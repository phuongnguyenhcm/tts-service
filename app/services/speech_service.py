"""Orchestration service running the Chunk -> Normalize -> Synthesize pipeline."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from app.services import ModelRegistry

from app.core import (
    TextChunker,
    InvalidOptionsError,
    AudioData,
    AudioEncoder,   # thêm
    AudioStream,
    ModelEntry,
    OutputFormat,   # thêm
    SynthesisOptions,
)

class SpeechService:
    """Engine-agnostic orchestrator: TextChunker -> Normalizer -> TTS -> AudioQueue."""

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        encoder: AudioEncoder | None = None,  
        text_queue_size: int = 4,
        audio_queue_size: int = 4,
    ) -> None:
        if text_queue_size < 1 or audio_queue_size < 1:
            raise InvalidOptionsError("Queue sizes must be at least 1.")
        self.registry = registry
        self.encoder = encoder or AudioEncoder()
        self.text_queue_size = text_queue_size
        self.audio_queue_size = audio_queue_size    

    async def prepare_stream(
        self,
        model_id: str,
        text: str,
        options: SynthesisOptions | None = None,
    ) -> AudioStream:
        """Validate/clean/chunk input, ensure engine is loaded, and return an AudioStream."""
        if not text or not text.strip():
            raise InvalidOptionsError("Input text must not be empty.")

        opts = options or SynthesisOptions()
        entry = self.registry.get(model_id)

        raw_chunks = self._chunk_text(text, entry)
        if not raw_chunks:
            raise InvalidOptionsError("Input text has no readable content after cleaning.")

        # Trong prepare_stream(...)
        if not entry.engine.is_loaded:
            await entry.engine.load()
        
        passthrough = self._should_passthrough(entry, opts.output_format)
        headers, media_type = self._build_headers(entry, opts.output_format)
        raw_stream = self._run_pipeline(entry, raw_chunks, opts)
        
        if passthrough:
            chunks = raw_stream
        else:
            engine_fmt = entry.engine.output_format
            chunks = self.encoder.encode_stream(
                raw_stream,
                fmt=opts.output_format,
                sample_rate=engine_fmt.sample_rate,
                channels=engine_fmt.channels,
                sample_width=engine_fmt.sample_width or 2,
            )
        return AudioStream(media_type=media_type, headers=headers, chunks=chunks)

    def _build_headers(
        self, entry: ModelEntry, output_format: OutputFormat
    ) -> tuple[dict[str, str], str]:
        """Build HTTP stream headers and media type from engine format and target output."""
        engine_fmt = entry.engine.output_format
        meta = self.encoder.get_meta(output_format)
        headers = {
            "X-Model-Id": entry.id,
            "X-Audio-Format": meta.format,
            "X-Audio-Sample-Rate": str(engine_fmt.sample_rate),
            "X-Audio-Channels": str(engine_fmt.channels),
            "Cache-Control": "no-cache",
        }
        if output_format in ("pcm", "wav") and engine_fmt.sample_width is not None:
            headers["X-Audio-Sample-Width"] = str(engine_fmt.sample_width)
        return headers, meta.mime_type   

    @staticmethod
    def _chunk_text(text: str, entry: ModelEntry) -> list[str]:
        """Clean and split text using the model's chunk_cfg thresholds."""
        first_chars = entry.chunk_cfg.get("first_chunk_chars", 180)
        max_chars = entry.chunk_cfg.get("max_chunk_chars", 700)
        if first_chars <= 0 or max_chars <= 0:
            raise InvalidOptionsError(
                "first_chunk_chars and max_chunk_chars must be greater than 0."
            )
        return TextChunker.split(
            text,
            first_chunk_chars=first_chars,
            max_chunk_chars=max_chars,
        )

    @staticmethod
    def _should_passthrough(entry: ModelEntry, output_format: OutputFormat) -> bool:
        """Pass-through khi engine đã xuất định dạng nén (vd: Edge trả mp3)."""
        engine_fmt = entry.engine.output_format.format
        if engine_fmt.startswith("pcm"):
            return False
        if engine_fmt == output_format:
            return True
        raise InvalidOptionsError(
            f"Model '{entry.id}' outputs '{engine_fmt}' and does not support '{output_format}'."
        )

    async def _run_pipeline(
        self,
        entry: ModelEntry,
        raw_chunks: list[str],
        options: SynthesisOptions,
    ) -> AsyncGenerator[bytes, None]:
        """Run Normalizer and TTS concurrently across bounded queues."""
        text_queue: asyncio.Queue[str | Exception | None] = asyncio.Queue(
            maxsize=self.text_queue_size
        )
        audio_queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue(
            maxsize=self.audio_queue_size
        )

        async def _normalize_worker() -> None:
            """Chặng 1: đưa từng chunk qua Normalizer (có thể gọi LLM) -> text_queue."""
            try:
                for raw_chunk in raw_chunks:
                    normalized = await entry.normalizer.normalize(raw_chunk)
                    if normalized.strip():
                        await text_queue.put(normalized)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await text_queue.put(exc)
            else:
                await text_queue.put(None)

        async def _tts_worker() -> None:
            """Chặng 2: lấy chunk đã chuẩn hóa -> engine.iter_audio() -> audio_queue."""
            try:
                while True:
                    item = await text_queue.get()
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        raise item

                    async with aclosing(
                        entry.engine.iter_audio(item, options)
                    ) as audio_stream:
                        async for audio_bytes in audio_stream:
                            if audio_bytes:
                                await audio_queue.put(audio_bytes)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await audio_queue.put(exc)
            else:
                await audio_queue.put(None)

        async with entry.semaphore:
            norm_task = asyncio.create_task(
                _normalize_worker(), name=f"norm-{entry.id}"
            )
            tts_task = asyncio.create_task(
                _tts_worker(), name=f"tts-{entry.id}"
            )

            try:
                while True:
                    item = await audio_queue.get()
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        raise item
                    yield item
            finally:
                for task in (norm_task, tts_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(norm_task, tts_task, return_exceptions=True)
    
    async def synthesize(
        self,
        model_id: str,
        text: str,
        options: SynthesisOptions | None = None,
    ) -> AudioData:
        """Clean, normalize, and synthesize text into a complete encoded audio payload."""
        if not text or not text.strip():
            raise InvalidOptionsError("Input text must not be empty.")

        opts = options or SynthesisOptions()
        entry = self.registry.get(model_id)

        raw_chunks = self._chunk_text(text, entry)
        if not raw_chunks:
            raise InvalidOptionsError("Input text has no readable content after cleaning.")

        if not entry.engine.is_loaded:
            await entry.engine.load()

        passthrough = self._should_passthrough(entry, opts.output_format)

        normalized_parts: list[str] = []
        for raw_chunk in raw_chunks:
            normalized = await entry.normalizer.normalize(raw_chunk)
            if normalized.strip():
                normalized_parts.append(normalized.strip())

        normalized_text = "\n".join(normalized_parts)
        if not normalized_text:
            raise InvalidOptionsError("Input text has no readable content after cleaning.")

        pcm_parts: list[bytes] = []
        async with entry.semaphore:
            async with aclosing(
                entry.engine.iter_audio(normalized_text, opts)
            ) as audio_stream:
                async for audio_bytes in audio_stream:
                    if audio_bytes:
                        pcm_parts.append(audio_bytes)

        raw_audio = b"".join(pcm_parts)
        engine_fmt = entry.engine.output_format
        meta = self.encoder.get_meta(opts.output_format)

        if passthrough:
            encoded_data = raw_audio
        else:
            encoded_data = await asyncio.to_thread(
                self.encoder.encode_bytes,
                raw_audio,
                fmt=opts.output_format,
                sample_rate=engine_fmt.sample_rate,
                channels=engine_fmt.channels,
                sample_width=engine_fmt.sample_width or 2,
            )

        return AudioData(
            data=encoded_data,
            format=meta.ext,
            mime_type=meta.mime_type,
            sample_rate=engine_fmt.sample_rate,
        )        
