"""Local Piper ONNX voice engine with stateless speed scaling and raw PCM iteration."""

import asyncio
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing
import io
from pathlib import Path
import re
import threading
from typing import Any
import wave
import math

from app.config import BASE_DIR
from app.core import (
    InvalidOptionsError, 
    ModelLoadError, 
    SynthesisError,
    AudioData,
    AudioFormat,
    SynthesisOptions,
    BaseText2Speech,
    iter_sync_in_thread
)

_PARAGRAPH_SPLIT_RE = re.compile(r"\r?\n+")
_MIN_LENGTH_SCALE = 0.25
_MAX_LENGTH_SCALE = 4.0
_MIN_SPEED = 0.25 
_MAX_SPEED = 4.0


def _validate_speed(speed: float) -> None:
    if not math.isfinite(speed) or not (_MIN_SPEED <= speed <= _MAX_SPEED):
        raise InvalidOptionsError(
            f"Synthesis speed must be between {_MIN_SPEED} and {_MAX_SPEED}."
        )


class PiperEngine(BaseText2Speech):
    """Stateless local TTS engine powered by Piper ONNX models."""

    model_id: str = "Piper TTS"

    def __init__(
        self,
        model_path: str | Path,
        *,
        # model_id: str = "piper",
        config_path: str | Path | None = None,
        length_scale: float = 1.0,
        noise_scale: float = 0.667,
        noise_w_scale: float = 0.8,
        speaker_id: int | None = None,
        use_cuda: bool = False,
        newline_pause: float = 0.50,
    ) -> None:
        if length_scale <= 0:
            raise InvalidOptionsError("Piper length_scale must be greater than 0.")
        if newline_pause < 0:
            raise InvalidOptionsError("Piper newline_pause must not be negative.")

        # self.model_id = model_id
        self.model_path = self._resolve_path(model_path)
        self.config_path = (
            self._resolve_path(config_path) if config_path is not None else None
        )
        self.length_scale = length_scale
        self.noise_scale = noise_scale
        self.noise_w_scale = noise_w_scale
        self.speaker_id = speaker_id
        self.use_cuda = use_cuda
        self.newline_pause = newline_pause

        self._voice: Any = None
        self._load_lock = asyncio.Lock()

    @staticmethod
    def _resolve_path(raw_path: str | Path) -> Path:
        """Resolve relative ONNX model paths against the project root directory."""
        path = Path(raw_path)
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def is_loaded(self) -> bool:
        """Return True when the ONNX voice model is loaded in memory."""
        return self._voice is not None

    @property
    def sample_rate(self) -> int:
        """Return the active Piper model sample rate in Hz."""
        if self._voice is None:
            return 22050
        return int(self._voice.config.sample_rate)

    def _load_sync(self) -> Any:
        """Blocking loader executed in a worker thread."""
        if not self.model_path.is_file():
            raise ModelLoadError(
                self.model_id, f"ONNX model file not found: '{self.model_path}'."
            )
        if self.config_path is not None and not self.config_path.is_file():
            raise ModelLoadError(
                self.model_id, f"Piper config file not found: '{self.config_path}'."
            )

        try:
            from piper_tts.voice import PiperVoice
        except ImportError as exc:
            try:
                from piper.voice import PiperVoice
            except ImportError:
                raise ModelLoadError(
                    self.model_id,
                    "Missing dependency 'piper-tts'. Install it with: pip install piper-tts",
                ) from exc

        try:
            return PiperVoice.load(
                str(self.model_path),
                config_path=str(self.config_path) if self.config_path else None,
                use_cuda=self.use_cuda,
            )
        except Exception as exc:
            raise ModelLoadError(self.model_id, str(exc)) from exc

    async def load(self) -> None:
        """Load the Piper ONNX model into memory without blocking the event loop."""
        if self._voice is not None:
            return

        async with self._load_lock:
            if self._voice is not None:
                return
            self._voice = await asyncio.to_thread(self._load_sync)

    @staticmethod
    def _split_paragraphs(text: str) -> list[str]:
        """Split text strictly on newline boundaries so Piper preserves in-sentence prosody."""
        return [
            part.strip()
            for part in _PARAGRAPH_SPLIT_RE.split(text)
            if part.strip() and any(ch.isalnum() for ch in part)
        ]

    def _resolve_length_scale(self, speed: float) -> float:
        """Convert request speed into a clamped Piper length_scale (smaller means faster)."""
        _validate_speed(speed=speed)
        
        raw_scale = self.length_scale / speed
        return max(_MIN_LENGTH_SCALE, min(_MAX_LENGTH_SCALE, raw_scale))

    def _build_silence_pcm(self, sample_rate: int, speed: float) -> bytes:
        """Generate 16-bit mono zero-PCM silence bytes scaled inversely with speed."""
        _validate_speed(speed=speed)
        
        if self.newline_pause <= 0:
            return b""
        scaled_pause = self.newline_pause / speed
        silence_frames = int(sample_rate * scaled_pause)
        return b"\x00" * (silence_frames * 2)

    def _iter_paragraph_pcm(
        self,
        voice: Any,
        paragraph: str,
        *,
        length_scale: float,
        speaker_id: int | None,
    ) -> Iterator[bytes]:
        """Yield raw 16-bit mono PCM byte chunks for a single paragraph."""
        try:
            from piper_tts.config import SynthesisConfig
        except ImportError:
            try:
                from piper.config import SynthesisConfig
            except ImportError:
                for pcm_bytes in voice.synthesize_stream_raw(
                    paragraph,
                    speaker_id=speaker_id,
                    length_scale=length_scale,
                    noise_scale=self.noise_scale,
                    noise_w=self.noise_w_scale,
                ):
                    if pcm_bytes:
                        yield pcm_bytes
                return

        syn_config = SynthesisConfig(
            speaker_id=speaker_id,
            length_scale=length_scale,
            noise_scale=self.noise_scale,
            noise_w_scale=self.noise_w_scale,
        )
        for chunk in voice.synthesize(paragraph, syn_config=syn_config):
            if chunk.audio_int16_bytes:
                yield chunk.audio_int16_bytes

    def _iter_text_pcm(
        self,
        voice: Any,
        text: str,
        options: SynthesisOptions,
        *,
        stop_event: threading.Event | None = None,
    ) -> Iterator[bytes]:
        """Yield raw 16-bit mono PCM chunks across paragraphs with zero-PCM newline pauses."""
        _validate_speed(options.speed)
        
        paragraphs = self._split_paragraphs(text)
        if not paragraphs:
            return

        sample_rate = int(voice.config.sample_rate)
        effective_length_scale = self._resolve_length_scale(options.speed)
        speaker_id = options.extra.get("speaker_id", self.speaker_id)
        silence_pcm = self._build_silence_pcm(sample_rate, options.speed)

        has_emitted_audio = False
        pending_silence = False

        for paragraph in paragraphs:
            if stop_event is not None and stop_event.is_set():
                return

            if has_emitted_audio and silence_pcm:
                pending_silence = True

            for pcm_bytes in self._iter_paragraph_pcm(
                voice,
                paragraph,
                length_scale=effective_length_scale,
                speaker_id=speaker_id,
            ):
                if stop_event is not None and stop_event.is_set():
                    return
                if not pcm_bytes:
                    continue

                # Emit paragraph silence only right before the next non-empty audio chunk
                if pending_silence:
                    yield silence_pcm
                    pending_silence = False

                has_emitted_audio = True
                yield pcm_bytes

    def iter_pcm(
        self,
        text: str,
        options: SynthesisOptions | None = None,
        *,
        stop_event: threading.Event | None = None,
    ) -> Iterator[bytes]:
        """Synchronously yield raw 16-bit mono PCM chunks for an already-loaded model.

        Callers in async services should invoke ``await engine.load()`` first and
        consume this generator inside a worker thread backed by their own queue.
        """
        if not text or not text.strip():
            return

        opts = options or SynthesisOptions()
        _validate_speed(opts.speed)

        # Snapshot the loaded voice reference so concurrent close() calls cannot break iteration
        voice = self._voice
        if voice is None:
            raise ModelLoadError(
                self.model_id,
                "Piper voice model is not loaded. Call 'await engine.load()' first.",
            )

        try:
            yield from self._iter_text_pcm(voice, text, opts, stop_event=stop_event)
        except (InvalidOptionsError, ModelLoadError, SynthesisError):
            raise
        except Exception as exc:
            raise SynthesisError(
                f"Piper PCM synthesis failed: {exc}", model_id=self.model_id
            ) from exc

    @property
    def output_format(self) -> AudioFormat:
        return AudioFormat(
            format="pcm_s16le",
            mime_type="audio/pcm",
            sample_rate=self.sample_rate,
            channels=1,
            sample_width=2,
        )

    async def iter_audio(
        self,
        text: str,
        options: SynthesisOptions | None = None,
    ) -> AsyncGenerator[bytes, None]:
        opts = options or SynthesisOptions()
        async with aclosing(
            iter_sync_in_thread(
                lambda stop_event: self.iter_pcm(text, opts, stop_event=stop_event),
                thread_name=f"piper-stream-{self.model_id}",
            )
        ) as stream:
            async for chunk in stream:
                yield chunk
    
    
    def _synthesize_sync(
        self, voice: Any, text: str, options: SynthesisOptions
    ) -> AudioData:
        """Run CPU-bound Piper inference and wrap PCM frames into an in-memory WAV payload."""
        sample_rate = int(voice.config.sample_rate)
        raw_pcm = b"".join(self._iter_text_pcm(voice, text, options))
        if not raw_pcm:
            return AudioData(
                data=b"",
                format="wav",
                mime_type="audio/wav",
                sample_rate=sample_rate,
            )

        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)  # 16-bit PCM
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(raw_pcm)

        return AudioData(
            data=wav_buffer.getvalue(),
            format="wav",
            mime_type="audio/wav",
            sample_rate=sample_rate,
        )

    async def synthesize(
        self,
        text: str,
        options: SynthesisOptions | None = None,
    ) -> AudioData:
        """Synthesize text to a complete in-memory WAV payload without mutating engine state."""
        if not text or not text.strip():
            return AudioData(
                data=b"",
                format="wav",
                mime_type="audio/wav",
                sample_rate=self.sample_rate if self.is_loaded else None,
            )

        opts = options or SynthesisOptions()
        # if opts.speed <= 0:
        #     raise InvalidOptionsError("Synthesis speed must be greater than 0.")
        _validate_speed(opts.speed)

        if not self.is_loaded:
            await self.load()

        voice = self._voice
        if voice is None:
            raise ModelLoadError(self.model_id, "Piper voice model is not loaded.")

        try:
            return await asyncio.to_thread(self._synthesize_sync, voice, text, opts)
        except (InvalidOptionsError, ModelLoadError, SynthesisError):
            raise
        except Exception as exc:
            raise SynthesisError(
                f"Piper synthesis failed: {exc}", model_id=self.model_id
            ) from exc

    async def close(self) -> None:
        """Release references to the loaded ONNX voice session."""
        self._voice = None
