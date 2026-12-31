"""Stateless async Microsoft Edge TTS engine yielding streamed MP3 chunks."""

from collections.abc import AsyncGenerator
import math
import re
from typing import Any

from app.core import (
    AudioFormat,
    BaseText2Speech,
    InvalidOptionsError,
    ModelLoadError,
    SynthesisError,
    SynthesisOptions,
)

_DEFAULT_SAMPLE_RATE = 24000
_MIN_RATE_PERCENT = -50
_MAX_RATE_PERCENT = 100
_PERCENT_RE = re.compile(r"^[+-]\d+%$")
_PITCH_RE = re.compile(r"^[+-]\d+Hz$")


def _validate_param(value: object, pattern: re.Pattern[str], name: str) -> str:
    """Validate an EdgeTTS prosody string such as '+0%' or '+0Hz'."""
    if not isinstance(value, str):
        raise InvalidOptionsError(f"EdgeTTS {name} must be a string.")
    cleaned = value.strip()
    if not pattern.match(cleaned):
        raise InvalidOptionsError(f"Invalid EdgeTTS {name} format: '{value}'.")
    return cleaned


def _validate_rate(value: object) -> str:
    """Validate an EdgeTTS rate string and enforce rate > -100%."""
    cleaned = _validate_param(value, _PERCENT_RE, "rate")
    if int(cleaned[:-1]) <= -100:
        raise InvalidOptionsError("EdgeTTS rate must be greater than '-100%'.")
    return cleaned


class EdgeTTSEngine(BaseText2Speech):
    """Stateless cloud TTS engine backed by the edge-tts library."""

    format: str = "mp3"
    mime_type: str = "audio/mpeg"
    model_id: str = "Edge TTS"

    def __init__(
        self,
        voice: str,
        *,
        rate: str = "+0%",
        volume: str = "+0%",
        pitch: str = "+0Hz",
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
    ) -> None:
        if not isinstance(voice, str) or not voice.strip():
            raise InvalidOptionsError("EdgeTTS voice must not be empty.")
        if sample_rate <= 0:
            raise InvalidOptionsError("EdgeTTS sample_rate must be greater than 0.")

        self.voice = voice.strip()
        self.rate = _validate_rate(rate)
        self.volume = _validate_param(volume, _PERCENT_RE, "volume")
        self.pitch = _validate_param(pitch, _PITCH_RE, "pitch")
        self._sample_rate = sample_rate

        self._edge_tts: Any = None

    @property
    def is_loaded(self) -> bool:
        """Return True once the edge-tts dependency has been initialized."""
        return self._edge_tts is not None

    @property
    def sample_rate(self) -> int:
        """Return the output sample rate in Hz (24 kHz mono MP3 by default)."""
        return self._sample_rate

    @property
    def output_format(self) -> AudioFormat:
        return AudioFormat(
            format=self.format,
            mime_type=self.mime_type,
            sample_rate=self.sample_rate,
        )

    async def load(self) -> None:
        """Lazily import edge-tts so deployments without it can still start."""
        if self._edge_tts is not None:
            return

        try:
            import edge_tts
        except ImportError as exc:
            raise ModelLoadError(
                self.model_id,
                "Missing dependency 'edge-tts'. Install it with: pip install edge-tts",
            ) from exc

        self._edge_tts = edge_tts

    def _resolve_voice(self, options: SynthesisOptions) -> str:
        """Resolve voice precedence: options.voice -> options.extra['voice'] -> self.voice."""
        extra_voice = options.extra.get("voice") if options.extra else None

        if options.voice is not None:
            raw_voice = options.voice
        elif extra_voice is not None:
            raw_voice = extra_voice
        else:
            return self.voice

        if not isinstance(raw_voice, str):
            raise InvalidOptionsError("EdgeTTS voice override must be a string.")
        cleaned = raw_voice.strip()
        if not cleaned:
            raise InvalidOptionsError("EdgeTTS voice override must not be empty.")
        return cleaned

    def _resolve_rate(self, speed: float, override: object | None) -> str:
        """Convert request speed into a clamped EdgeTTS rate percentage string.

        When an explicit rate override is provided, it takes precedence over
        both self.rate and request speed.
        """
        if override is not None:
            return _validate_rate(override)

        base_speed = 1.0 + int(self.rate[:-1]) / 100.0
        effective_percent = round((base_speed * speed - 1.0) * 100)
        clamped = max(_MIN_RATE_PERCENT, min(_MAX_RATE_PERCENT, effective_percent))
        return f"{clamped:+d}%"

    async def iter_audio(
        self,
        text: str,
        options: SynthesisOptions | None = None,
    ) -> AsyncGenerator[bytes, None]:
        """Asynchronously yield raw MP3 byte chunks for the upper-layer queue.

        Unlike PiperEngine.iter_pcm(), this runs directly on the event loop
        without a worker thread and stops immediately on task cancellation.
        """
        # Skip empty or punctuation-only text to avoid EdgeTTS NoAudioReceived errors
        if not text or not any(ch.isalnum() for ch in text):
            return

        opts = options or SynthesisOptions()
        if not math.isfinite(opts.speed) or opts.speed <= 0:
            raise InvalidOptionsError("Synthesis speed must be a finite number greater than 0.")

        if not self.is_loaded:
            await self.load()

        # Snapshot the module reference so concurrent close() calls cannot break streaming
        edge_tts = self._edge_tts
        if edge_tts is None:
            raise ModelLoadError(self.model_id, "EdgeTTS engine is not initialized.")

        extra = opts.extra or {}
        voice = self._resolve_voice(opts)
        rate = self._resolve_rate(opts.speed, extra.get("rate"))
        volume = (
            _validate_param(extra["volume"], _PERCENT_RE, "volume")
            if extra.get("volume") is not None
            else self.volume
        )
        pitch = (
            _validate_param(extra["pitch"], _PITCH_RE, "pitch")
            if extra.get("pitch") is not None
            else self.pitch
        )

        try:
            # Create a fresh Communicate instance per request to keep the engine stateless
            communicate = edge_tts.Communicate(
                text=text,
                voice=voice,
                rate=rate,
                volume=volume,
                pitch=pitch,
            )
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    audio_bytes = chunk.get("data")
                    if audio_bytes:
                        yield audio_bytes
        except (InvalidOptionsError, ModelLoadError, SynthesisError):
            raise
        except Exception as exc:
            raise SynthesisError(
                f"EdgeTTS synthesis failed: {exc}", model_id=self.model_id
            ) from exc

    async def close(self) -> None:
        """Clear the cached module reference."""
        self._edge_tts = None