from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TYPE_CHECKING

from .exceptions import InvalidOptionsError

if TYPE_CHECKING:
    from .interfaces import BaseText2Speech, BaseTextNormalizer

MIN_SPEED = 0.25
MAX_SPEED = 4.0


@dataclass(frozen=True, slots=True)
class ModelEntry:
    """Runtime bundle representing a single model entry from models.json."""

    id: str
    description: str
    preload: bool
    max_concurrency: int
    semaphore: asyncio.Semaphore
    chunk_cfg: dict[str, Any]
    normalizer: BaseTextNormalizer
    engine: BaseText2Speech
    normalizer_cfg: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkingConfig:
    """Progressive chunking thresholds bound to a composite TTS model."""

    first_chunk_chars: int = 180
    max_chunk_chars: int = 700

    def __post_init__(self) -> None:
        if self.first_chunk_chars <= 0 or self.max_chunk_chars <= 0:
            raise InvalidOptionsError(
                "first_chunk_chars and max_chunk_chars must be greater than 0."
            )


@dataclass(frozen=True)
class ModelSpec:
    """Static definition of a distributable end-to-end TTS pipeline (server scope)."""

    id: str
    voice: dict[str, Any]
    normalizer: dict[str, Any] = field(default_factory=lambda: {"type": "basic"})
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    description: str = ""
    preload: bool = False
    max_concurrency: int = 1

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise InvalidOptionsError("ModelSpec.id must not be empty.")
        if not self.voice.get("type"):
            raise InvalidOptionsError(f"ModelSpec '{self.id}' is missing voice.type.")
        if not self.normalizer.get("type"):
            raise InvalidOptionsError(
                f"ModelSpec '{self.id}' is missing normalizer.type."
            )
        if self.max_concurrency < 1:
            raise InvalidOptionsError(
                f"ModelSpec '{self.id}' must have max_concurrency >= 1."
            )


OutputFormat = Literal["mp3", "wav", "pcm"]
VALID_OUTPUT_FORMATS: tuple[OutputFormat, ...] = ("mp3", "wav", "pcm")


@dataclass(frozen=True)
class SynthesisOptions:
    """Per-request runtime overrides passed to voice engines (request scope)."""

    voice: str | None = None
    speed: float = 1.0
    output_format: OutputFormat = "mp3"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            isinstance(self.speed, bool)
            or not isinstance(self.speed, (int, float))
            or not math.isfinite(self.speed)
            or not (MIN_SPEED <= self.speed <= MAX_SPEED)
        ):
            raise InvalidOptionsError(
                f"Synthesis speed must be between {MIN_SPEED} and {MAX_SPEED}."
            )

        if self.output_format not in VALID_OUTPUT_FORMATS:
            raise InvalidOptionsError(
                f"output_format must be one of {VALID_OUTPUT_FORMATS}."
            )


@dataclass(frozen=True)
class AudioData:
    """Complete synthesized audio payload for a single text segment (chunk scope)."""

    data: bytes
    format: str  # "wav" | "mp3"
    mime_type: str  # "audio/wav" | "audio/mpeg"
    sample_rate: int | None = None

    @property
    def is_empty(self) -> bool:
        return len(self.data) == 0


@dataclass(frozen=True)
class AudioChunk:
    """Synthesized audio paired with streaming metadata yielded to routers (chunk scope)."""

    index: int
    audio: AudioData
    pause_after: float = 0.0

    def __post_init__(self) -> None:
        if self.index < 0:
            raise InvalidOptionsError("AudioChunk.index must not be negative.")
        if self.pause_after < 0:
            raise InvalidOptionsError("AudioChunk.pause_after must not be negative.")


@dataclass(slots=True)
class AudioStream:
    """Prepared HTTP streaming response metadata and async byte iterator."""

    media_type: str
    headers: Mapping[str, str]
    chunks: AsyncGenerator[bytes, None]


@dataclass(frozen=True, slots=True)
class AudioFormat:
    """Output stream metadata advertised by a TTS engine."""

    format: str  # "pcm_s16le" | "mp3" | "wav"
    mime_type: str  # "audio/pcm" | "audio/mpeg"
    sample_rate: int
    channels: int = 1
    sample_width: int | None = (
        None  # byte/sample (ví dụ: 2 cho pcm_s16le, None cho mp3)
    )
