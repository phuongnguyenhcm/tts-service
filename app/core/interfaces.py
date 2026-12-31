from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing
from typing import Any, Generic, TypeVar

from .types import AudioData, AudioFormat, SynthesisOptions

_Product = TypeVar("_Product")


class BaseFactory(ABC, Generic[_Product]):
    @classmethod
    @abstractmethod
    def _create(cls, cfg: Mapping[str, Any]) -> _Product:
        raise NotImplementedError

    @classmethod
    def create(cls, cfg: Mapping[str, Any]) -> _Product:
        return cls._create(cfg)


class BaseTextNormalizer(ABC):
    @abstractmethod
    async def _normalize(self, text: str) -> str: ...

    async def normalize(self, text: str) -> str:
        return await self._normalize(text)


class BaseText2Speech(ABC):
    """Unified async streaming contract for both local (sync) and cloud (async) TTS."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @property
    @abstractmethod
    def output_format(self) -> AudioFormat: ...

    @abstractmethod
    async def load(self) -> None: ...

    @abstractmethod
    def iter_audio(
        self,
        text: str,
        options: SynthesisOptions | None = None,
    ) -> AsyncGenerator[bytes, None]:
        """Yield encoded/raw audio chunks asynchronously as they are produced."""
        ...

    async def synthesize(
        self,
        text: str,
        options: SynthesisOptions | None = None,
    ) -> AudioData:
        """Default full-audio helper built on top of iter_audio()."""
        chunks: list[bytes] = []
        async with aclosing(self.iter_audio(text, options)) as stream:
            async for chunk in stream:
                if chunk:
                    chunks.append(chunk)

        fmt = self.output_format
        return AudioData(
            data=b"".join(chunks),
            format=fmt.format,
            mime_type=fmt.mime_type,
            sample_rate=fmt.sample_rate,
        )

    async def close(self) -> None:
        """Release resources (no-op by default for stateless engines)."""
        return None
