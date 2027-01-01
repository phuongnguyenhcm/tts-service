from collections.abc import AsyncGenerator
from dataclasses import dataclass
import io
import struct
import wave

import lameenc

from .types import OutputFormat


@dataclass(frozen=True, slots=True)
class EncodedMeta:
    format: OutputFormat
    mime_type: str
    ext: str


_FORMAT_META: dict[OutputFormat, EncodedMeta] = {
    "mp3": EncodedMeta(format="mp3", mime_type="audio/mpeg", ext="mp3"),
    "wav": EncodedMeta(format="wav", mime_type="audio/wav", ext="wav"),
    "pcm": EncodedMeta(format="pcm", mime_type="audio/pcm", ext="pcm"),
}


class AudioEncoder:
    """Chuyển đổi Raw PCM (16-bit signed LE) sang mp3, wav hoặc giữ nguyên pcm."""

    def __init__(self, mp3_bitrate: int = 64, mp3_quality: int = 5) -> None:
        self.mp3_bitrate = mp3_bitrate
        self.mp3_quality = mp3_quality

    @staticmethod
    def get_meta(fmt: OutputFormat) -> EncodedMeta:
        return _FORMAT_META[fmt]

    def _new_mp3_encoder(self, sample_rate: int, channels: int) -> lameenc.Encoder:
        enc = lameenc.Encoder()
        enc.set_bit_rate(self.mp3_bitrate)
        enc.set_in_sample_rate(sample_rate)
        enc.set_channels(channels)
        enc.set_quality(self.mp3_quality)
        return enc

    @staticmethod
    def _build_streaming_wav_header(
        sample_rate: int, channels: int = 1, sample_width: int = 2
    ) -> bytes:
        """Tạo 44-byte WAV header với kích thước 0xFFFFFFFF cho streaming."""
        unknown_size = 0xFFFFFFFF
        return struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            unknown_size,
            b"WAVE",
            b"fmt ",
            16,
            1,
            channels,
            sample_rate,
            sample_rate * channels * sample_width,
            channels * sample_width,
            sample_width * 8,
            b"data",
            unknown_size,
        )

    async def encode_stream(
        self,
        pcm_stream: AsyncGenerator[bytes, None],
        *,
        fmt: OutputFormat,
        sample_rate: int,
        channels: int = 1,
        sample_width: int = 2,
    ) -> AsyncGenerator[bytes, None]:
        """Bọc PCM AsyncGenerator thành stream theo định dạng mong muốn."""
        try:
            if fmt == "pcm":
                async for chunk in pcm_stream:
                    yield chunk
            elif fmt == "wav":
                header_sent = False
                async for chunk in pcm_stream:
                    if not header_sent:
                        yield self._build_streaming_wav_header(
                            sample_rate, channels, sample_width
                        )
                        header_sent = True
                    yield chunk
            else:  # mp3
                encoder = self._new_mp3_encoder(sample_rate, channels)
                has_audio = False
                async for chunk in pcm_stream:
                    has_audio = True
                    if mp3_bytes := encoder.encode(chunk):
                        yield bytes(mp3_bytes)
                if has_audio and (tail := encoder.flush()):
                    yield bytes(tail)
        finally:
            await pcm_stream.aclose()

    def encode_bytes(
        self,
        raw_pcm: bytes,
        *,
        fmt: OutputFormat,
        sample_rate: int,
        channels: int = 1,
        sample_width: int = 2,
    ) -> bytes:
        """Nén toàn bộ buffer PCM (dùng cho endpoint /synthesize download)."""
        if not raw_pcm or fmt == "pcm":
            return raw_pcm

        if fmt == "wav":
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(channels)
                wf.setsampwidth(sample_width)
                wf.setframerate(sample_rate)
                wf.writeframes(raw_pcm)
            return buf.getvalue()

        # mp3
        encoder = self._new_mp3_encoder(sample_rate, channels)
        return bytes(encoder.encode(raw_pcm)) + bytes(encoder.flush())
