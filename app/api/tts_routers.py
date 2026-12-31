from collections.abc import AsyncGenerator
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.core import MAX_SPEED, MIN_SPEED, SynthesisOptions
from app.services import SpeechService

logger = logging.getLogger(__name__)

tts_router = APIRouter(prefix="/tts", tags=["TTS"])


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000)
    model_id: str = Field(..., min_length=1)
    voice: str | None = None
    speed: float = Field(default=1.0, ge=MIN_SPEED, le=MAX_SPEED, allow_inf_nan=False)
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("text", "model_id")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty or whitespace")
        return cleaned

    def to_options(self) -> SynthesisOptions:
        return SynthesisOptions(
            voice=self.voice,
            speed=self.speed,
            extra=self.extra,
        )


def _get_service(request: Request) -> SpeechService:
    return request.app.state.speech_service


@tts_router.get("/models")
async def list_models(request: Request) -> list[dict[str, Any]]:
    return _get_service(request).registry.list_models()


@tts_router.post("/synthesize/stream")
async def synthesize_stream(payload: SynthesizeRequest, request: Request) -> Response:
    service = _get_service(request)
    try:
        audio_stream = await service.prepare_stream(
            payload.model_id,
            payload.text,
            payload.to_options(),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    stream = audio_stream.chunks
    # Kéo chunk đầu để nếu lỗi (normalizer/engine/extra) trước byte đầu thì vẫn trả 4xx/5xx chuẩn
    try:
        first_chunk = await anext(stream)
    except StopAsyncIteration:
        await stream.aclose()
        return Response(
            content=b"",
            media_type=audio_stream.media_type,
            headers=audio_stream.headers,
        )
    except Exception:
        await stream.aclose()
        raise

    async def _body() -> AsyncGenerator[bytes, None]:
        try:
            yield first_chunk
            async for chunk in stream:
                yield chunk
        except Exception:
            logger.exception(
                "TTS stream failed mid-flight for model '%s'", payload.model_id
            )
            raise
        finally:
            # Đóng generator -> hủy norm_task/tts_task -> nhả entry.semaphore -> bật stop_event của Piper
            await stream.aclose()

    return StreamingResponse(
        _body(),
        media_type=audio_stream.media_type,
        headers=audio_stream.headers,
    )


@tts_router.post("/synthesize")
async def synthesize(payload: SynthesizeRequest, request: Request) -> Response:
    service = _get_service(request)
    try:
        audio = await service.synthesize(
            payload.model_id,
            payload.text,
            payload.to_options(),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    ext = (audio.format or "bin").strip().lstrip(".")
    headers = {
        "Content-Disposition": f'attachment; filename="speech.{ext}"',
        "X-Model-Id": payload.model_id,
        "X-Audio-Format": audio.format,
        "Cache-Control": "no-store",
    }
    if audio.sample_rate is not None:
        headers["X-Audio-Sample-Rate"] = str(audio.sample_rate)

    return Response(
        content=audio.data,
        media_type=audio.mime_type,
        headers=headers,
    )

