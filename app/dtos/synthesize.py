from typing import Any
from pydantic import BaseModel, Field, field_validator

from app.core import MAX_SPEED, MIN_SPEED, OutputFormat, SynthesisOptions


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000)
    model_id: str = Field(..., min_length=1)
    voice: str | None = None
    speed: float = Field(default=1.0, ge=MIN_SPEED, le=MAX_SPEED, allow_inf_nan=False)
    output_format: OutputFormat = "mp3"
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
            output_format=self.output_format,
            extra=self.extra,
        )
