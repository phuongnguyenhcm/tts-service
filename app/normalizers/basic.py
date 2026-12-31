from app.core import (
    BaseTextNormalizer
)

class BasicNormalizer(BaseTextNormalizer):
    async def _normalize(self, text: str) -> str:
        return text