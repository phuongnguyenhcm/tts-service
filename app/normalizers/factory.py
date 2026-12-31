from collections.abc import Mapping
from typing import Any

from app.core import BaseFactory, BaseTextNormalizer, InvalidOptionsError

from .basic import BasicNormalizer


class NormalizerFactory(BaseFactory[BaseTextNormalizer]):
    @classmethod
    def _create(cls, cfg: Mapping[str, Any]) -> BaseTextNormalizer:
        normalizer_type = cfg.get("type", "basic")

        if isinstance(normalizer_type, str) and normalizer_type.lower() == "basic":
            return BasicNormalizer()

        raise InvalidOptionsError(f"Unsupported normalizer type '{normalizer_type}'.")

