"""Minimal factory mapping models.json voice configs to engine instances."""

from collections.abc import Mapping
from typing import Any

from app.core import BaseFactory, InvalidOptionsError, BaseText2Speech
from .edge_engine import EdgeTTSEngine
from .piper_engine import PiperEngine


class EngineFactory(BaseFactory[BaseText2Speech]):
    @classmethod
    def _create(cls, cfg: Mapping[str, Any]) -> BaseText2Speech:
        """Create a Piper or EdgeTTS engine from a model's 'voice' config dict."""
        engine_type = cfg.get("type")

        if engine_type == "piper":
            return PiperEngine(
                model_path=cfg["model_path"],
                length_scale=cfg.get("length_scale", 1.0),
                noise_scale=cfg.get("noise_scale", 0.667),
                noise_w_scale=cfg.get("noise_w_scale", 0.8),
                speaker_id=cfg.get("speaker_id"),
                use_cuda=cfg.get("use_cuda", False),
                newline_pause=cfg.get("newline_pause", 0.50),
            )

        if engine_type == "edge":
            return EdgeTTSEngine(
                voice=cfg["voice"],
                rate=cfg.get("rate", "+0%"),
                volume=cfg.get("volume", "+0%"),
                pitch=cfg.get("pitch", "+0Hz"),
            )

        raise InvalidOptionsError(f"Unsupported voice type '{engine_type}'.")
