"""Model registry loading models.json with shared Piper engine and semaphore reuse."""

import asyncio
import json
from pathlib import Path
from typing import Any

from app.config import BASE_DIR
from app.core import BaseText2Speech, InvalidOptionsError, ModelEntry
from app.engines import EngineFactory
from app.normalizers.factory import NormalizerFactory


class ModelRegistry:
    """Stores configured TTS models and deduplicates shared local ONNX engines."""

    def __init__(self, entries: dict[str, ModelEntry]) -> None:
        self._entries = entries

    @staticmethod
    def _resolve_path(raw_path: str) -> Path:
        """Resolve a relative model path against BASE_DIR for consistent cache keys."""
        path = Path(raw_path)
        return path.resolve() if path.is_absolute() else (BASE_DIR / path).resolve()

    @classmethod
    def from_json_file(
        cls,
        path: str | Path,
        *,
        normalizer_factory: NormalizerFactory | None = None,
    ) -> "ModelRegistry":
        """Load model entries from a models.json array."""
        config_path = Path(path)
        specs = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(specs, list):
            raise InvalidOptionsError("models.json root must be a JSON array.")
        if normalizer_factory is None:
            normalizer_factory = NormalizerFactory()

        # Pre-compute the strictest concurrency cap per local ONNX file
        piper_limits: dict[str, int] = {}
        for spec in specs:
            model_id = spec["id"]
            max_conc = spec.get("max_concurrency", 1)
            if not isinstance(max_conc, int) or max_conc < 1:
                raise InvalidOptionsError(
                    f"Model '{model_id}' requires integer max_concurrency >= 1."
                )
            voice_cfg = spec["voice"]
            if voice_cfg.get("type") == "piper":
                sem_key = str(cls._resolve_path(voice_cfg["model_path"]))
                piper_limits[sem_key] = min(piper_limits.get(sem_key, max_conc), max_conc)

        entries: dict[str, ModelEntry] = {}
        shared_engines: dict[tuple[Any, ...], BaseText2Speech] = {}
        shared_semaphores: dict[str, asyncio.Semaphore] = {}

        for spec in specs:
            model_id = spec["id"].strip()
            if not model_id:
                raise InvalidOptionsError("Every model entry requires a non-empty 'id'.")
            if model_id in entries:
                raise InvalidOptionsError(f"Duplicate model id '{model_id}' in models.json.")

            voice_cfg = spec["voice"]
            max_conc = spec.get("max_concurrency", 1)

            if voice_cfg.get("type") == "piper":
                resolved_model = str(cls._resolve_path(voice_cfg["model_path"]))
                engine_key = (
                    resolved_model,
                    voice_cfg.get("config_path"),
                    voice_cfg.get("length_scale", 1.0),
                    voice_cfg.get("noise_scale", 0.667),
                    voice_cfg.get("noise_w_scale", 0.8),
                    voice_cfg.get("speaker_id"),
                    voice_cfg.get("use_cuda", False),
                    voice_cfg.get("newline_pause", 0.50),
                )
                engine = shared_engines.get(engine_key)
                if engine is None:
                    engine = EngineFactory.create(voice_cfg)
                    shared_engines[engine_key] = engine

                semaphore = shared_semaphores.get(resolved_model)
                if semaphore is None:
                    semaphore = asyncio.Semaphore(piper_limits[resolved_model])
                    shared_semaphores[resolved_model] = semaphore
            else:
                engine = EngineFactory.create(voice_cfg)
                semaphore = asyncio.Semaphore(max_conc)

            normalizer_cfg = spec.get("normalizer", {"type": "basic"})
            normalizer = normalizer_factory.create(normalizer_cfg)

            entries[model_id] = ModelEntry(
                id=model_id,
                description=spec.get("description", ""),
                preload=bool(spec.get("preload", False)),
                max_concurrency=max_conc,
                semaphore=semaphore,
                chunk_cfg=dict(spec.get("chunking", False) or {}),
                normalizer=normalizer,
                engine=engine,
                normalizer_cfg=normalizer_cfg,
            )

        return cls(entries)

    def get(self, model_id: str) -> ModelEntry:
        """Return the model entry for model_id or raise KeyError."""
        entry = self._entries.get(model_id)
        if entry is None:
            raise KeyError(f"Unknown model id: '{model_id}'.")
        return entry

    def list_models(self) -> list[dict[str, Any]]:
        """Return lightweight metadata describing all registered models."""
        return [
            {
                "id": entry.id,
                "description": entry.description,
                "loaded": entry.engine.is_loaded,
                "max_concurrency": entry.max_concurrency,
                "normalizer": entry.normalizer_cfg.get("type", "basic"),
            }
            for entry in self._entries.values()
        ]

    async def preload(self) -> None:
        """Load each unique engine marked with preload=true exactly once."""
        loaded_ids: set[int] = set()
        for entry in self._entries.values():
            if not entry.preload or id(entry.engine) in loaded_ids:
                continue
            await entry.engine.load()
            loaded_ids.add(id(entry.engine))

    async def close(self) -> None:
        """Release each unique engine instance exactly once."""
        closed_ids: set[int] = set()
        for entry in self._entries.values():
            if id(entry.engine) in closed_ids:
                continue
            await entry.engine.close()
            closed_ids.add(id(entry.engine))
