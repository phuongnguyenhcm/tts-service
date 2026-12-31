"""Application configuration loader for environment variables and model definitions."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from app.core.exceptions import InvalidOptionsError
from app.core.types import ChunkingConfig, ModelSpec

BASE_DIR = Path(__file__).resolve().parent.parent
_VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_CHUNKING_KEYS = frozenset({"first_chunk_chars", "max_chunk_chars"})


@dataclass(frozen=True)
class Settings:
    """Immutable server-level settings loaded from environment variables."""

    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"
    models_config_path: Path = BASE_DIR / "models.json"
    default_model_id: str | None = None
    openrouter_api_keys: tuple[str, ...] = ()
    glm_api_keys: tuple[str, ...] = ()
    llm_timeout_seconds: float = 30.0
    max_text_chars: int = 50_000


def _resolve_path(raw_path: str | Path) -> Path:
    """Resolve relative paths against the project root directory."""
    path = Path(raw_path)
    return path if path.is_absolute() else BASE_DIR / path


def _parse_optional_str(name: str) -> str | None:
    """Return a trimmed environment variable string, or None when unset or blank."""
    raw = os.getenv(name)
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned or None


def _parse_int(
    name: str,
    default: int,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Parse and range-check an integer environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default

    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise InvalidOptionsError(
            f"Environment variable '{name}' must be an integer, got '{raw}'."
        ) from exc

    if min_value is not None and value < min_value:
        raise InvalidOptionsError(
            f"Environment variable '{name}' must be >= {min_value}, got {value}."
        )
    if max_value is not None and value > max_value:
        raise InvalidOptionsError(
            f"Environment variable '{name}' must be <= {max_value}, got {value}."
        )
    return value


def _parse_float(
    name: str,
    default: float,
    *,
    min_value: float | None = None,
) -> float:
    """Parse and validate a floating-point environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default

    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise InvalidOptionsError(
            f"Environment variable '{name}' must be a number, got '{raw}'."
        ) from exc

    if min_value is not None and value < min_value:
        raise InvalidOptionsError(
            f"Environment variable '{name}' must be >= {min_value}, got {value}."
        )
    return value


def _parse_csv_tuple(raw: str | None) -> tuple[str, ...]:
    """Split a comma-separated string into a tuple of non-empty trimmed values."""
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _require_strict_int(value: Any, field_name: str, model_id: str) -> int:
    """Validate that a JSON value is an integer (explicitly rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidOptionsError(
            f"Model '{model_id}' field '{field_name}' must be an integer."
        )
    return value


def _parse_chunking(raw: Any, model_id: str) -> ChunkingConfig:
    """Parse optional progressive chunking thresholds for a composite model."""
    if raw is None:
        return ChunkingConfig()
    if not isinstance(raw, dict):
        raise InvalidOptionsError(
            f"Model '{model_id}' field 'chunking' must be an object."
        )

    unknown_keys = set(raw.keys()) - _CHUNKING_KEYS
    if unknown_keys:
        unknown_list = ", ".join(sorted(unknown_keys))
        raise InvalidOptionsError(
            f"Model '{model_id}' has unknown chunking field(s): {unknown_list}."
        )

    kwargs: dict[str, int] = {}
    for key in _CHUNKING_KEYS:
        if key in raw:
            kwargs[key] = _require_strict_int(raw[key], f"chunking.{key}", model_id)

    return ChunkingConfig(**kwargs)


def _parse_model_spec(raw: Any, index: int) -> ModelSpec:
    """Convert a single JSON entry from models.json into a validated ModelSpec."""
    if not isinstance(raw, dict):
        raise InvalidOptionsError(
            f"models.json entry at index {index} must be an object."
        )

    model_id = raw.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise InvalidOptionsError(
            f"models.json entry at index {index} must define a non-empty string 'id'."
        )
    model_id = model_id.strip()

    voice = raw.get("voice")
    if not isinstance(voice, dict):
        raise InvalidOptionsError(
            f"Model '{model_id}' must define 'voice' as an object."
        )

    normalizer = raw.get("normalizer", {"type": "basic"})
    if not isinstance(normalizer, dict):
        raise InvalidOptionsError(
            f"Model '{model_id}' field 'normalizer' must be an object."
        )

    description = raw.get("description", "")
    if not isinstance(description, str):
        raise InvalidOptionsError(
            f"Model '{model_id}' field 'description' must be a string."
        )

    preload = raw.get("preload", False)
    if not isinstance(preload, bool):
        raise InvalidOptionsError(
            f"Model '{model_id}' field 'preload' must be a boolean."
        )

    max_concurrency = _require_strict_int(
        raw.get("max_concurrency", 1), "max_concurrency", model_id
    )
    chunking = _parse_chunking(raw.get("chunking"), model_id)

    return ModelSpec(
        id=model_id,
        voice=dict(voice),
        normalizer=dict(normalizer),
        chunking=chunking,
        description=description.strip(),
        preload=preload,
        max_concurrency=max_concurrency,
    )


def load_settings(env_path: str | Path | None = None) -> Settings:
    """Load environment variables from .env (without overriding OS env) into Settings."""
    target_env = _resolve_path(env_path) if env_path is not None else BASE_DIR / ".env"
    # Existing process environment variables take precedence over values in .env
    load_dotenv(dotenv_path=target_env, override=False)

    log_level = (_parse_optional_str("LOG_LEVEL") or "INFO").upper()
    if log_level not in _VALID_LOG_LEVELS:
        valid = ", ".join(sorted(_VALID_LOG_LEVELS))
        raise InvalidOptionsError(
            f"Environment variable 'LOG_LEVEL' must be one of [{valid}], got '{log_level}'."
        )

    raw_models_path = _parse_optional_str("MODELS_CONFIG_PATH") or "models.json"
    models_config_path = _resolve_path(raw_models_path)

    return Settings(
        app_host=_parse_optional_str("APP_HOST") or "0.0.0.0",
        app_port=_parse_int("APP_PORT", 8000, min_value=1, max_value=65535),
        log_level=log_level,
        models_config_path=models_config_path,
        default_model_id=_parse_optional_str("DEFAULT_MODEL_ID"),
        openrouter_api_keys=_parse_csv_tuple(
            _parse_optional_str("OPENROUTER_API_KEYS")
        ),
        glm_api_keys=_parse_csv_tuple(_parse_optional_str("GLM_API_KEYS")),
        llm_timeout_seconds=_parse_float("LLM_TIMEOUT_SECONDS", 30.0, min_value=0.1),
        max_text_chars=_parse_int("MAX_TEXT_CHARS", 50_000, min_value=1),
    )


def load_model_specs(config_path: str | Path) -> list[ModelSpec]:
    """Read and validate composite ModelSpec entries from a JSON array file."""
    path = _resolve_path(config_path)
    if not path.is_file():
        raise InvalidOptionsError(f"Model config file not found: '{path}'.")

    try:
        raw_text = path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except OSError as exc:
        raise InvalidOptionsError(
            f"Failed to read model config file '{path}': {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise InvalidOptionsError(
            f"Invalid JSON in '{path}' at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc

    if not isinstance(payload, list) or not payload:
        raise InvalidOptionsError(
            f"Model config file '{path}' must contain a non-empty JSON array."
        )

    specs: list[ModelSpec] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(payload):
        spec = _parse_model_spec(item, idx)
        if spec.id in seen_ids:
            raise InvalidOptionsError(
                f"Duplicate model id '{spec.id}' found in '{path}'."
            )
        seen_ids.add(spec.id)
        specs.append(spec)

    return specs


def load_config(env_path: str | Path | None = None) -> tuple[Settings, list[ModelSpec]]:
    """Load settings and model specs together, verifying cross-field consistency."""
    settings = load_settings(env_path=env_path)
    specs = load_model_specs(settings.models_config_path)

    if settings.default_model_id is not None:
        registered_ids = {spec.id for spec in specs}
        if settings.default_model_id not in registered_ids:
            raise InvalidOptionsError(
                f"DEFAULT_MODEL_ID '{settings.default_model_id}' is not defined in "
                f"'{settings.models_config_path}'."
            )

    return settings, specs