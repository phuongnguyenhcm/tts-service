class TTSCoreError(Exception):
    """Base exception for all domain-level errors in the TTS service."""


class ModelNotFoundError(TTSCoreError):
    """Raised when a requested model ID is not registered (maps to HTTP 404)."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        super().__init__(f"Model '{model_id}' not found.")


class ModelLoadError(TTSCoreError):
    """Raised when a model fails to initialize or load into memory (maps to HTTP 503)."""

    def __init__(self, model_id: str, reason: str) -> None:
        self.model_id = model_id
        self.reason = reason
        super().__init__(f"Failed to load model '{model_id}': {reason}")


class InvalidOptionsError(TTSCoreError):
    """Raised when model configuration or synthesis options are invalid (maps to HTTP 400)."""


class SynthesisError(TTSCoreError):
    """Raised when audio synthesis fails during streaming (emitted as an NDJSON error event)."""

    def __init__(self, message: str, model_id: str | None = None) -> None:
        self.model_id = model_id
        prefix = f"[{model_id}] " if model_id else ""
        super().__init__(f"{prefix}{message}")