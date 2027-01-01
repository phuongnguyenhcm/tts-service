from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core import InvalidOptionsError, ModelLoadError, SynthesisError
from app.api import router

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from app.config import BASE_DIR, load_settings
from app.services import ModelRegistry, SpeechService

settings = load_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    registry = ModelRegistry.from_json_file(settings.models_config_path)
    app.state.settings = settings
    app.state.speech_service = SpeechService(registry)
    try:
        await registry.preload()
        yield
    finally:
        await registry.close()


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Model-Id",
        "Content-Disposition",
        "X-Audio-Format",
        "X-Audio-Sample-Rate",
        "X-Audio-Channels",
        "X-Audio-Sample-Width",
    ],
)


@app.exception_handler(InvalidOptionsError)
async def _handle_invalid_options(_: Request, exc: InvalidOptionsError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(ModelLoadError)
async def _handle_model_load(_: Request, exc: ModelLoadError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(SynthesisError)
async def _handle_synthesis(_: Request, exc: SynthesisError) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": str(exc)})


app.include_router(router)

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        log_level=settings.log_level.lower(),
    )
