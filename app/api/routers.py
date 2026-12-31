from fastapi import APIRouter
from .tts_routers import tts_router

v1_routers = APIRouter(prefix="/v1", tags=["v1"])
v1_routers.include_router(tts_router)

router = APIRouter(prefix="/api")
router.include_router(v1_routers)

