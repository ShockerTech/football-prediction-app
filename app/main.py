import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import router
from app.config import get_settings
from app.container import build_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with build_service(get_settings()) as service:
        app.state.service = service
        app.state.ingest_lock = asyncio.Lock()
        app.state.last_report = None
        yield


app = FastAPI(title="Football data pipeline", lifespan=lifespan)
app.include_router(router)
