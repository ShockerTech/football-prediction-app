from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from app.config import Settings
from app.providers.factory import build_provider
from app.repository import MatchRepository
from app.service import IngestionService


@asynccontextmanager
async def build_service(settings: Settings) -> AsyncIterator[IngestionService]:
    provider = build_provider(settings)
    repo = await MatchRepository.connect(settings.supabase_db_url)
    try:
        yield IngestionService(provider, repo, default_seasons=settings.backfill_seasons)
    finally:
        await provider.aclose()
        await repo.close()
