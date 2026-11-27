"""Read-only API for the frontend. This is what the Hugging Face Space runs:

    uvicorn app.web:app --host 0.0.0.0 --port 7860

It needs only SUPABASE_URL + SUPABASE_SECRET_KEY (HTTPS). Ingestion, training and value runs are
separate jobs (see .github/workflows/daily.yml) and use a direct Postgres connection.
"""
from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.board import board_window, build_board
from app.schemas import BoardOut
from app.supabase_rest import SupabaseRest

log = logging.getLogger("web")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class WebSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    supabase_url: str                 # https://<project-ref>.supabase.co
    supabase_secret_key: str          # sb_secret_... (or legacy service_role JWT). Server-side only.
    read_api_key: str | None = None   # if set, callers must send it as X-API-Key
    display_timezone: str = "UTC"     # used when the caller does not pass ?tz=


@lru_cache
def get_settings() -> WebSettings:
    return WebSettings()


def require_read_key(x_api_key: str | None = Header(default=None),
                     settings: WebSettings = Depends(get_settings)) -> None:
    if settings.read_api_key and not (
        x_api_key and secrets.compare_digest(x_api_key, settings.read_api_key)
    ):
        raise HTTPException(status_code=401, detail="invalid or missing API key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    app.state.db = SupabaseRest(s.supabase_url, s.supabase_secret_key)
    yield
    await app.state.db.aclose()


app = FastAPI(title="Football value board API", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/fixtures/board", response_model=BoardOut, dependencies=[Depends(require_read_key)])
async def fixtures_board(
    request: Request,
    response: Response,
    tz: str | None = Query(default=None, max_length=64, description="IANA timezone, e.g. Africa/Accra"),
    settings: WebSettings = Depends(get_settings),
):
    """Today's and tomorrow's fixtures (in `tz`) with odds, model probabilities, EV and analysis."""
    try:
        zone = ZoneInfo(tz or settings.display_timezone)
    except (ZoneInfoNotFoundError, ValueError):
        raise HTTPException(status_code=422, detail="unknown timezone")

    now = datetime.now(timezone.utc)
    today, start, end = board_window(now, zone)
    try:
        rows = await request.app.state.db.rpc(
            "fixtures_board", {"p_start": start.isoformat(), "p_end": end.isoformat()})
    except httpx.HTTPError as exc:
        log.error("supabase call failed: %r", exc)  # e.g. project paused, bad key
        raise HTTPException(status_code=503, detail="database unavailable")
    response.headers["Cache-Control"] = "public, max-age=30"
    return build_board(rows, zone, today, now)
