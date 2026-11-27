from __future__ import annotations

import secrets
from dataclasses import asdict
from typing import Awaitable, Callable

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.domain import League, Match
from app.service import IngestionReport, IngestionService

router = APIRouter()


def get_service(request: Request) -> IngestionService:
    return request.app.state.service


def require_admin(
    x_admin_token: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> None:
    if not settings.admin_token or not x_admin_token or not secrets.compare_digest(
        x_admin_token, settings.admin_token
    ):
        raise HTTPException(status_code=401, detail="invalid admin token")


class BackfillRequest(BaseModel):
    leagues: list[League] | None = None
    seasons: list[int] | None = None  # start years, e.g. [2023, 2024, 2025]
    with_odds: bool = True
    force: bool = False


async def _run_job(app, label: str, job: Callable[[], Awaitable[IngestionReport]]) -> None:
    async with app.state.ingest_lock:
        try:
            app.state.last_report = {"job": label, **asdict(await job())}
        except Exception as exc:  # surfaced via /ingest/status
            app.state.last_report = {"job": label, "fatal": repr(exc)}


def _claim_lock(request: Request) -> None:
    if request.app.state.ingest_lock.locked():
        raise HTTPException(status_code=409, detail="an ingestion job is already running")


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/matches", response_model=list[Match])
async def matches(
    league: League | None = None,
    season: int | None = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    service: IngestionService = Depends(get_service),
):
    return await service.repo.list_matches(league=league, season=season, limit=limit, offset=offset)


@router.get("/fixtures/upcoming", response_model=list[Match])
async def upcoming(
    days: int = Query(7, ge=1, le=14), service: IngestionService = Depends(get_service)
):
    return await service.repo.upcoming(days)


@router.post("/ingest/backfill", status_code=202, dependencies=[Depends(require_admin)])
async def backfill(
    req: BackfillRequest,
    request: Request,
    tasks: BackgroundTasks,
    service: IngestionService = Depends(get_service),
):
    _claim_lock(request)
    tasks.add_task(
        _run_job, request.app, "backfill",
        lambda: service.backfill(req.leagues, req.seasons, with_odds=req.with_odds, force=req.force),
    )
    return {"status": "started"}


@router.post("/ingest/upcoming", status_code=202, dependencies=[Depends(require_admin)])
async def sync_upcoming(
    request: Request,
    tasks: BackgroundTasks,
    days: int = Query(7, ge=1, le=14),
    service: IngestionService = Depends(get_service),
):
    _claim_lock(request)
    tasks.add_task(_run_job, request.app, "upcoming", lambda: service.sync_upcoming(days=days))
    return {"status": "started"}


@router.get("/ingest/status", dependencies=[Depends(require_admin)])
async def status(request: Request):
    return {
        "running": request.app.state.ingest_lock.locked(),
        "last_report": request.app.state.last_report,
    }
