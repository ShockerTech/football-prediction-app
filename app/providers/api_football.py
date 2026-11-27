from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence

import httpx

from app.domain import League, Match, MatchStatus, Odds1X2, season_for
from app.providers.base import (
    DailyQuotaExhausted,
    FootballDataProvider,
    PlanRestriction,
    ProviderError,
)

log = logging.getLogger(__name__)

LEAGUE_IDS: dict[League, int] = {
    League.PREMIER_LEAGUE: 39,
    League.LA_LIGA: 140,
    League.BUNDESLIGA: 78,
    League.SERIE_A: 135,
    League.LIGUE_1: 61,
}
MATCH_WINNER_BET_ID = 1
MAX_ATTEMPTS = 3

_FINISHED = {"FT", "AET", "PEN"}
_SCHEDULED = {"NS", "TBD"}
_LIVE = {"1H", "HT", "2H", "ET", "BT", "P", "LIVE", "INT"}


def _map_status(short: str) -> MatchStatus:
    if short in _FINISHED:
        return MatchStatus.FINISHED
    if short in _SCHEDULED:
        return MatchStatus.SCHEDULED
    if short in _LIVE:
        return MatchStatus.LIVE
    return MatchStatus.OTHER


class _RateLimiter:
    """Spaces requests evenly so we never exceed N per minute."""

    def __init__(self, per_minute: int) -> None:
        self._interval = 60.0 / per_minute + 0.2
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def wait(self) -> None:
        async with self._lock:
            delay = self._next - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self._next = time.monotonic() + self._interval


class ApiFootballProvider(FootballDataProvider):
    name = "api_football"

    def __init__(
        self,
        api_key: str | None,
        base_url: str = "https://v3.football.api-sports.io",
        bookmaker_id: int = 8,
        requests_per_minute: int = 10,
        quota_reserve: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError("API_FOOTBALL_KEY is not set")
        self._client = httpx.AsyncClient(
            base_url=base_url, headers={"x-apisports-key": api_key}, timeout=30.0
        )
        self._bookmaker_id = bookmaker_id
        self._limiter = _RateLimiter(requests_per_minute)
        self._reserve = quota_reserve
        self._daily_remaining: int | None = None

    async def aclose(self) -> None:
        await self._client.aclose()

    # ------------------------------------------------------------------ public

    async def fetch_matches(self, league: League, season: int) -> list[Match]:
        body = await self._get("/fixtures", {"league": LEAGUE_IDS[league], "season": season})
        return self._parse_fixtures(body, league, season)

    async def fetch_odds(self, league: League, season: int) -> dict[str, Odds1X2]:
        result: dict[str, Odds1X2] = {}
        page = 1
        while True:
            body = await self._get(
                "/odds",
                {
                    "league": LEAGUE_IDS[league],
                    "season": season,
                    "bookmaker": self._bookmaker_id,
                    "page": page,
                },
            )
            for item in body.get("response", []):
                odds = self._parse_odds_item(item)
                if odds:
                    result[str(item["fixture"]["id"])] = odds
            if page >= body.get("paging", {}).get("total", 1):
                return result
            page += 1

    async def fetch_upcoming(self, leagues: Sequence[League], days: int = 7) -> list[Match]:
        start = datetime.now(timezone.utc).date()
        end = start + timedelta(days=days)
        seasons = sorted({season_for(start), season_for(end)})
        out: list[Match] = []
        for league in leagues:
            for season in seasons:
                body = await self._get(
                    "/fixtures",
                    {
                        "league": LEAGUE_IDS[league],
                        "season": season,
                        "from": start.isoformat(),
                        "to": end.isoformat(),
                    },
                )
                matches = [
                    m
                    for m in self._parse_fixtures(body, league, season)
                    if m.status is MatchStatus.SCHEDULED
                ]
                if not matches:
                    continue  # skip the odds call: saves quota
                odds = await self.fetch_odds(league, season)
                for m in matches:
                    m.odds = odds.get(m.provider_match_id)
                out.extend(matches)
        return out

    # ----------------------------------------------------------------- parsing

    def _parse_fixtures(self, body: dict[str, Any], league: League, season: int) -> list[Match]:
        matches = []
        for item in body.get("response", []):
            try:
                fx, teams, goals = item["fixture"], item["teams"], item["goals"]
                matches.append(
                    Match(
                        provider=self.name,
                        provider_match_id=str(fx["id"]),
                        league=league,
                        season=season,
                        kickoff_at=datetime.fromisoformat(fx["date"]),
                        status=_map_status(fx["status"]["short"]),
                        home_team=teams["home"]["name"],
                        away_team=teams["away"]["name"],
                        home_team_provider_id=str(teams["home"]["id"]),
                        away_team_provider_id=str(teams["away"]["id"]),
                        home_goals=goals["home"],
                        away_goals=goals["away"],
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                log.warning("skipping malformed fixture %r: %s", item.get("fixture", {}).get("id"), exc)
        return matches

    @staticmethod
    def _parse_odds_item(item: dict[str, Any]) -> Odds1X2 | None:
        updated = item.get("update")
        for bookmaker in item.get("bookmakers", []):
            for bet in bookmaker.get("bets", []):
                if bet.get("id") != MATCH_WINNER_BET_ID:
                    continue
                try:
                    values = {v["value"]: Decimal(v["odd"]) for v in bet["values"]}
                    return Odds1X2(
                        home=values["Home"],
                        draw=values["Draw"],
                        away=values["Away"],
                        bookmaker=bookmaker.get("name"),
                        updated_at=datetime.fromisoformat(updated) if updated else None,
                    )
                except (KeyError, InvalidOperation, ValueError):
                    continue
        return None

    # -------------------------------------------------------------------- http

    async def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if self._daily_remaining is not None and self._daily_remaining <= self._reserve:
                raise DailyQuotaExhausted(f"{self._daily_remaining} daily requests left")
            await self._limiter.wait()
            try:
                resp = await self._client.get(path, params=params)
            except httpx.TransportError as exc:
                log.warning("transport error on %s (attempt %d): %s", path, attempt, exc)
                await asyncio.sleep(2**attempt)
                continue

            remaining = resp.headers.get("x-ratelimit-requests-remaining")
            if remaining and remaining.isdigit():
                self._daily_remaining = int(remaining)

            if resp.status_code == 429 or resp.status_code >= 500:
                await asyncio.sleep(5 * attempt)
                continue
            resp.raise_for_status()

            body = resp.json()
            errors = body.get("errors")
            if errors:
                errs = errors if isinstance(errors, dict) else {"error": errors}
                if "rateLimit" in errs:  # per-minute cap hit: wait it out and retry
                    await asyncio.sleep(61)
                    continue
                if "requests" in errs:
                    raise DailyQuotaExhausted(str(errs["requests"]))
                if "plan" in errs:
                    raise PlanRestriction(str(errs["plan"]))
                raise ProviderError(str(errs))
            return body
        raise ProviderError(f"{path} failed after {MAX_ATTEMPTS} attempts")
