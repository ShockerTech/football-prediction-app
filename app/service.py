from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Sequence

from app.domain import League, last_completed_seasons, season_for
from app.providers.base import DailyQuotaExhausted, FootballDataProvider, PlanRestriction
from app.repository import MatchRepository

log = logging.getLogger(__name__)


@dataclass
class IngestionReport:
    matches_upserted: int = 0
    odds_received: int = 0
    completed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    stopped_early: str | None = None


class IngestionService:
    """Orchestrates provider -> database. Depends only on the provider interface."""

    def __init__(
        self, provider: FootballDataProvider, repo: MatchRepository, default_seasons: int = 3
    ) -> None:
        self.provider = provider
        self.repo = repo
        self._default_seasons = default_seasons

    async def backfill(
        self,
        leagues: Sequence[League] | None = None,
        seasons: Sequence[int] | None = None,
        *,
        with_odds: bool = True,
        force: bool = False,
    ) -> IngestionReport:
        """Resumable: finished (league, season, stage) steps are skipped on re-runs."""
        leagues = leagues or list(League)
        seasons = seasons or last_completed_seasons(self._default_seasons)
        current = season_for(date.today())
        pname = self.provider.name
        report = IngestionReport()

        for league in leagues:
            for season in seasons:
                tag = f"{league.value}/{season}"
                in_progress_season = season >= current  # never mark these as complete
                try:
                    if force or not await self.repo.is_done(pname, league, season, "matches"):
                        matches = await self.provider.fetch_matches(league, season)
                        report.matches_upserted += await self.repo.upsert_matches(matches)
                        if not in_progress_season:
                            await self.repo.mark_done(pname, league, season, "matches")
                        log.info("%s: %d matches", tag, len(matches))

                    if with_odds and (force or not await self.repo.is_done(pname, league, season, "odds")):
                        odds = await self.provider.fetch_odds(league, season)
                        report.odds_received += await self.repo.apply_odds(pname, odds)
                        if not in_progress_season:
                            await self.repo.mark_done(pname, league, season, "odds")
                        log.info("%s: odds for %d matches", tag, len(odds))

                    report.completed.append(tag)
                except DailyQuotaExhausted as exc:
                    report.stopped_early = f"daily quota exhausted at {tag}: {exc}. Re-run later to resume."
                    log.warning(report.stopped_early)
                    return report
                except PlanRestriction as exc:
                    report.errors.append(f"{tag}: {exc}")
                    log.warning("%s: plan restriction: %s", tag, exc)
        return report

    async def sync_upcoming(
        self, leagues: Sequence[League] | None = None, days: int = 7
    ) -> IngestionReport:
        """Fetch the next `days` days of fixtures (+ odds) and upsert them.
        Run daily: it also snapshots pre-match odds before they disappear from the API."""
        report = IngestionReport()
        try:
            matches = await self.provider.fetch_upcoming(leagues or list(League), days)
        except DailyQuotaExhausted as exc:
            report.stopped_early = f"daily quota exhausted: {exc}"
            return report
        except PlanRestriction as exc:
            report.errors.append(str(exc))
            return report
        report.matches_upserted = await self.repo.upsert_matches(matches)
        report.odds_received = sum(1 for m in matches if m.odds)
        return report
