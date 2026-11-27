"""The data-source interface. To switch providers, implement this and nothing else."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Sequence

from app.domain import League, Match, Odds1X2


class ProviderError(Exception):
    """Generic upstream failure."""


class DailyQuotaExhausted(ProviderError):
    """Daily request budget used up; resume tomorrow."""


class PlanRestriction(ProviderError):
    """The current subscription cannot access the requested data (e.g. a season)."""


class FootballDataProvider(ABC):
    name: ClassVar[str]

    @abstractmethod
    async def fetch_matches(self, league: League, season: int) -> list[Match]:
        """All matches of one league-season (results + fixtures), without odds."""

    @abstractmethod
    async def fetch_odds(self, league: League, season: int) -> dict[str, Odds1X2]:
        """1X2 odds for one league-season, keyed by provider_match_id."""

    @abstractmethod
    async def fetch_upcoming(self, leagues: Sequence[League], days: int = 7) -> list[Match]:
        """Scheduled matches in the next `days` days, with odds attached when available."""

    async def aclose(self) -> None:
        return None
