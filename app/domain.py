"""Provider-neutral domain models. Nothing in here knows about API-Football."""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel


class League(str, Enum):
    PREMIER_LEAGUE = "premier_league"
    LA_LIGA = "la_liga"
    BUNDESLIGA = "bundesliga"
    SERIE_A = "serie_a"
    LIGUE_1 = "ligue_1"


class MatchStatus(str, Enum):
    SCHEDULED = "scheduled"
    LIVE = "live"
    FINISHED = "finished"
    OTHER = "other"  # postponed, cancelled, abandoned, awarded...


class Odds1X2(BaseModel):
    home: Decimal
    draw: Decimal
    away: Decimal
    bookmaker: str | None = None
    updated_at: datetime | None = None


class Match(BaseModel):
    provider: str
    provider_match_id: str
    league: League
    season: int  # start year: 2024 means 2024/25
    kickoff_at: datetime
    status: MatchStatus
    home_team: str
    away_team: str
    home_team_provider_id: str | None = None
    away_team_provider_id: str | None = None
    home_goals: int | None = None
    away_goals: int | None = None
    odds: Odds1X2 | None = None
    odds_open: Odds1X2 | None = None


def season_for(d: date) -> int:
    """European season start-year containing date d (seasons roll over in July)."""
    return d.year if d.month >= 7 else d.year - 1


def last_completed_seasons(n: int, today: date | None = None) -> list[int]:
    current = season_for(today or date.today())
    return list(range(current - n, current))
