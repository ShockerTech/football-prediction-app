from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel


class OddsOut(BaseModel):
    home: float
    draw: float
    away: float
    bookmaker: str | None = None
    updated_at: datetime | None = None


class OutcomeOut(BaseModel):
    outcome: Literal["home", "draw", "away"]
    model_prob: float
    odds: float
    fair_prob: float
    edge: float
    ev: float
    is_value: bool


class FixtureOut(BaseModel):
    id: str
    league: str
    kickoff_at: datetime
    status: str
    home_team: str
    away_team: str
    home_goals: int | None = None
    away_goals: int | None = None
    odds: OddsOut | None = None
    outcomes: list[OutcomeOut] = []
    analysis: str | None = None
    evaluated_at: datetime | None = None


class DayOut(BaseModel):
    date: date
    label: Literal["today", "tomorrow"]
    fixtures: list[FixtureOut]


class BoardOut(BaseModel):
    generated_at: datetime
    timezone: str
    days: list[DayOut]
