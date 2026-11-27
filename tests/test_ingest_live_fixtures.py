"""Tests for scripts/ingest_live_fixtures.py with a fake SDK client and repo (no network, DB or pydantic)."""
import asyncio
import enum
import importlib.util
import sys
import types
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("ingest_live_fixtures", SCRIPTS / "ingest_live_fixtures.py")
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)

UTC = timezone.utc
NOW = datetime(2026, 11, 21, 12, 0, tzinfo=UTC)


# ---- stand-in for app.domain (the real one needs pydantic) ----
class League(str, enum.Enum):
    PREMIER_LEAGUE = "premier_league"
    LA_LIGA = "la_liga"
    BUNDESLIGA = "bundesliga"
    SERIE_A = "serie_a"


class MatchStatus(str, enum.Enum):
    SCHEDULED = "scheduled"


@dataclass
class Odds1X2:
    home: Decimal
    draw: Decimal
    away: Decimal
    bookmaker: str | None = None
    updated_at: datetime | None = None


@dataclass
class Match:
    provider: str
    provider_match_id: str
    league: League
    season: int
    kickoff_at: datetime
    status: MatchStatus
    home_team: str
    away_team: str
    home_team_provider_id: str | None = None
    away_team_provider_id: str | None = None
    home_goals: int | None = None
    away_goals: int | None = None
    odds: Odds1X2 | None = None


fake_domain = types.ModuleType("app.domain")
fake_domain.League, fake_domain.MatchStatus, fake_domain.Odds1X2, fake_domain.Match = League, MatchStatus, Odds1X2, Match
fake_domain.season_for = lambda d: d.year if d.month >= 7 else d.year - 1
sys.modules["app.domain"] = fake_domain


def ev(i, home, away, hours, status="pending"):
    return {"id": i, "home": home, "away": away, "date": (NOW + timedelta(hours=hours)).isoformat().replace("+00:00", "Z"),
            "status": status}


def odds_payload(bm="Bet365", h="2.10", d="3.40", a="3.60"):
    return {"id": 1, "bookmakers": {bm: [{"name": "ML", "updatedAt": "2026-11-21T10:00:00Z",
                                          "odds": [{"home": h, "draw": d, "away": a}]}]}}


class RateLimitError(Exception):
    def __init__(self, retry_after):
        super().__init__("rate limited")
        self.retry_after = retry_after


class ForbiddenError(Exception): ...


class FakeClient:
    def __init__(self, events, odds, selected=("Bet365",), leagues=None, fail_odds=None):
        self.events, self.odds, self.selected, self.fail_odds = events, odds, list(selected), fail_odds
        self.leagues = leagues if leagues is not None else [
            {"name": "Premier League", "slug": "england-premier-league"}, {"name": "La Liga", "slug": "spain-laliga"},
            {"name": "La Liga 2", "slug": "spain-laliga-2"}, {"name": "Bundesliga", "slug": "germany-bundesliga"},
            {"name": "Serie A", "slug": "italy-serie-a"}]
        self.calls = []

    async def get_leagues(self, sport, all=None):
        self.calls.append("get_leagues")
        return self.leagues

    async def get_selected_bookmakers(self):
        self.calls.append("get_selected_bookmakers")
        return {"bookmakers": self.selected}

    async def get_events(self, sport, league, status, from_=None, to=None):
        self.calls.append(("get_events", league, status))
        return self.events.get(league, [])

    async def get_event_odds(self, event_id, bookmakers, markets):
        self.calls.append(("get_event_odds", event_id, tuple(bookmakers), tuple(markets)))
        if self.fail_odds:
            raise self.fail_odds
        return self.odds.get(event_id)


class FakeRepo:
    def __init__(self, existing=()):
        self.existing, self.upserted = list(existing), []

    async def upcoming(self, days):
        return [x for x in self.existing + self.upserted if x.kickoff_at < NOW + timedelta(days=days)]

    async def upsert_matches(self, matches):
        for mt in matches:
            self.existing = [x for x in self.existing if x.provider_match_id != mt.provider_match_id]
        self.upserted += list(matches)
        return len(matches)


PAIRS = [("Manchester United", "33"), ("Fulham", "36"), ("Tottenham", "47"), ("Wolves", "39"), ("Real Madrid", "541")]


async def pairs():
    return PAIRS


def run(client, repo, **kw):
    kw.setdefault("leagues", ["premier_league", "la_liga"])
    kw.setdefault("limiter", m.HourlyLimiter(100, notify=lambda s: None))
    return asyncio.run(m.ingest(client, repo, pairs, now=NOW, log=lambda s: None, **kw))


EVENTS = {"england-premier-league": [ev(1001, "Man United", "Fulham", 24), ev(1002, "Spurs", "Wolverhampton Wanderers", 48),
                                     ev(1003, "Man United", "Fulham", 30, status="live"), ev(1004, "Chelsea", "Arsenal", 24 * 9)],
          "spain-laliga": [ev(2001, "Real Madrid", "Valencia", 26)]}
ODDS = {1001: odds_payload(), 1002: odds_payload(h="2.5", d="3.3", a="2.9"), 2001: odds_payload(h="1.4", d="5", a="8")}


def test_league_slug_resolution():
    payload = [{"slug": "spain-laliga-2"}, {"slug": "spain-primera-laliga-women"}, {"slug": "germany-bundesliga-2"},
               {"slug": "germany-bundesliga"}, {"slug": "italy-serie-a-women"}, {"slug": "italy-serie-a"}]
    assert m.resolve_league_slug(payload, "bundesliga") == "germany-bundesliga"
    assert m.resolve_league_slug(payload, "serie_a") == "italy-serie-a"
    assert m.resolve_league_slug([{"slug": "spain-liga-laliga"}, {"slug": "spain-liga-laliga-2"}], "la_liga") == "spain-liga-laliga"
    assert m.resolve_league_slug([{"slug": "spain-la-liga"}], "la_liga") == "spain-la-liga"      # second candidate
    assert m.resolve_league_slug(payload, "premier_league") is None
    assert m.resolve_league_slug([], "la_liga", override="x-y") == "x-y"


def test_error_kind_and_names():
    assert m.error_kind(RateLimitError(5)) == "rate" and m.error_kind(ForbiddenError()) == "access"
    assert m.error_kind(ValueError()) == "other"
    assert m.names_from({"bookmakers": ["Bet365", {"name": "SingBet"}]}) == ["Bet365", "SingBet"]
    assert m.names_from([]) == [] and m.names_from(None) == []


def test_team_index_resolves_and_reports_unknown():
    t = m.TeamIndex(PAIRS)
    assert t.resolve("Man United") == ("Manchester United", "33")
    assert t.resolve("Spurs") == ("Tottenham", "47") and t.resolve("Wolverhampton Wanderers") == ("Wolves", "39")
    assert t.resolve("Real Madrid CF") == ("Real Madrid", "541")
    assert t.resolve("Valencia") is None


def test_end_to_end_insert_new_rows():
    client, repo = FakeClient(EVENTS, ODDS), FakeRepo()
    rep = run(client, repo)
    assert rep.fixtures == 3 and rep.per_league == {"premier_league": 2, "la_liga": 1}   # live + >7 days dropped
    assert rep.new_rows == 3 and rep.refreshed_existing == 0 and rep.upserted == 3 and rep.with_odds == 3
    assert rep.unresolved == ["Valencia"] and rep.ready == 2 and (rep.before, rep.after) == (0, 3)
    first = next(x for x in repo.upserted if x.provider_match_id == "oa-1001")
    assert first.provider == "api_football" and first.status == MatchStatus.SCHEDULED and first.league == League.PREMIER_LEAGUE
    assert (first.home_team, first.home_team_provider_id, first.away_team_provider_id) == ("Manchester United", "33", "36")
    assert first.season == 2026 and first.odds.home == Decimal("2.10") and first.odds.bookmaker == "Bet365"
    assert ("get_event_odds", 1001, ("Bet365",), ("ML",)) in client.calls
    valencia = next(x for x in repo.upserted if x.provider_match_id == "oa-2001")
    assert valencia.away_team == "Valencia" and valencia.away_team_provider_id is None   # kept, flagged unresolved


def test_existing_row_is_refreshed_not_duplicated():
    existing = Match("api_football", "1234567", League.PREMIER_LEAGUE, 2026, NOW + timedelta(hours=24, minutes=30),
                     MatchStatus.SCHEDULED, "Manchester United", "Fulham", "33", "36")
    repo = FakeRepo([existing])
    rep = run(FakeClient(EVENTS, ODDS), repo, leagues=["premier_league"])
    assert rep.refreshed_existing == 1 and rep.new_rows == 1
    refreshed = next(x for x in repo.upserted if x.provider_match_id == "1234567")      # keeps the API-Football id
    assert refreshed.odds.home == Decimal("2.10") and refreshed.kickoff_at == existing.kickoff_at
    assert not any(x.provider_match_id == "oa-1001" for x in repo.upserted)             # no duplicate row


def test_dry_run_writes_nothing_and_require_odds():
    repo = FakeRepo()
    rep = run(FakeClient(EVENTS, {1001: odds_payload()}), repo, dry_run=True)
    assert rep.upserted == 0 and repo.upserted == [] and rep.after is None and rep.with_odds == 1
    repo2 = FakeRepo()
    rep2 = run(FakeClient(EVENTS, {1001: odds_payload()}), repo2, require_odds=True)
    assert rep2.skipped_no_odds == 2 and [x.provider_match_id for x in repo2.upserted] == ["oa-1001"]


def test_bookmaker_choice_and_fallback_to_selected():
    client = FakeClient(EVENTS, {k: odds_payload(bm="SingBet") for k in ODDS}, selected=("SingBet", "Unibet"))
    rep = run(client, FakeRepo(), leagues=["premier_league"])
    assert rep.bookmaker == "SingBet" and ("get_event_odds", 1001, ("SingBet",), ("ML",)) in client.calls
    unknown = FakeClient(EVENTS, ODDS, selected=())                                  # no selection info: try Bet365
    assert run(unknown, FakeRepo(), leagues=["premier_league"]).bookmaker == "Bet365"


def test_access_problem_and_rate_limit_paths():
    rep = run(FakeClient(EVENTS, ODDS, fail_odds=ForbiddenError("plan lacks Bet365")), FakeRepo(), leagues=["premier_league"])
    assert rep.upserted == 0 and rep.problems and "Bet365" in rep.problems[0]
    repo = FakeRepo()
    rep = run(FakeClient(EVENTS, ODDS, fail_odds=RateLimitError(3600)), repo, leagues=["premier_league"])
    assert rep.stopped and rep.upserted == 2 and rep.with_odds == 0                  # fixtures still stored, no odds
    slept = []

    async def fake_sleep(d):
        slept.append(d)

    class Flaky(FakeClient):
        n = 0

        async def get_events(self, *a, **k):
            Flaky.n += 1
            if Flaky.n == 1:
                raise RateLimitError(5)
            return await super().get_events(*a, **k)
    rep = run(Flaky(EVENTS, ODDS), FakeRepo(), leagues=["premier_league"], sleep=fake_sleep)
    assert slept == [6.0] and rep.fixtures == 2                                       # short wait: sleep and retry


def test_unlisted_league_reports_problem():
    rep = run(FakeClient(EVENTS, ODDS, leagues=[{"slug": "england-premier-league"}]), FakeRepo(), leagues=["premier_league", "bundesliga"])
    assert any("bundesliga" in p for p in rep.problems) and rep.fixtures == 2
