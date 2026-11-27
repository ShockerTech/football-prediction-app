"""Tests for scripts/ingest_fivedollar_fixtures.py with a fake sync client and repo (no network, DB or pydantic)."""
import asyncio
import enum
import importlib.util
import sys
import types
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("ingest_fivedollar_fixtures", SCRIPTS / "ingest_fivedollar_fixtures.py")
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)

UTC = timezone.utc
NOW = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)


# ---- stand-in for app.domain (the real one needs pydantic); installed per test so other tests are unaffected ----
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


@pytest.fixture(autouse=True)
def _fake_domain(monkeypatch):
    monkeypatch.setitem(sys.modules, "app.domain", fake_domain)


# ---- fakes ----
class Page(list):
    def __init__(self, items, page=1, has_more=False):
        super().__init__(items)
        self.page, self.has_more = page, has_more


class APIError(Exception):
    def __init__(self, status_code, message="boom", code="err"):
        super().__init__(message)
        self.status_code, self.message, self.code = status_code, message, code


class RateLimitError(APIError):
    def __init__(self, retry_after):
        super().__init__(429, "slow down")
        self.retry_after = retry_after


def fx(i, league_id, home, away, hours, status="scheduled", home_id=None, away_id=None):
    k = NOW + timedelta(hours=hours)
    return {"id": i, "league": {"id": league_id, "name": "x"}, "status": status,
            "teams": {"home": {"id": home_id or i * 10 + 1, "name": home}, "away": {"id": away_id or i * 10 + 2, "name": away}},
            "kickoff_utc": k.isoformat(), "kickoff_ts": int(k.timestamp())}


LEAGUES = [
    {"id": 39, "name": "Premier League", "country": "England"},
    {"id": 140, "name": "La Liga", "country": "Spain"},
    {"id": 78, "name": "Bundesliga", "country": "Germany"},
    {"id": 79, "name": "Bundesliga", "country": "Austria"},          # decoy
    {"id": 135, "name": "Serie A", "country": "Italy"},
    {"id": 71, "name": "Serie A", "country": "Brazil"},              # decoy
    {"id": 80, "name": "2. Bundesliga", "country": "Germany"},       # decoy
]


class FakeClient:
    def __init__(self, fixtures_by_league, odds=None, league_window_error=None, odds_error=None, per_page=100):
        self.by_league, self.odds, self.league_window_error, self.odds_error = fixtures_by_league, odds or {}, league_window_error, odds_error
        self.per_page, self.calls = per_page, []

    def leagues(self, popular=False):
        self.calls.append(("leagues", popular))
        return Page(LEAGUES)

    def _window(self, rows, start_time, end_time, status, page):
        rows = [r for r in rows if start_time <= datetime.fromisoformat(r["kickoff_utc"]) < end_time and r["status"] == status]
        chunk = rows[(page - 1) * self.per_page: page * self.per_page]
        return Page(chunk, page, has_more=page * self.per_page < len(rows))

    def league_fixtures(self, league_id, start_time=None, end_time=None, status="all", page=1):
        self.calls.append(("league_fixtures", league_id, start_time, end_time, page))
        if self.league_window_error and (end_time - start_time) > timedelta(days=1):
            raise self.league_window_error
        return self._window(self.by_league.get(league_id, []), start_time, end_time, status, page)

    def fixtures(self, start_time=None, end_time=None, status="all", page=1):
        self.calls.append(("fixtures", start_time, end_time, page))
        if self.league_window_error and (end_time - start_time) > timedelta(days=1):
            raise self.league_window_error          # a plan's window limit applies to both endpoints
        allrows = [r for rows in self.by_league.values() for r in rows]
        return self._window(allrows, start_time, end_time, status, page)

    def fixture_odds(self, fixture_id, bookmakers, market):
        self.calls.append(("fixture_odds", fixture_id, tuple(bookmakers), market))
        if self.odds_error:
            raise self.odds_error
        return self.odds.get(fixture_id)


class FakeRepo:
    def __init__(self, existing=()):
        self.existing, self.upserted = list(existing), []

    async def upcoming(self, days):
        return list(self.existing)

    async def upsert_matches(self, matches):
        self.upserted += list(matches)
        return len(matches)


PAIRS = [("Manchester United", "33"), ("Fulham", "36"), ("Tottenham", "47"), ("Wolves", "39"),
         ("Real Madrid", "541"), ("Bayern Munich", "157")]


async def pairs():
    return PAIRS


def run(client, repo, **kw):
    kw.setdefault("leagues", list(m.LEAGUE_RULES))
    kw.setdefault("limiter", m.HourlyLimiter(1000, window=60.0, notify=lambda s: None))
    return asyncio.run(m.ingest(client, repo, pairs, now=NOW, log=lambda s: None, **kw))


BASE = {39: [fx(1, 39, "Man United", "Fulham", 24, home_id=2618, away_id=2619), fx(2, 39, "Spurs", "Wolverhampton Wanderers", 48),
             fx(3, 39, "Chelsea", "Arsenal", 24 * 8), fx(4, 39, "Everton", "Brentford", 30, status="live")],
        140: [fx(5, 140, "Real Madrid CF", "Valencia", 26)], 78: [fx(6, 78, "Bayern München", "Mainz", 50)]}
ODDS = {1: {"bookmaker": "bet365", "market": "1x2", "odds": {"home": 2.1, "draw": 3.4, "away": 3.6}},
        2: {"markets": [{"market": "1x2", "outcomes": [{"name": "Home", "price": "2.5"}, {"name": "Draw", "price": "3.3"},
                                                        {"name": "Away", "price": "2.9"}]}]}}


# ---- tests ----
def test_league_mapping_uses_country_not_just_name():
    found, problems = m.map_leagues(LEAGUES, list(m.LEAGUE_RULES))
    assert found == {"premier_league": 39, "la_liga": 140, "bundesliga": 78, "serie_a": 135} and problems == []
    _, problems = m.map_leagues([{"id": 79, "name": "Bundesliga", "country": "Austria"}], ["bundesliga"])
    assert problems and "bundesliga" in problems[0]
    found, _ = m.map_leagues([], ["premier_league"], {"premier_league": 39})
    assert found == {"premier_league": 39}


def test_fixture_parsing_kickoff_formats_and_status():
    raw = fx(1, 39, "A", "B", 5)
    assert m.parse_fixture(raw, "premier_league").kickoff == NOW + timedelta(hours=5)
    only_ts = {k: v for k, v in raw.items() if k != "kickoff_utc"}
    assert m.parse_fixture(only_ts, "premier_league").kickoff == NOW + timedelta(hours=5)
    assert m.parse_fixture(dict(raw, status="live"), "premier_league") is None
    assert m.parse_fixture({"id": 1}, "premier_league") is None
    assert m.parse_fixture(raw, "premier_league").home_id == "11"


def test_odds_parser_shapes():
    assert m.parse_1x2({"home": 2.1, "draw": 3.4, "away": 3.6}) == (Decimal("2.1"), Decimal("3.4"), Decimal("3.6"))
    assert m.parse_1x2({"data": {"bet365": {"1": "2.0", "X": "3.0", "2": "4.0"}}}) == (Decimal("2.0"), Decimal("3.0"), Decimal("4.0"))
    sel = [{"market": "1x2", "selections": [{"label": "Home", "odds": 1.5}, {"label": "Draw", "odds": 4.0}, {"label": "Away", "odds": 7.0}]}]
    assert m.parse_1x2(sel) == (Decimal("1.5"), Decimal("4.0"), Decimal("7.0"))
    assert m.parse_1x2({"home": 2.0, "away": 3.0}) is None                    # incomplete set
    assert m.parse_1x2({"home": 0.5, "draw": 3, "away": 3}) is None           # prices must be > 1
    assert m.parse_1x2(None) is None and m.parse_1x2([]) is None


def test_end_to_end_default_provider():
    client, repo = FakeClient(BASE, ODDS), FakeRepo()
    rep = run(client, repo)
    assert rep.fixtures == 4 and rep.per_league == {"premier_league": 2, "la_liga": 1, "bundesliga": 1, "serie_a": 0}
    assert rep.odds_found == 2 and rep.upserted == 4 and rep.problems == []     # live + >7 day fixtures excluded
    first = next(x for x in repo.upserted if x.provider_match_id == "1")
    assert (first.provider, first.status, first.league) == ("fivedollar", MatchStatus.SCHEDULED, League.PREMIER_LEAGUE)
    assert first.home_team == "Manchester United" and first.away_team == "Fulham"        # mapped onto existing names
    assert (first.home_team_provider_id, first.away_team_provider_id) == ("2618", "2619")  # the provider's own ids
    assert first.odds.home == Decimal("2.1") and first.odds.bookmaker == "Bet365" and first.season == 2026
    assert ("fixture_odds", 1, ("bet365",), "1x2") in client.calls
    second = next(x for x in repo.upserted if x.provider_match_id == "2")
    assert second.home_team == "Tottenham" and second.away_team == "Wolves" and second.odds.draw == Decimal("3.3")
    valencia = next(x for x in repo.upserted if x.provider_match_id == "5")
    assert valencia.odds is None and valencia.away_team == "Valencia" and "Valencia" in rep.mismatches
    assert "Mainz" in rep.mismatches and "Bayern München" not in rep.mismatches


def test_single_window_call_per_league_and_pagination():
    client = FakeClient({39: [fx(i, 39, "Man United", "Fulham", 10 + i) for i in range(1, 6)]}, per_page=2)
    rep = run(client, FakeRepo(), leagues=["premier_league"])
    lf = [c for c in client.calls if c[0] == "league_fixtures"]
    assert rep.fixtures == 5 and len(lf) == 3 and [c[4] for c in lf] == [1, 2, 3]     # followed has_more
    assert lf[0][2] == NOW and lf[0][3] == NOW + timedelta(days=7)


def test_day_by_day_fallback_when_week_window_fails_or_is_empty():
    rows = {39: [fx(1, 39, "Man United", "Fulham", 24), fx(2, 39, "Spurs", "Wolves", 60)]}
    err = FakeClient(rows, league_window_error=APIError(400, "window too large"))
    rep = run(err, FakeRepo(), leagues=["premier_league"])
    assert rep.fixtures == 2
    day_calls = [c for c in err.calls if c[0] == "league_fixtures" and (c[3] - c[2]) == timedelta(days=1)]
    assert len(day_calls) == 7                                                            # one call per day
    off = FakeClient(rows, league_window_error=APIError(400))
    assert run(off, FakeRepo(), leagues=["premier_league"], day_fallback=False).fixtures == 0


def test_falls_back_to_fixtures_endpoint_filtered_by_league():
    class NoLeagueFixtures(FakeClient):
        def league_fixtures(self, *a, **k):
            raise TypeError("unexpected keyword")
    client = NoLeagueFixtures(BASE)
    rep = run(client, FakeRepo(), leagues=["premier_league"])
    assert rep.per_league == {"premier_league": 2}                                        # La Liga/Bundesliga rows filtered out
    assert any(c[0] == "fixtures" for c in client.calls)


def test_free_tier_odds_error_keeps_fixtures_and_stops_odds_calls():
    client = FakeClient(BASE, odds_error=APIError(403, "odds require the Pro plan", "plan_required"))
    repo = FakeRepo()
    rep = run(client, repo)
    assert rep.upserted == 4 and rep.odds_found == 0 and all(x.odds is None for x in repo.upserted)
    assert "403" in rep.odds_blocked and sum(1 for c in client.calls if c[0] == "fixture_odds") == 1    # stopped after one call
    flaky = FakeClient(BASE, odds_error=APIError(500, "oops"))
    rep2 = run(flaky, FakeRepo())
    assert rep2.upserted == 4 and "3 odds calls failed in a row" in rep2.odds_blocked and sum(1 for c in flaky.calls if c[0] == "fixture_odds") == 3


def test_rate_limit_waits_then_retries_and_gives_up_when_long():
    slept = []

    async def fake_sleep(d):
        slept.append(d)

    class Flaky(FakeClient):
        n = 0

        def leagues(self, popular=False):
            Flaky.n += 1
            if Flaky.n == 1:
                raise RateLimitError(5)
            return super().leagues(popular)
    rep = run(Flaky(BASE), FakeRepo(), sleep=fake_sleep)
    assert slept == [6.0] and rep.fixtures == 4
    class Never(FakeClient):
        def leagues(self, popular=False):
            raise RateLimitError(3600)
    rep = run(Never(BASE), FakeRepo())
    assert rep.stopped and rep.upserted == 0


def test_unparsed_odds_payload_is_counted_not_fatal():
    client = FakeClient(BASE, odds={1: {"unexpected": "shape"}})
    rep = run(client, FakeRepo())
    assert rep.odds_found == 0 and rep.odds_unparsed == 1 and rep.upserted == 4


def test_dry_run_and_duplicate_detection():
    existing = [Match("api_football", "999", League.PREMIER_LEAGUE, 2026, NOW + timedelta(hours=24, minutes=30),
                      MatchStatus.SCHEDULED, "Manchester United", "Fulham")]
    repo = FakeRepo(existing)
    rep = run(FakeClient(BASE, ODDS), repo, dry_run=True)
    assert rep.upserted == 0 and repo.upserted == [] and rep.duplicates == 1
    repo2 = FakeRepo(existing)
    rep2 = run(FakeClient(BASE, ODDS), repo2, skip_duplicates=True)
    assert rep2.skipped_duplicates == 1 and rep2.upserted == 3 and "1" not in [x.provider_match_id for x in repo2.upserted]
    same_provider = [Match("fivedollar", "1", League.PREMIER_LEAGUE, 2026, NOW + timedelta(hours=24), MatchStatus.SCHEDULED,
                           "Manchester United", "Fulham")]
    assert run(FakeClient(BASE, ODDS), FakeRepo(same_provider)).duplicates == 0           # own rows are updated, not duplicates


def test_api_football_provider_mode_matches_history_keys():
    repo = FakeRepo()
    rep = run(FakeClient(BASE, ODDS), repo, provider="api_football")
    first = next(x for x in repo.upserted if x.provider_match_id == "fd-1")
    assert first.provider == "api_football" and (first.home_team_provider_id, first.away_team_provider_id) == ("33", "36")
    valencia = next(x for x in repo.upserted if x.provider_match_id == "fd-5")
    assert valencia.away_team_provider_id is None and rep.upserted == 4


def test_api_key_resolution(tmp_path, monkeypatch):
    s = types.SimpleNamespace(fivedollar_api_key="from-settings")
    assert m.resolve_api_key(s) == ("from-settings", "Settings.fivedollar_api_key")
    monkeypatch.setenv("FIVEDOLLARFOOTBALL_API_KEY", "from-env")
    assert m.resolve_api_key(types.SimpleNamespace())[0] == "from-env"
    monkeypatch.delenv("FIVEDOLLARFOOTBALL_API_KEY")
    monkeypatch.chdir(tmp_path)
    assert m.resolve_api_key(types.SimpleNamespace())[0] is None
