#!/usr/bin/env python
"""Ingest the next 7 days of fixtures + pre-match 1X2 odds from Odds-API.io into `matches`.

Run from the project root (so `.env` is found):

    python scripts/ingest_live_fixtures.py --dry-run     # fetch + plan, print, write nothing
    python scripts/ingest_live_fixtures.py               # upsert into Supabase
    python -m app.value.cli run --no-analysis            # then: value bets for the new fixtures

Needs in `.env`: SUPABASE_DB_URL and ODDS_API_IO_KEY. Needs installed: odds-api-io, asyncpg.

What it does
  1. Resolves league slugs via get_leagues("football") and lists upcoming events per league with
     get_events(status="pending") for the next --days days.
  2. Fetches 1X2 ("ML") odds per event for ONE bookmaker: Bet365 if your account can use it, otherwise
     the first bookmaker selected on your account.
  3. Maps each team to the API-Football team id already stored in `matches` (by normalised name), so the
     model's rolling-form history lines up. Unmatched teams get no id and the value run will skip them.
  4. Skips creating a duplicate when an upcoming row for the same teams/kickoff (+/- 1 day) already exists:
     the existing row (same provider_match_id) just gets the fresh odds.
  5. Upserts with MatchRepository.upsert_matches: provider='api_football', status='scheduled',
     provider_match_id='oa-<Odds-API.io event id>' (the prefix cannot collide with numeric API-Football ids).
"""
from __future__ import annotations

import argparse
import asyncio
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Sequence

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from import_odds_api_io import (  # noqa: E402  (shared helpers)
    _ALIASES, BudgetExhausted, Event, HourlyLimiter, OddsResult, _parse_dt, extract_ml_odds,
    find_event, name_score, normalize_team,
)

PROVIDER = "api_football"   # as requested: same provider as the history the model learns from
ID_PREFIX = "oa-"

# Per league: candidate slugs, then a heuristic (country + keyword in the slug) against get_leagues().
LEAGUES: dict[str, dict[str, Any]] = {
    "premier_league": {"candidates": ["england-premier-league"], "country": "england", "keywords": ["premier-league"]},
    "la_liga": {"candidates": ["spain-laliga", "spain-la-liga"], "country": "spain", "keywords": ["laliga", "la-liga"]},
    "bundesliga": {"candidates": ["germany-bundesliga"], "country": "germany", "keywords": ["bundesliga"]},
    "serie_a": {"candidates": ["italy-serie-a"], "country": "italy", "keywords": ["serie-a"]},
}
_EXCLUDED_SLUG_TOKENS = {"2", "ii", "b", "women", "womens", "u19", "u21", "u23", "cup", "youth", "reserves", "playoffs"}

# Name variants for the non-English leagues (keys are already-normalised forms, see normalize_team).
_EXTRA_ALIASES = {
    "atl madrid": "atletico madrid", "atletico de madrid": "atletico madrid",
    "athletic bilbao": "athletic club", "ath bilbao": "athletic club", "celta de vigo": "celta vigo",
    "alaves": "deportivo alaves", "bayern munchen": "bayern munich",
    "borussia m gladbach": "borussia monchengladbach", "m gladbach": "borussia monchengladbach",
    "monchengladbach": "borussia monchengladbach", "gladbach": "borussia monchengladbach",
    "mainz": "mainz 05", "fsv mainz 05": "mainz 05", "1 fsv mainz 05": "mainz 05",
    "tsg hoffenheim": "hoffenheim", "tsg 1899 hoffenheim": "hoffenheim", "1899 hoffenheim": "hoffenheim",
    "1 union berlin": "union berlin", "1 heidenheim": "heidenheim",
    "internazionale": "inter milan", "inter": "inter milan", "milan": "ac milan", "roma": "as roma", "napoli": "ssc napoli",
}
for _k, _v in _EXTRA_ALIASES.items():
    _ALIASES.setdefault(_k, _v)


# ----------------------------------------------------------------------------- helpers

def _pick(d: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if d.get(k) not in (None, ""):
            return d[k]
    return None


def names_from(data: Any) -> list[str]:
    """Bookmaker names from a list of strings/dicts, or a dict wrapping such a list."""
    if isinstance(data, dict):
        for key in ("bookmakers", "selected", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    out = []
    for item in data if isinstance(data, list) else []:
        name = item if isinstance(item, str) else (item.get("name") if isinstance(item, dict) else None)
        if name:
            out.append(str(name))
    return out


def error_kind(exc: BaseException) -> str:
    """Classify SDK exceptions by class name so this works across SDK versions."""
    names = {c.__name__ for c in type(exc).__mro__}
    if names & {"RateLimitError", "RateLimitExceededError"}:
        return "rate"
    if names & {"ForbiddenError", "InvalidAPIKeyError", "AddOnRequiredError"}:
        return "access"
    if "NotFoundError" in names:
        return "notfound"
    return "other"


def resolve_league_slug(payload: Any, key: str, override: str | None = None) -> str | None:
    if override:
        return override
    slugs = []
    for item in payload if isinstance(payload, list) else []:
        slug = item if isinstance(item, str) else (_pick(item, "slug", "key", "id") if isinstance(item, dict) else None)
        if slug:
            slugs.append(str(slug))
    spec = LEAGUES[key]
    for cand in spec["candidates"]:
        if cand in slugs:
            return cand
    loose = [s for s in slugs if spec["country"] in s and any(k in s for k in spec["keywords"])
             and not set(re.split(r"[-_]", s)) & _EXCLUDED_SLUG_TOKENS]
    return min(loose, key=len) if loose else None


@dataclass(frozen=True)
class Fixture:
    raw_id: Any
    event_id: str
    league: str
    home: str
    away: str
    kickoff: datetime


def parse_fixture(ev: dict[str, Any], league: str) -> Fixture | None:
    eid, home, away = _pick(ev, "id", "eventId"), _pick(ev, "home", "homeTeam", "home_team"), _pick(ev, "away", "awayTeam", "away_team")
    kickoff = _parse_dt(_pick(ev, "date", "startTime", "commence_time"))
    if eid is None or not home or not away or kickoff is None:
        return None
    if str(ev.get("status", "")).lower() in {"live", "settled", "finished", "cancelled", "canceled", "postponed"}:
        return None
    return Fixture(eid, str(eid), league, str(home), str(away), kickoff)


class TeamIndex:
    """normalised name -> (canonical name, provider team id), built from teams already in `matches`."""

    def __init__(self, pairs: Iterable[tuple[str, str]]) -> None:
        counts: dict[str, Counter] = {}
        for name, pid in pairs:
            if name and pid:
                counts.setdefault(normalize_team(name), Counter())[(name, str(pid))] += 1
        self._map = {k: c.most_common(1)[0][0] for k, c in counts.items()}

    def __len__(self) -> int:
        return len(self._map)

    def resolve(self, name: str, min_score: float = 0.85) -> tuple[str, str] | None:
        n = normalize_team(name)
        if n in self._map:
            return self._map[n]
        ranked = sorted(((name_score(n, k), k) for k in self._map), reverse=True)[:2]
        if ranked and ranked[0][0] >= min_score:
            second_close = len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.05 and self._map[ranked[1][1]] != self._map[ranked[0][1]]
            if not second_close:
                return self._map[ranked[0][1]]
        return None


@dataclass
class Planned:
    fixture: Fixture
    provider_match_id: str
    home_team: str
    away_team: str
    home_id: str | None
    away_id: str | None
    kickoff: datetime
    odds: OddsResult | None
    existing: Any = None   # the existing Match row this plan refreshes, if any

    @property
    def ready(self) -> bool:
        return self.odds is not None and self.home_id is not None and self.away_id is not None


def plan_fixtures(fixtures: Sequence[Fixture], odds: dict[str, OddsResult | None], teams: TeamIndex,
                  existing: Sequence[Any], tolerance: timedelta = timedelta(days=1)) -> tuple[list[Planned], list[str]]:
    by_pmid = {m.provider_match_id: m for m in existing}
    pool = [Event(m.provider_match_id, m.home_team, m.away_team, m.kickoff_at) for m in existing]
    planned, unresolved, seen = [], [], set()
    for fx in fixtures:
        if fx.event_id in seen:
            continue
        seen.add(fx.event_id)
        hit, _ = find_event(fx.home, fx.away, fx.kickoff, pool, tolerance)
        if hit is not None:  # already stored: keep its identity, refresh odds only
            m = by_pmid[hit.id]
            planned.append(Planned(fx, m.provider_match_id, m.home_team, m.away_team, m.home_team_provider_id,
                                   m.away_team_provider_id, m.kickoff_at, odds.get(fx.event_id), existing=m))
            continue
        ids, names = [], []
        for team in (fx.home, fx.away):
            r = teams.resolve(team)
            if r is None:
                unresolved.append(team)
            names.append(r[0] if r else team)
            ids.append(r[1] if r else None)
        planned.append(Planned(fx, f"{ID_PREFIX}{fx.event_id}", names[0], names[1], ids[0], ids[1], fx.kickoff,
                               odds.get(fx.event_id)))
    return planned, sorted(set(unresolved))


def to_match(p: Planned) -> Any:
    """Planned row -> app.domain.Match (imported lazily so this module loads without pydantic)."""
    from app.domain import Match, MatchStatus, Odds1X2, season_for

    o = p.odds
    odds = Odds1X2(home=o.home, draw=o.draw, away=o.away, bookmaker=o.bookmaker, updated_at=o.updated_at) if o else None
    league = p.existing.league if p.existing is not None else _league_enum(p.fixture.league)
    season = p.existing.season if p.existing is not None else season_for(p.kickoff.astimezone(timezone.utc).date())
    return Match(
        provider=PROVIDER, provider_match_id=p.provider_match_id, league=league, season=season,
        kickoff_at=p.kickoff, status=MatchStatus.SCHEDULED, home_team=p.home_team, away_team=p.away_team,
        home_team_provider_id=p.home_id, away_team_provider_id=p.away_id, odds=odds)


def _league_enum(key: str) -> Any:
    from app.domain import League
    return League(key)


# ------------------------------------------------------------------------------- Odds-API.io

class Api:
    """Rate-limited wrapper around the async SDK client with rate-limit handling."""

    def __init__(self, client: Any, limiter: HourlyLimiter, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 max_wait: float = 90.0) -> None:
        self.client, self.limiter, self.sleep, self.max_wait, self.requests = client, limiter, sleep, max_wait, 0

    async def call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        fn = getattr(self.client, method)
        for attempt in range(3):
            await self.limiter.acquire()
            self.requests += 1
            try:
                return await fn(*args, **kwargs)
            except Exception as exc:
                if error_kind(exc) != "rate":
                    raise
                wait = float(getattr(exc, "retry_after", None) or 60)
                if wait > self.max_wait or attempt == 2:
                    raise BudgetExhausted(f"rate limited by Odds-API.io (retry after {wait:.0f}s); re-run later") from exc
                await self.sleep(wait + 1)
        raise AssertionError("unreachable")


class AccessProblem(Exception):
    """Key invalid or plan lacks the endpoint/bookmaker."""


async def choose_bookmaker(api: Api, preferred: str, select: bool, log: Callable[[str], None]) -> str:
    try:
        selected = names_from(await api.call("get_selected_bookmakers"))
    except Exception as exc:
        if error_kind(exc) == "rate":
            raise
        selected = []  # unknown: try the preferred bookmaker and let the odds call say if it is not allowed
    if select and preferred.lower() not in {s.lower() for s in selected}:
        try:
            await api.call("select_bookmakers", [preferred])
            log(f"selected {preferred} on your Odds-API.io account")
            return preferred
        except Exception as exc:
            log(f"could not select {preferred}: {exc}")
    if not selected or preferred.lower() in {s.lower() for s in selected}:
        return preferred
    log(f"{preferred} is not among your selected bookmakers {selected}; using {selected[0]}")
    return selected[0]


async def fetch_fixtures(api: Api, slugs: dict[str, str], start: datetime, end: datetime) -> tuple[list[Fixture], dict[str, int]]:
    fixtures, per_league = [], {}
    for key, slug in slugs.items():
        kwargs = dict(sport="football", league=slug, status="pending")
        try:
            events = await api.call("get_events", from_=start, to=end, **kwargs)
        except TypeError:  # older/newer SDKs name the window arguments start/end
            events = await api.call("get_events", start=start, end=end, **kwargs)
        found = [f for f in (parse_fixture(e, key) for e in events or []) if f and start <= f.kickoff <= end]
        per_league[key] = len(found)
        fixtures += found
    return fixtures, per_league


async def fetch_odds(api: Api, fixtures: Sequence[Fixture], bookmaker: str,
                     log: Callable[[str], None]) -> tuple[dict[str, OddsResult | None], int]:
    out: dict[str, OddsResult | None] = {}
    failed = 0
    for fx in fixtures:
        try:
            payload = await api.call("get_event_odds", fx.raw_id, bookmakers=[bookmaker], markets=["ML"])
            out[fx.event_id] = extract_ml_odds(payload, bookmaker)
        except BudgetExhausted:
            raise
        except Exception as exc:
            kind = error_kind(exc)
            if kind == "access":
                raise AccessProblem(str(exc)) from exc
            if kind != "notfound":
                failed += 1
                log(f"  odds request failed for {fx.home} v {fx.away}: {type(exc).__name__}: {exc}")
            out[fx.event_id] = None
    return out, failed


# ------------------------------------------------------------------------------ orchestration

@dataclass
class Report:
    per_league: dict[str, int] = field(default_factory=dict)
    fixtures: int = 0
    with_odds: int = 0
    refreshed_existing: int = 0
    new_rows: int = 0
    ready: int = 0
    upserted: int = 0
    odds_failed: int = 0
    unresolved: list[str] = field(default_factory=list)
    skipped_no_odds: int = 0
    before: int = 0
    after: int | None = None
    requests: int = 0
    bookmaker: str = ""
    stopped: str | None = None
    problems: list[str] = field(default_factory=list)


async def ingest(client: Any, repo: Any, load_pairs: Callable[[], Awaitable[list[tuple[str, str]]]], *,
                 leagues: Sequence[str], days: int = 7, bookmaker: str = "Bet365", select_bookmaker: bool = False,
                 require_odds: bool = False, dry_run: bool = False, tolerance: timedelta = timedelta(days=1),
                 slug_overrides: dict[str, str] | None = None, limiter: HourlyLimiter | None = None,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep, now: datetime | None = None,
                 log: Callable[[str], None] = print) -> Report:
    now = now or datetime.now(timezone.utc)
    end = now + timedelta(days=days)
    api = Api(client, limiter or HourlyLimiter(90), sleep)
    report = Report()
    fixtures: list[Fixture] = []
    odds: dict[str, OddsResult | None] = {}
    try:
        try:
            payload = await api.call("get_leagues", "football")
        except Exception as exc:
            if error_kind(exc) == "rate":
                raise
            payload = []
            log(f"could not list leagues ({exc}); relying on default slugs")
        slugs = {}
        for key in leagues:
            slug = resolve_league_slug(payload, key, (slug_overrides or {}).get(key)) or (
                LEAGUES[key]["candidates"][0] if not payload else None)
            if slug:
                slugs[key] = slug
            else:
                report.problems.append(f"no Odds-API.io league found for {key}; pass --league-slug {key}=<slug>")
        log("leagues: " + ", ".join(f"{k}={v}" for k, v in slugs.items()))

        report.bookmaker = await choose_bookmaker(api, bookmaker, select_bookmaker, log)
        fixtures, report.per_league = await fetch_fixtures(api, slugs, now, end)
        report.fixtures = len(fixtures)
        log(f"{len(fixtures)} upcoming fixtures in the next {days} days: {report.per_league}")

        odds, report.odds_failed = await fetch_odds(api, fixtures, report.bookmaker, log)
    except BudgetExhausted as exc:
        report.stopped = str(exc)  # carry on with what we have: fixtures without odds are still useful
    except AccessProblem as exc:
        report.problems.append(
            f"Odds-API.io refused the request: {exc}. Your key/plan may not include this bookmaker or endpoint; "
            f"try --bookmaker <one you can use> or --select-bookmaker.")
        report.requests = api.requests
        return report
    report.requests = api.requests

    existing = await repo.upcoming(days + 2)
    report.before = sum(1 for m in existing if m.kickoff_at <= end)
    teams = TeamIndex(await load_pairs())
    if len(teams) == 0:
        report.problems.append("no teams with provider ids in `matches`: history features will be empty for these fixtures")
    planned, report.unresolved = plan_fixtures(fixtures, odds, teams, existing, tolerance)
    if require_odds:
        report.skipped_no_odds = sum(p.odds is None for p in planned)
        planned = [p for p in planned if p.odds is not None]

    report.with_odds = sum(p.odds is not None for p in planned)
    report.refreshed_existing = sum(p.existing is not None for p in planned)
    report.new_rows = len(planned) - report.refreshed_existing
    report.ready = sum(p.ready for p in planned)
    for p in sorted(planned, key=lambda p: p.kickoff):
        o = p.odds
        log(f"  {p.kickoff:%a %d %b %H:%M} {p.fixture.league:<14} {p.home_team} v {p.away_team} | "
            + (f"{o.bookmaker} {o.home}/{o.draw}/{o.away}" if o else "no odds")
            + f" | team ids {'ok' if p.home_id and p.away_id else 'MISSING'}"
            + (" | existing row" if p.existing is not None else ""))

    if not dry_run and planned:
        report.upserted = await repo.upsert_matches([to_match(p) for p in planned])
        report.after = len(await repo.upcoming(days))
    return report


async def load_team_pairs(pool: Any) -> list[tuple[str, str]]:
    rows = await pool.fetch(
        "select home_team as name, home_team_provider_id as pid from matches "
        "where provider = $1 and home_team_provider_id is not null "
        "union select away_team, away_team_provider_id from matches "
        "where provider = $1 and away_team_provider_id is not null", PROVIDER)
    return [(r["name"], r["pid"]) for r in rows]


# ------------------------------------------------------------------------------------ main

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--days", type=int, default=7, help="look-ahead window (default 7)")
    p.add_argument("--leagues", default=",".join(LEAGUES), help=f"comma list of {sorted(LEAGUES)} (default all four)")
    p.add_argument("--bookmaker", default="Bet365", help="preferred bookmaker (default Bet365)")
    p.add_argument("--select-bookmaker", action="store_true",
                   help="select --bookmaker on your Odds-API.io account if it is not selected (changes account settings)")
    p.add_argument("--league-slug", action="append", default=[], metavar="KEY=SLUG",
                   help="override a league slug, e.g. la_liga=spain-laliga")
    p.add_argument("--require-odds", action="store_true", help="skip fixtures without 1X2 odds instead of storing them")
    p.add_argument("--tolerance-days", type=float, default=1.0, help="kickoff tolerance when de-duplicating (default 1)")
    p.add_argument("--requests-per-hour", type=int, default=90, help="client-side budget (free tier: 100/hour)")
    p.add_argument("--dry-run", action="store_true", help="fetch and plan, write nothing")
    return p.parse_args(argv)


async def amain(args: argparse.Namespace) -> int:
    from app.config import Settings  # same loading as the app: pydantic-settings reading .env

    class ScriptSettings(Settings):
        odds_api_io_key: str | None = None

    settings = ScriptSettings()
    if not settings.odds_api_io_key:
        print("ODDS_API_IO_KEY is not set (add it to .env).")
        return 1
    leagues = [x.strip() for x in args.leagues.split(",") if x.strip()]
    bad = [x for x in leagues if x not in LEAGUES]
    overrides = dict(kv.split("=", 1) for kv in args.league_slug if "=" in kv)
    if bad:
        print(f"Unknown league(s) {bad}; choose from {sorted(LEAGUES)}")
        return 1
    try:
        from odds_api import AsyncOddsAPIClient
    except ImportError:
        print("Missing dependency: pip install odds-api-io")
        return 1
    from app.repository import MatchRepository  # reuse the project's asyncpg connection pattern

    def make_client() -> Any:
        try:
            return AsyncOddsAPIClient(api_key=settings.odds_api_io_key, max_retries=2)
        except TypeError:
            return AsyncOddsAPIClient(api_key=settings.odds_api_io_key)

    repo = await MatchRepository.connect(settings.supabase_db_url)
    try:
        pool = getattr(repo, "pool", None) or repo._pool
        async with make_client() as client:
            report = await ingest(
                client, repo, lambda: load_team_pairs(pool), leagues=leagues, days=args.days,
                bookmaker=args.bookmaker, select_bookmaker=args.select_bookmaker, require_odds=args.require_odds,
                dry_run=args.dry_run, tolerance=timedelta(days=args.tolerance_days), slug_overrides=overrides,
                limiter=HourlyLimiter(args.requests_per_hour, block=False))
    finally:
        await repo.close()

    print("\n=== summary ===")
    print(f"fixtures found:        {report.fixtures}  {report.per_league}")
    print(f"with {report.bookmaker or 'bookmaker'} 1X2 odds:  {report.with_odds}"
          + (f"  (skipped without odds: {report.skipped_no_odds})" if report.skipped_no_odds else ""))
    print(f"new rows / refreshed:  {report.new_rows} / {report.refreshed_existing}")
    print(f"upserted:              {report.upserted}{' [dry run: nothing written]' if args.dry_run else ''}")
    if report.after is not None:
        print(f"scheduled matches in the next {args.days} days: {report.before} -> {report.after}")
    print(f"ready for the value run (odds + both teams matched to history): {report.ready}")
    if report.unresolved:
        print(f"teams not matched to existing history (no model features): {report.unresolved}")
    if report.odds_failed:
        print(f"odds requests that failed: {report.odds_failed}")
    print(f"Odds-API.io requests used: {report.requests}")
    for problem in report.problems:
        print(f"PROBLEM: {problem}")
    if report.stopped:
        print(f"stopped early: {report.stopped}")
    if report.upserted:
        print("\nNext: python -m app.value.cli run --no-analysis   (add Groq analyses by dropping --no-analysis)")
    return 1 if report.problems else 0


def main() -> None:
    sys.exit(asyncio.run(amain(parse_args())))


if __name__ == "__main__":
    main()
