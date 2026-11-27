#!/usr/bin/env python
"""Ingest the next 7 days of fixtures (+ Bet365 1X2 odds where the plan allows) from 5DollarFootballAPI.

Run from the project root (so `.env` is found):

    pip install fivedollarfootball
    python scripts/ingest_fivedollar_fixtures.py --dry-run
    python scripts/ingest_fivedollar_fixtures.py
    python -m app.value.cli run --no-analysis

API key: FIVEDOLLARFOOTBALL_API_KEY in `.env`. Preferred route is the `Settings.fivedollar_api_key` field
(see the snippet at the bottom of this docstring); until that field exists the script reads `.env`
directly, so it works either way.

    # app/config.py  (the only existing file to touch)
    from pydantic import AliasChoices, Field
    ...
    fivedollar_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("FIVEDOLLARFOOTBALL_API_KEY", "FIVEDOLLAR_API_KEY"))

(A plain `fivedollar_api_key: str | None = None` would only read FIVEDOLLAR_API_KEY, not
FIVEDOLLARFOOTBALL_API_KEY, which is why the alias is needed.)

Behaviour
  * Leagues: client.leagues(popular=True) mapped to premier_league / la_liga / bundesliga / serie_a by
    name AND country (so Austria's "Bundesliga" or Brazil's "Serie A" are not picked). Override with
    --league-id premier_league=39.
  * Window: now .. now+7d (UTC) per league in ONE call; if that errors or returns nothing, one call per day.
  * Odds: client.fixture_odds(id, bookmakers=["bet365"], market="1x2") per fixture. Any failure -> odds None,
    the fixture is still stored. A plan/auth error (401/402/403) stops further odds calls.
  * Team names are mapped onto the names already in `matches` with the shared normalize_team().
  * Upsert via MatchRepository.upsert_matches: provider='fivedollar', provider_match_id=str(fixture id),
    status='scheduled'. Re-runs are idempotent and never replace stored odds with NULL.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Sequence

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from import_odds_api_io import (  # noqa: E402  (shared helpers, imported not modified)
    _ALIASES, BudgetExhausted, Event, HourlyLimiter, find_event, name_score, normalize_team,
)

DEFAULT_PROVIDER = "fivedollar"
LEAGUE_RULES: dict[str, dict[str, set[str]]] = {
    "premier_league": {"names": {"premier league"}, "countries": {"england", "united kingdom", "uk"}},
    "la_liga": {"names": {"la liga", "laliga", "primera division", "la liga ea sports", "laliga ea sports"},
                "countries": {"spain"}},
    "bundesliga": {"names": {"bundesliga"}, "countries": {"germany"}},
    "serie_a": {"names": {"serie a"}, "countries": {"italy"}},
}
# Name variants for the non-English leagues (keys are normalised forms; existing keys are never replaced).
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


# ----------------------------------------------------------------------------- small helpers

def _norm(text: Any) -> str:
    s = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s)).strip()


def error_kind(exc: BaseException) -> str:
    names = {c.__name__ for c in type(exc).__mro__}
    if "RateLimitError" in names:
        return "rate"
    code = getattr(exc, "status_code", None)
    if "AuthenticationError" in names or code in (401, 402, 403):
        return "access"
    return "other"


def describe(exc: BaseException) -> str:
    code, msg = getattr(exc, "status_code", None), getattr(exc, "message", None) or str(exc)
    return f"{type(exc).__name__}{f' {code}' if code else ''}: {msg}"


def resolve_api_key(settings: Any) -> tuple[str | None, str]:
    key = getattr(settings, "fivedollar_api_key", None)
    if key:
        return key, "Settings.fivedollar_api_key"
    if os.environ.get("FIVEDOLLARFOOTBALL_API_KEY"):
        return os.environ["FIVEDOLLARFOOTBALL_API_KEY"], "environment"
    try:  # Settings has no such field yet: read .env directly (python-dotenv ships with pydantic-settings)
        from dotenv import dotenv_values
        values = dotenv_values(".env")
        key = values.get("FIVEDOLLARFOOTBALL_API_KEY") or values.get("FIVEDOLLAR_API_KEY")
        if key:
            return key, ".env (add the Settings field to read it the usual way)"
    except ImportError:
        pass
    return None, ""


# --------------------------------------------------------------------------------- leagues

def map_leagues(payload: Any, wanted: Sequence[str], overrides: dict[str, int] | None = None) -> tuple[dict[str, int], list[str]]:
    found: dict[str, int] = {}
    problems: list[str] = []
    items = [x for x in (payload or []) if isinstance(x, dict)]
    for key in wanted:
        if overrides and key in overrides:
            found[key] = overrides[key]
            continue
        rule = LEAGUE_RULES[key]
        cands = [x for x in items if _norm(x.get("name")) in rule["names"]]

        def country(x: dict[str, Any]) -> str:
            c = x.get("country")
            return _norm(c.get("name") if isinstance(c, dict) else c)

        cands = [x for x in cands if not country(x) or country(x) in rule["countries"]]
        if len(cands) == 1:
            found[key] = cands[0]["id"]
        else:
            problems.append(f"{key}: {'no match' if not cands else 'ambiguous match'} in client.leagues(popular=True); "
                            f"pass --league-id {key}=<id>")
    return found, problems


# -------------------------------------------------------------------------------- fixtures

@dataclass(frozen=True)
class Fx:
    fid: str
    league: str
    home: str
    away: str
    home_id: str | None
    away_id: str | None
    kickoff: datetime


def parse_fixture(raw: dict[str, Any], league: str) -> Fx | None:
    try:
        teams = raw["teams"]
        home, away = teams["home"]["name"], teams["away"]["name"]
        fid = raw["id"]
    except (KeyError, TypeError):
        return None
    kickoff = None
    if raw.get("kickoff_utc"):
        try:
            kickoff = datetime.fromisoformat(str(raw["kickoff_utc"]).replace("Z", "+00:00"))
        except ValueError:
            kickoff = None
    if kickoff is None and isinstance(raw.get("kickoff_ts"), (int, float)):
        kickoff = datetime.fromtimestamp(raw["kickoff_ts"], tz=timezone.utc)
    if kickoff is None or not home or not away:
        return None
    if kickoff.tzinfo is None:
        kickoff = kickoff.replace(tzinfo=timezone.utc)
    if str(raw.get("status", "scheduled")).lower() != "scheduled":
        return None
    hid, aid = teams["home"].get("id"), teams["away"].get("id")
    return Fx(str(fid), league, str(home), str(away), None if hid is None else str(hid),
              None if aid is None else str(aid), kickoff)


# ------------------------------------------------------------------------------------ odds

_LABELS = {"home": "home", "1": "home", "h": "home", "draw": "draw", "x": "draw", "d": "draw",
           "away": "away", "2": "away", "a": "away"}
_PRICE_KEYS = ("price", "odds", "odd", "value", "decimal")
_NAME_KEYS = ("name", "label", "outcome", "selection", "key", "side")


def _num(v: Any) -> Decimal | None:
    if isinstance(v, (dict, list, bool)) or v is None:
        return None
    try:
        d = Decimal(str(v))
    except InvalidOperation:
        return None
    return d if d > 1 else None


def _from_mapping(d: dict[str, Any]) -> dict[str, Decimal] | None:
    got = {}
    for k, v in d.items():
        lab, n = _LABELS.get(str(k).strip().lower()), _num(v)
        if lab and n:
            got[lab] = n
    return got if len(got) == 3 else None


def _from_selections(items: list[Any]) -> dict[str, Decimal] | None:
    got = {}
    for it in items:
        if not isinstance(it, dict):
            return None
        label = next((str(it[k]).strip().lower() for k in _NAME_KEYS if k in it), None)
        price = next((n for k in _PRICE_KEYS if k in it and (n := _num(it[k]))), None)
        lab = _LABELS.get(label or "")
        if lab and price:
            got[lab] = price
    return got if len(got) == 3 else None


def parse_1x2(node: Any, depth: int = 0) -> tuple[Decimal, Decimal, Decimal] | None:
    """Find a complete home/draw/away price set anywhere in the odds payload (its exact shape isn't
    documented in the client README, so this accepts mappings and name/price lists)."""
    if depth > 8:
        return None
    found = None
    if isinstance(node, dict):
        found = _from_mapping(node)
        if not found:
            for k in sorted(node, key=lambda k: "bet365" not in _norm(k).replace(" ", "")):
                r = parse_1x2(node[k], depth + 1)
                if r:
                    return r
    elif isinstance(node, list):
        found = _from_selections(node)
        if not found:
            for item in node:
                r = parse_1x2(item, depth + 1)
                if r:
                    return r
    return (found["home"], found["draw"], found["away"]) if found else None


# ------------------------------------------------------------------------------ API access

class Api:
    """Runs the blocking SDK calls in a thread, throttled, with rate-limit handling."""

    def __init__(self, limiter: HourlyLimiter, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 max_wait: float = 90.0) -> None:
        self.limiter, self.sleep, self.max_wait, self.requests = limiter, sleep, max_wait, 0

    async def call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        for attempt in range(2):
            await self.limiter.acquire()
            self.requests += 1
            try:
                return await asyncio.to_thread(fn, *args, **kwargs)  # the SDK is synchronous (requests)
            except Exception as exc:
                if error_kind(exc) != "rate":
                    raise
                wait = float(getattr(exc, "retry_after", None) or 60)  # the SDK already retried twice
                if wait > self.max_wait or attempt == 1:
                    raise BudgetExhausted(f"rate limited (retry after {wait:.0f}s); re-run later") from exc
                await self.sleep(wait + 1)
        raise AssertionError("unreachable")

    async def collect(self, fn: Callable[..., Any], **kwargs: Any) -> list[Any]:
        """All rows of a paginated SDK method (follows Page.has_more)."""
        page_obj = await self.call(fn, **kwargs)
        rows, page = list(page_obj or []), getattr(page_obj, "page", 1) or 1
        for _ in range(20):
            if not getattr(page_obj, "has_more", False):
                break
            page += 1
            page_obj = await self.call(fn, page=page, **kwargs)
            rows += list(page_obj or [])
        return rows


class AccessProblem(Exception): ...


async def fetch_league(api: Api, client: Any, key: str, league_id: Any, start: datetime, end: datetime, *,
                       day_fallback: bool, log: Callable[[str], None]) -> list[Fx]:
    async def window(ws: datetime, we: datetime) -> list[dict[str, Any]] | None:
        kw = dict(start_time=ws, end_time=we, status="scheduled")
        try:
            return await api.collect(lambda **k: client.league_fixtures(league_id, **k), **kw)
        except BudgetExhausted:
            raise
        except Exception as exc:
            if error_kind(exc) == "access":
                raise AccessProblem(describe(exc)) from exc
            log(f"  {key}: league_fixtures failed ({describe(exc)}); trying fixtures() + league filter")
        try:
            rows = await api.collect(client.fixtures, **kw)
            return [r for r in rows if str((r.get("league") or {}).get("id")) == str(league_id)]
        except BudgetExhausted:
            raise
        except Exception as exc:
            if error_kind(exc) == "access":
                raise AccessProblem(describe(exc)) from exc
            log(f"  {key}: fixtures() failed too ({describe(exc)})")
            return None

    raw = await window(start, end)
    if (not raw) and day_fallback:
        log(f"  {key}: 7-day window gave {'an error' if raw is None else 'no fixtures'}; trying day by day")
        raw = []
        for d in range(max(1, (end - start).days)):
            ws, we = start + timedelta(days=d), min(start + timedelta(days=d + 1), end)
            raw += await window(ws, we) or []
    seen, out = set(), []
    for r in raw or []:
        fx = parse_fixture(r, key)
        if fx and fx.fid not in seen and start <= fx.kickoff < end:
            seen.add(fx.fid)
            out.append(fx)
    return out


@dataclass
class OddsOutcome:
    odds: dict[str, tuple[Decimal, Decimal, Decimal] | None] = field(default_factory=dict)
    errors: Counter = field(default_factory=Counter)
    unparsed: int = 0
    blocked: str | None = None


async def fetch_odds(api: Api, client: Any, fixtures: Sequence[Fx], bookmaker: str, log: Callable[[str], None],
                     show_raw: bool = False) -> OddsOutcome:
    out, consecutive = OddsOutcome(), 0
    for fx in fixtures:
        if out.blocked:
            out.odds[fx.fid] = None
            continue
        try:
            payload = await api.call(client.fixture_odds, int(fx.fid) if fx.fid.isdigit() else fx.fid,
                                     bookmakers=[bookmaker], market="1x2")
        except BudgetExhausted as exc:
            out.blocked, out.odds[fx.fid] = f"stopped: {exc}", None
            continue
        except Exception as exc:
            out.odds[fx.fid] = None
            out.errors[describe(exc)] += 1
            consecutive += 1
            if error_kind(exc) == "access":
                out.blocked = f"odds not available on this key/plan ({describe(exc)})"
            elif consecutive >= 3:
                out.blocked = f"3 odds calls failed in a row (last: {describe(exc)})"
            continue
        consecutive = 0
        if show_raw and not out.odds:
            log(f"  raw odds payload for {fx.home} v {fx.away}: {str(payload)[:900]}")
        parsed = parse_1x2(payload)
        if parsed is None and payload:
            out.unparsed += 1
            if out.unparsed == 1:
                log(f"  odds payload for {fx.home} v {fx.away} had no home/draw/away prices; "
                    f"re-run with --show-raw-odds to inspect it: {str(payload)[:300]}")
        out.odds[fx.fid] = parsed
    return out


# ------------------------------------------------------------------------------- planning

class TeamIndex:
    """normalised name -> (canonical name, team id) from the history already in `matches`."""

    def __init__(self, pairs: Iterable[tuple[str, str | None]]) -> None:
        counts: dict[str, Counter] = {}
        for name, pid in pairs:
            if name:
                counts.setdefault(normalize_team(name), Counter())[(name, None if pid is None else str(pid))] += 1
        self._map = {k: c.most_common(1)[0][0] for k, c in counts.items()}

    def __len__(self) -> int:
        return len(self._map)

    def resolve(self, name: str, min_score: float = 0.85) -> tuple[str, str | None] | None:
        n = normalize_team(name)
        if n in self._map:
            return self._map[n]
        ranked = sorted(((name_score(n, k), k) for k in self._map), reverse=True)[:2]
        if ranked and ranked[0][0] >= min_score:
            tie = len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.05 and self._map[ranked[1][1]] != self._map[ranked[0][1]]
            if not tie:
                return self._map[ranked[0][1]]
        return None


@dataclass
class Row:
    fx: Fx
    provider: str
    pmid: str
    home: str
    away: str
    home_id: str | None
    away_id: str | None
    odds: tuple[Decimal, Decimal, Decimal] | None
    duplicate_of: Any = None


def plan(fixtures: Sequence[Fx], odds: dict[str, Any], teams: TeamIndex, existing: Sequence[Any], *,
         provider: str = DEFAULT_PROVIDER, tolerance: timedelta = timedelta(days=1)) -> tuple[list[Row], list[str]]:
    other = [m for m in existing if m.provider != provider]
    pool = [Event(str(i), m.home_team, m.away_team, m.kickoff_at) for i, m in enumerate(other)]
    rows, mismatches = [], []
    for fx in fixtures:
        names, ids = [], []
        for team, own_id in ((fx.home, fx.home_id), (fx.away, fx.away_id)):
            r = teams.resolve(team)
            if r is None:
                mismatches.append(team)
            names.append(r[0] if r else team)
            ids.append((r[1] if r else None) if provider == "api_football" else own_id)
        pmid = f"fd-{fx.fid}" if provider == "api_football" else fx.fid
        hit, _ = find_event(fx.home, fx.away, fx.kickoff, pool, tolerance)
        rows.append(Row(fx, provider, pmid, names[0], names[1], ids[0], ids[1], odds.get(fx.fid),
                        other[int(hit.id)] if hit else None))
    return rows, sorted(set(mismatches))


def to_match(r: Row) -> Any:
    """Row -> app.domain.Match (domain imported lazily so this module loads without pydantic)."""
    from app.domain import League, Match, MatchStatus, Odds1X2, season_for

    odds = Odds1X2(home=r.odds[0], draw=r.odds[1], away=r.odds[2], bookmaker="Bet365") if r.odds else None
    return Match(
        provider=r.provider, provider_match_id=r.pmid, league=League(r.fx.league),
        season=season_for(r.fx.kickoff.astimezone(timezone.utc).date()), kickoff_at=r.fx.kickoff,
        status=MatchStatus.SCHEDULED, home_team=r.home, away_team=r.away,
        home_team_provider_id=r.home_id, away_team_provider_id=r.away_id, odds=odds)


# -------------------------------------------------------------------------- orchestration

@dataclass
class Report:
    leagues: dict[str, Any] = field(default_factory=dict)
    per_league: dict[str, int] = field(default_factory=dict)
    fixtures: int = 0
    odds_found: int = 0
    odds_errors: dict[str, int] = field(default_factory=dict)
    odds_unparsed: int = 0
    odds_blocked: str | None = None
    upserted: int = 0
    mismatches: list[str] = field(default_factory=list)
    duplicates: int = 0
    skipped_duplicates: int = 0
    problems: list[str] = field(default_factory=list)
    requests: int = 0
    stopped: str | None = None


async def ingest(client: Any, repo: Any, load_pairs: Callable[[], Awaitable[list[tuple[str, str | None]]]], *,
                 leagues: Sequence[str], days: int = 7, bookmaker: str = "bet365", provider: str = DEFAULT_PROVIDER,
                 league_ids: dict[str, int] | None = None, dry_run: bool = False, day_fallback: bool = True,
                 skip_duplicates: bool = False, show_raw: bool = False, limiter: HourlyLimiter | None = None,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep, now: datetime | None = None,
                 log: Callable[[str], None] = print) -> Report:
    start = now or datetime.now(timezone.utc)
    end = start + timedelta(days=days)
    api = Api(limiter or HourlyLimiter(8, window=60.0), sleep)
    report = Report()
    fixtures: list[Fx] = []
    outcome = OddsOutcome()
    try:
        payload = await api.call(client.leagues, popular=True)
        report.leagues, problems = map_leagues(list(payload or []), leagues, league_ids)
        report.problems += problems
        log("leagues: " + ", ".join(f"{k}={v}" for k, v in report.leagues.items()))
        for key, lid in report.leagues.items():
            found = await fetch_league(api, client, key, lid, start, end, day_fallback=day_fallback, log=log)
            report.per_league[key] = len(found)
            fixtures += found
        report.fixtures = len(fixtures)
        log(f"{len(fixtures)} scheduled fixtures in the next {days} days: {report.per_league}")
        outcome = await fetch_odds(api, client, fixtures, bookmaker, log, show_raw)
    except BudgetExhausted as exc:
        report.stopped = str(exc)
    except AccessProblem as exc:
        report.problems.append(f"5DollarFootballAPI refused the request: {exc}")
        report.requests = api.requests
        return report
    report.requests = api.requests
    report.odds_errors, report.odds_unparsed, report.odds_blocked = dict(outcome.errors), outcome.unparsed, outcome.blocked
    report.odds_found = sum(v is not None for v in outcome.odds.values())

    existing = await repo.upcoming(days + 2)
    teams = TeamIndex(await load_pairs())
    rows, report.mismatches = plan(fixtures, outcome.odds, teams, existing, provider=provider)
    report.duplicates = sum(r.duplicate_of is not None for r in rows)
    if skip_duplicates:
        report.skipped_duplicates = report.duplicates
        rows = [r for r in rows if r.duplicate_of is None]

    for r in sorted(rows, key=lambda r: r.fx.kickoff):
        o = r.odds
        log(f"  {r.fx.kickoff:%a %d %b %H:%M} {r.fx.league:<14} {r.home} v {r.away} | "
            + (f"Bet365 {o[0]}/{o[1]}/{o[2]}" if o else "no odds")
            + (f" | possible duplicate of {r.duplicate_of.provider}:{r.duplicate_of.provider_match_id}" if r.duplicate_of else ""))
    if not dry_run and rows:
        report.upserted = await repo.upsert_matches([to_match(r) for r in rows])
    return report


async def load_team_pairs(pool: Any) -> list[tuple[str, str | None]]:
    """Team names (and API-Football ids) already stored, used to canonicalise names."""
    rows = await pool.fetch(
        "select home_team as name, home_team_provider_id as pid from matches where provider = 'api_football' "
        "union select away_team, away_team_provider_id from matches where provider = 'api_football'")
    return [(r["name"], r["pid"]) for r in rows]


# ------------------------------------------------------------------------------------ main

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--days", type=int, default=7, help="look-ahead window in days (default 7)")
    p.add_argument("--leagues", default=",".join(LEAGUE_RULES), help="comma list (default all four)")
    p.add_argument("--league-id", action="append", default=[], metavar="KEY=ID", help="override a league id")
    p.add_argument("--bookmaker", default="bet365", help="bookmaker slug for odds (default bet365)")
    p.add_argument("--provider", default=DEFAULT_PROVIDER, choices=[DEFAULT_PROVIDER, "api_football"],
                   help="value stored in matches.provider. 'api_football' stores fd-<id> ids and API-Football team ids so "
                        "the model's history lines up (see the note in the summary)")
    p.add_argument("--requests-per-minute", type=int, default=8, help="client-side throttle (Pro plan allows 10)")
    p.add_argument("--no-day-by-day", action="store_true", help="don't fall back to one call per day")
    p.add_argument("--skip-duplicates", action="store_true", help="don't store fixtures that look like rows from another provider")
    p.add_argument("--show-raw-odds", action="store_true", help="print the first raw odds payload (to check parsing)")
    p.add_argument("--dry-run", action="store_true", help="fetch and plan, write nothing")
    return p.parse_args(argv)


async def amain(args: argparse.Namespace) -> int:
    from app.config import Settings  # same loading as the app: pydantic-settings reading .env

    settings = Settings()
    key, source = resolve_api_key(settings)
    if not key:
        print("FIVEDOLLARFOOTBALL_API_KEY is not set (add it to .env).")
        return 1
    leagues = [x.strip() for x in args.leagues.split(",") if x.strip()]
    bad = [x for x in leagues if x not in LEAGUE_RULES]
    if bad:
        print(f"Unknown league(s) {bad}; choose from {sorted(LEAGUE_RULES)}")
        return 1
    overrides = {k: int(v) for k, v in (kv.split("=", 1) for kv in args.league_id if "=" in kv)}
    try:
        from fivedollarfootball import Client
    except ImportError:
        print("Missing dependency: pip install fivedollarfootball")
        return 1
    from app.repository import MatchRepository  # reuse the project's asyncpg connection pattern

    print(f"API key from {source}")
    client = Client(key)
    repo = await MatchRepository.connect(settings.supabase_db_url)
    try:
        pool = getattr(repo, "pool", None) or repo._pool
        report = await ingest(
            client, repo, lambda: load_team_pairs(pool), leagues=leagues, days=args.days, bookmaker=args.bookmaker,
            provider=args.provider, league_ids=overrides, dry_run=args.dry_run, day_fallback=not args.no_day_by_day,
            skip_duplicates=args.skip_duplicates, show_raw=args.show_raw_odds,
            limiter=HourlyLimiter(args.requests_per_minute, window=60.0))
    finally:
        await repo.close()

    print("\n=== summary ===")
    print(f"fixtures found:       {report.fixtures}  {report.per_league}")
    print(f"fixtures with odds:   {report.odds_found}")
    print(f"fixtures upserted:    {report.upserted}{' [dry run: nothing written]' if args.dry_run else ''}")
    print(f"team-name mismatches: {len(report.mismatches)}{(' ' + str(report.mismatches)) if report.mismatches else ''}")
    if report.duplicates:
        print(f"possible duplicates of rows from other providers: {report.duplicates}"
              f"{' (skipped)' if report.skipped_duplicates else ' (use --skip-duplicates to leave them out)'}")
    print(f"5DollarFootballAPI requests used: {report.requests}")
    if report.fixtures and report.odds_found == 0:
        print("\nWARNING: no 1X2 odds were returned. The free tier has no odds (they need the $5/month plan), so these "
              "fixtures are stored with odds = NULL and `matches_evaluated` in `python -m app.value.cli run` stays 0 "
              "until odds are available.")
    if report.odds_blocked:
        print(f"odds: {report.odds_blocked}")
    for msg, n in report.odds_errors.items():
        print(f"odds error x{n}: {msg}")
    if report.odds_unparsed:
        print(f"{report.odds_unparsed} odds responses had no home/draw/away prices (try --show-raw-odds)")
    if args.provider == DEFAULT_PROVIDER and report.fixtures:
        print("\nNOTE: with provider 'fivedollar' the model's team keys ('fivedollar:<team id>') don't match your history "
              "('api_football:<team id>'), so even with odds `app.value.cli run` will report skipped_incomplete_history "
              "for these fixtures. Re-run with --provider api_football to store matching team ids, or key the features "
              "by team name in app/ml/features.py.")
    for problem in report.problems:
        print(f"PROBLEM: {problem}")
    if report.stopped:
        print(f"stopped early: {report.stopped}")
    return 1 if report.problems else 0


def main() -> None:
    sys.exit(asyncio.run(amain(parse_args())))


if __name__ == "__main__":
    main()
