#!/usr/bin/env python
"""Backfill odds_home/draw/away in `matches` from Odds-API.io historical closing odds.

Run from the project root (so `.env` is found):

    python scripts/import_odds_api_io.py --limit 5 --dry-run   # probe: is historical odds data available?
    python scripts/import_odds_api_io.py --limit 10            # small real run
    python scripts/import_odds_api_io.py                       # everything still pending (resumable)

Needs in `.env`: SUPABASE_DB_URL (same as the rest of the project) and ODDS_API_IO_KEY.
Needs installed: odds-api-io, aiohttp (a dependency of the SDK), asyncpg.

How it works
  1. Selects matches for --season/--league with odds_home IS NULL that are not already finished
     according to `odds_import_progress` (created automatically; failed rows are retried).
  2. Lists settled events per 30-day window (GET /v3/historical/events) and matches each of your
     matches to an event by normalised team names and kickoff within +/- --tolerance-days.
  3. Fetches closing 1X2 ("ML") odds per event (GET /v3/historical/odds), Bet365 first, then any
     bookmaker. Writes only when all three odds columns are still NULL.
  4. Stops cleanly when the request budget is used up; re-running resumes.

Note: the SDK's documented method list has no historical endpoints, so historical calls go straight
to the documented REST endpoints with aiohttp. The SDK client is used for the bookmaker list.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # so `from app...` works when run as `python scripts/...`
    sys.path.insert(0, str(ROOT))

API_BASE = "https://api.odds-api.io/v3"
# Only slugs shown in the Odds-API.io docs are listed; for other leagues pass --oa-league
# (list slugs with `get_leagues("football")`).
LEAGUE_SLUGS = {"premier_league": "england-premier-league", "la_liga": "spain-laliga"}
# The docs say closing odds only go back to December 2025.
DOCUMENTED_COVERAGE_START = datetime(2025, 12, 1, tzinfo=timezone.utc)
STATIC_FALLBACK_BOOKMAKERS = ["Pinnacle", "Unibet", "William Hill", "Betway", "Bwin", "1xBet", "Marathonbet"]
WINDOW = timedelta(days=30)  # the events endpoint accepts at most 31 days per request

FOOTBALL_DATA_HELP = """\
Use football-data.co.uk CSV files instead:
  index:     https://www.football-data.co.uk/englandm.php   (E0 = Premier League)
  2024/25:   https://www.football-data.co.uk/mmz4281/2425/E0.csv
  The files usually carry Bet365 columns B365H/B365D/B365A (and closing B365CH/B365CD/B365CA).
  Match rows on Date + HomeTeam + AwayTeam (reuse normalize_team() from this script)."""

# --------------------------------------------------------------------------- team matching

_ALIASES = {
    "man utd": "manchester united", "man united": "manchester united", "manchester utd": "manchester united",
    "man city": "manchester city",
    "spurs": "tottenham hotspur", "tottenham": "tottenham hotspur",
    "wolves": "wolverhampton wanderers", "wolverhampton": "wolverhampton wanderers",
    "newcastle": "newcastle united", "newcastle utd": "newcastle united",
    "nottm forest": "nottingham forest", "nott m forest": "nottingham forest",
    "nottingham": "nottingham forest", "forest": "nottingham forest",
    "west ham": "west ham united",
    "brighton": "brighton and hove albion", "brighton hove albion": "brighton and hove albion",
    "leicester": "leicester city", "ipswich": "ipswich town", "leeds": "leeds united",
    "sheffield utd": "sheffield united", "luton": "luton town", "norwich": "norwich city",
    "west brom": "west bromwich albion", "palace": "crystal palace", "villa": "aston villa",
    # La Liga names (football-data.co.uk abbreviates; API-Football uses full names)
    "ath bilbao": "athletic bilbao", "athletic club": "athletic bilbao",
    "ath madrid": "atletico madrid", "atletico": "atletico madrid",
    "cd alaves": "alaves",
    # Bundesliga names (football-data.co.uk abbreviates; API-Football uses full names)
    "m gladbach": "borussia monchengladbach", "monchengladbach": "borussia monchengladbach",
    "ein frankfurt": "eintracht frankfurt", "frankfurt": "eintracht frankfurt",
    "dortmund": "borussia dortmund",
    "leverkusen": "bayer leverkusen",
    "bayern munich": "bayern munchen", "bayern": "bayern munchen",
    "hoffenheim": "1899 hoffenheim",
    "mainz": "fsv mainz 05",
    "freiburg": "sc freiburg",
    "stuttgart": "vfb stuttgart",
    "wolfsburg": "vfl wolfsburg",
    "bochum": "vfl bochum",
    "union berlin": "union berlin",
    "werder bremen": "werder bremen",
    "rb leipzig": "rb leipzig",
    "holstein kiel": "holstein kiel",
    "augsburg": "augsburg",
    "heidenheim": "1 heidenheim",
    "st pauli": "st pauli",
    "hamburg": "hamburger sv",
}
_NOISE = {"fc", "afc", "cf", "the"}
_GENERIC = {"united", "city", "town", "albion", "rovers", "athletic", "wanderers", "county"}


def normalize_team(name: str) -> str:
    """'Man United' / 'Manchester Utd' / 'Manchester United FC' -> 'manchester united'."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s.replace("&", " and "))
    s = " ".join(t for t in s.split() if t not in _NOISE)
    return _ALIASES.get(s, s)


def name_score(a: str, b: str) -> float:
    """Similarity of two already-normalised names in [0, 1]."""
    if a == b:
        return 1.0
    ta, tb = set(a.split()), set(b.split())
    short = ta if len(ta) <= len(tb) else tb
    if short and (ta <= tb or tb <= ta) and not short <= _GENERIC:
        return 0.95  # 'newcastle' vs 'newcastle united'
    return SequenceMatcher(None, a, b).ratio()


@dataclass(frozen=True)
class Event:
    id: str
    home: str
    away: str
    kickoff: datetime
    bookmaker_count: int | None = None


def _parse_dt(value: Any) -> datetime | None:
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def parse_events(payload: Any) -> list[Event]:
    out = []
    for item in payload if isinstance(payload, list) else []:
        kickoff = _parse_dt(item.get("date"))
        if item.get("id") is None or not item.get("home") or not item.get("away") or kickoff is None:
            continue
        count = item.get("bookmakerCount")
        out.append(Event(str(item["id"]), item["home"], item["away"], kickoff,
                         count if isinstance(count, int) else None))
    return out


def find_event(home: str, away: str, kickoff: datetime, events: Sequence[Event],
               tolerance: timedelta = timedelta(days=1), min_score: float = 0.85) -> tuple[Event | None, str]:
    """Best event for a match: both teams must match (home with home) and kickoff within tolerance."""
    nh, na = normalize_team(home), normalize_team(away)
    ranked, swapped = [], False
    for ev in events:
        delta = abs(ev.kickoff - kickoff)
        if delta > tolerance:
            continue
        eh, ea = normalize_team(ev.home), normalize_team(ev.away)
        score = min(name_score(nh, eh), name_score(na, ea))
        if score >= min_score:
            ranked.append((score, -delta.total_seconds(), ev))
        elif min(name_score(nh, ea), name_score(na, eh)) >= min_score:
            swapped = True
    if not ranked:
        return None, ("event found with home/away swapped" if swapped else "no event with matching teams in window")
    ranked.sort(key=lambda r: (r[0], r[1]), reverse=True)
    if len(ranked) > 1 and ranked[0][:2] == ranked[1][:2]:
        return None, "ambiguous: several equally good events"
    return ranked[0][2], ""


# ------------------------------------------------------------------------------ odds parsing

@dataclass(frozen=True)
class OddsResult:
    bookmaker: str
    home: Decimal
    draw: Decimal
    away: Decimal
    updated_at: datetime | None = None


def extract_ml_odds(payload: Any, preferred: str = "Bet365") -> OddsResult | None:
    """1X2 ('ML') odds from a /historical/odds response; the preferred bookmaker first, then any."""
    event = payload[0] if isinstance(payload, list) and payload else payload
    books = event.get("bookmakers") if isinstance(event, dict) else None
    if not isinstance(books, dict):
        return None
    for name in sorted(books, key=lambda b: (b.lower() != preferred.lower(), b.lower())):
        for market in books[name] or []:
            if str(market.get("name", "")).strip().lower() != "ml":
                continue
            for row in market.get("odds") or []:
                try:
                    h, d, a = (Decimal(str(row[k])) for k in ("home", "draw", "away"))
                except (KeyError, ArithmeticError, ValueError):
                    continue
                if min(h, d, a) > 1:
                    return OddsResult(name, h, d, a, _parse_dt(market.get("updatedAt")))
    return None


# --------------------------------------------------------------------- rate limiting / HTTP

class ApiError(Exception): ...
class AccessDenied(ApiError): ...      # 401/403: bad key or plan without access
class NotFound(ApiError): ...
class BudgetExhausted(Exception): ...  # out of requests for now; resume later


class HourlyLimiter:
    """Sliding-window limiter: at most `limit` requests per `window` seconds."""

    def __init__(self, limit: int, window: float = 3600.0, *, block: bool = True,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 notify: Callable[[str], None] = print) -> None:
        self.limit, self.window, self.block = limit, window, block
        self._clock, self._sleep, self._notify = clock, sleep, notify
        self._stamps: deque[float] = deque()

    async def acquire(self) -> None:
        while True:
            now = self._clock()
            while self._stamps and now - self._stamps[0] >= self.window:
                self._stamps.popleft()
            if len(self._stamps) < self.limit:
                self._stamps.append(now)
                return
            delay = self._stamps[0] + self.window - now + 1.0
            if not self.block:
                raise BudgetExhausted(f"hourly budget of {self.limit} requests used; window resets in {delay / 60:.0f} min")
            self._notify(f"  rate limit: {self.limit} requests used, sleeping {delay / 60:.1f} min (Ctrl-C is safe; re-run resumes)")
            await self._sleep(delay)


class HistoricalClient:
    """Thin aiohttp wrapper over the documented /v3/historical/* endpoints."""

    def __init__(self, api_key: str, session: Any, limiter: HourlyLimiter,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        import aiohttp

        self._aiohttp, self._key, self._session, self._limiter, self._sleep = aiohttp, api_key, session, limiter, sleep
        self.requests = 0

    def _redact(self, text: str) -> str:
        return text.replace(self._key, "***")

    async def _get(self, path: str, params: dict[str, Any]) -> Any:
        last = "no response"
        for attempt in range(1, 4):
            await self._limiter.acquire()
            self.requests += 1
            try:
                async with self._session.get(f"{API_BASE}{path}", params={**params, "apiKey": self._key},
                                             timeout=self._aiohttp.ClientTimeout(total=60)) as resp:
                    status, text = resp.status, await resp.text()
            except (self._aiohttp.ClientError, asyncio.TimeoutError) as exc:
                last = self._redact(f"{type(exc).__name__}: {exc}")
                await self._sleep(2**attempt)
                continue
            if status == 429:
                last = "HTTP 429 (rate limited)"
                await self._sleep(min(60 * attempt, 300))
                continue
            if status >= 500:
                last = f"HTTP {status}"
                await self._sleep(2**attempt)
                continue
            if status in (401, 403):
                raise AccessDenied(f"HTTP {status}: {self._redact(text[:300])}")
            if status == 404:
                raise NotFound(f"HTTP 404 for {path}")
            if status >= 400:
                raise ApiError(f"HTTP {status}: {self._redact(text[:300])}")
            return json.loads(text)
        if last.startswith("HTTP 429"):
            raise BudgetExhausted("server-side rate limit still active; wait up to an hour and re-run")
        raise ApiError(f"{path} failed after 3 attempts: {last}")

    async def events(self, league: str, start: datetime, end: datetime) -> list[Event]:
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        data = await self._get("/historical/events", {
            "sport": "football", "league": league,
            "from": start.astimezone(timezone.utc).strftime(fmt), "to": end.astimezone(timezone.utc).strftime(fmt)})
        return parse_events(data)

    async def odds(self, event_id: str, bookmakers: Sequence[str]) -> Any:
        return await self._get("/historical/odds", {
            "eventId": event_id, "bookmakers": ",".join(bookmakers), "markets": "ML"})


class EventIndex:
    """Lazily loads 30-day windows of settled events and caches them."""

    def __init__(self, client: Any, league: str, origin: datetime) -> None:
        self._client, self._league = client, league
        self._origin = origin.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        self._loaded: set[int] = set()
        self._events: dict[str, Event] = {}
        self.windows_loaded = 0

    async def near(self, kickoff: datetime, tolerance: timedelta) -> list[Event]:
        lo, hi = kickoff - tolerance, kickoff + tolerance
        first, last = int((lo - self._origin) / WINDOW // 1), int((hi - self._origin) / WINDOW // 1)
        for idx in range(max(first, 0), last + 1):
            if idx in self._loaded:
                continue
            start = self._origin + idx * WINDOW
            for ev in await self._client.events(self._league, start, start + WINDOW - timedelta(seconds=1)):
                self._events[ev.id] = ev
            self._loaded.add(idx)
            self.windows_loaded += 1
        return [e for e in self._events.values() if lo <= e.kickoff <= hi]


# ------------------------------------------------------------------------------ importer

@dataclass(frozen=True)
class MatchRow:
    id: Any
    home_team: str
    away_team: str
    kickoff: datetime


@dataclass
class Stats:
    matched: int = 0
    updated: int = 0
    no_event: int = 0
    no_odds: int = 0
    already_had_odds: int = 0
    failed: int = 0
    odds_lookups: int = 0
    odds_found: int = 0
    stopped: str | None = None        # budget exhausted: just resume later
    blocked_kind: str | None = None   # 'access' | 'no_odds'
    blocked_msg: str | None = None

    @property
    def skipped(self) -> int:
        return self.no_event + self.no_odds + self.already_had_odds


class Importer:
    def __init__(self, db: Any, client: Any, index: EventIndex, *, bookmaker: str = "Bet365",
                 fallback_names: Callable[[], Awaitable[list[str]]] | None = None,
                 tolerance: timedelta = timedelta(days=1), probe: int = 5,
                 log: Callable[[str], None] = print) -> None:
        self.db, self.client, self.index = db, client, index
        self.bookmaker, self.fallback_names, self.tolerance, self.probe, self.log = bookmaker, fallback_names, tolerance, probe, log
        self.stats = Stats()

    async def run(self, rows: Sequence[MatchRow]) -> Stats:
        s = self.stats
        for i, row in enumerate(rows, 1):
            label = f"[{i}/{len(rows)}] {row.home_team} vs {row.away_team} {row.kickoff:%Y-%m-%d}"
            try:
                self.log(f"{label} -> {await self._one(row)}")
            except BudgetExhausted as exc:
                s.stopped = str(exc)
                break
            except AccessDenied as exc:
                s.blocked_kind, s.blocked_msg = "access", str(exc)
                break
            except Exception as exc:  # network/db hiccup: record and move on, retried next run
                s.failed += 1
                self.log(f"{label} -> FAILED: {exc!r}")
                await self.db.record(row.id, "failed", repr(exc)[:500])
            if s.odds_lookups >= self.probe and s.odds_found == 0:
                s.blocked_kind = "no_odds"
                s.blocked_msg = f"events matched but none of the first {s.odds_lookups} had 1X2 odds"
                break
        return s

    async def _one(self, row: MatchRow) -> str:
        s = self.stats
        events = await self.index.near(row.kickoff, self.tolerance)
        ev, note = find_event(row.home_team, row.away_team, row.kickoff, events, self.tolerance)
        if ev is None:
            s.no_event += 1
            await self.db.record(row.id, "no_event", note)
            return f"no event ({note}; {len(events)} candidates)"
        s.matched += 1
        s.odds_lookups += 1

        result = extract_ml_odds(await self._odds(ev.id, [self.bookmaker]), self.bookmaker)
        if result is None and self.fallback_names:
            names = [n for n in await self.fallback_names() if n.lower() != self.bookmaker.lower()][:29]
            if names:
                result = extract_ml_odds(await self._odds(ev.id, [self.bookmaker, *names]), self.bookmaker)
        if result is None:
            s.no_odds += 1
            await self.db.record(row.id, "no_odds", f"event {ev.id} has no 1X2 odds (bookmakerCount={ev.bookmaker_count})")
            return f"event {ev.id} (bookmakerCount={ev.bookmaker_count}) has no 1X2 odds"

        s.odds_found += 1
        odds_txt = f"{result.bookmaker} {result.home}/{result.draw}/{result.away}"
        if await self.db.apply_odds(row, ev, result):
            s.updated += 1
            return f"event {ev.id} | {odds_txt} | updated"
        s.already_had_odds += 1
        return f"event {ev.id} | {odds_txt} | skipped (row already has odds)"

    async def _odds(self, event_id: str, names: Sequence[str]) -> Any:
        try:
            return await self.client.odds(event_id, names)
        except NotFound:
            return None


def build_verdict(stats: Stats, no_events_only: bool) -> tuple[str, int]:
    """(message, exit_code). Exit code 2 means historical odds are not obtainable from Odds-API.io."""
    if stats.blocked_kind == "access":
        return (f"Odds-API.io refused the request ({stats.blocked_msg}).\n"
                "Either the key is wrong or your plan has no access to historical data.\n" + FOOTBALL_DATA_HELP, 2)
    if stats.blocked_kind == "no_odds" or (stats.matched and not stats.odds_found and not stats.stopped):
        return ("Odds-API.io found your matches (it has fixtures and scores) but returned NO historical odds.\n"
                "Its docs say closing odds only go back to December 2025, so earlier seasons carry none.\n"
                + FOOTBALL_DATA_HELP, 2)
    if no_events_only:
        return ("No Odds-API.io events matched your rows. Check --oa-league, --season and the team names "
                "(see the 'no event' lines above).", 1)
    if stats.odds_found:
        return ("OK: Odds-API.io returned historical 1X2 odds for your matches.", 0)
    return ("Nothing processed.", 0)


# ----------------------------------------------------------------------------------- database

class Db:
    """asyncpg access; adapts to the column names actually present in `matches`."""

    def __init__(self, pool: Any, dry_run: bool = False) -> None:
        self.pool, self.dry_run = pool, dry_run
        self.cols: dict[str, str] = {}
        self.kick = ""
        self.progress_exists = False

    async def introspect(self) -> None:
        rows = await self.pool.fetch(
            "select column_name, data_type from information_schema.columns "
            "where table_schema = 'public' and table_name = 'matches'")
        self.cols = {r["column_name"]: r["data_type"] for r in rows}
        kick = next((c for c in ("kickoff_at", "kickoff") if c in self.cols), None)
        missing = [c for c in ("id", "home_team", "away_team", "season", "league", "odds_home", "odds_draw", "odds_away")
                   if c not in self.cols] + ([] if kick else ["kickoff / kickoff_at"])
        if missing:
            raise SystemExit(f"`matches` is missing expected columns: {', '.join(missing)}")
        self.kick = kick  # type: ignore[assignment]
        self.progress_exists = bool(await self.pool.fetchval("select to_regclass('public.odds_import_progress')"))

    async def ensure_progress_table(self) -> None:
        id_type = self.cols["id"]  # bigint / integer / uuid ... mirror matches.id
        await self.pool.execute(
            f"create table if not exists odds_import_progress ("
            f"match_id {id_type} primary key, status text not null, error_message text, "
            f"updated_at timestamptz not null default now())")
        await self.pool.execute("alter table odds_import_progress enable row level security")
        self.progress_exists = True

    async def pending(self, season: str, league: str, limit: int | None, retry: bool) -> list[MatchRow]:
        join = "left join odds_import_progress p on p.match_id = m.id" if self.progress_exists else ""
        cond = ""
        if self.progress_exists:  # done = updated / no_event / no_odds / skipped; failed rows are retried
            cond = "and (p.match_id is null or p.status = 'failed')" if not retry else "and (p.match_id is null or p.status <> 'updated')"
        sql = (f"select m.id, m.home_team, m.away_team, m.{self.kick} as kickoff from matches m {join} "
               f"where m.season::text = $1 and m.league = $2 and m.odds_home is null {cond} "
               f"order by m.{self.kick}, m.id" + (" limit $3" if limit else ""))
        args: list[Any] = [season, league] + ([limit] if limit else [])
        out = []
        for r in await self.pool.fetch(sql, *args):
            k = r["kickoff"]
            out.append(MatchRow(r["id"], r["home_team"], r["away_team"], k if k.tzinfo else k.replace(tzinfo=timezone.utc)))
        return out

    async def record(self, match_id: Any, status: str, message: str | None = None) -> None:
        if self.dry_run:
            return
        await self.pool.execute(
            "insert into odds_import_progress (match_id, status, error_message) values ($1, $2, $3) "
            "on conflict (match_id) do update set status = excluded.status, "
            "error_message = excluded.error_message, updated_at = now()", match_id, status, message)

    async def apply_odds(self, row: MatchRow, ev: Event, res: OddsResult) -> bool:
        """True if written. Never overwrites: the UPDATE only fires while all three odds are NULL."""
        if self.dry_run:
            return True
        sets = ["odds_home = $2", "odds_draw = $3", "odds_away = $4"]
        args: list[Any] = [row.id, res.home, res.draw, res.away]
        for col, value in (("odds_bookmaker", res.bookmaker), ("odds_updated_at", res.updated_at)):
            if col in self.cols and value is not None:
                args.append(value)
                sets.append(f"{col} = ${len(args)}")
        if "updated_at" in self.cols:
            sets.append("updated_at = now()")
        sql = (f"update matches set {', '.join(sets)} where id = $1 "
               f"and odds_home is null and odds_draw is null and odds_away is null")
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                done = (await conn.execute(sql, *args)).endswith(" 1")
                await conn.execute(
                    "insert into odds_import_progress (match_id, status, error_message) values ($1, $2, $3) "
                    "on conflict (match_id) do update set status = excluded.status, "
                    "error_message = excluded.error_message, updated_at = now()",
                    row.id, "updated" if done else "skipped", None if done else "row already had odds")
        return done


# --------------------------------------------------------------------------------------- main

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--limit", type=int, help="process only the first N pending matches (probe / test mode)")
    p.add_argument("--season", default="2024", help="matches.season value (default 2024)")
    p.add_argument("--league", default="premier_league", help="matches.league value (default premier_league)")
    p.add_argument("--oa-league", help="Odds-API.io league slug (default derived from --league)")
    p.add_argument("--bookmaker", default="Bet365", help="preferred bookmaker (default Bet365)")
    p.add_argument("--no-fallback", action="store_true", help="never fall back to other bookmakers")
    p.add_argument("--tolerance-days", type=float, default=1.0, help="kickoff tolerance in days (default 1)")
    p.add_argument("--requests-per-hour", type=int, default=90,
                   help="client-side budget; the free tier allows 100, default leaves headroom")
    p.add_argument("--stop-on-limit", action="store_true", help="exit when the budget is used instead of sleeping")
    p.add_argument("--probe", type=int, default=5, help="abort after N odds lookups that all came back empty")
    p.add_argument("--retry", action="store_true", help="also retry no_event / no_odds / skipped rows")
    p.add_argument("--dry-run", action="store_true", help="query the API but write nothing to the database")
    return p.parse_args(argv)


def _bookmaker_names(data: Any) -> list[str]:
    names = []
    for item in data or []:
        name = item if isinstance(item, str) else (item.get("name") if isinstance(item, dict) else getattr(item, "name", None))
        if name:
            names.append(str(name))
    return names


async def amain(args: argparse.Namespace) -> int:
    from app.config import Settings  # same loading as the app: pydantic-settings reading .env

    class ScriptSettings(Settings):
        odds_api_io_key: str | None = None

    settings = ScriptSettings()
    if not settings.odds_api_io_key:
        print("ODDS_API_IO_KEY is not set (add it to .env).")
        return 1
    slug = args.oa_league or LEAGUE_SLUGS.get(args.league)
    if not slug:
        print(f"No Odds-API.io slug known for league {args.league!r}; pass --oa-league (e.g. england-premier-league).")
        return 1
    try:
        import aiohttp
        from odds_api import AsyncOddsAPIClient
    except ImportError as exc:
        print(f"Missing dependency ({exc}). Install with: pip install odds-api-io aiohttp")
        return 1
    from app.repository import MatchRepository  # reuse the project's asyncpg connection pattern

    repo = await MatchRepository.connect(settings.supabase_db_url)
    try:
        db = Db(getattr(repo, "pool", None) or repo._pool, args.dry_run)
        await db.introspect()
        if not args.dry_run:
            await db.ensure_progress_table()
        rows = await db.pending(args.season, args.league, args.limit, args.retry)
        if not rows:
            print("Nothing pending (all matches have odds or were already processed). Use --retry to re-check.")
            return 0
        tol = timedelta(days=args.tolerance_days)
        print(f"{len(rows)} pending matches ({rows[0].kickoff:%Y-%m-%d} to {rows[-1].kickoff:%Y-%m-%d}), "
              f"league slug {slug}{' [dry run]' if args.dry_run else ''}")
        if rows[0].kickoff < DOCUMENTED_COVERAGE_START:
            print("WARNING: Odds-API.io documents closing odds only from December 2025; these matches are older, "
                  "so expect no odds. The probe below will confirm.")

        limiter = HourlyLimiter(args.requests_per_hour, block=not args.stop_on_limit)
        async with AsyncOddsAPIClient(api_key=settings.odds_api_io_key) as sdk, aiohttp.ClientSession() as session:
            async def fallback() -> list[str]:
                if args.no_fallback:
                    return []
                try:
                    await limiter.acquire()
                    names = _bookmaker_names(await sdk.get_bookmakers())
                except Exception:
                    names = []
                return names or STATIC_FALLBACK_BOOKMAKERS

            client = HistoricalClient(settings.odds_api_io_key, session, limiter)
            index = EventIndex(client, slug, rows[0].kickoff - tol)
            importer = Importer(db, client, index, bookmaker=args.bookmaker,
                                fallback_names=None if args.no_fallback else fallback,
                                tolerance=tol, probe=args.probe)
            stats = await importer.run(rows)
            requests = client.requests
    finally:
        await repo.close()

    print("\n=== summary ===")
    print(f"matched (event found): {stats.matched}")
    print(f"odds updated:          {stats.updated}")
    print(f"skipped:               {stats.skipped} (no event {stats.no_event}, no odds {stats.no_odds}, "
          f"already had odds {stats.already_had_odds})")
    print(f"failed:                {stats.failed}")
    print(f"API requests used:     {requests}")
    if stats.stopped:
        print(f"stopped early: {stats.stopped}\nRe-run the same command to resume.")
    message, code = build_verdict(stats, no_events_only=stats.matched == 0 and stats.no_event > 0)
    print("\n" + message)
    return code


def main() -> None:
    sys.exit(asyncio.run(amain(parse_args())))


if __name__ == "__main__":
    main()