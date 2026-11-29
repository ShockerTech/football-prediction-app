#!/usr/bin/env python
"""Backfill odds_open_home/draw/away in `matches` from football-data.co.uk Bet365 OPENING odds (B365H/D/A).

Run from the project root (so `.env` is found):

    python scripts/backfill_opening_odds.py --dry-run     # download, match, report; write nothing
    python scripts/backfill_opening_odds.py               # 2024 / premier_league (the defaults)
    python scripts/backfill_opening_odds.py --season 2023 --league la_liga
    python scripts/backfill_opening_odds.py --file E0.csv # use a CSV you downloaded yourself

The CSV URL is derived from --season/--league (2024 + premier_league ->
https://www.football-data.co.uk/mmz4281/2425/E0.csv); override it with --url.

Rules
  * Rows are matched by team name + kickoff within +/- --tolerance-days using the team normaliser and
    matcher from import_odds_api_io.py ('Man United' -> 'Manchester United', ...). One CSV row is used
    for at most one match.
  * odds_open_* are written only while ALL THREE are still NULL (enforced in the UPDATE itself), so
    existing values are never overwritten. odds_home/draw/away are not touched.
  * The odds_open_* columns must exist. If they don't, the script prints the ALTER TABLE to run (or run it
    for you with --create-columns); --dry-run works without them.
Needs only SUPABASE_DB_URL in `.env` and asyncpg; no API key.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import sys
import urllib.request
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Sequence

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from import_odds_api_io import Event, MatchRow, find_event, normalize_team  # noqa: E402  (shared, not modified)

try:  # CSV kickoff times are UK local time
    from zoneinfo import ZoneInfo

    _LONDON: Any = ZoneInfo("Europe/London")
except Exception:  # no tz database (e.g. Windows without tzdata): fall back to UTC
    _LONDON = timezone.utc

LEAGUE_CODES = {"premier_league": "E0", "la_liga": "SP1", "bundesliga": "D1", "serie_a": "I1", "ligue_1": "F1"}
OPEN_COLS = ("odds_open_home", "odds_open_draw", "odds_open_away")
ALTER_SQL = ("alter table matches add column if not exists odds_open_home numeric(7,3), "
             "add column if not exists odds_open_draw numeric(7,3), add column if not exists odds_open_away numeric(7,3)")


def csv_url(season: str, league: str) -> str:
    if not (season.isdigit() and len(season) == 4):
        raise ValueError(f"--season must be the start year, e.g. 2024 (got {season!r})")
    if league not in LEAGUE_CODES:
        raise ValueError(f"no football-data.co.uk code for {league!r}; pass --url (known: {sorted(LEAGUE_CODES)})")
    y = int(season)
    return f"https://www.football-data.co.uk/mmz4281/{y % 100:02d}{(y + 1) % 100:02d}/{LEAGUE_CODES[league]}.csv"


# ------------------------------------------------------------------------------ CSV parsing

@dataclass(frozen=True)
class CsvRow:
    home: str
    away: str
    kickoff: datetime  # UTC
    opening: tuple[Decimal, Decimal, Decimal] | None


def parse_date(text: str):
    """DD/MM/YYYY (current files) or DD/MM/YY (older files)."""
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            continue
    return None


def decode_csv(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):  # files are sometimes cp1252, sometimes carry a BOM
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def fetch_text(url: str, timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (football-pipeline odds backfill)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return decode_csv(resp.read())


def parse_csv(text: str) -> tuple[list[CsvRow], list[str]]:
    reader = csv.DictReader(io.StringIO(text))
    fields = {(f or "").strip() for f in (reader.fieldnames or [])}
    if not {"Date", "HomeTeam", "AwayTeam"} <= fields:
        raise ValueError(f"not a football-data results CSV (columns found: {sorted(fields)[:8]})")
    rows, warnings = [], []
    for n, raw in enumerate(reader, start=2):
        row = {(k or "").strip(): (v or "").strip() for k, v in raw.items()}
        if not row.get("HomeTeam") or not row.get("AwayTeam"):
            continue  # trailing blank lines
        day = parse_date(row.get("Date", ""))
        if day is None:
            warnings.append(f"line {n}: unreadable date {row.get('Date')!r}, row ignored")
            continue
        try:
            t = datetime.strptime(row.get("Time", ""), "%H:%M").time()
        except ValueError:
            t = time(12, 0)  # older files have no Time column; noon keeps +/-1 day matching safe
        kickoff = datetime.combine(day, t, tzinfo=_LONDON).astimezone(timezone.utc)
        try:
            triple = tuple(Decimal(row[c]) for c in ("B365H", "B365D", "B365A"))
        except (KeyError, InvalidOperation):
            triple = None
        opening = triple if triple and all(v > 1 for v in triple) else None
        rows.append(CsvRow(row["HomeTeam"], row["AwayTeam"], kickoff, opening))
    return rows, warnings


# ----------------------------------------------------------------------------------- database

@dataclass(frozen=True)
class DbRow:
    match: MatchRow
    has_open: bool  # any odds_open_* already set


class OpenOddsDb:
    """asyncpg access; adapts to the column names present in `matches`."""

    def __init__(self, pool: Any, dry_run: bool = False) -> None:
        self.pool, self.dry_run = pool, dry_run
        self.cols: set[str] = set()
        self.kick = ""

    @property
    def has_open_cols(self) -> bool:
        return all(c in self.cols for c in OPEN_COLS)

    async def introspect(self) -> None:
        rows = await self.pool.fetch(
            "select column_name from information_schema.columns where table_schema = 'public' and table_name = 'matches'")
        self.cols = {r["column_name"] for r in rows}
        kick = next((c for c in ("kickoff_at", "kickoff") if c in self.cols), None)
        missing = [c for c in ("id", "home_team", "away_team", "season", "league") if c not in self.cols] + ([] if kick else ["kickoff / kickoff_at"])
        if missing:
            raise SystemExit(f"`matches` is missing expected columns: {', '.join(missing)}")
        self.kick = kick  # type: ignore[assignment]

    async def create_columns(self) -> None:
        await self.pool.execute(ALTER_SQL)
        self.cols |= set(OPEN_COLS)

    async def rows(self, season: str, league: str) -> list[DbRow]:
        has_open = ("(odds_open_home is not null or odds_open_draw is not null or odds_open_away is not null)"
                    if self.has_open_cols else "false")
        sql = (f"select id, home_team, away_team, {self.kick} as kickoff, {has_open} as has_open from matches "
               f"where season::text = $1 and league = $2 order by {self.kick}, id")
        out = []
        for r in await self.pool.fetch(sql, season, league):
            k = r["kickoff"]
            out.append(DbRow(MatchRow(r["id"], r["home_team"], r["away_team"], k if k.tzinfo else k.replace(tzinfo=timezone.utc)),
                             bool(r["has_open"])))
        return out

    async def apply_many(self, updates: Sequence[tuple[Any, tuple[Decimal, Decimal, Decimal]]]) -> int:
        """Returns how many rows were written. The UPDATE itself only fires while all three are NULL."""
        if self.dry_run or not updates:
            return len(updates) if self.dry_run else 0
        sets = "odds_open_home = $2, odds_open_draw = $3, odds_open_away = $4" + (", updated_at = now()" if "updated_at" in self.cols else "")
        sql = (f"update matches set {sets} where id = $1 "
               f"and odds_open_home is null and odds_open_draw is null and odds_open_away is null")
        written = 0
        async with self.pool.acquire() as conn:
            async with conn.transaction():  # all-or-nothing; re-running is safe either way
                for match_id, (h, d, a) in updates:
                    written += (await conn.execute(sql, match_id, h, d, a)).endswith(" 1")
        return written


async def prepare(db: OpenOddsDb, create_columns: bool) -> str | None:
    """None when the odds_open_* columns are usable; otherwise a message explaining what to run."""
    if db.has_open_cols:
        return None
    if create_columns and not db.dry_run:
        await db.create_columns()
        return None
    return ("The odds_open_home/draw/away columns do not exist in `matches`. Run this in the Supabase SQL editor "
            "(or re-run with --create-columns):\n  " + ALTER_SQL + ";")


# ----------------------------------------------------------------------------- orchestration

@dataclass
class Stats:
    matched: int = 0
    updated: int = 0
    no_match: int = 0
    no_csv_odds: int = 0
    already_set: int = 0

    @property
    def skipped(self) -> int:
        return self.no_match + self.no_csv_odds + self.already_set


async def run(db: OpenOddsDb, csv_rows: Sequence[CsvRow], rows: Sequence[DbRow], *,
              tolerance: timedelta = timedelta(days=1), verbose: bool = False,
              log: Callable[[str], None] = print) -> tuple[Stats, list[CsvRow]]:
    events = [Event(str(i), r.home, r.away, r.kickoff) for i, r in enumerate(csv_rows)]
    free = {e.id: e for e in events}   # CSV rows not yet used by a match
    stats, updates = Stats(), []
    for dbr in rows:
        m = dbr.match
        if dbr.has_open:
            stats.already_set += 1
            continue
        hit, note = find_event(m.home_team, m.away_team, m.kickoff, list(free.values()), tolerance)
        if hit is None:
            stats.no_match += 1
            if verbose:
                log(f"  no CSV row for {m.home_team} v {m.away_team} {m.kickoff:%Y-%m-%d} ({note}; "
                    f"normalised '{normalize_team(m.home_team)}' v '{normalize_team(m.away_team)}')")
            continue
        free.pop(hit.id)
        stats.matched += 1
        opening = csv_rows[int(hit.id)].opening
        if opening is None:
            stats.no_csv_odds += 1
            continue
        updates.append((m.id, opening))
    written = await db.apply_many(updates)
    stats.updated = written
    stats.already_set += len(updates) - written   # guard fired: another run/process filled them first
    return stats, [csv_rows[int(i)] for i in free]


# ------------------------------------------------------------------------------------ main

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--season", default="2024", help="matches.season value = start year (default 2024)")
    p.add_argument("--league", default="premier_league", help="matches.league value (default premier_league)")
    p.add_argument("--url", help="CSV URL (default derived from --season/--league)")
    p.add_argument("--file", help="read this local CSV instead of downloading")
    p.add_argument("--tolerance-days", type=float, default=1.0, help="kickoff tolerance in days (default 1)")
    p.add_argument("--create-columns", action="store_true", help="add the odds_open_* columns if they are missing")
    p.add_argument("--verbose", action="store_true", help="explain every match that finds no CSV row")
    p.add_argument("--dry-run", action="store_true", help="match and report, write nothing (not even the columns)")
    return p.parse_args(argv)


async def amain(args: argparse.Namespace) -> int:
    try:
        url = args.url or csv_url(args.season, args.league)
        if args.file:
            text = decode_csv(Path(args.file).read_bytes())
        else:
            print(f"Downloading {url}")
            text = await asyncio.to_thread(fetch_text, url)
        csv_rows, warnings = parse_csv(text)
    except (OSError, ValueError) as exc:
        print(f"Could not load the CSV: {exc}\nDownload it in a browser and pass it with --file.")
        return 1
    for w in warnings:
        print(f"WARNING {w}")
    if not csv_rows:
        print("The CSV contains no matches.")
        return 1
    print(f"CSV: {len(csv_rows)} matches, {min(r.kickoff for r in csv_rows):%Y-%m-%d} to "
          f"{max(r.kickoff for r in csv_rows):%Y-%m-%d}; opening odds (B365H/D/A) on {sum(r.opening is not None for r in csv_rows)}")

    from app.config import Settings  # same loading as the app: pydantic-settings reading .env
    from app.repository import MatchRepository

    repo = await MatchRepository.connect(Settings().supabase_db_url)
    try:
        db = OpenOddsDb(getattr(repo, "pool", None) or repo._pool, args.dry_run)
        await db.introspect()
        problem = await prepare(db, args.create_columns)
        if problem and not args.dry_run:
            print(problem)
            return 2
        if problem:
            print(f"NOTE (dry run): {problem}\n")
        rows = await db.rows(args.season, args.league)
        if not rows:
            print(f"No matches found for season={args.season!r} league={args.league!r}.")
            return 1
        stats, unused = await run(db, csv_rows, rows, tolerance=timedelta(days=args.tolerance_days), verbose=args.verbose)
    finally:
        await repo.close()

    print(f"\n=== summary ({len(rows)} matches for season {args.season}, {args.league}) ===")
    print(f"matched to a CSV row: {stats.matched}")
    print(f"rows {'that would be updated' if args.dry_run else 'updated'}:{' ' * 3}{stats.updated}")
    print(f"rows skipped:         {stats.skipped} (no CSV row {stats.no_match}, no B365 odds in CSV {stats.no_csv_odds}, "
          f"opening odds already set {stats.already_set})")
    if unused:
        print(f"CSV rows not matched to any match: {len(unused)}"
              + "".join(f"\n  {r.kickoff:%Y-%m-%d} {r.home} v {r.away}" for r in unused[:10]))
    if stats.no_match:
        print("'No CSV row' usually means a team-name mismatch: add an alias to _ALIASES in import_odds_api_io.py "
              "(--verbose shows the normalised names).")
    return 0


def main() -> None:
    sys.exit(asyncio.run(amain(parse_args())))


if __name__ == "__main__":
    main()
