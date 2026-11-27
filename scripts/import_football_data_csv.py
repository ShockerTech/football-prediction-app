#!/usr/bin/env python
"""Backfill odds_home/draw/away in `matches` from a football-data.co.uk results CSV.

Run from the project root (so `.env` is found):

    python scripts/import_football_data_csv.py --dry-run          # download, match, report; write nothing
    python scripts/import_football_data_csv.py                    # write odds for every unmatched-odds row
    python scripts/import_football_data_csv.py --file E0.csv      # use a CSV you downloaded yourself

Defaults target Premier League 2024/25 (matches.season = '2024'):
    https://www.football-data.co.uk/mmz4281/2425/E0.csv

Odds columns: Bet365 closing (B365CH/B365CD/B365CA) when all three are present, otherwise Bet365
opening (B365H/B365D/B365A). `odds_bookmaker` is set to 'Bet365 closing' or 'Bet365 opening'.

Shares team-name normalisation, matching, the never-overwrite UPDATE (only while all three odds
columns are NULL) and the `odds_import_progress` table with import_odds_api_io.py.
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
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from import_odds_api_io import Db, Event, Importer  # noqa: E402  (shared logic)

DEFAULT_URL = "https://www.football-data.co.uk/mmz4281/2425/E0.csv"
CLOSING_COLS = ("B365CH", "B365CD", "B365CA")
OPENING_COLS = ("B365H", "B365D", "B365A")
REQUIRED_COLS = {"Date", "HomeTeam", "AwayTeam"}

try:  # CSV kickoff times are UK local time
    from zoneinfo import ZoneInfo

    _LONDON: Any = ZoneInfo("Europe/London")
except Exception:  # no tz database (e.g. Windows without tzdata): fall back to UTC
    _LONDON = timezone.utc


# ------------------------------------------------------------------------------ parsing

def parse_date(text: str) -> date | None:
    """DD/MM/YYYY (current files) or DD/MM/YY (older files)."""
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            continue
    return None


def _parse_time(text: str | None) -> time:
    try:
        return datetime.strptime((text or "").strip(), "%H:%M").time()
    except ValueError:
        return time(12, 0)  # older files have no Time column; noon keeps +/-1 day matching safe


def _triple(row: dict[str, str], cols: Sequence[str]) -> tuple[Decimal, Decimal, Decimal] | None:
    try:
        vals = tuple(Decimal(row[c].strip()) for c in cols)
    except (KeyError, AttributeError, InvalidOperation):
        return None
    return vals if all(v > 1 for v in vals) else None  # type: ignore[return-value]


@dataclass(frozen=True)
class CsvRow:
    home: str
    away: str
    kickoff: datetime  # UTC
    closing: tuple[Decimal, Decimal, Decimal] | None
    opening: tuple[Decimal, Decimal, Decimal] | None


def decode_csv(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):  # football-data files are sometimes cp1252, sometimes with a BOM
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def parse_csv(text: str) -> tuple[list[CsvRow], list[str]]:
    reader = csv.DictReader(io.StringIO(text))
    fields = {(f or "").strip() for f in (reader.fieldnames or [])}
    if not REQUIRED_COLS <= fields:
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
        kickoff = datetime.combine(day, _parse_time(row.get("Time")), tzinfo=_LONDON).astimezone(timezone.utc)
        rows.append(CsvRow(row["HomeTeam"], row["AwayTeam"], kickoff, _triple(row, CLOSING_COLS), _triple(row, OPENING_COLS)))
    return rows, warnings


def fetch_text(url: str, timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (football-pipeline odds importer)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return decode_csv(resp.read())


# ------------------------------------------------------- adapter so Importer can be reused

class CsvSource:
    """Looks like the EventIndex + API client that Importer expects, but serves CSV rows."""

    def __init__(self, rows: Sequence[CsvRow]) -> None:
        self.rows = list(rows)
        self.events = [Event(str(i), r.home, r.away, r.kickoff) for i, r in enumerate(self.rows)]
        self.used: set[str] = set()
        self.served = {"closing": 0, "opening": 0}

    async def near(self, kickoff: datetime, tolerance: timedelta) -> list[Event]:
        lo, hi = kickoff - tolerance, kickoff + tolerance
        return [e for e in self.events if lo <= e.kickoff <= hi and e.id not in self.used]  # one CSV row, one match

    async def odds(self, event_id: str, names: Sequence[str]) -> dict[str, Any] | None:
        self.used.add(event_id)
        row = self.rows[int(event_id)]
        if row.closing:
            label, triple = "Bet365 closing", row.closing
        elif row.opening:
            label, triple = "Bet365 opening", row.opening
        else:
            return None
        self.served[label.split()[1]] += 1
        h, d, a = triple
        return {"bookmakers": {label: [{"name": "ML", "odds": [{"home": str(h), "draw": str(d), "away": str(a)}]}]}}


# ------------------------------------------------------------------------------------ main

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--url", default=DEFAULT_URL, help=f"CSV URL (default {DEFAULT_URL})")
    p.add_argument("--file", help="read this local CSV instead of downloading")
    p.add_argument("--season", default="2024", help="matches.season value (default 2024 = 2024/25)")
    p.add_argument("--league", default="premier_league", help="matches.league value (default premier_league)")
    p.add_argument("--tolerance-days", type=float, default=1.0, help="kickoff tolerance in days (default 1)")
    p.add_argument("--limit", type=int, help="process only the first N pending matches")
    p.add_argument("--dry-run", action="store_true", help="match and report, write nothing to the database")
    return p.parse_args(argv)


async def amain(args: argparse.Namespace) -> int:
    try:
        if args.file:
            text = decode_csv(Path(args.file).read_bytes())
        else:
            print(f"Downloading {args.url}")
            text = await asyncio.to_thread(fetch_text, args.url)
        rows, warnings = parse_csv(text)
    except (OSError, ValueError) as exc:
        print(f"Could not load the CSV: {exc}\nDownload it in a browser and pass it with --file.")
        return 1
    for w in warnings:
        print(f"WARNING {w}")
    if not rows:
        print("The CSV contains no matches.")
        return 1
    n_close, n_open = sum(r.closing is not None for r in rows), sum(r.opening is not None for r in rows)
    print(f"CSV: {len(rows)} matches, {min(r.kickoff for r in rows):%Y-%m-%d} to {max(r.kickoff for r in rows):%Y-%m-%d}; "
          f"closing odds on {n_close}, opening odds on {n_open}")

    from app.config import Settings  # same loading as the app: pydantic-settings reading .env
    from app.repository import MatchRepository

    settings = Settings()
    repo = await MatchRepository.connect(settings.supabase_db_url)
    try:
        db = Db(getattr(repo, "pool", None) or repo._pool, args.dry_run)
        await db.introspect()
        if not args.dry_run:
            await db.ensure_progress_table()
        # retry=True: ignore 'no_event/no_odds' marks left by the Odds-API.io script; only 'updated' rows are done
        pending = await db.pending(args.season, args.league, args.limit, retry=True)
        if not pending:
            print("Nothing pending: every matching row already has odds.")
            return 0
        print(f"{len(pending)} matches with NULL odds{' [dry run: nothing will be written]' if args.dry_run else ''}")

        source = CsvSource(rows)
        importer = Importer(db, source, source, bookmaker="Bet365", tolerance=timedelta(days=args.tolerance_days),
                            probe=10**9, log=print)  # probe disabled: the CSV is a known data source
        stats = await importer.run(pending)
    finally:
        await repo.close()

    unused = [source.rows[int(e.id)] for e in source.events if e.id not in source.used]
    print("\n=== summary ===")
    print(f"matched (CSV row found): {stats.matched}")
    print(f"odds {'that would be updated' if args.dry_run else 'updated'}:{' ' * 4}{stats.updated} "
          f"(closing {source.served['closing']}, opening fallback {source.served['opening']})")
    print(f"skipped:                 {stats.skipped} (no CSV row {stats.no_event}, no odds in CSV {stats.no_odds}, "
          f"already had odds {stats.already_had_odds})")
    print(f"failed:                  {stats.failed}")
    if unused and not args.limit:
        print(f"CSV rows not matched to any DB row: {len(unused)}"
              + "".join(f"\n  {r.kickoff:%Y-%m-%d} {r.home} v {r.away}" for r in unused[:10]))
    if stats.no_event:
        print("Rows with 'no CSV row' usually mean a team-name mismatch: add the alias to _ALIASES in import_odds_api_io.py.")
    return 0 if not stats.failed else 1


def main() -> None:
    sys.exit(asyncio.run(amain(parse_args())))


if __name__ == "__main__":
    main()