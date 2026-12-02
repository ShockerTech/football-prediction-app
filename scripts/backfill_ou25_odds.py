"""Backfill Over/Under 2.5 odds (Bet365) from football-data.co.uk CSVs.

    python scripts/backfill_ou25_odds.py [--season 2024 ...] [--league E0 ...]
                                         [--dry-run] [--url URL | --file PATH]

Run this ONCE yourself before using the script (columns are not created here):

    ALTER TABLE matches
        ADD COLUMN IF NOT EXISTS odds_over25  numeric(7,3),
        ADD COLUMN IF NOT EXISTS odds_under25 numeric(7,3);

CSV columns used: Date, HomeTeam, AwayTeam, Time, B365>2.5, B365<2.5.
Seasons are given by start year (2024 -> 2425). Leagues: E0 (Premier League),
SP1 (La Liga), D1 (Bundesliga), I1 (Serie A).
Matching: fuzzy team-name match via find_event (same rule as the 1X2 importer),
kickoff within +/-1 day. Only NULL odds are written.

Env: SUPABASE_DB_URL (from .env).
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import io
import os
import sys
import urllib.request
from datetime import datetime, time, timezone, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season_code}/{league_code}.csv"
LEAGUES = ("E0", "SP1", "D1", "I1")
DEFAULT_SEASONS = (2022, 2023, 2024)

# Column names in `matches` used for matching - adjust if yours differ.
HOME_COL, AWAY_COL, DATE_COL = "home_team", "away_team", "kickoff_at"

try:  # CSV kickoff times are UK local time
    from zoneinfo import ZoneInfo

    _LONDON = ZoneInfo("Europe/London")
except Exception:  # no tz database (e.g. Windows without tzdata): fall back to UTC
    _LONDON = timezone.utc


def _parse_date(text: str):
    """DD/MM/YYYY (current files) or DD/MM/YY (older files)."""
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            continue
    return None


def _parse_time(text: str | None):
    try:
        return datetime.strptime((text or "").strip(), "%H:%M").time()
    except ValueError:
        return time(12, 0)  # older files have no Time column; noon keeps +/-1 day matching safe


def season_code(year: int) -> str:
    return f"{year % 100:02d}{(year + 1) % 100:02d}"


def _load_import_module():
    """Import scripts/import_odds_api_io.py without running its main. Returns the module."""
    path = SCRIPTS / "import_odds_api_io.py"
    if not path.exists():
        raise RuntimeError(f"{path} not found; cannot reuse fuzzy matcher")
    spec = importlib.util.spec_from_file_location("import_odds_api_io", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["import_odds_api_io"] = mod
    spec.loader.exec_module(mod)  # relies on that file being import-safe (__main__ guard)
    return mod


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        env = ROOT / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def read_csv(url: str | None, file: str | None) -> pd.DataFrame:
    if file:
        raw = Path(file).read_bytes()
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
    return pd.read_csv(io.BytesIO(raw), encoding="latin-1", on_bad_lines="skip")


def parse_csv(df, norm):
    need = ["Date", "HomeTeam", "AwayTeam"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise RuntimeError(f"CSV is missing columns: {missing}")
    has_cols = "B365>2.5" in df.columns and "B365<2.5" in df.columns
    has_time = "Time" in df.columns
    out, no_odds = [], 0
    df = df.dropna(subset=need)
    for _, r in df.iterrows():
        day = _parse_date(str(r["Date"]))
        if day is None:
            continue
        t = _parse_time(str(r["Time"])) if has_time else time(12, 0)
        kickoff = datetime.combine(day, t, tzinfo=_LONDON).astimezone(timezone.utc)
        over = pd.to_numeric(r.get("B365>2.5"), errors="coerce") if has_cols else float("nan")
        under = pd.to_numeric(r.get("B365<2.5"), errors="coerce") if has_cols else float("nan")
        if pd.isna(over) or pd.isna(under) or over <= 1 or under <= 1:
            no_odds += 1
            continue
        out.append({"kickoff": kickoff,
                    "home_raw": str(r["HomeTeam"]), "away_raw": str(r["AwayTeam"]),
                    "home": norm(str(r["HomeTeam"])), "away": norm(str(r["AwayTeam"])),
                    "over": float(over), "under": float(under)})
    return out, no_odds


async def run(args) -> None:
    import asyncpg

    _load_env()
    imp = _load_import_module()
    norm = imp.normalize_team
    find_event = imp.find_event
    Event = imp.Event

    sources: list[tuple[str, pd.DataFrame]] = []
    if args.file:
        sources.append((args.file, read_csv(None, args.file)))
    elif args.url:
        sources.append((args.url, read_csv(args.url, None)))
    else:
        for yr in args.season or DEFAULT_SEASONS:
            for lg in args.league or LEAGUES:
                url = BASE_URL.format(season_code=season_code(int(yr)), league_code=lg)
                try:
                    sources.append((url, read_csv(url, None)))
                except Exception as exc:  # noqa: BLE001
                    print(f"  could not download {url}: {exc}")

    stats = {"matched": 0, "updated": 0, "no_csv_row": 0, "no_odds": 0, "already_set": 0}
    pool = await asyncpg.create_pool(os.environ["SUPABASE_DB_URL"], min_size=1, max_size=2,
                                     statement_cache_size=0)
    try:
        for name, df in sources:
            rows, no_odds = parse_csv(df, norm)
            stats["no_odds"] += no_odds
            if not rows:
                print(f"{name}: no usable rows ({no_odds} without O/U odds)")
                continue
            all_dates = [r["kickoff"].date() for r in rows]
            lo, hi = min(all_dates) - timedelta(days=1), max(all_dates) + timedelta(days=1)
            async with pool.acquire() as conn:
                db_rows = await conn.fetch(
                    f"SELECT id, {HOME_COL} AS home, {AWAY_COL} AS away, "
                    f"{DATE_COL} AS kickoff_at, odds_over25, odds_under25 FROM matches "
                    f"WHERE {DATE_COL}::date BETWEEN $1 AND $2", lo, hi)

            # Build Event objects from the DB rows so find_event can fuzzy-match them.
            db_events = []
            db_by_id = {}
            for m in db_rows:
                k = m["kickoff_at"]
                if k.tzinfo is None:
                    k = k.replace(tzinfo=timezone.utc)
                ev = Event(str(m["id"]), m["home"], m["away"], k)
                db_events.append(ev)
                db_by_id[str(m["id"])] = m

            n_upd = 0
            for r in rows:
                ev, note = find_event(r["home_raw"], r["away_raw"], r["kickoff"],
                                      db_events, tolerance=timedelta(days=1))
                if ev is None:
                    stats["no_csv_row"] += 1
                    continue
                m = db_by_id.get(ev.id)
                if m is None:
                    stats["no_csv_row"] += 1
                    continue
                stats["matched"] += 1
                if m["odds_over25"] is not None and m["odds_under25"] is not None:
                    stats["already_set"] += 1
                    continue
                if not args.dry_run:
                    async with pool.acquire() as conn:
                        await conn.execute(
                            "UPDATE matches SET odds_over25 = COALESCE(odds_over25, $2), "
                            "odds_under25 = COALESCE(odds_under25, $3) WHERE id = $1",
                            m["id"], r["over"], r["under"])
                stats["updated"] += 1
                n_upd += 1
            print(f"{name}: {len(rows)} CSV rows with odds, {n_upd} "
                  f"{'would be ' if args.dry_run else ''}updated")
    finally:
        await pool.close()

    print("\nSummary" + (" (dry-run, nothing written)" if args.dry_run else ""))
    print(f"  matched: {stats['matched']}")
    print(f"  updated: {stats['updated']}")
    print("  skipped:")
    print(f"    CSV row with no matching DB match: {stats['no_csv_row']}")
    print(f"    no O/U odds in CSV: {stats['no_odds']}")
    print(f"    already set: {stats['already_set']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Backfill O/U 2.5 odds from football-data.co.uk")
    ap.add_argument("--season", nargs="+", type=int, help="start year(s), e.g. 2024 (-> 2425)")
    ap.add_argument("--league", nargs="+", choices=LEAGUES, help="league code(s)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--url", help="explicit CSV URL (overrides --season/--league)")
    ap.add_argument("--file", help="local CSV path (overrides --url/--season/--league)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()