"""Backfill BTTS closing odds (bet365) from 5DollarFootballAPI into matches.

    python scripts/backfill_btts_odds.py [--dry-run] [--limit N] [--requests-per-minute 8]

Run this ONCE yourself before using the script (columns are not created here):

    ALTER TABLE matches
        ADD COLUMN IF NOT EXISTS odds_btts_yes numeric(7,3),
        ADD COLUMN IF NOT EXISTS odds_btts_no  numeric(7,3);

The btts_odds_progress table is created automatically if missing, making the run
resumable: matches already marked done/no_odds are skipped on the next run
(failed ones are retried).

Env: DATABASE_URL, FIVEDOLLARFOOTBALL_API_KEY (from .env).
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROGRESS_DDL = """
CREATE TABLE IF NOT EXISTS btts_odds_progress (
    match_id   bigint PRIMARY KEY,
    status     text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
)
"""

CANDIDATES_SQL = """
SELECT m.id, m.provider_match_id
FROM matches m
LEFT JOIN btts_odds_progress p ON p.match_id = m.id
WHERE m.provider = 'api_football'
  AND m.provider_match_id NOT LIKE 'fd-%'
  AND m.odds_btts_yes IS NULL
  AND m.home_goals IS NOT NULL
  AND (p.match_id IS NULL OR p.status = 'failed')
ORDER BY m.id
"""

UPDATE_SQL = """
UPDATE matches
SET odds_btts_yes = COALESCE(odds_btts_yes, $2),
    odds_btts_no  = COALESCE(odds_btts_no,  $3)
WHERE id = $1
"""

MARK_SQL = """
INSERT INTO btts_odds_progress (match_id, status, updated_at) VALUES ($1, $2, now())
ON CONFLICT (match_id) DO UPDATE SET status = EXCLUDED.status, updated_at = now()
"""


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


def _get(obj, *names):
    """Read attribute or dict key, trying several names."""
    for n in names:
        if isinstance(obj, dict):
            if n in obj:
                return obj[n]
        elif hasattr(obj, n):
            return getattr(obj, n)
    return None


def _as_float(v):
    try:
        f = float(v)
        return f if f > 1.0 else None  # decimal odds must exceed 1
    except (TypeError, ValueError):
        return None


def parse_btts(resp) -> tuple[float | None, float | None]:
    """Extract (yes, no) decimal odds from a fixture_odds response.

    The response shape is not documented here, so this walks the payload
    defensively: it looks for any node with a yes/no pair (as keys, or as
    label/odd value entries) anywhere in the structure.
    """
    yes = no = None

    def visit(node):
        nonlocal yes, no
        if node is None or (yes is not None and no is not None):
            return
        if hasattr(node, "model_dump"):
            node = node.model_dump()
        elif hasattr(node, "dict") and not isinstance(node, dict):
            try:
                node = node.dict()
            except Exception:  # noqa: BLE001
                pass
        if isinstance(node, dict):
            low = {str(k).lower(): v for k, v in node.items()}
            # shape A: {"yes": 1.8, "no": 1.95}
            if "yes" in low and "no" in low and _as_float(low["yes"]) and _as_float(low["no"]):
                yes, no = _as_float(low["yes"]), _as_float(low["no"])
                return
            # shape B: {"value"/"label"/"name": "Yes", "odd"/"odds"/"price": 1.8}
            label = next((low[k] for k in ("value", "label", "name", "selection", "outcome") if k in low), None)
            price = next((low[k] for k in ("odd", "odds", "price") if k in low), None)
            if isinstance(label, str) and _as_float(price):
                if label.strip().lower() == "yes" and yes is None:
                    yes = _as_float(price)
                elif label.strip().lower() == "no" and no is None:
                    no = _as_float(price)
            for v in node.values():
                visit(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                visit(v)

    visit(resp)
    return yes, no


async def run(args) -> None:
    import asyncpg

    _load_env()
    key = os.environ.get("FIVEDOLLARFOOTBALL_API_KEY")
    if not key:
        sys.exit("FIVEDOLLARFOOTBALL_API_KEY is not set (.env)")

    from fivedollarfootball import Client  # adjust class name if your client differs

    client = Client(api_key=key)
    pool = await asyncpg.create_pool(os.environ["SUPABASE_DB_URL"], min_size=1, max_size=2,
                                     statement_cache_size=0)
    stats = {"matched": 0, "updated": 0, "skipped": 0, "failed": 0}
    interval = 60.0 / max(args.requests_per_minute, 1)

    try:
        async with pool.acquire() as conn:
            if not args.dry_run:
                await conn.execute(PROGRESS_DDL)
            try:
                rows = await conn.fetch(CANDIDATES_SQL)
            except asyncpg.UndefinedTableError:
                # dry-run on a DB where the progress table doesn't exist yet
                rows = await conn.fetch(CANDIDATES_SQL.replace(
                    "LEFT JOIN btts_odds_progress p ON p.match_id = m.id", "").replace(
                    "AND (p.match_id IS NULL OR p.status = 'failed')", ""))
        rows = [r for r in rows if str(r["provider_match_id"]).isdigit()]
        if args.limit:
            rows = rows[: args.limit]
        print(f"{len(rows)} candidate matches (rate {args.requests_per_minute}/min"
              f"{', dry-run' if args.dry_run else ''})")

        last = 0.0
        for i, r in enumerate(rows, start=1):
            wait = interval - (time.monotonic() - last)
            if wait > 0:
                await asyncio.sleep(wait)
            last = time.monotonic()

            mid, fid = r["id"], int(r["provider_match_id"])
            stats["matched"] += 1
            try:
                resp = await asyncio.to_thread(
                    client.fixture_odds, fid, bookmakers=["bet365"], market="btts")
                yes, no = parse_btts(resp)
            except Exception as exc:  # noqa: BLE001
                stats["failed"] += 1
                print(f"[{i}/{len(rows)}] fixture {fid}: FAILED {type(exc).__name__}: {exc}")
                if not args.dry_run:
                    async with pool.acquire() as conn:
                        await conn.execute(MARK_SQL, mid, "failed")
                continue

            if yes is None or no is None:
                stats["skipped"] += 1
                print(f"[{i}/{len(rows)}] fixture {fid}: no BTTS odds")
                if not args.dry_run:
                    async with pool.acquire() as conn:
                        await conn.execute(MARK_SQL, mid, "no_odds")
                continue

            print(f"[{i}/{len(rows)}] fixture {fid}: yes={yes} no={no}")
            if args.dry_run:
                stats["updated"] += 1
                continue
            async with pool.acquire() as conn:
                async with conn.transaction():
                    res = await conn.execute(UPDATE_SQL, mid, yes, no)
                    await conn.execute(MARK_SQL, mid, "done")
            stats["updated"] += 1
    finally:
        await pool.close()

    print("\nSummary")
    print(f"  matched: {stats['matched']}")
    print(f"  updated: {stats['updated']}{' (would update; dry-run)' if args.dry_run else ''}")
    print(f"  skipped (no odds / already set): {stats['skipped']}")
    print(f"  failed:  {stats['failed']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Backfill BTTS closing odds")
    ap.add_argument("--dry-run", action="store_true", help="fetch and print, write nothing")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--requests-per-minute", type=int, default=8)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
