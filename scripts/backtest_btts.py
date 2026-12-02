"""Backtest the BTTS model on historical matches that have BTTS closing odds.

    python scripts/backtest_btts.py [--dry-run] [--limit N]

Requires columns odds_btts_yes / odds_btts_no (see scripts/backfill_btts_odds.py).

Rolling form features need the *full* match history, so the feature frame is built
from every finished match and only afterwards restricted to rows with BTTS odds.

CAVEAT: the model is trained on all finished matches, so backtesting on those same
matches is in-sample. Treat ROI as optimistic unless the model was trained on an
earlier cut-off (use --after YYYY-MM-DD to restrict the backtest window).
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ml.train_btts import (  # noqa: E402
    FEATURE_COLS, MODELS_DIR, _load_env, add_label, build_frame, date_column,
    predict_btts, required_columns,
)

THRESHOLDS = (0.05, 0.10, 0.15)
OUT_PATH = MODELS_DIR / "backtest_btts.md"
ID_CANDIDATES = ("id", "match_id")


async def load_data():
    import asyncpg

    from app.repository import MatchRepository

    _load_env()
    pool = await asyncpg.create_pool(os.environ["DATABASE_URL"], min_size=1, max_size=2,
                                     statement_cache_size=0)
    try:
        repo = MatchRepository(pool)  # adjust if your constructor differs
        matches = await repo.finished_matches()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, odds_btts_yes, odds_btts_no FROM matches "
                "WHERE odds_btts_yes IS NOT NULL AND odds_btts_no IS NOT NULL"
            )
        return matches, pd.DataFrame([dict(r) for r in rows])
    finally:
        await pool.close()


def make_bets(frame: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """One row per (match, side) with p, odds, EV and realised result."""
    id_col = next((c for c in ID_CANDIDATES if c in frame.columns), None)
    if id_col is None:
        raise RuntimeError(f"Feature frame has none of {ID_CANDIDATES}; cannot join BTTS odds")
    odds = odds.copy()
    for c in ("odds_btts_yes", "odds_btts_no"):
        odds[c] = odds[c].astype(float)
    df = frame.merge(odds, left_on=id_col, right_on="id", how="inner", suffixes=("", "_odds"))
    df = df.dropna(subset=required_columns(df)).reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()

    probs = predict_btts(df)
    df = df.join(probs)
    dc = date_column(df)

    rows = []
    for side, p_col, o_col in (("yes", "p_yes", "odds_btts_yes"), ("no", "p_no", "odds_btts_no")):
        won = (df["btts"] == 1) if side == "yes" else (df["btts"] == 0)
        ev = df[p_col] * df[o_col] - 1.0
        rows.append(pd.DataFrame({
            "match_id": df[id_col],
            "date": df[dc] if dc else None,
            "home": df.get("home_team", df.get("home_name", "")),
            "away": df.get("away_team", df.get("away_name", "")),
            "outcome": side,
            "model_prob": df[p_col],
            "odds": df[o_col],
            "ev": ev.round(6),  # same rounding rule as detector.py
            "won": won,
        }))
    return pd.concat(rows, ignore_index=True)


def summarise(bets: pd.DataFrame, thr: float) -> dict:
    sel = bets[bets["ev"] > thr]  # round(ev, 6) > threshold
    n = len(sel)
    wins = int(sel["won"].sum())
    returned = float((sel["odds"] * sel["won"]).sum())  # stake back + profit on wins
    # ROI per spec: +odds-1 on win, -1 on loss  => profit = returned - staked
    profit = float(np.where(sel["won"], sel["odds"] - 1.0, -1.0).sum())
    return {
        "bets": n, "wins": wins,
        "hit": wins / n if n else 0.0,
        "staked": float(n), "returned": returned,
        "profit": profit,
        "roi": profit / n if n else 0.0,
    }


def fmt_table(bets: pd.DataFrame, outcome: str | None = None) -> list[str]:
    sub = bets if outcome is None else bets[bets["outcome"] == outcome]
    lines = ["| EV threshold | Bets | Wins | Hit rate | Staked | Returned | Profit | ROI |",
             "|---|---|---|---|---|---|---|---|"]
    for t in THRESHOLDS:
        s = summarise(sub, t)
        lines.append(f"| >{t:.0%} | {s['bets']} | {s['wins']} | {s['hit']:.1%} | "
                     f"{s['staked']:.2f} | {s['returned']:.2f} | {s['profit']:+.2f} | {s['roi']:+.2%} |")
    return lines


def build_report(bets: pd.DataFrame, n_matches: int) -> str:
    out = [
        "# BTTS backtest",
        "",
        f"Generated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}",
        "",
        f"- Matches with BTTS odds and complete features: {n_matches}",
        "- Stake: 1 unit per flagged bet. Win returns odds - 1 profit, loss -1.",
        "- Flag rule: round(EV, 6) > threshold, EV = p * odds - 1.",
        "- Caveat: model is trained on all finished matches, so this backtest is in-sample unless "
        "the model was trained on an earlier cut-off.",
        "",
        "## Summary (all bets)",
        "",
        *fmt_table(bets),
        "",
        "## Split by outcome",
        "",
        "### Yes",
        "",
        *fmt_table(bets, "yes"),
        "",
        "### No",
        "",
        *fmt_table(bets, "no"),
        "",
        "## Top 20 bets by EV (EV > 5%)",
        "",
        "| # | Date | Match | Pick | p | Odds | EV | Result |",
        "|---|---|---|---|---|---|---|---|",
    ]
    top = bets[bets["ev"] > THRESHOLDS[0]].sort_values("ev", ascending=False).head(20)
    for i, r in enumerate(top.itertuples(), start=1):
        d = str(r.date)[:10] if r.date is not None else ""
        out.append(f"| {i} | {d} | {r.home} vs {r.away} | {r.outcome} | {r.model_prob:.3f} | "
                   f"{r.odds:.2f} | {r.ev:+.1%} | {'WIN' if r.won else 'loss'} |")
    out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest BTTS value bets")
    ap.add_argument("--dry-run", action="store_true", help="print only, write nothing")
    ap.add_argument("--limit", type=int, default=None, help="use only the N most recent matches with odds")
    ap.add_argument("--after", type=str, default=None, help="only matches on/after YYYY-MM-DD")
    args = ap.parse_args()

    matches, odds = asyncio.run(load_data())
    if odds.empty:
        print("No matches with odds_btts_yes / odds_btts_no. Run scripts/backfill_btts_odds.py first.")
        return
    frame = add_label(build_frame(matches))
    dc = date_column(frame)
    if args.after and dc:
        frame = frame[pd.to_datetime(frame[dc], utc=True) >= pd.Timestamp(args.after, tz="UTC")]
    if args.limit:
        id_col = next(c for c in ID_CANDIDATES if c in frame.columns)
        keep = frame[frame[id_col].isin(odds["id"])].tail(args.limit)[id_col]
        odds = odds[odds["id"].isin(keep)]

    bets = make_bets(frame, odds)
    if bets.empty:
        print("No usable matches after joining odds and dropping rows with incomplete features.")
        return
    report = build_report(bets, bets["match_id"].nunique())
    print(report)

    if args.dry_run:
        print("\n[dry-run] nothing written")
        return
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(report, encoding="utf-8")
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
