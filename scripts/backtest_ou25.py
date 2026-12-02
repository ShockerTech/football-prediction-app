"""Backtest the Over/Under 2.5 model on matches that have O/U 2.5 odds.

    python scripts/backtest_ou25.py [--dry-run] [--limit N] [--after YYYY-MM-DD]

Requires columns odds_over25 / odds_under25 (see scripts/backfill_ou25_odds.py).
Features are built from the full finished-match history first (rolling form needs
it), then restricted to rows with odds.

CAVEAT: the model is trained on all finished matches, so this backtest is in-sample
unless the model was trained on an earlier cut-off; ROI will look optimistic.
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

from app.ml.train_btts import MODELS_DIR, _load_env, build_frame, date_column, required_columns  # noqa: E402
from app.ml.train_ou25 import add_label, predict_ou25  # noqa: E402

THRESHOLDS = (0.05, 0.10, 0.15)
OUT_PATH = MODELS_DIR / "backtest_ou25.md"


async def load_data():
    import asyncpg

    from app.repository import MatchRepository

    _load_env()
    pool = await asyncpg.create_pool(os.environ["SUPABASE_DB_URL"], min_size=1, max_size=2,
                                     statement_cache_size=0)
    try:
        repo = MatchRepository(pool)  # adjust if your constructor differs
        matches = await repo.finished_matches()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT provider_match_id::text AS provider_match_id, "
                "odds_over25, odds_under25 FROM matches "
                "WHERE odds_over25 IS NOT NULL AND odds_under25 IS NOT NULL"
            )
        return matches, pd.DataFrame([dict(r) for r in rows])
    finally:
        await pool.close()


def make_bets(frame: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    if "match_id" not in frame.columns:
        raise RuntimeError("Feature frame has no 'match_id' column; cannot join O/U odds")
    odds = odds.copy()
    for c in ("odds_over25", "odds_under25"):
        odds[c] = odds[c].astype(float)
    # The feature frame's match_id is "provider:provider_match_id"; extract the
    # provider_match_id so it lines up with the odds query, which selects it as text.
    frame = frame.copy()
    frame["provider_match_id"] = (
        frame["match_id"].astype(str).str.split(":", n=1).str[-1]
    )
    # The odds side is already text (::text in the query); make the frame side text too.
    odds["provider_match_id"] = odds["provider_match_id"].astype(str)
    df = frame.merge(odds, on="provider_match_id", how="inner", suffixes=("", "_odds"))
    df = df.dropna(subset=required_columns(df)).reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()

    df = df.join(predict_ou25(df))
    dc = date_column(df)

    rows = []
    for side, p_col, o_col in (("over", "p_over", "odds_over25"), ("under", "p_under", "odds_under25")):
        won = (df["over25"] == 1) if side == "over" else (df["over25"] == 0)
        ev = df[p_col] * df[o_col] - 1.0
        rows.append(pd.DataFrame({
            "match_id": df["match_id"],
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
    sel = bets[bets["ev"] > thr]
    n = len(sel)
    wins = int(sel["won"].sum())
    returned = float((sel["odds"] * sel["won"]).sum())
    profit = float(np.where(sel["won"], sel["odds"] - 1.0, -1.0).sum())
    return {"bets": n, "wins": wins, "hit": wins / n if n else 0.0,
            "staked": float(n), "returned": returned, "profit": profit,
            "roi": profit / n if n else 0.0}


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
        "# Over/Under 2.5 backtest",
        "",
        f"Generated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}",
        "",
        f"- Matches with O/U 2.5 odds and complete features: {n_matches}",
        "- Stake: 1 unit per flagged bet. Win returns odds - 1 profit, loss -1.",
        "- Flag rule: round(EV, 6) > threshold, EV = p * odds - 1.",
        "- Caveat: model is trained on all finished matches, so this backtest is in-sample unless "
        "the model was trained on an earlier cut-off.",
        "",
        "## Summary (all bets)", "", *fmt_table(bets), "",
        "## Split by outcome", "",
        "### Over", "", *fmt_table(bets, "over"), "",
        "### Under", "", *fmt_table(bets, "under"), "",
        "## Top 20 bets by EV (EV > 5%)", "",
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
    ap = argparse.ArgumentParser(description="Backtest Over/Under 2.5 value bets")
    ap.add_argument("--dry-run", action="store_true", help="print only, write nothing")
    ap.add_argument("--limit", type=int, default=None, help="use only the N most recent matches with odds")
    ap.add_argument("--after", type=str, default=None, help="only matches on/after YYYY-MM-DD")
    args = ap.parse_args()

    matches, odds = asyncio.run(load_data())
    if odds.empty:
        print("No matches with odds_over25 / odds_under25. Run scripts/backfill_ou25_odds.py first.")
        return
    frame = add_label(build_frame(matches))
    dc = date_column(frame)
    if args.after and dc:
        frame = frame[pd.to_datetime(frame[dc], utc=True) >= pd.Timestamp(args.after, tz="UTC")]
    if args.limit:
        # Frame's match_id is "provider:provider_match_id"; keep the trailing part
        # so it lines up with the odds frame's text provider_match_id.
        keep = set(frame["match_id"].astype(str).str.split(":", n=1).str[-1])
        odds = odds[odds["provider_match_id"].astype(str).isin(keep)]
        frame = frame.tail(args.limit)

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