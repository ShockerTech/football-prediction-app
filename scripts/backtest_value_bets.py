#!/usr/bin/env python
"""Backtest the calibrated model's value-bet signals on historical matches.

Run from the project root:

    python scripts/backtest_value_bets.py --dry-run
    python scripts/backtest_value_bets.py
    python scripts/backtest_value_bets.py --threshold 0.10 --output models/value_backtest.md

Loads finished matches with odds, computes calibrated probabilities via the
existing model artifact, runs the same detector used by app.value.cli, and
computes realised ROI per EV threshold. Writes nothing to the database in
--dry-run mode. Never modifies any existing file.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.domain import Match
from app.ml.features import REQUIRED, build_features, matches_to_frame
from app.ml.predict import DEFAULT_MODEL, apply_temperature, load_artifact
from app.repository import MatchRepository
from app.value.detector import DEFAULT_EV_THRESHOLD, evaluate_match


@dataclass
class Bucket:
    threshold: float
    bets: int = 0
    wins: int = 0
    staked: float = 0.0
    returned: float = 0.0
    outcomes: list[dict] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        return self.wins / self.bets if self.bets else 0.0

    @property
    def roi(self) -> float:
        return (self.returned - self.staked) / self.staked if self.staked else 0.0


@dataclass
class Outcome:
    match_id: str
    home_team: str
    away_team: str
    kickoff: datetime
    outcome: str  # home | draw | away
    model_prob: float
    odds: float
    ev: float
    won: bool
    stake: float = 1.0
    payout: float = 0.0


def result_of(match: Match) -> str | None:
    """Return 'home', 'draw', 'away', or None if the match has no final score."""
    if match.home_goals is None or match.away_goals is None:
        return None
    if match.home_goals > match.away_goals:
        return "home"
    if match.home_goals < match.away_goals:
        return "away"
    return "draw"


def outcome_odds(match: Match, outcome: str) -> float | None:
    if match.odds is None:
        return None
    return {"home": match.odds.home, "draw": match.odds.draw, "away": match.odds.away}.get(outcome)


def build_fixtures_frame(matches: Sequence[Match]):
    """Build a fixtures DataFrame with the SAME column layout as matches_to_frame.

    predict_fixtures does pd.concat([history, fixtures]) and then groups by
    home_id / away_id (strings like 'api_football:536'). The fixtures frame must
    therefore carry those exact columns, with home_goals / away_goals left as NaN
    so build_features treats them as unplayed.
    """
    import pandas as pd

    rows = []
    for m in matches:
        rows.append({
            "match_id": f"{m.provider}:{m.provider_match_id}",
            "kickoff_at": m.kickoff_at,
            "league": m.league.value,
            "season": m.season,
            "home_id": f"{m.provider}:{m.home_team_provider_id or m.home_team}",
            "away_id": f"{m.provider}:{m.away_team_provider_id or m.away_team}",
            "home_team": m.home_team,
            "away_team": m.away_team,
            "home_goals": float("nan"),
            "away_goals": float("nan"),
        })
    return pd.DataFrame(rows)


async def run_backtest(
    threshold: float,
    model_path: str,
    limit: int | None,
    log=print,
) -> list[Outcome]:
    settings = Settings()
    repo = await MatchRepository.connect(settings.supabase_db_url)
    try:
        finished = await repo.finished_matches()
        log(f"loaded {len(finished)} finished matches")

        usable = [m for m in finished if result_of(m) is not None and m.odds is not None]
        log(f"{len(usable)} usable (result + odds)")
        if limit:
            usable = usable[:limit]
            log(f"limited to {len(usable)} for this run")

        if not usable:
            return []

        # Build features on the FULL finished history. Every finished match gets
        # a pre-match feature row (rolling form computed from strictly prior matches),
        # so we don't need to hold out the usable rows as "fixtures".
        history_df = matches_to_frame(finished)

        artifact = load_artifact(model_path)
        all_feats = build_features(history_df, **artifact["feature_params"])

        # Filter to the usable matches (those with results and odds).
        usable_ids = {f"{m.provider}:{m.provider_match_id}" for m in usable}
        feats = all_feats[all_feats["match_id"].isin(usable_ids)].copy()
        log(f"{len(feats)} feature rows for usable matches")

        if feats.empty:
            log("no feature rows; nothing to backtest")
            return []

        # Predict with the model, apply temperature if present.
        import numpy as np
        from app.ml.predict import apply_temperature

        X = feats[artifact["features"]]
        p = artifact["model"].predict_proba(X)
        if artifact.get("temperature"):
            p = apply_temperature(p, artifact["temperature"])
        feats["p_home"] = p[:, 0]
        feats["p_draw"] = p[:, 1]
        feats["p_away"] = p[:, 2]

        # Same rule as predict_fixtures: complete history means all REQUIRED
        # feature columns are non-NaN.
        feats["history_complete"] = feats[REQUIRED].notna().all(axis=1)

        before = len(feats)
        feats = feats[feats["history_complete"] == True]  # noqa: E712
        log(f"kept {len(feats)} of {before} rows with complete history")
        if feats.empty:
            log("no predictions with complete history; nothing to backtest")
            return []

        # Now iterate the usable matches and evaluate flags.
        pred_by_id = dict(zip(feats["match_id"], feats.to_dict("records")))
        outcomes: list[Outcome] = []
        for m in usable:
            key = f"{m.provider}:{m.provider_match_id}"
            pred = pred_by_id.get(key)
            if pred is None:
                continue
            home_p = float(pred["p_home"])
            draw_p = float(pred["p_draw"])
            away_p = float(pred["p_away"])
            total = home_p + draw_p + away_p
            if total <= 0:
                continue
            home_p, draw_p, away_p = home_p / total, draw_p / total, away_p / total

            match_eval = evaluate_match(
                [home_p, draw_p, away_p],
                [float(m.odds.home), float(m.odds.draw), float(m.odds.away)],
                threshold,
            )
            winner = result_of(m)
            for flag in match_eval.outcomes:
                if not flag.is_value:
                    continue
                outcome_name = flag.outcome
                odd = outcome_odds(m, outcome_name)
                if odd is None:
                    continue
                won = outcome_name == winner
                outcomes.append(Outcome(
                    match_id=key,
                    home_team=m.home_team,
                    away_team=m.away_team,
                    kickoff=m.kickoff_at,
                    outcome=outcome_name,
                    model_prob=float(flag.model_prob),
                    odds=float(odd),
                    ev=float(flag.ev),
                    won=won,
                    stake=1.0,
                    payout=(float(odd) if won else 0.0),
                ))
        return outcomes
    finally:
        await repo.close()


def summarize(outcomes: Sequence[Outcome], threshold: float) -> Bucket:
    b = Bucket(threshold=threshold)
    for o in outcomes:
        if o.ev < threshold:
            continue
        b.bets += 1
        b.staked += o.stake
        b.returned += o.payout
        if o.won:
            b.wins += 1
        b.outcomes.append({
            "match_id": o.match_id,
            "home_team": o.home_team,
            "away_team": o.away_team,
            "outcome": o.outcome,
            "model_prob": o.model_prob,
            "odds": o.odds,
            "ev": o.ev,
            "won": o.won,
        })
    return b


def write_report(buckets: Sequence[Bucket], path: str) -> None:
    lines = ["# Value-bet backtest", ""]
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    lines.append("")
    lines.append("| threshold | bets | wins | hit rate | staked | returned | ROI |")
    lines.append("|---|---|---|---|---|---|---|")
    for b in buckets:
        lines.append(
            f"| EV > {b.threshold:.2%} | {b.bets} | {b.wins} | {b.hit_rate:.1%} | "
            f"{b.staked:.0f} | {b.returned:.2f} | {b.roi:+.1%} |"
        )
    lines.append("")
    primary = buckets[0]
    by_outcome: dict[str, Bucket] = defaultdict(lambda: Bucket(threshold=primary.threshold))
    for o in primary.outcomes:
        key = o["outcome"]
        b = by_outcome[key]
        b.bets += 1
        b.staked += 1.0
        if o["won"]:
            b.wins += 1
            b.returned += o["odds"]
    lines.append(f"## By outcome at EV > {primary.threshold:.2%}")
    lines.append("")
    lines.append("| outcome | bets | wins | hit rate | ROI |")
    lines.append("|---|---|---|---|---|")
    for key in ("home", "draw", "away"):
        b = by_outcome.get(key)
        if not b or b.bets == 0:
            continue
        lines.append(f"| {key} | {b.bets} | {b.wins} | {b.hit_rate:.1%} | {b.roi:+.1%} |")
    lines.append("")
    lines.append("## Top 20 bets by EV")
    lines.append("")
    lines.append("| match | outcome | model p | odds | EV | won |")
    lines.append("|---|---|---|---|---|---|")
    top = sorted(primary.outcomes, key=lambda o: o["ev"], reverse=True)[:20]
    for o in top:
        lines.append(
            f"| {o['home_team']} v {o['away_team']} | {o['outcome']} | "
            f"{o['model_prob']:.1%} | {o['odds']:.2f} | {o['ev']:+.1%} | {'✓' if o['won'] else '✗'} |"
        )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        "A positive ROI at a given threshold suggests the model's signals carried real edge "
        "on this sample. A negative ROI suggests the model is overconfident about edge, or "
        "that Bet365's closing lines are sharper than the features. Compare with the "
        "calibration report: if T is close to 1.0 but ROI is negative, the issue is the "
        "features, not the calibration."
    )
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--threshold", type=float, default=DEFAULT_EV_THRESHOLD,
                   help=f"primary EV threshold (default {DEFAULT_EV_THRESHOLD:.0%})")
    p.add_argument("--model", default=DEFAULT_MODEL, help="model artifact path")
    p.add_argument("--limit", type=int, help="process only the first N matches")
    p.add_argument("--output", default="models/value_backtest.md", help="report path")
    p.add_argument("--dry-run", action="store_true", help="do not write the report")
    return p.parse_args(argv)


async def amain(args: argparse.Namespace) -> int:
    log = print
    thresholds = sorted({0.05, 0.10, 0.15, args.threshold})
    try:
        outcomes = await run_backtest(
            threshold=min(thresholds),
            model_path=args.model,
            limit=args.limit,
            log=log,
        )
    except Exception as exc:
        print(f"backtest failed: {type(exc).__name__}: {exc}")
        return 1

    if not outcomes:
        print("No value bets produced. Check that finished_matches() returns rows with odds, "
              "and that predict_fixtures works on your data.")
        return 0

    buckets = [summarize(outcomes, t) for t in thresholds]
    print()
    print("=== backtest summary ===")
    print(f"{'threshold':>10} {'bets':>6} {'wins':>6} {'hit':>6} {'staked':>8} {'returned':>10} {'ROI':>8}")
    for b in buckets:
        print(f"{b.threshold:>10.0%} {b.bets:>6} {b.wins:>6} {b.hit_rate:>6.1%} {b.staked:>8.0f} {b.returned:>10.2f} {b.roi:>+8.1%}")

    if not args.dry_run:
        write_report(buckets, args.output)
        print(f"\nreport written to {args.output}")

    return 0


def main() -> None:
    sys.exit(asyncio.run(amain(parse_args())))


if __name__ == "__main__":
    main()