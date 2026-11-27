from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from app.ml.features import matches_to_frame
from app.ml.predict import load_artifact, predict_fixtures
from app.value.analysis import (
    AnalysisContext, AnalysisWriter, WriterQuotaExhausted, word_count,
)
from app.value.detector import DEFAULT_EV_THRESHOLD, evaluate_match

log = logging.getLogger(__name__)

FORM_KEYS = [f"{s}_{c}" for s in ("home", "away")
             for c in ("pts_5", "gf_5", "ga_5", "venue_win_rate")]


@dataclass
class ValueRunReport:
    run_id: str
    matches_evaluated: int = 0
    skipped_no_odds: int = 0
    skipped_incomplete_history: int = 0
    value_outcomes: int = 0
    matches_with_value: int = 0
    analyses_written: int = 0
    analyses_failed: int = 0
    errors: list[str] = field(default_factory=list)
    stopped_early: str | None = None


def _num(x: Any) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


class ValueBetService:
    def __init__(self, matches_repo, value_repo, writer: AnalysisWriter | None = None,
                 ev_threshold: float = DEFAULT_EV_THRESHOLD) -> None:
        self.matches = matches_repo
        self.values = value_repo
        self.writer = writer
        self.ev_threshold = ev_threshold

    async def run(self, model_path: str | Path, days: int = 7, *,
                  generate_analysis: bool = True) -> ValueRunReport:
        """Predict upcoming fixtures, compute EV against stored odds, save, then write analyses."""
        run_id = uuid.uuid4()
        report = ValueRunReport(run_id=str(run_id))

        artifact = load_artifact(model_path)
        upcoming = await self.matches.upcoming(days)
        if not upcoming:
            return report
        history = matches_to_frame(await self.matches.finished_matches())
        preds = predict_fixtures(artifact, history, matches_to_frame(upcoming), include_features=True)
        by_id = {f"{m.provider}:{m.provider_match_id}": m for m in upcoming}
        trained_at = datetime.fromisoformat(artifact["trained_at"])

        rows: list[dict[str, Any]] = []
        for rec in preds.to_dict("records"):
            m = by_id[rec["match_id"]]
            if m.odds is None:
                report.skipped_no_odds += 1
                continue
            if not rec["history_complete"]:  # e.g. newly promoted team: EV would be noise
                report.skipped_incomplete_history += 1
                continue
            ev = evaluate_match(
                [float(rec["p_home"]), float(rec["p_draw"]), float(rec["p_away"])],
                [float(m.odds.home), float(m.odds.draw), float(m.odds.away)],
                self.ev_threshold,
            )
            context = {
                "league": rec["league"], "kickoff_at": rec["kickoff_at"].isoformat(),
                "home_team": rec["home_team"], "away_team": rec["away_team"],
                "form": {k: _num(rec[k]) for k in FORM_KEYS},
            }
            provider, pmid = rec["match_id"].split(":", 1)
            report.matches_evaluated += 1
            report.value_outcomes += len(ev.value_outcomes)
            report.matches_with_value += bool(ev.value_outcomes)
            for o in ev.outcomes:
                rows.append({
                    "provider": provider, "provider_match_id": pmid, "outcome": o.outcome,
                    "model_prob": o.model_prob, "odds": o.odds, "implied_prob": o.implied_prob,
                    "fair_prob": o.fair_prob, "edge": o.edge, "ev": o.ev, "is_value": o.is_value,
                    "ev_threshold": self.ev_threshold, "odds_bookmaker": m.odds.bookmaker,
                    "odds_updated_at": m.odds.updated_at, "model_trained_at": trained_at,
                    "context": context,
                })
        await self.values.save_evaluations(run_id, rows)

        if generate_analysis and self.writer is not None:
            await self.generate_analyses(run_id, report)
        return report

    async def generate_analyses(self, run_id: uuid.UUID,
                                report: ValueRunReport | None = None) -> ValueRunReport:
        """Write analyses for flagged matches of a run that don't have one yet (safe to re-run)."""
        if self.writer is None:
            raise RuntimeError("no analysis writer configured (is GROQ_API_KEY set?)")
        report = report or ValueRunReport(run_id=str(run_id))
        for pm in await self.values.pending_analyses(run_id):
            c = pm.context
            ctx = AnalysisContext(c["home_team"], c["away_team"], c["league"], c["kickoff_at"],
                                  c["form"], pm.flagged)
            try:
                text = await self.writer.write(ctx)
            except WriterQuotaExhausted as exc:
                report.stopped_early = f"analysis quota exhausted: {exc}. Re-run `analyze` later."
                break
            except Exception as exc:  # keep going: the value bets are already saved
                report.analyses_failed += 1
                report.errors.append(f"{c['home_team']} vs {c['away_team']}: {exc!r}")
                continue
            await self.values.save_analysis(run_id, pm.provider, pm.provider_match_id, text,
                                            word_count(text), self.writer.model)
            report.analyses_written += 1
        return report
