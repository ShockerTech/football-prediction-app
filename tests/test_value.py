"""Run with: pytest tests/test_value.py   (the service test needs xgboost installed)."""
import asyncio
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pytest

from app.value.analysis import (
    AnalysisContext, AnalysisWriter, FlaggedOutcome, WriterQuotaExhausted, build_prompt, word_count,
)
from app.value.detector import evaluate_match


def test_ev_math_and_boundary():
    r = evaluate_match([0.5, 0.3, 0.2], [2.2, 3.5, 3.4])
    home, draw, away = r.outcomes
    assert home.ev == pytest.approx(0.10) and home.is_value
    assert draw.ev == pytest.approx(0.05) and not draw.is_value   # exactly 5% is NOT > 5%
    assert away.ev == pytest.approx(-0.32) and not away.is_value
    assert [o.outcome for o in r.value_outcomes] == ["home"]
    assert sum(o.fair_prob for o in r.outcomes) == pytest.approx(1.0)
    assert home.implied_prob == pytest.approx(1 / 2.2)
    assert home.fair_prob == pytest.approx((1 / 2.2) / r.overround)
    assert home.edge == pytest.approx(0.5 - home.fair_prob)
    assert r.overround > 1.0


def test_validation():
    with pytest.raises(ValueError):
        evaluate_match([0.5, 0.3, 0.2], [1.0, 3.0, 3.0])        # odds must be > 1
    with pytest.raises(ValueError):
        evaluate_match([0.5, 0.5, 0.5], [2.0, 3.0, 3.0])        # probs must sum to 1
    with pytest.raises(ValueError):
        evaluate_match([0.5, 0.5], [2.0, 3.0])                  # wrong length


def test_prompt_contents():
    ctx = AnalysisContext(
        "Arsenal", "Chelsea", "premier_league", "2026-11-07T15:00:00+00:00",
        {"home_pts_5": 13.0, "home_gf_5": 9.0, "home_ga_5": 3.0, "home_venue_win_rate": 0.7,
         "away_pts_5": 4.0, "away_gf_5": 4.0, "away_ga_5": 8.0, "away_venue_win_rate": None},
        [FlaggedOutcome("home", 0.55, 2.1, 1 / 2.1, 0.45, 0.155)],
    )
    p = build_prompt(ctx)
    for s in ["Arsenal vs Chelsea", "13 points", "55.0%", "2.10", "47.6%", "45.0%", "+15.5%", "70%"]:
        assert s in p, s
    assert "nan" not in p.lower() and "None" not in p
    assert word_count("one two  three\nfour") == 4


class FakeWriter(AnalysisWriter):
    name, model = "fake", "fake-llm"

    def __init__(self, fail_on=None, quota_after=None):
        self.calls, self.fail_on, self.quota_after = [], fail_on, quota_after

    async def write(self, ctx):
        if self.quota_after is not None and len(self.calls) >= self.quota_after:
            raise WriterQuotaExhausted("daily limit")
        self.calls.append(ctx)
        if ctx.home_team == self.fail_on:
            raise RuntimeError("boom")
        return " ".join(["word"] * 50)


class FakeValueRepo:
    def __init__(self):
        self.rows, self.analyses = [], {}

    async def save_evaluations(self, run_id, rows):
        self.rows += [dict(r, run_id=run_id) for r in rows]
        return len(rows)

    async def pending_analyses(self, run_id):
        from app.value.repository import PendingMatch
        out = {}
        for r in self.rows:
            if r["run_id"] != run_id or not r["is_value"]:
                continue
            key = (r["provider"], r["provider_match_id"])
            if (run_id, *key) in self.analyses:
                continue
            pm = out.setdefault(key, PendingMatch(*key, r["context"]))
            pm.flagged.append(FlaggedOutcome(r["outcome"], r["model_prob"], r["odds"],
                                             r["implied_prob"], r["fair_prob"], r["ev"]))
        return list(out.values())

    async def save_analysis(self, run_id, provider, pmid, text, wc, model):
        self.analyses[(run_id, provider, pmid)] = (text, wc, model)


def _as_match(row, odds=None):
    h, a = int(row.home_id.split(":")[1]), int(row.away_id.split(":")[1])
    g = lambda v: None if np.isnan(v) else int(v)
    return SimpleNamespace(
        provider="fake", provider_match_id=row.match_id, league=SimpleNamespace(value=row.league),
        season=row.season, kickoff_at=row.kickoff_at, home_team=row.home_team, away_team=row.away_team,
        home_team_provider_id=str(h), away_team_provider_id=str(a),
        home_goals=g(row.home_goals), away_goals=g(row.away_goals), odds=odds)


class FakeMatchRepo:
    def __init__(self, hist, fixtures, odds_for):
        self._h = [_as_match(r) for r in hist.itertuples()]
        self._f = [_as_match(r, odds_for(i)) for i, r in enumerate(fixtures.itertuples())]

    async def finished_matches(self): return self._h
    async def upcoming(self, days): return self._f


def test_service_end_to_end(tmp_path):
    pytest.importorskip("xgboost")
    try:
        from test_ml import synth
    except ImportError:
        from tests.test_ml import synth
    from app.ml.train import TrainConfig, train_model
    from app.value.service import ValueBetService

    hist, fx = synth()
    train_model(hist, TrainConfig(n_splits=3, max_estimators=60), out_dir=tmp_path)
    model = tmp_path / "xgb_1x2.joblib"

    rng = np.random.default_rng(1)
    prior = np.array([0.46, 0.23, 0.31])

    def odds_for(i):
        if i == 0:
            return None                                   # match without odds -> skipped
        o = 1 / (prior * 1.06 * rng.uniform(0.6, 1.4, 3))   # noisy prices with a 6% margin
        o = np.maximum(o, 1.05)
        return SimpleNamespace(home=Decimal(str(round(o[0], 2))), draw=Decimal(str(round(o[1], 2))),
                               away=Decimal(str(round(o[2], 2))), bookmaker="Bet365", updated_at=None)

    values = FakeValueRepo()
    svc = ValueBetService(FakeMatchRepo(hist, fx, odds_for), values, FakeWriter(fail_on=None))
    report = asyncio.run(svc.run(model, days=7))

    assert report.skipped_no_odds == 1
    assert len(values.rows) == 3 * report.matches_evaluated
    for r in values.rows:                                  # stored flag agrees with the formula
        assert r["is_value"] == (round(r["model_prob"] * r["odds"] - 1, 6) > 0.05)
        assert r["context"]["form"]["home_pts_5"] is not None
    assert report.value_outcomes == sum(r["is_value"] for r in values.rows) > 0
    assert report.analyses_written == report.matches_with_value == len(values.analyses)
    assert all(v[1] == 50 for v in values.analyses.values())

    # resumability: quota runs out mid-way, a later call finishes the rest
    values2 = FakeValueRepo()
    w = FakeWriter(quota_after=1)
    svc2 = ValueBetService(FakeMatchRepo(hist, fx, odds_for), values2, w)
    rep2 = asyncio.run(svc2.run(model, days=7))
    if rep2.matches_with_value > 1:
        assert rep2.stopped_early and rep2.analyses_written == 1
        svc2.writer = FakeWriter()
        rep3 = asyncio.run(svc2.generate_analyses(next(iter(values2.rows))["run_id"]))
        assert len(values2.analyses) == rep2.matches_with_value and rep3.stopped_early is None
