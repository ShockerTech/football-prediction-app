"""Run with: pytest tests/test_ml.py   (the smoke test needs xgboost installed)."""
import numpy as np
import pandas as pd
import pytest

from app.ml.features import FEATURES, REQUIRED, build_features


def _rounds(n):
    teams, out = list(range(n)), []
    for r in range(n - 1):
        out.append([(teams[i], teams[n - 1 - i]) if r % 2 == 0 else (teams[n - 1 - i], teams[i])
                    for i in range(n // 2)])
        teams = [teams[0], teams[-1]] + teams[1:-1]
    return out


def synth(n_teams=20, seasons=(2020, 2021, 2022, 2023, 2024), seed=0, spread=0.45):
    """Synthetic league with real latent team strength. Returns (history, fixtures)."""
    rng = np.random.default_rng(seed)
    att, dfn = rng.normal(0, spread, n_teams), rng.normal(0, spread, n_teams)
    rows, base = [], pd.Timestamp("2022-08-13", tz="UTC")
    rd = _rounds(n_teams)
    sched = rd + [[(a, h) for h, a in r] for r in rd]
    for si, season in enumerate(list(seasons) + [seasons[-1] + 1]):
        last = season == seasons[-1] + 1
        for ri, pairs in enumerate(sched[:1] if last else sched):
            for h, a in pairs:
                hg = np.nan if last else rng.poisson(np.exp(0.25 + 0.2 + att[h] - dfn[a]))
                ag = np.nan if last else rng.poisson(np.exp(0.2 + att[a] - dfn[h]))
                rows.append(dict(
                    match_id=f"s:{season}-{ri}-{h}-{a}", league="premier_league", season=season,
                    kickoff_at=base + pd.Timedelta(days=365 * si + 7 * ri),
                    home_id=f"s:{h}", away_id=f"s:{a}", home_team=f"T{h}", away_team=f"T{a}",
                    home_goals=hg, away_goals=ag))
    df = pd.DataFrame(rows)
    played = df["home_goals"].notna()
    return df[played].reset_index(drop=True), df[~played].reset_index(drop=True)


def test_no_lookahead():
    hist, _ = synth()
    base = build_features(hist)
    cutoff = base["kickoff_at"].iloc[len(base) // 2]
    tampered = hist.copy()
    later = tampered["kickoff_at"] >= cutoff
    tampered.loc[later, ["home_goals", "away_goals"]] = 9.0   # rewrite the future (and the match itself)
    again = build_features(tampered)
    cols = FEATURES + ["match_id"]
    a = base[base["kickoff_at"] <= cutoff][cols].reset_index(drop=True)
    b = again[again["kickoff_at"] <= cutoff][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_rolling_values_by_hand():
    hist, _ = synth()
    feats = build_features(hist)
    row = feats.iloc[400]
    team = row["home_id"]
    prev = hist[(hist["kickoff_at"] < row["kickoff_at"]) &
                ((hist["home_id"] == team) | (hist["away_id"] == team))].sort_values("kickoff_at").tail(5)
    pts = gf = ga = 0.0
    for _, m in prev.iterrows():
        h = m["home_id"] == team
        f, g = (m["home_goals"], m["away_goals"]) if h else (m["away_goals"], m["home_goals"])
        pts += 3 if f > g else 1 if f == g else 0
        gf += f; ga += g
    assert (row["home_pts_5"], row["home_gf_5"], row["home_ga_5"]) == (pts, gf, ga)


def test_upcoming_uses_latest_state():
    hist, fx = synth()
    feats = build_features(pd.concat([hist, fx], ignore_index=True))
    row = feats[feats["match_id"] == fx["match_id"].iloc[0]].iloc[0]
    team = row["home_id"]
    prev = hist[(hist["home_id"] == team) | (hist["away_id"] == team)].sort_values("kickoff_at").tail(5)
    gf = sum(m["home_goals"] if m["home_id"] == team else m["away_goals"] for _, m in prev.iterrows())
    assert row["home_gf_5"] == gf and not np.isnan(row["away_pts_5"])


def test_pipeline_smoke(tmp_path):
    pytest.importorskip("xgboost")
    from app.ml.predict import load_artifact, predict_fixtures
    from app.ml.train import TrainConfig, train_model

    hist, fx = synth()
    summary = train_model(hist, TrainConfig(n_splits=3, max_estimators=60), out_dir=tmp_path)
    assert (tmp_path / "xgb_1x2.joblib").exists() and (tmp_path / "reliability_curve.png").exists()
    preds = predict_fixtures(load_artifact(tmp_path / "xgb_1x2.joblib"), hist, fx)
    assert len(preds) == len(fx)
    assert np.allclose(preds[["p_home", "p_draw", "p_away"]].sum(axis=1), 1.0)
    assert preds[["p_home", "p_draw", "p_away"]].notna().all().all()


def test_features_carry_signal():
    """Walk-forward logistic regression on the features must beat class priors when team
    strength is real. Guards against sign/alignment bugs in the feature code."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    hist, _ = synth()
    f = build_features(hist)
    d = f[f["played"]].dropna(subset=REQUIRED).reset_index(drop=True)
    X, y = d[FEATURES].fillna(d[FEATURES].mean()), d["result"].astype(int).to_numpy()
    ll_m = ll_b = 0.0
    n = 0
    for tr, te in TimeSeriesSplit(n_splits=4).split(X):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])
        prior = np.bincount(y[tr], minlength=3) / len(tr)
        ll_m += -np.log(p[np.arange(len(te)), y[te]]).sum()
        ll_b += -np.log(prior[y[te]]).sum()
        n += len(te)
    assert ll_m / n < ll_b / n
