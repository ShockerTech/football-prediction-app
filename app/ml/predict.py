from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.ml.calibration import apply_temperature
from app.ml.features import REQUIRED, build_features, matches_to_frame

DEFAULT_MODEL = "models/xgb_1x2.joblib"


def load_artifact(path: str | Path = DEFAULT_MODEL) -> dict[str, Any]:
    return joblib.load(path)


def predict_fixtures(artifact: dict[str, Any], history: pd.DataFrame, fixtures: pd.DataFrame,
                     calibrate: bool = True, include_features: bool = False) -> pd.DataFrame:
    """Pure function (no DB): probabilities for `fixtures` using finished `history`.

    calibrate=True applies the temperature fitted on out-of-fold predictions at training time.
    `history_complete` is False when a team lacks a full 5-match history (e.g. newly promoted);
    treat those predictions with extra suspicion.
    """
    cols = ["match_id", "kickoff_at", "league", "season", "home_team", "away_team", "p_home",
            "p_draw", "p_away", "history_complete"]
    if fixtures.empty:
        return pd.DataFrame(columns=cols)
    fixtures = fixtures.assign(home_goals=np.nan, away_goals=np.nan)
    ids = set(fixtures["match_id"])
    hist = history[history["home_goals"].notna() & history["away_goals"].notna()
                   & ~history["match_id"].isin(ids)]
    feats = build_features(pd.concat([hist, fixtures], ignore_index=True), **artifact["feature_params"])
    rows = feats[feats["match_id"].isin(ids)]

    p = artifact["model"].predict_proba(rows[artifact["features"]])
    if calibrate and artifact.get("temperature"):
        p = apply_temperature(p, artifact["temperature"])

    out = rows[["match_id", "kickoff_at", "league", "season", "home_team", "away_team"]].copy()
    out["p_home"], out["p_draw"], out["p_away"] = p[:, 0], p[:, 1], p[:, 2]
    out["history_complete"] = rows[REQUIRED].notna().all(axis=1).to_numpy()
    if include_features:
        out = pd.concat([out, rows[artifact["features"]]], axis=1)
    return out.sort_values("kickoff_at").reset_index(drop=True)


async def predict_upcoming(repo, model_path: str | Path = DEFAULT_MODEL, days: int = 7,
                           calibrate: bool = True, include_features: bool = False) -> pd.DataFrame:
    """Predict the next `days` days of fixtures stored in the DB (run the upcoming sync first)."""
    artifact = load_artifact(model_path)
    history = matches_to_frame(await repo.finished_matches())
    fixtures = matches_to_frame(await repo.upcoming(days))
    return predict_fixtures(artifact, history, fixtures, calibrate)
