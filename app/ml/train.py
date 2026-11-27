from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from app.ml.calibration import CalibrationResult, calibration_report, nll
from app.ml.features import CLASSES, DEFAULT_PARAMS, FEATURES, REQUIRED, build_features

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    n_splits: int = 5
    inner_val_frac: float = 0.15        # last 15% of each training chunk -> early stopping
    early_stopping_rounds: int = 40
    max_estimators: int = 800
    seed: int = 42
    feature_params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    # Deliberately conservative: shallow trees, slow learning, strong regularisation.
    xgb_params: dict = field(default_factory=lambda: dict(
        max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=5, reg_lambda=5.0))


def _make_model(n_estimators: int, cfg: TrainConfig, early_stopping: int | None = None):
    from xgboost import XGBClassifier
    return XGBClassifier(
        objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
        n_estimators=n_estimators, early_stopping_rounds=early_stopping,
        random_state=cfg.seed, n_jobs=-1, **cfg.xgb_params,
    )


def brier_multi(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.sum((p - np.eye(3)[y]) ** 2, axis=1)))


def train_model(history: pd.DataFrame, cfg: TrainConfig | None = None,
                out_dir: str | Path = "models") -> dict:
    """history: DataFrame from matches_to_frame() holding finished matches only."""
    cfg = cfg or TrainConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    feats = build_features(history, **cfg.feature_params)
    data = feats[feats["played"]].dropna(subset=REQUIRED).reset_index(drop=True)  # sorted by kickoff
    if len(data) < 300:
        raise ValueError(f"only {len(data)} usable matches; need at least ~300 for walk-forward CV")
    X, y = data[FEATURES], data["result"].astype(int).to_numpy()
    log.info("training rows: %d (dropped %d without 5-match history)",
             len(data), int(feats["played"].sum()) - len(data))

    oof_p, oof_y, oof_base, folds, best_iters = [], [], [], [], []
    for k, (tr, te) in enumerate(TimeSeriesSplit(n_splits=cfg.n_splits).split(X), start=1):
        cut = int(len(tr) * (1 - cfg.inner_val_frac))
        inner_tr, inner_val = tr[:cut], tr[cut:]
        probe = _make_model(cfg.max_estimators, cfg, cfg.early_stopping_rounds)
        probe.fit(X.iloc[inner_tr], y[inner_tr], eval_set=[(X.iloc[inner_val], y[inner_val])], verbose=False)
        best_n = max(int(probe.best_iteration) + 1, 10)
        best_iters.append(best_n)

        model = _make_model(best_n, cfg)           # refit on the full past, fixed rounds
        model.fit(X.iloc[tr], y[tr], verbose=False)
        p = model.predict_proba(X.iloc[te])
        prior = np.bincount(y[tr], minlength=3) / len(tr)
        base = np.tile(prior, (len(te), 1))

        oof_p.append(p); oof_y.append(y[te]); oof_base.append(base)
        folds.append({
            "fold": k, "n_train": int(len(tr)), "n_test": int(len(te)), "rounds": best_n,
            "test_from": str(data["kickoff_at"].iloc[te[0]].date()),
            "test_to": str(data["kickoff_at"].iloc[te[-1]].date()),
            "logloss": nll(p, y[te]), "baseline_logloss": nll(base, y[te]),
            "brier": brier_multi(p, y[te]), "accuracy": float((p.argmax(1) == y[te]).mean()),
        })
        log.info("fold %d: logloss %.4f (baseline %.4f)", k, folds[-1]["logloss"], folds[-1]["baseline_logloss"])

    P, Y, B = np.vstack(oof_p), np.concatenate(oof_y), np.vstack(oof_base)
    cal: CalibrationResult = calibration_report(P, Y, out / "reliability_curve.png", seed=cfg.seed)

    cv = {
        "n_oof": int(len(Y)), "logloss": nll(P, Y), "baseline_logloss": nll(B, Y),
        "brier": brier_multi(P, Y), "baseline_brier": brier_multi(B, Y),
        "accuracy": float((P.argmax(1) == Y).mean()), "folds": folds,
    }

    # Final model on all data; rounds scaled up slightly for the extra data.
    n_final = max(int(np.median(best_iters) * 1.1), 10)
    final = _make_model(n_final, cfg)
    final.fit(X, y, verbose=False)

    artifact = {
        "model": final, "features": FEATURES, "classes": CLASSES,
        "feature_params": cfg.feature_params, "temperature": cal.temperature,
        "trained_at": datetime.now(timezone.utc).isoformat(), "n_train": int(len(data)),
        "trained_through": str(data["kickoff_at"].iloc[-1].date()), "cv": cv, "config": asdict(cfg),
    }
    model_path = out / "xgb_1x2.joblib"
    joblib.dump(artifact, model_path)
    _write_markdown(out / "calibration_report.md", cv, cal)
    return {"model_path": str(model_path), "report": str(out / "calibration_report.md"),
            "plot": str(out / "reliability_curve.png"), "cv": cv, "calibration": asdict(cal)}


def _write_markdown(path: Path, cv: dict, cal: CalibrationResult) -> None:
    L = ["# Calibration report", "", f"**{cal.verdict}**", "",
         f"Walk-forward out-of-fold predictions: n = {cal.n}. Plot: `reliability_curve.png`.", "",
         "## Accuracy of probabilities (lower is better)", "",
         "| | model | baseline (training-set class frequencies) |", "|---|---|---|",
         f"| log loss | {cv['logloss']:.4f} | {cv['baseline_logloss']:.4f} |",
         f"| Brier (multiclass) | {cv['brier']:.4f} | {cv['baseline_brier']:.4f} |", "",
         f"Accuracy {cv['accuracy']:.3f}.", "",
         "## Over/under-confidence", "",
         f"- Temperature T = {cal.temperature:.3f}, 95% bootstrap CI {cal.temperature_ci[0]:.3f} to "
         f"{cal.temperature_ci[1]:.3f}. T > 1 means overconfident, T < 1 underconfident.",
         f"- Log loss {cal.logloss_raw:.4f} raw vs {cal.logloss_scaled:.4f} after temperature scaling "
         f"(fitted on these same predictions, so slightly optimistic).",
         f"- Mean confidence (top probability) {cal.mean_confidence:.3f} vs accuracy {cal.accuracy:.3f}."]
    if cal.high_conf:
        h = cal.high_conf
        L.append(f"- Matches with top probability >= 0.55: n = {h['n']}, mean confidence "
                 f"{h['mean_confidence']:.3f}, actual accuracy {h['accuracy']:.3f}.")
    L += ["", "## Per class (one-vs-rest)", "",
          "Slope < 1 means predictions are too extreme (overconfident); > 1 too timid. "
          "Intercept shows bias. ECE is the mean gap between predicted and observed frequency.", "",
          "| class | slope | intercept | ECE | mean predicted | observed rate |", "|---|---|---|---|---|---|"]
    for name, c in cal.per_class.items():
        L.append(f"| {name} | {c['slope']:.2f} | {c['intercept']:.2f} | {c['ece']:.3f} | "
                 f"{c['mean_pred']:.3f} | {c['observed_rate']:.3f} |")
    L += ["", "## Folds", "", "| fold | train | test | test period | rounds | log loss | baseline | accuracy |",
          "|---|---|---|---|---|---|---|---|"]
    for f in cv["folds"]:
        L.append(f"| {f['fold']} | {f['n_train']} | {f['n_test']} | {f['test_from']} to {f['test_to']} | "
                 f"{f['rounds']} | {f['logloss']:.4f} | {f['baseline_logloss']:.4f} | {f['accuracy']:.3f} |")
    L += ["", "Caveats: matches are serially correlated, so the bootstrap CI is somewhat too narrow; "
          "the draw class has probabilities in a narrow band, so its slope is noisy."]
    path.write_text("\n".join(L) + "\n")
