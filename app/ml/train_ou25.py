"""Train a form-only Over/Under 2.5 goals binary XGBoost classifier.

Standalone CLI (no changes to app/ml/cli.py):

    python app/ml/train_ou25.py --splits 5

Outputs:
    models/xgb_ou25.joblib
    models/calibration_report_ou25.md
    models/reliability_curve_ou25.png

Also exposes ``predict_ou25(fixtures)`` -> DataFrame[p_over, p_under].

Shared helpers (feature frame, binary temperature scaling, DB loading) are
imported from app.ml.train_btts, so that file must stay in place.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import log_loss  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # allow `python app/ml/train_ou25.py`
    sys.path.insert(0, str(ROOT))

from app.ml.train_btts import (  # noqa: E402
    FEATURE_COLS, MODELS_DIR, XGB_PARAMS, _load_matches, apply_temperature,
    bootstrap_temperature, build_frame, fit_temperature, required_columns,
)

MODEL_PATH = MODELS_DIR / "xgb_ou25.joblib"
LINE = 2.5


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    for c in ("home_goals", "away_goals"):
        if c not in df.columns:
            raise RuntimeError(f"Feature frame has no '{c}' column; cannot build over25 label")
    df = df.copy()
    df["over25"] = ((df["home_goals"] + df["away_goals"]) > LINE).astype(int)
    return df


def train(matches, splits: int = 5, out_dir: Path = MODELS_DIR) -> dict:
    df = add_label(build_frame(matches))
    n_all = len(df)
    df = df.dropna(subset=required_columns(df)).reset_index(drop=True)
    if len(df) < 200:
        raise RuntimeError(f"Only {len(df)} usable rows (of {n_all}); too few to train")

    X = df[FEATURE_COLS].astype(float).to_numpy()
    y = df["over25"].to_numpy()

    oof_idx, oof_p, base_p, fold_rows = [], [], [], []
    for k, (tr, te) in enumerate(TimeSeriesSplit(n_splits=splits).split(X), start=1):
        m = XGBClassifier(**XGB_PARAMS).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        base = np.full(len(te), np.clip(y[tr].mean(), 1e-6, 1 - 1e-6))
        fold_rows.append((k, len(tr), len(te),
                          log_loss(y[te], p, labels=[0, 1]),
                          log_loss(y[te], base, labels=[0, 1])))
        oof_idx.append(te)
        oof_p.append(p)
        base_p.append(base)

    idx = np.concatenate(oof_idx)
    p_raw = np.concatenate(oof_p)
    p_base = np.concatenate(base_p)
    y_oof = y[idx]

    T = fit_temperature(p_raw, y_oof)
    T_lo, T_hi = bootstrap_temperature(p_raw, y_oof)
    p_cal = apply_temperature(p_raw, T)
    ll_raw = log_loss(y_oof, p_raw, labels=[0, 1])
    ll_cal = log_loss(y_oof, p_cal, labels=[0, 1])
    ll_base = log_loss(y_oof, p_base, labels=[0, 1])

    final = XGBClassifier(**XGB_PARAMS).fit(X, y)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": final,
        "temperature": T,
        "features": FEATURE_COLS,
        "line": LINE,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_rows": int(len(df)),
        "cv_log_loss_calibrated": float(ll_cal),
    }, out_dir / "xgb_ou25.joblib")

    _plot_reliability(y_oof, p_raw, p_cal, out_dir / "reliability_curve_ou25.png")
    _write_report(out_dir / "calibration_report_ou25.md", df, y, fold_rows,
                  ll_raw, ll_cal, ll_base, T, T_lo, T_hi, n_all, splits)
    return {"T": T, "T_ci": (T_lo, T_hi), "ll_raw": ll_raw, "ll_cal": ll_cal,
            "ll_base": ll_base, "n_rows": len(df)}


def _plot_reliability(y, p_raw, p_cal, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    for p, label, style in ((p_raw, "raw", "o-"), (p_cal, "calibrated", "s-")):
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, style, label=label)
    ax.set_xlabel("Predicted P(over 2.5)")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Reliability curve - over 2.5 (out-of-fold)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _write_report(path, df, y, fold_rows, ll_raw, ll_cal, ll_base, T, T_lo, T_hi, n_all, splits):
    lines = [
        "# Over/Under 2.5 calibration report",
        "",
        f"Generated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}",
        "",
        f"- Matches loaded: {n_all}",
        f"- Usable rows (>=5 prior matches per team): {len(df)}",
        f"- Over 2.5 rate: {y.mean():.4f}",
        f"- Features (form only): {', '.join(FEATURE_COLS)}",
        f"- CV: TimeSeriesSplit, {splits} folds (train on past, test on future)",
        "",
        "## Out-of-fold log loss",
        "",
        "| Model | Log loss |",
        "|---|---|",
        f"| Baseline (train-fold class frequency) | {ll_base:.5f} |",
        f"| XGBoost raw | {ll_raw:.5f} |",
        f"| XGBoost + temperature scaling | {ll_cal:.5f} |",
        "",
        f"Improvement over baseline (calibrated): {ll_base - ll_cal:+.5f}",
        "",
        "Note: T is fitted on the same out-of-fold predictions it is scored on, so the "
        "calibrated figure is slightly optimistic (one parameter, so the effect is small).",
        "",
        "## Per-fold",
        "",
        "| Fold | Train | Test | XGB raw | Baseline |",
        "|---|---|---|---|---|",
    ]
    for k, ntr, nte, a, b in fold_rows:
        lines.append(f"| {k} | {ntr} | {nte} | {a:.5f} | {b:.5f} |")
    lines += [
        "",
        "## Temperature",
        "",
        f"T = {T:.4f} (95% bootstrap CI: {T_lo:.4f} - {T_hi:.4f}, 1000 resamples)",
        "",
        "T > 1 means the raw model was overconfident; T < 1 underconfident. "
        "If the CI contains 1.0, calibration adds little.",
        "",
        "## Reliability curve",
        "",
        "![reliability](reliability_curve_ou25.png)",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def predict_ou25(fixtures: pd.DataFrame, model_path: Path | str = MODEL_PATH) -> pd.DataFrame:
    """Return DataFrame[p_over, p_under] (calibrated), indexed like ``fixtures``."""
    bundle = joblib.load(model_path)
    X = fixtures[bundle["features"]].astype(float)
    raw = bundle["model"].predict_proba(X)[:, 1]
    p_over = apply_temperature(raw, bundle["temperature"])
    return pd.DataFrame({"p_over": p_over, "p_under": 1.0 - p_over}, index=fixtures.index)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the Over/Under 2.5 XGBoost model")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=MODELS_DIR)
    args = ap.parse_args()

    matches = asyncio.run(_load_matches())
    res = train(matches, splits=args.splits, out_dir=args.out_dir)
    print(f"rows={res['n_rows']}  baseline={res['ll_base']:.5f}  raw={res['ll_raw']:.5f}  "
          f"calibrated={res['ll_cal']:.5f}")
    print(f"T={res['T']:.4f}  95% CI=({res['T_ci'][0]:.4f}, {res['T_ci'][1]:.4f})")
    print(f"Wrote artifacts to {args.out_dir}")


if __name__ == "__main__":
    main()
