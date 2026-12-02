"""Train a form-only BTTS (both teams to score) binary XGBoost classifier.

Standalone CLI (no changes to app/ml/cli.py):

    python app/ml/train_btts.py --splits 5

Outputs:
    models/xgb_btts.joblib
    models/calibration_report_btts.md
    models/reliability_curve_btts.png

Also exposes ``predict_btts(fixtures)`` for the backtest script.

Notes
-----
* Features are the rolling BINARY_FEATURES from features.py: scored/conceded
  rates, BTTS rate, goals for/against, total goals, over-2.5 rate, plus diffs.
  These are scoring-side features, which is what BTTS actually depends on.
* Calibration is binary temperature scaling (p -> sigmoid(logit(p) / T)), fitted
  on out-of-fold predictions. It is implemented locally so this file does not
  depend on the multiclass API in app/ml/calibration.py.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import log_loss  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # allow `python app/ml/train_btts.py`
    sys.path.insert(0, str(ROOT))

from app.ml.features import build_features, matches_to_frame  # noqa: E402

try:
    from app.ml.features import BINARY_FEATURES, REQUIRED  # type: ignore
except ImportError:  # pragma: no cover - older features.py without the binary set
    from app.ml.features import REQUIRED  # type: ignore

    BINARY_FEATURES = [
        "home_scored_rate_5", "home_conceded_rate_5", "home_btts_rate_5",
        "home_goals_for_5", "home_goals_against_5", "home_total_goals_5", "home_over25_rate_5",
        "away_scored_rate_5", "away_conceded_rate_5", "away_btts_rate_5",
        "away_goals_for_5", "away_goals_against_5", "away_total_goals_5", "away_over25_rate_5",
        "scored_rate_5_diff", "conceded_rate_5_diff", "btts_rate_5_diff",
        "goals_for_5_diff", "goals_against_5_diff", "total_goals_5_diff", "over25_rate_5_diff",
    ]

FEATURE_COLS = BINARY_FEATURES
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "xgb_btts.joblib"
DATE_COLS = ("kickoff", "kickoff_at", "kickoff_time", "match_date", "date", "utc_date", "played_at")

XGB_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=3,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=2.0,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def date_column(df: pd.DataFrame) -> str | None:
    for c in DATE_COLS:
        if c in df.columns:
            return c
    return None


def build_frame(matches) -> pd.DataFrame:
    """matches -> feature frame (reuses features.py), sorted chronologically."""
    df = matches_to_frame(matches)
    # Always go through build_features so the binary columns are present.
    out = build_features(df)
    if isinstance(out, pd.DataFrame):
        df = out
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise RuntimeError(f"Feature frame is missing columns: {missing}")
    dc = date_column(df)
    if dc:
        df = df.sort_values(dc, kind="stable")
    return df.reset_index(drop=True)


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    for c in ("home_goals", "away_goals"):
        if c not in df.columns:
            raise RuntimeError(f"Feature frame has no '{c}' column; cannot build BTTS label")
    df = df.copy()
    df["btts"] = ((df["home_goals"] > 0) & (df["away_goals"] > 0)).astype(int)
    return df


def required_columns(df: pd.DataFrame) -> list[str]:
    """Columns that must be non-NaN for a row to be usable.

    We require the form-history columns (REQUIRED) plus the binary features.
    """
    extra = [c for c in REQUIRED if c in df.columns and not str(c).startswith("implied_")]
    return list(dict.fromkeys(FEATURE_COLS + extra))


async def _load_matches():
    import asyncpg

    from app.repository import MatchRepository

    _load_env()
    dsn = os.environ["SUPABASE_DB_URL"]
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2, statement_cache_size=0)
    try:
        repo = MatchRepository(pool)
        return await repo.finished_matches()
    finally:
        await pool.close()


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


# --------------------------------------------------------------------------- #
# Temperature scaling (binary)
# --------------------------------------------------------------------------- #
def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def apply_temperature(p: np.ndarray, T: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-_logit(np.asarray(p, dtype=float)) / T))


def fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    res = minimize_scalar(
        lambda T: log_loss(y, apply_temperature(p, T), labels=[0, 1]),
        bounds=(0.05, 10.0),
        method="bounded",
    )
    return float(res.x)


def bootstrap_temperature(p: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y)
    ts = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        ts.append(fit_temperature(p[idx], y[idx]))
    lo, hi = np.percentile(ts, [2.5, 97.5])
    return float(lo), float(hi)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _new_model() -> XGBClassifier:
    return XGBClassifier(**XGB_PARAMS)


def train(matches, splits: int = 5, out_dir: Path = MODELS_DIR) -> dict:
    df = add_label(build_frame(matches))
    n_all = len(df)
    df = df.dropna(subset=required_columns(df)).reset_index(drop=True)
    if len(df) < 200:
        raise RuntimeError(f"Only {len(df)} usable rows (of {n_all}); too few to train")

    X = df[FEATURE_COLS].astype(float).to_numpy()
    y = df["btts"].to_numpy()

    oof_idx, oof_p, base_p = [], [], []
    fold_rows = []
    for k, (tr, te) in enumerate(TimeSeriesSplit(n_splits=splits).split(X), start=1):
        m = _new_model().fit(X[tr], y[tr])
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

    final = _new_model().fit(X, y)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final,
        "temperature": T,
        "features": FEATURE_COLS,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_rows": int(len(df)),
        "cv_log_loss_calibrated": float(ll_cal),
    }
    joblib.dump(bundle, out_dir / "xgb_btts.joblib")

    _plot_reliability(y_oof, p_raw, p_cal, out_dir / "reliability_curve_btts.png")
    _write_report(out_dir / "calibration_report_btts.md", df, y, fold_rows,
                  ll_raw, ll_cal, ll_base, T, T_lo, T_hi, n_all, splits)
    return {"T": T, "T_ci": (T_lo, T_hi), "ll_raw": ll_raw, "ll_cal": ll_cal, "ll_base": ll_base,
            "n_rows": len(df)}


def _plot_reliability(y, p_raw, p_cal, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    for p, label, style in ((p_raw, "raw", "o-"), (p_cal, "calibrated", "s-")):
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, style, label=label)
    ax.set_xlabel("Predicted P(BTTS = yes)")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Reliability curve - BTTS yes (out-of-fold)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _write_report(path, df, y, fold_rows, ll_raw, ll_cal, ll_base, T, T_lo, T_hi, n_all, splits):
    lines = [
        "# BTTS calibration report",
        "",
        f"Generated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}",
        "",
        f"- Matches loaded: {n_all}",
        f"- Usable rows (>=5 prior matches per team): {len(df)}",
        f"- BTTS yes rate: {y.mean():.4f}",
        f"- Features (binary-market): {', '.join(FEATURE_COLS)}",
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
        "![reliability](reliability_curve_btts.png)",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def predict_btts(fixtures: pd.DataFrame, model_path: Path | str = MODEL_PATH) -> pd.DataFrame:
    """Return DataFrame[p_yes, p_no] (calibrated), indexed like ``fixtures``."""
    bundle = joblib.load(model_path)
    feats = bundle["features"]
    X = fixtures[feats].astype(float)
    raw = bundle["model"].predict_proba(X)[:, 1]
    p_yes = apply_temperature(raw, bundle["temperature"])
    return pd.DataFrame({"p_yes": p_yes, "p_no": 1.0 - p_yes}, index=fixtures.index)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Train the BTTS XGBoost model")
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