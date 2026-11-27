"""Calibration diagnostics for 3-class probabilities (reliability curves, temperature scaling)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

from app.ml.features import CLASSES

EPS = 1e-12


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))))


def apply_temperature(p: np.ndarray, T: float) -> np.ndarray:
    """p_T ∝ p^(1/T). T > 1 flattens (less confident), T < 1 sharpens."""
    z = np.log(np.clip(p, EPS, 1.0)) / T
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    res = minimize_scalar(lambda T: nll(apply_temperature(p, T), y),
                          bounds=(0.25, 4.0), method="bounded")
    return float(res.x)


def reliability_bins(p: np.ndarray, y_bin: np.ndarray, n_bins: int = 10):
    """Equal-count bins -> (mean predicted, observed frequency, count) per bin."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, max(len(edges) - 2, 0))
    xs, ys, ns = [], [], []
    for b in range(max(len(edges) - 1, 1)):
        m = idx == b
        if m.any():
            xs.append(p[m].mean()); ys.append(y_bin[m].mean()); ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


@dataclass
class CalibrationResult:
    n: int
    temperature: float
    temperature_ci: tuple[float, float]
    logloss_raw: float
    logloss_scaled: float
    mean_confidence: float
    accuracy: float
    high_conf: dict | None
    per_class: dict[str, dict] = field(default_factory=dict)
    verdict: str = ""


def calibration_report(
    p: np.ndarray, y: np.ndarray, png_path: str | Path, *,
    n_bins: int = 10, n_boot: int = 300, seed: int = 0,
) -> CalibrationResult:
    rng = np.random.default_rng(seed)
    n = len(y)
    T = fit_temperature(p, y)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        boots.append(fit_temperature(p[i], y[i]))
    lo, hi = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
    p_scaled = apply_temperature(p, T)

    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    hc_mask = conf >= 0.55
    high_conf = (
        {"n": int(hc_mask.sum()), "mean_confidence": float(conf[hc_mask].mean()),
         "accuracy": float(correct[hc_mask].mean())}
        if hc_mask.sum() >= 30 else None
    )

    per_class = {}
    for k, name in enumerate(CLASSES):
        yk = (y == k).astype(int)
        pk = np.clip(p[:, k], 1e-6, 1 - 1e-6)
        xs, ys, ns = reliability_bins(pk, yk, n_bins)
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.log(pk / (1 - pk))[:, None], yk)
        per_class[name] = {
            "slope": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0]),
            "ece": float(np.sum(ns / ns.sum() * np.abs(ys - xs))),
            "mean_pred": float(pk.mean()), "observed_rate": float(yk.mean()),
        }

    ll_raw, ll_scaled = nll(p, y), nll(p_scaled, y)
    if lo > 1.0:
        verdict = (f"OVERCONFIDENT: T = {T:.2f} (95% CI {lo:.2f}-{hi:.2f}) is above 1, i.e. "
                   f"probabilities are more extreme than outcomes justify.")
    elif hi < 1.0:
        verdict = (f"UNDERCONFIDENT: T = {T:.2f} (95% CI {lo:.2f}-{hi:.2f}) is below 1, i.e. "
                   f"probabilities are too cautious.")
    else:
        verdict = (f"NO SIGNIFICANT OVER/UNDER-CONFIDENCE: T = {T:.2f} (95% CI {lo:.2f}-{hi:.2f}) "
                   f"includes 1.")
    res = CalibrationResult(
        n=n, temperature=T, temperature_ci=(lo, hi), logloss_raw=ll_raw, logloss_scaled=ll_scaled,
        mean_confidence=float(conf.mean()), accuracy=float(correct.mean()),
        high_conf=high_conf, per_class=per_class, verdict=verdict,
    )
    plot_reliability(p, p_scaled, y, res, png_path, n_bins)
    return res


def plot_reliability(p, p_scaled, y, res: CalibrationResult, path, n_bins: int = 10) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), gridspec_kw={"height_ratios": [3, 1]})
    for k, name in enumerate(CLASSES):
        yk = (y == k).astype(int)
        ax, hx = axes[0, k], axes[1, k]
        xs, ys, ns = reliability_bins(p[:, k], yk, n_bins)
        xs2, ys2, _ = reliability_bins(p_scaled[:, k], yk, n_bins)
        hi = max(xs.max(), ys.max(), xs2.max(), ys2.max()) * 1.05
        ax.plot([0, hi], [0, hi], "k--", lw=1, label="perfect calibration")
        ax.plot(xs, ys, "o-", color="tab:blue", label="model (out-of-fold)")
        ax.plot(xs2, ys2, "s:", color="tab:orange", label=f"after temperature T={res.temperature:.2f}")
        pc = res.per_class[name]
        ax.set_title(f"{name}\nslope={pc['slope']:.2f}  ECE={pc['ece']:.3f}")
        ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency")
        ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(loc="upper left", fontsize=8)
        hx.hist(p[:, k], bins=30, color="tab:blue", alpha=0.7)
        hx.set_xlabel("predicted probability"); hx.set_ylabel("matches")
    fig.suptitle(f"Reliability curves, walk-forward out-of-fold predictions (n={res.n})\n{res.verdict}",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130)
    plt.close(fig)
