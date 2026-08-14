"""Elbow detection and bootstrap CIs per README §7.

Fits a saturating curve ECE(S) ~= a + b/S to the MC-sample sweep and finds
the point where marginal calibration gain per unit latency drops below a
threshold — this is the "sub-millisecond" headline claim.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit


def _saturating_curve(S: np.ndarray, a: float, b: float) -> np.ndarray:
    # S=0 (deterministic) is excluded from the fit domain — 1/S is undefined there.
    return a + b / S


def fit_elbow_curve(
    S_values: np.ndarray, ece_values: np.ndarray
) -> tuple[float, float]:
    """Fit ECE ~= a + b/S over S>0 points. Returns (a, b)."""
    mask = S_values > 0
    S = S_values[mask].astype(np.float64)
    ece = ece_values[mask].astype(np.float64)
    (a, b), _ = curve_fit(_saturating_curve, S, ece, p0=[ece.min(), 1.0])
    return float(a), float(b)


def find_elbow_point(
    S_values: np.ndarray,
    ece_values: np.ndarray,
    latency_values: np.ndarray,
    marginal_gain_threshold: float = 0.001,
) -> dict[str, float]:
    """Identify the smallest S (and its latency) below which cutting S further
    causes calibration error to rise sharply.

    Walks the sweep from high S to low S and finds where the marginal ECE
    increase per unit latency saved exceeds `marginal_gain_threshold`
    (in ECE units per ms). Everything below that point is "the elbow."
    """
    order = np.argsort(S_values)
    S = S_values[order]
    ece = ece_values[order]
    latency = latency_values[order]

    elbow_idx = 0  # default: no elbow found, whole sweep is "sharp"
    for i in range(len(S) - 1, 0, -1):
        d_ece = ece[i - 1] - ece[i]
        d_latency = latency[i] - latency[i - 1]
        if d_latency <= 0:
            continue
        marginal = d_ece / d_latency
        if marginal > marginal_gain_threshold:
            elbow_idx = i
            break

    return {
        "elbow_S": float(S[elbow_idx]),
        "elbow_latency_ms": float(latency[elbow_idx]),
        "elbow_ece": float(ece[elbow_idx]),
    }


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 1000, ci: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Bootstrap CI on the mean of `values`. Returns (mean, lower, upper)."""
    rng = np.random.default_rng(seed)
    n = len(values)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(values, size=n, replace=True)
        boot_means[i] = sample.mean()
    alpha = (1 - ci) / 2
    lower = float(np.percentile(boot_means, 100 * alpha))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha)))
    return float(values.mean()), lower, upper


def bootstrap_metric_by_sample_count(
    per_example_correct: dict[int, np.ndarray],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[int, tuple[float, float, float]]:
    """Bootstrap accuracy CIs per S value, to confirm accuracy plateaus while
    calibration keeps moving (README §7's core dissociation finding).

    `per_example_correct` maps S -> boolean/0-1 array of per-example correctness.
    """
    return {
        S: bootstrap_ci(correct.astype(np.float64), n_boot=n_boot, ci=ci, seed=seed)
        for S, correct in per_example_correct.items()
    }
