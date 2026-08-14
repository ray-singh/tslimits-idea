"""Calibration metrics: ECE, multi-class Brier score, NLL, reliability diagram data.

`probs` is always (n_samples, n_classes), already softmax-normalized.
`labels` is (n_samples,) of integer class indices.
"""
from __future__ import annotations

import numpy as np


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """Top-label ECE with equal-width confidence bins."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (confidences > lo) & (confidences <= hi)
        if lo == 0.0:
            in_bin |= confidences == 0.0
        bin_size = in_bin.sum()
        if bin_size == 0:
            continue
        bin_acc = accuracies[in_bin].mean()
        bin_conf = confidences[in_bin].mean()
        ece += (bin_size / n) * abs(bin_acc - bin_conf)
    return float(ece)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score: mean squared error vs. one-hot labels."""
    n_classes = probs.shape[1]
    one_hot = np.eye(n_classes)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def negative_log_likelihood(
    probs: np.ndarray, labels: np.ndarray, eps: float = 1e-12
) -> float:
    """Mean NLL of the true class under the predicted distribution."""
    true_class_probs = probs[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.clip(true_class_probs, eps, 1.0))))


def reliability_diagram_data(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> dict[str, np.ndarray]:
    """Bin-level (confidence, accuracy, count) for plotting a reliability diagram."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confidence = np.zeros(n_bins)
    bin_accuracy = np.zeros(n_bins)
    bin_count = np.zeros(n_bins, dtype=np.int64)

    for i, (lo, hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
        in_bin = (confidences > lo) & (confidences <= hi)
        if lo == 0.0:
            in_bin |= confidences == 0.0
        count = in_bin.sum()
        bin_count[i] = count
        if count > 0:
            bin_confidence[i] = confidences[in_bin].mean()
            bin_accuracy[i] = accuracies[in_bin].mean()

    return {
        "bin_edges": bin_edges,
        "bin_confidence": bin_confidence,
        "bin_accuracy": bin_accuracy,
        "bin_count": bin_count,
    }


def calibration_report(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> dict[str, float]:
    return {
        "ece": expected_calibration_error(probs, labels, n_bins),
        "brier": brier_score(probs, labels),
        "nll": negative_log_likelihood(probs, labels),
    }


def bootstrap_calibration_report(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Bootstrap CIs for accuracy and ECE of a single config (README §7).

    Resamples (prob, label) pairs together with replacement. ECE can't be
    bootstrapped as a per-example mean like accuracy can — bin membership
    depends on the whole resampled sample, not a fixed per-example value —
    so each bootstrap draw recomputes ECE from scratch on the resampled set.

    NOTE: comparing two independent CIs from this function (e.g. S=0 vs
    S=32) understates statistical power when both come from the same model
    evaluated on the same test set — use `bootstrap_paired_diff` for that
    comparison instead, which resamples the same indices for both configs
    and directly bounds their difference.
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    accs = np.empty(n_boot)
    eces = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        p, l = probs[idx], labels[idx]
        accs[i] = (p.argmax(axis=1) == l).mean()
        eces[i] = expected_calibration_error(p, l, n_bins=n_bins)

    alpha = (1 - ci) / 2

    def summarize(arr: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(arr.mean()),
            "lower": float(np.percentile(arr, 100 * alpha)),
            "upper": float(np.percentile(arr, 100 * (1 - alpha))),
        }

    return {"accuracy": summarize(accs), "ece": summarize(eces)}


def bootstrap_paired_diff(
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """CI on ECE(b) - ECE(a) for two configs evaluated on the same test set
    (e.g. S=0 vs S=32, or S=0 vs temperature scaling).

    Resamples the same indices for both `probs_a` and `probs_b` each draw,
    so shared test-set sampling noise cancels out of the difference — this
    is a much more powerful test than comparing two independent CIs from
    `bootstrap_calibration_report`, since both configs share the same model
    and the same underlying examples.
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        l = labels[idx]
        ece_a = expected_calibration_error(probs_a[idx], l, n_bins=n_bins)
        ece_b = expected_calibration_error(probs_b[idx], l, n_bins=n_bins)
        diffs[i] = ece_b - ece_a

    alpha = (1 - ci) / 2
    return {
        "mean": float(diffs.mean()),
        "lower": float(np.percentile(diffs, 100 * alpha)),
        "upper": float(np.percentile(diffs, 100 * (1 - alpha))),
    }
