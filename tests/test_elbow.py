import numpy as np

from tslimits.analysis.elbow import bootstrap_ci, find_elbow_point, fit_elbow_curve


def test_fit_elbow_curve_recovers_known_parameters():
    a_true, b_true = 0.05, 0.3
    S = np.array([1, 2, 4, 8, 16, 32], dtype=float)
    ece = a_true + b_true / S  # noiseless saturating curve
    a_fit, b_fit = fit_elbow_curve(S, ece)
    assert np.isclose(a_fit, a_true, atol=1e-3)
    assert np.isclose(b_fit, b_true, atol=1e-3)


def test_fit_elbow_curve_ignores_S_zero():
    # S=0 (1/S undefined) must be excluded from the fit domain without erroring.
    S = np.array([0, 1, 2, 4, 8], dtype=float)
    ece = np.array([0.3, 0.35, 0.2, 0.12, 0.08])
    a, b = fit_elbow_curve(S, ece)
    assert np.isfinite(a) and np.isfinite(b)


def test_find_elbow_point_detects_mid_sweep_plateau():
    S = np.array([0, 1, 2, 4, 8, 16, 32], dtype=float)
    latency = np.array([0.5, 0.6, 0.8, 1.2, 2.0, 3.6, 7.0])
    ece = np.array([0.30, 0.29, 0.15, 0.09, 0.071, 0.070, 0.0699])  # saturates by S=8
    elbow = find_elbow_point(S, ece, latency, marginal_gain_threshold=0.001)
    assert elbow["elbow_S"] == 8.0


def test_find_elbow_point_falls_back_to_zero_when_already_flat():
    S = np.array([0, 1, 2, 4, 8, 16, 32], dtype=float)
    latency = np.array([0.5, 0.6, 0.8, 1.2, 2.0, 3.6, 7.0])
    ece = np.full_like(S, 0.07)  # flat everywhere, nothing to gain from more samples
    elbow = find_elbow_point(S, ece, latency, marginal_gain_threshold=0.001)
    assert elbow["elbow_S"] == 0.0


def test_bootstrap_ci_mean_within_interval_and_interval_shrinks_with_n():
    rng = np.random.default_rng(0)
    small = rng.normal(0.8, 0.05, size=20)
    large = rng.normal(0.8, 0.05, size=2000)

    mean_small, lo_small, hi_small = bootstrap_ci(small, n_boot=500, seed=1)
    mean_large, lo_large, hi_large = bootstrap_ci(large, n_boot=500, seed=1)

    assert lo_small <= mean_small <= hi_small
    assert lo_large <= mean_large <= hi_large
    assert (hi_large - lo_large) < (hi_small - lo_small)
