import numpy as np

from tslimits.calibration.metrics import (
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
)


def test_ece_is_zero_for_perfectly_calibrated_confident_correct_predictions():
    probs = np.array([[0.0, 0.0, 1.0]] * 10)
    labels = np.array([2] * 10)
    assert expected_calibration_error(probs, labels, n_bins=10) == 0.0


def test_ece_is_nonzero_for_overconfident_wrong_predictions():
    probs = np.array([[0.0, 0.0, 1.0]] * 10)
    labels = np.array([0] * 10)
    ece = expected_calibration_error(probs, labels, n_bins=10)
    assert ece > 0.9  # fully confident, fully wrong -> ECE close to 1


def test_brier_score_zero_for_perfect_one_hot_predictions():
    probs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    labels = np.array([0, 1])
    assert brier_score(probs, labels) == 0.0


def test_brier_score_matches_hand_computation():
    probs = np.array([[0.5, 0.5, 0.0]])
    labels = np.array([0])
    # one-hot = [1,0,0]; squared errors = [0.25, 0.25, 0.0] -> sum = 0.5
    assert np.isclose(brier_score(probs, labels), 0.5)


def test_nll_matches_hand_computation():
    probs = np.array([[0.5, 0.25, 0.25]])
    labels = np.array([0])
    expected = -np.log(0.5)
    assert np.isclose(negative_log_likelihood(probs, labels), expected)


def test_nll_penalizes_confident_wrong_predictions_heavily():
    probs = np.array([[0.99, 0.005, 0.005]])
    labels = np.array([2])
    assert negative_log_likelihood(probs, labels) > 5.0
