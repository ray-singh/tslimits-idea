import numpy as np
import pytest

from tslimits.data.fi2010 import make_windows_all_stocks, split_by_stock


def _make_synthetic_multistock(n_stocks=5, timesteps_per_stock=200, seed=0):
    rng = np.random.default_rng(seed)
    segments = []
    for stock_id in range(n_stocks):
        seg = rng.normal(loc=0.0, scale=0.01, size=(45, timesteps_per_stock))
        seg[0] += stock_id * 50  # large level shift in row 0 marks a stock boundary
        seg[40:45] = rng.integers(1, 4, size=(5, timesteps_per_stock))
        segments.append(seg)
    return np.concatenate(segments, axis=1), timesteps_per_stock


def test_split_by_stock_recovers_exact_segment_boundaries():
    data, per_stock_len = _make_synthetic_multistock()
    segments = split_by_stock(data, n_stocks=5)
    assert len(segments) == 5
    for i, seg in enumerate(segments):
        assert seg.shape[1] == per_stock_len
        assert np.isclose(seg[0].mean(), i * 50, atol=1.0)


def test_windowing_does_not_cross_stock_boundaries():
    data, per_stock_len = _make_synthetic_multistock()
    window = 100
    X, y = make_windows_all_stocks(data, window=window, horizon_k=10, n_stocks=5)
    expected_per_stock = per_stock_len - window + 1
    assert X.shape[0] == 5 * expected_per_stock
    assert X.shape[1:] == (window, 40)
    assert y.shape[0] == X.shape[0]


def test_windowing_naive_full_slide_would_overcount():
    # Sanity check that the boundary-aware count is strictly less than a naive
    # slide across the whole concatenated array would give — i.e. the fix in
    # make_windows_all_stocks is actually doing something.
    data, per_stock_len = _make_synthetic_multistock()
    window = 100
    X, _ = make_windows_all_stocks(data, window=window, horizon_k=10, n_stocks=5)
    naive_count = data.shape[1] - window + 1
    assert X.shape[0] < naive_count


def test_labels_are_zero_indexed_in_valid_range():
    data, _ = _make_synthetic_multistock()
    _, y = make_windows_all_stocks(data, window=100, horizon_k=10, n_stocks=5)
    assert y.min() >= 0
    assert y.max() <= 2


@pytest.mark.parametrize("horizon_k", [10, 20, 30, 50, 100])
def test_all_horizons_are_indexable(horizon_k):
    data, _ = _make_synthetic_multistock()
    X, y = make_windows_all_stocks(data, window=100, horizon_k=horizon_k, n_stocks=5)
    assert len(X) == len(y)
    assert len(X) > 0
