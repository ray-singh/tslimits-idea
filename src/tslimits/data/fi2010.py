"""FI-2010 loading and windowing.

Row/column layout and stock-boundary handling verified against the reference
FI-2010 loaders (2026-08-13):
  - github.com/Jeonghwan-Cheon/lob-deep-learning (loaders/fi2010_loader.py)
  - github.com/zcakhaa/Multi-Horizon-Forecasting-for-Limit-Order-Books (code_gpu/preprocess.py)
Both confirm: `data[:40, :]` = LOB features, `data[-5:, :]` = per-horizon
labels in {1,2,3} for k in {10,20,30,50,100} in that order. Not yet verified:
actual F1 against published numbers (README §3's required sanity check) —
that needs real downloaded data, which isn't in this repo yet.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

N_FEATURES = 40
HORIZONS = (10, 20, 30, 50, 100)
N_STOCKS = 5


def load_fi2010_file(path: str | Path) -> np.ndarray:
    """Load a single FI-2010 z-score-normalized text file.

    Returns array of shape (n_rows, n_timesteps): first 40 rows are LOB
    features, last 5 rows are per-horizon labels.
    """
    return np.loadtxt(str(path))


def split_by_stock(data: np.ndarray, n_stocks: int = N_STOCKS) -> list[np.ndarray]:
    """Split a raw FI-2010 file into its n_stocks column segments.

    FI-2010 files concatenate all stocks column-wise (time axis) into one
    array. Boundaries are detected via the largest jumps in row 0 (first LOB
    feature), following the convention in Jeonghwan-Cheon/lob-deep-learning's
    `__extract_stock__`. Windowing must not cross these boundaries, or a
    window would splice together two unrelated stocks' price levels.
    """
    n_boundaries = n_stocks - 1
    diffs = np.abs(np.diff(data[0], prepend=np.inf))
    boundary_starts = np.sort(np.argsort(diffs)[-(n_boundaries + 1):])
    boundary_starts = np.append(boundary_starts, [data.shape[1]])
    return [
        data[:, boundary_starts[i] : boundary_starts[i + 1]]
        for i in range(len(boundary_starts) - 1)
    ]


def make_windows(
    stock_segment: np.ndarray, window: int, horizon_k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build sliding windows of shape (n_windows, window, n_features) and labels.

    `stock_segment` must be a single contiguous stock's data (see
    `split_by_stock`) — windowing across a stock boundary would produce
    garbage examples. Labels are 0-indexed (0=down, 1=stationary, 2=up).
    """
    features = stock_segment[:N_FEATURES, :].T  # (n_timesteps, n_features)
    horizon_idx = HORIZONS.index(horizon_k)
    labels = stock_segment[-5:, :][horizon_idx].astype(np.int64) - 1  # -> {0, 1, 2}

    n_timesteps = features.shape[0]
    n_windows = n_timesteps - window + 1
    if n_windows <= 0:
        return (
            np.empty((0, window, N_FEATURES), dtype=features.dtype),
            np.empty((0,), dtype=np.int64),
        )
    X = np.lib.stride_tricks.sliding_window_view(features, window, axis=0)
    X = X[:n_windows].transpose(0, 2, 1)  # (n_windows, window, n_features)
    y = labels[window - 1 : window - 1 + n_windows]
    return X, y


def make_windows_all_stocks(
    data: np.ndarray, window: int, horizon_k: int, n_stocks: int = N_STOCKS
) -> tuple[np.ndarray, np.ndarray]:
    """Window each stock segment separately, then concatenate — avoids
    cross-stock-boundary contamination (see `split_by_stock`)."""
    Xs, ys = [], []
    for segment in split_by_stock(data, n_stocks=n_stocks):
        X, y = make_windows(segment, window, horizon_k)
        Xs.append(X)
        ys.append(y)
    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)


def make_windows_all_stocks_train_val(
    data: np.ndarray,
    window: int,
    horizon_k: int,
    val_frac: float,
    n_stocks: int = N_STOCKS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Like `make_windows_all_stocks`, but carves a time-held-out validation
    slice from the *end* of each stock segment before windowing.

    A `window - 1`-column gap is dropped at the train/val boundary so no
    window straddles it (which would leak val-period LOB history into a
    train example or vice versa). Used to fit temperature scaling on data
    disjoint from both training and the test set (README §5's baseline #2
    was previously fit on the test set itself — see run_mc_sweep.py).
    """
    Xs_train, ys_train, Xs_val, ys_val = [], [], [], []
    for segment in split_by_stock(data, n_stocks=n_stocks):
        n = segment.shape[1]
        val_len = int(round(n * val_frac))
        val_start = n - val_len
        train_end = max(0, val_start - (window - 1))
        X_tr, y_tr = make_windows(segment[:, :train_end], window, horizon_k)
        X_val, y_val = make_windows(segment[:, val_start:], window, horizon_k)
        Xs_train.append(X_tr)
        ys_train.append(y_tr)
        Xs_val.append(X_val)
        ys_val.append(y_val)
    return (
        np.concatenate(Xs_train, axis=0),
        np.concatenate(ys_train, axis=0),
        np.concatenate(Xs_val, axis=0),
        np.concatenate(ys_val, axis=0),
    )


class FI2010Dataset(Dataset):
    """Windowed FI-2010 dataset for a single fixed horizon."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Model input convention: (1, window, n_features) — channel-first for conv layers.
        return self.X[idx].unsqueeze(0), self.y[idx]


def build_datasets(
    train_paths: list[str | Path],
    test_paths: list[str | Path],
    window: int,
    horizon_k: int,
) -> tuple[FI2010Dataset, FI2010Dataset]:
    """Build train/test datasets, windowing per-file and per-stock so that no
    window straddles a stock boundary (and, since each file is windowed
    separately, no window straddles a file boundary either)."""

    def _build(paths: list[str | Path]) -> tuple[np.ndarray, np.ndarray]:
        Xs, ys = [], []
        for path in paths:
            data = load_fi2010_file(path)
            X, y = make_windows_all_stocks(data, window, horizon_k)
            Xs.append(X)
            ys.append(y)
        return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)

    X_train, y_train = _build(train_paths)
    X_test, y_test = _build(test_paths)
    return FI2010Dataset(X_train, y_train), FI2010Dataset(X_test, y_test)


def build_datasets_with_val(
    train_paths: list[str | Path],
    test_paths: list[str | Path],
    window: int,
    horizon_k: int,
    val_frac: float = 0.15,
) -> tuple[FI2010Dataset, FI2010Dataset, FI2010Dataset]:
    """Like `build_datasets`, but also carves a validation split out of the
    train files (a time-held-out tail of each stock segment, see
    `make_windows_all_stocks_train_val`) for post-hoc calibration fitting
    (temperature scaling) without leaking the test set into that fit."""
    Xs_train, ys_train, Xs_val, ys_val = [], [], [], []
    for path in train_paths:
        data = load_fi2010_file(path)
        X_tr, y_tr, X_val, y_val = make_windows_all_stocks_train_val(
            data, window, horizon_k, val_frac
        )
        Xs_train.append(X_tr)
        ys_train.append(y_tr)
        Xs_val.append(X_val)
        ys_val.append(y_val)
    train_ds = FI2010Dataset(np.concatenate(Xs_train, axis=0), np.concatenate(ys_train, axis=0))
    val_ds = FI2010Dataset(np.concatenate(Xs_val, axis=0), np.concatenate(ys_val, axis=0))

    Xs_test, ys_test = [], []
    for path in test_paths:
        data = load_fi2010_file(path)
        X, y = make_windows_all_stocks(data, window, horizon_k)
        Xs_test.append(X)
        ys_test.append(y)
    test_ds = FI2010Dataset(np.concatenate(Xs_test, axis=0), np.concatenate(ys_test, axis=0))

    return train_ds, val_ds, test_ds
