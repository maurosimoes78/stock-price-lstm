"""Sliding windows, chronological split and a train-only scaler."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def make_windows(series: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """Turn a 1-D series into supervised pairs.

    ``X[i] = series[i : i + lookback]`` and ``y[i] = series[i + lookback]``, so every
    target lies strictly after the inputs that predict it.
    """
    series = np.asarray(series, dtype=float)
    if series.ndim != 1:
        raise ValueError("series must be one-dimensional")
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    n = len(series) - lookback
    if n < 1:
        raise ValueError(f"series of length {len(series)} too short for lookback={lookback}")
    x = np.lib.stride_tricks.sliding_window_view(series, lookback)[:n].copy()
    y = series[lookback:].copy()
    return x, y


@dataclass(frozen=True)
class TemporalSplit:
    """Chronological train/test split. Never shuffles: the test block is the most recent."""

    train_fraction: float = 0.8

    def __post_init__(self) -> None:
        if not 0.0 < self.train_fraction < 1.0:
            raise ValueError("train_fraction must be in (0, 1)")

    def n_train(self, n_obs: int) -> int:
        n_train = int(n_obs * self.train_fraction)
        if n_train < 1 or n_train >= n_obs:
            raise ValueError(f"cannot split {n_obs} observations with {self.train_fraction}")
        return n_train


class StandardScaler1D:
    """Mean/std scaler for a 1-D series; ``fit`` must only ever see training data."""

    def __init__(self) -> None:
        self.mean_: float | None = None
        self.std_: float | None = None

    def fit(self, values: np.ndarray) -> StandardScaler1D:
        values = np.asarray(values, dtype=float)
        self.mean_ = float(values.mean())
        std = float(values.std())
        self.std_ = std if std > 0 else 1.0
        return self

    def _check(self) -> tuple[float, float]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("scaler is not fitted")
        return self.mean_, self.std_

    def transform(self, values: np.ndarray) -> np.ndarray:
        mean, std = self._check()
        return (np.asarray(values, dtype=float) - mean) / std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        mean, std = self._check()
        return np.asarray(values, dtype=float) * std + mean
