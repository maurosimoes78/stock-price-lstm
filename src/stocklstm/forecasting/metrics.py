"""Forecast error metrics on aligned price series."""

from __future__ import annotations

import numpy as np


def _arrays(actual, predicted) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if a.shape != p.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {p.shape}")
    if a.size == 0:
        raise ValueError("empty input")
    return a, p


def rmse(actual, predicted) -> float:
    a, p = _arrays(actual, predicted)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def mae(actual, predicted) -> float:
    a, p = _arrays(actual, predicted)
    return float(np.mean(np.abs(a - p)))


def mape(actual, predicted) -> float:
    """Mean absolute percentage error, in percent. Prices are strictly positive."""
    a, p = _arrays(actual, predicted)
    if np.any(a == 0):
        raise ValueError("MAPE is undefined when an actual value is zero")
    return float(np.mean(np.abs((a - p) / a)) * 100.0)


def directional_accuracy(previous, actual, predicted) -> float:
    """Share of days where the predicted move from ``previous`` has the actual move's sign.

    Days where the forecast predicts no move (e.g. the last-value baseline) carry no
    directional call and are excluded; if no day has a call the result is NaN.
    """
    prev, a = _arrays(previous, actual)
    _, p = _arrays(previous, predicted)
    pred_move = np.sign(p - prev)
    true_move = np.sign(a - prev)
    called = pred_move != 0
    if not called.any():
        return float("nan")
    return float(np.mean(pred_move[called] == true_move[called]))
