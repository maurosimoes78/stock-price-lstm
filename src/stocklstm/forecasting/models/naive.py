"""Honest baselines that any learned model has to beat."""

from __future__ import annotations

import numpy as np

from stocklstm.forecasting.models.base import Forecaster, ReturnForecaster


class DriftForecaster(ReturnForecaster):
    """Random walk with drift: every day moves by the mean training log return.

    In a rising market this always calls "up", so its directional accuracy equals the
    share of up days in the test period, the bar a directional model has to clear.
    """

    name = "drift"

    def __init__(self) -> None:
        self._mu: float | None = None

    def _fit_returns(self, train_returns: np.ndarray) -> None:
        self._mu = float(train_returns.mean())

    def _predict_returns(self, returns: np.ndarray, start: int) -> np.ndarray:
        if self._mu is None:
            raise RuntimeError("model is not fitted")
        return np.full(len(returns) - start, self._mu)


class LastValueForecaster(Forecaster):
    """Random-walk baseline: the next price equals the current one."""

    name = "last_value"

    def _fit(self, train: np.ndarray) -> None:
        return None

    def _predict(self, prices: np.ndarray, start: int) -> np.ndarray:
        return prices[start - 1 : -1]


class MovingAverageForecaster(Forecaster):
    """The next price equals the mean of the last ``window`` prices."""

    def __init__(self, window: int = 5) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self.name = f"moving_average_{window}"

    def _fit(self, train: np.ndarray) -> None:
        return None

    def _predict(self, prices: np.ndarray, start: int) -> np.ndarray:
        if start < self.window:
            raise ValueError("training block shorter than the averaging window")
        cumulative = np.concatenate(([0.0], np.cumsum(prices)))
        ends = np.arange(start, len(prices))
        return (cumulative[ends] - cumulative[ends - self.window]) / self.window
