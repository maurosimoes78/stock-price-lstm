"""ARIMA on daily log returns (statsmodels)."""

from __future__ import annotations

import warnings

import numpy as np

from stocklstm.forecasting.models.base import ReturnForecaster


class ArimaForecaster(ReturnForecaster):
    """ARIMA(p, d, q) with a constant, fitted on training returns only.

    Test predictions re-run the Kalman filter over the full return series with the
    parameters frozen, so each one-step forecast conditions only on earlier returns.
    """

    def __init__(self, order: tuple[int, int, int] = (1, 0, 1)) -> None:
        self.order = tuple(order)
        self.name = "arima_" + "".join(str(o) for o in self.order)
        self._result = None

    def _fit_returns(self, train_returns: np.ndarray) -> None:
        from statsmodels.tsa.arima.model import ARIMA

        trend = "c" if self.order[1] == 0 else "n"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._result = ARIMA(train_returns, order=self.order, trend=trend).fit()

    def _predict_returns(self, returns: np.ndarray, start: int) -> np.ndarray:
        if self._result is None:
            raise RuntimeError("model is not fitted")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            applied = self._result.apply(returns)
            prediction = applied.get_prediction(start=start, end=len(returns) - 1)
        return np.asarray(prediction.predicted_mean)
