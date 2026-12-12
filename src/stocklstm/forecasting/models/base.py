"""Forecaster contracts.

Strategy: each model is a ``Forecaster``; evaluation code depends only on this interface.
Template Method: ``Forecaster.forecast`` fixes the protocol (validate -> fit on the
training block only -> one-step-ahead predictions over the test block) and subclasses
fill in ``_fit`` and ``_predict``. ``ReturnForecaster`` is a second template layer for
models that work on log returns and map them back to prices.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Forecaster(ABC):
    """Predicts ``p[t]`` for every test position ``t`` using only ``p[:t]``."""

    name: str = "forecaster"

    def forecast(self, prices: pd.Series, n_train: int) -> pd.Series:
        values = prices.to_numpy(dtype=float)
        if np.isnan(values).any():
            raise ValueError("prices contain NaN")
        if not 1 <= n_train < len(values):
            raise ValueError("n_train must leave at least one test observation")
        self._fit(values[:n_train])
        predictions = np.asarray(self._predict(values, n_train), dtype=float)
        if predictions.shape != (len(values) - n_train,):
            raise RuntimeError(f"{self.name} returned {predictions.shape} predictions")
        return pd.Series(predictions, index=prices.index[n_train:], name=self.name)

    @abstractmethod
    def _fit(self, train: np.ndarray) -> None:
        """Learn from the training block only."""

    @abstractmethod
    def _predict(self, prices: np.ndarray, start: int) -> np.ndarray:
        """Return one prediction per position ``t >= start``, each from ``prices[:t]``."""


class ReturnForecaster(Forecaster):
    """Template for models of daily log returns ``r[i] = log(p[i+1] / p[i])``.

    The price forecast is ``p[t-1] * exp(r_hat[t-1])``, where ``r_hat[t-1]`` may only
    depend on ``r[:t-1]``, i.e. on prices up to ``t-1``.
    """

    def _fit(self, train: np.ndarray) -> None:
        self._fit_returns(np.diff(np.log(train)))

    def _predict(self, prices: np.ndarray, start: int) -> np.ndarray:
        returns = np.diff(np.log(prices))
        predicted = np.asarray(self._predict_returns(returns, start - 1), dtype=float)
        return prices[start - 1 : -1] * np.exp(predicted)

    @abstractmethod
    def _fit_returns(self, train_returns: np.ndarray) -> None: ...

    @abstractmethod
    def _predict_returns(self, returns: np.ndarray, start: int) -> np.ndarray:
        """One prediction per return index ``i >= start``, each from ``returns[:i]``."""
