"""Walk-forward evaluation of several forecasters on the same chronological split."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from stocklstm.forecasting.metrics import directional_accuracy, mae, mape, rmse
from stocklstm.forecasting.models.base import Forecaster
from stocklstm.forecasting.windowing import TemporalSplit


@dataclass(frozen=True)
class Evaluation:
    """Predictions (test dates x models, plus ``actual`` and ``previous``) and metrics."""

    predictions: pd.DataFrame
    metrics: pd.DataFrame


def score(previous: pd.Series, actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    return {
        "rmse": rmse(actual, predicted),
        "mae": mae(actual, predicted),
        "mape_pct": mape(actual, predicted),
        "directional_accuracy": directional_accuracy(previous, actual, predicted),
        # Diagnostic: a model that almost always calls "up" just mirrors the market drift.
        "up_call_share": float((predicted > previous).mean()),
    }


def evaluate(prices: pd.Series, forecasters: list[Forecaster], split: TemporalSplit) -> Evaluation:
    """Fit each model on the training block and score its one-step test forecasts."""
    prices = prices.dropna()
    n_train = split.n_train(len(prices))
    frame = pd.DataFrame(
        {"previous": prices.shift(1).iloc[n_train:], "actual": prices.iloc[n_train:]}
    )
    for model in forecasters:
        frame[model.name] = model.forecast(prices, n_train)
    metrics = pd.DataFrame(
        {m.name: score(frame["previous"], frame["actual"], frame[m.name]) for m in forecasters}
    ).T
    metrics.index.name = "model"
    return Evaluation(predictions=frame, metrics=metrics)
