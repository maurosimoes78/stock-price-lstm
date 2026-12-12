"""Factory: builds forecasters by name so the CLI and pipeline never import concrete models."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from stocklstm.forecasting.models.base import Forecaster

Builder = Callable[..., Forecaster]


def _last_value(**_: Any) -> Forecaster:
    from stocklstm.forecasting.models.naive import LastValueForecaster

    return LastValueForecaster()


def _drift(**_: Any) -> Forecaster:
    from stocklstm.forecasting.models.naive import DriftForecaster

    return DriftForecaster()


def _moving_average(window: int = 5, **_: Any) -> Forecaster:
    from stocklstm.forecasting.models.naive import MovingAverageForecaster

    return MovingAverageForecaster(window)


def _arima(order: tuple[int, int, int] = (1, 0, 1), **_: Any) -> Forecaster:
    from stocklstm.forecasting.models.arima import ArimaForecaster

    return ArimaForecaster(order)


def _lstm(**params: Any) -> Forecaster:
    from dataclasses import fields

    from stocklstm.forecasting.models.lstm import LstmConfig, LstmForecaster

    known = {f.name for f in fields(LstmConfig)}
    return LstmForecaster(LstmConfig(**{k: v for k, v in params.items() if k in known}))


class ForecasterFactory:
    """Registry-based Factory; new models are added with ``register`` (open/closed)."""

    def __init__(self) -> None:
        self._builders: dict[str, Builder] = {
            "last_value": _last_value,
            "drift": _drift,
            "moving_average": _moving_average,
            "arima": _arima,
            "lstm": _lstm,
        }

    @property
    def names(self) -> list[str]:
        return list(self._builders)

    def register(self, name: str, builder: Builder) -> None:
        self._builders[name] = builder

    def create(self, name: str, **params: Any) -> Forecaster:
        try:
            builder = self._builders[name]
        except KeyError:
            raise ValueError(f"unknown model {name!r}; choose from {self.names}") from None
        return builder(**params)
