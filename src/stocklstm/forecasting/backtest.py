"""Long/flat backtest driven by a model's predicted direction, against buy-and-hold."""

from __future__ import annotations

import pandas as pd

from stocklstm.analysis.risk import annualized_return, annualized_volatility, sharpe_ratio


def strategy_returns(
    previous: pd.Series, actual: pd.Series, predicted: pd.Series, cost_bps: float = 5.0
) -> pd.Series:
    """Hold the stock on day ``t`` only when the forecast made at ``t-1`` points up.

    The position is decided from information available at the previous close, and every
    change of position pays ``cost_bps`` basis points.
    """
    position = (predicted > previous).astype(float)
    market = actual / previous - 1.0
    trades = position.diff().abs().fillna(position.iloc[0])
    return position * market - trades * cost_bps / 10_000.0


def _summary(returns: pd.Series) -> dict[str, float]:
    equity = (1.0 + returns).cumprod()
    return {
        "total_return": float(equity.iloc[-1] - 1.0),
        "annual_return": annualized_return(returns),
        "annual_volatility": annualized_volatility(returns),
        "sharpe": sharpe_ratio(returns),
        "max_drawdown": float((equity / equity.cummax() - 1.0).min()),
    }


def backtest(predictions: pd.DataFrame, models: list[str], cost_bps: float = 5.0) -> pd.DataFrame:
    """One row per model plus ``buy_and_hold`` on the test period."""
    prev, actual = predictions["previous"], predictions["actual"]
    rows = {"buy_and_hold": _summary(actual / prev - 1.0)}
    for name in models:
        rows[name] = _summary(strategy_returns(prev, actual, predictions[name], cost_bps))
    table = pd.DataFrame(rows).T
    table.index.name = "strategy"
    return table
