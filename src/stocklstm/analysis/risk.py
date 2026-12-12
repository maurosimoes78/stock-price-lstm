"""Risk metrics computed from daily prices.

All annualised figures assume 252 trading days per year.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from stocklstm.analysis.returns import daily_returns

TRADING_DAYS = 252


def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def annualized_return(returns: pd.Series) -> float:
    """Geometric (CAGR-style) annualised return."""
    growth = float((1.0 + returns).prod())
    return growth ** (TRADING_DAYS / len(returns)) - 1.0


def drawdown(close: pd.Series) -> pd.Series:
    """Fractional distance below the running peak (0 at a new high, negative otherwise)."""
    return close / close.cummax() - 1.0


def max_drawdown(close: pd.Series) -> float:
    return float(drawdown(close).min())


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Annualised Sharpe ratio of daily returns against a constant annual risk-free rate."""
    excess = returns - risk_free_rate / TRADING_DAYS
    std = excess.std(ddof=1)
    if std == 0 or np.isnan(std):
        return float("nan")
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))


def historical_var(returns: pd.Series, level: float = 0.95) -> float:
    """One-day historical Value at Risk, reported as a positive loss fraction."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    return float(-np.quantile(returns.to_numpy(), 1.0 - level))


def historical_cvar(returns: pd.Series, level: float = 0.95) -> float:
    """Expected shortfall: mean loss on the days beyond the historical VaR."""
    var = historical_var(returns, level)
    tail = returns[returns <= -var]
    return float(-tail.mean())


@dataclass(frozen=True)
class RiskReport:
    ticker: str
    annual_return: float
    annual_volatility: float
    sharpe: float
    max_drawdown: float
    var_95: float
    cvar_95: float

    def as_dict(self) -> dict[str, float | str]:
        return asdict(self)


def risk_report(close: pd.DataFrame, risk_free_rate: float = 0.0) -> pd.DataFrame:
    """One row of risk metrics per ticker."""
    rets = daily_returns(close)
    rows = [
        RiskReport(
            ticker=ticker,
            annual_return=annualized_return(rets[ticker]),
            annual_volatility=annualized_volatility(rets[ticker]),
            sharpe=sharpe_ratio(rets[ticker], risk_free_rate),
            max_drawdown=max_drawdown(close[ticker]),
            var_95=historical_var(rets[ticker]),
            cvar_95=historical_cvar(rets[ticker]),
        ).as_dict()
        for ticker in close.columns
    ]
    return pd.DataFrame(rows).set_index("ticker")
