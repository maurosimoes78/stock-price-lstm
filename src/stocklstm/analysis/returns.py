"""Return and trend transforms on price frames (dates x tickers)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns ``p_t / p_{t-1} - 1`` (first row dropped)."""
    return close.pct_change().iloc[1:]


def log_returns(close: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Daily log returns ``log(p_t / p_{t-1})`` (first row dropped)."""
    return np.log(close / close.shift(1)).iloc[1:]


def moving_averages(close: pd.Series, windows: tuple[int, ...] = (20, 50, 200)) -> pd.DataFrame:
    """Price together with its simple moving averages, one column per window."""
    frame = {"close": close}
    frame.update({f"sma_{w}": close.rolling(w).mean() for w in windows})
    return pd.DataFrame(frame)
