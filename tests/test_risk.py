import numpy as np
import pandas as pd
import pytest

from stocklstm.analysis.returns import daily_returns, log_returns, moving_averages
from stocklstm.analysis.risk import (
    TRADING_DAYS,
    annualized_volatility,
    drawdown,
    historical_cvar,
    historical_var,
    max_drawdown,
    risk_report,
    sharpe_ratio,
)


def test_returns_and_moving_averages():
    close = pd.DataFrame({"A": [100.0, 110.0, 99.0]})
    np.testing.assert_allclose(daily_returns(close)["A"], [0.1, -0.1])
    np.testing.assert_allclose(log_returns(close)["A"], np.log([1.1, 0.9]))
    ma = moving_averages(pd.Series([1.0, 2.0, 3.0, 4.0]), windows=(2,))
    np.testing.assert_allclose(ma["sma_2"].iloc[1:], [1.5, 2.5, 3.5])


def test_drawdown_and_max_drawdown():
    close = pd.Series([100.0, 120.0, 90.0, 130.0, 65.0])
    np.testing.assert_allclose(drawdown(close), [0, 0, -0.25, 0, -0.5])
    assert max_drawdown(close) == pytest.approx(-0.5)


def test_historical_var_and_cvar_on_uniform_losses():
    returns = pd.Series(np.linspace(-0.10, 0.09, 20))  # -10% .. +9% in 1% steps
    var = historical_var(returns, 0.95)
    assert var == pytest.approx(-np.quantile(returns, 0.05))
    assert historical_cvar(returns, 0.95) >= var
    with pytest.raises(ValueError):
        historical_var(returns, 1.0)


def test_sharpe_and_volatility_scale_with_trading_days():
    returns = pd.Series([0.01, -0.005, 0.002, 0.004])
    assert annualized_volatility(returns) == pytest.approx(returns.std() * np.sqrt(TRADING_DAYS))
    expected = returns.mean() / returns.std() * np.sqrt(TRADING_DAYS)
    assert sharpe_ratio(returns) == pytest.approx(expected)
    assert np.isnan(sharpe_ratio(pd.Series([0.01, 0.01, 0.01])))


def test_risk_report_has_one_row_per_ticker(snapshot_path):
    from stocklstm.data.panel import PricePanel

    close = PricePanel.load_csv(snapshot_path).close
    report = risk_report(close)
    assert list(report.index) == list(close.columns)
    assert (report["annual_volatility"] > 0).all()
    assert (report["max_drawdown"] <= 0).all()
    assert (report["var_95"] > 0).all()
