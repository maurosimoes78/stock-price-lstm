import numpy as np
import pandas as pd
import pytest

from stocklstm.cli import main
from stocklstm.forecasting.backtest import backtest, strategy_returns


def test_strategy_holds_only_on_predicted_up_days():
    previous = pd.Series([100.0, 100.0, 100.0])
    actual = pd.Series([110.0, 90.0, 105.0])
    predicted = pd.Series([101.0, 99.0, 101.0])  # long, flat, long
    rets = strategy_returns(previous, actual, predicted, cost_bps=0.0)
    np.testing.assert_allclose(rets, [0.10, 0.0, 0.05])


def test_trading_costs_are_charged_on_position_changes():
    previous = pd.Series([100.0, 100.0, 100.0])
    actual = previous.copy()
    predicted = pd.Series([101.0, 99.0, 101.0])
    rets = strategy_returns(previous, actual, predicted, cost_bps=10.0)
    np.testing.assert_allclose(rets, [-0.001, -0.001, -0.001])


def test_backtest_table_includes_buy_and_hold():
    frame = pd.DataFrame(
        {"previous": [100.0, 101.0, 102.0], "actual": [101.0, 102.0, 101.0], "m": [102.0] * 3}
    )
    table = backtest(frame, ["m"], cost_bps=0.0)
    assert list(table.index) == ["buy_and_hold", "m"]
    assert table.loc["buy_and_hold", "total_return"] == pytest.approx(0.01)


def test_cli_run_end_to_end_on_snapshot(tmp_path, snapshot_path, capsys):
    out = tmp_path / "out"
    code = main(
        [
            "run",
            "--csv",
            str(snapshot_path),
            "--tickers",
            "AAPL",
            "--start",
            "2023-01-01",
            "--end",
            "2025-01-01",
            "--epochs",
            "2",
            "--lookback",
            "10",
            "--output",
            str(out),
        ]
    )
    assert code == 0
    metrics = pd.read_csv(out / "forecast_metrics.csv")
    expected = {"last_value", "drift", "moving_average_5", "arima_101", "lstm"}
    assert set(metrics["model"]) == expected
    assert metrics[["rmse", "mae", "mape_pct"]].notna().all().all()
    assert (out / "backtest.csv").exists()
    assert (out / "risk.csv").exists()
    assert (out / "figures" / "forecast_AAPL.png").exists()
    assert "summary.md" in capsys.readouterr().out
