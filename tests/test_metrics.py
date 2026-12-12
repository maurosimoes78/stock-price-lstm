import math

import numpy as np
import pytest

from stocklstm.forecasting.metrics import directional_accuracy, mae, mape, rmse


def test_error_metrics_on_known_values():
    actual = [100.0, 200.0, 300.0]
    predicted = [110.0, 190.0, 300.0]
    assert rmse(actual, predicted) == pytest.approx(math.sqrt(200 / 3))
    assert mae(actual, predicted) == pytest.approx(20 / 3)
    assert mape(actual, predicted) == pytest.approx((10 + 5 + 0) / 3)


def test_perfect_forecast_has_zero_error():
    a = np.array([1.0, 2.0, 3.0])
    assert rmse(a, a) == mae(a, a) == mape(a, a) == 0.0


def test_directional_accuracy_counts_sign_agreement():
    previous = [10.0, 10.0, 10.0, 10.0]
    actual = [11.0, 9.0, 11.0, 9.0]
    predicted = [12.0, 9.5, 9.0, 9.9]  # right, right, wrong, right
    assert directional_accuracy(previous, actual, predicted) == pytest.approx(0.75)


def test_directional_accuracy_skips_no_move_forecasts():
    previous = [10.0, 10.0, 10.0]
    actual = [11.0, 9.0, 11.0]
    predicted = [10.0, 9.0, 12.0]  # no call, right, right
    assert directional_accuracy(previous, actual, predicted) == pytest.approx(1.0)
    assert math.isnan(directional_accuracy(previous, actual, previous))


def test_shape_mismatch_and_zero_actuals_raise():
    with pytest.raises(ValueError):
        rmse([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        mape([0.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        mae([], [])
