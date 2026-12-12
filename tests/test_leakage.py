"""No model may use information from the future.

For every forecaster, perturbing the prices after position ``k`` must leave every
prediction for positions ``<= k`` unchanged, and the fitted state must depend only on
the training block.
"""

import numpy as np
import pandas as pd
import pytest

from stocklstm.forecasting.factory import ForecasterFactory

N_TRAIN = 480
TINY_LSTM = {"epochs": 2, "lookback": 10, "hidden_size": 8, "batch_size": 32}


def _model(name):
    params = TINY_LSTM if name == "lstm" else {}
    return ForecasterFactory().create(name, **params)


def _perturb_after(prices: pd.Series, k: int) -> pd.Series:
    shocked = prices.copy()
    shocked.iloc[k + 1 :] *= np.linspace(1.5, 0.5, len(prices) - k - 1)
    return shocked


@pytest.mark.parametrize("name", ForecasterFactory().names)
def test_predictions_ignore_future_prices(name, random_walk):
    k = N_TRAIN + 40
    base = _model(name).forecast(random_walk, N_TRAIN)
    shocked = _model(name).forecast(_perturb_after(random_walk, k), N_TRAIN)
    upto = base.index <= random_walk.index[k]
    np.testing.assert_allclose(base[upto], shocked[upto], rtol=1e-9)
    assert not np.allclose(base[~upto], shocked[~upto]), "test block was not perturbed"


@pytest.mark.parametrize("name", ForecasterFactory().names)
def test_fit_ignores_the_test_block(name, random_walk):
    """Changing only test prices must not change the prediction of the first test day."""
    base = _model(name).forecast(random_walk, N_TRAIN)
    shocked = _model(name).forecast(_perturb_after(random_walk, N_TRAIN - 1), N_TRAIN)
    assert base.iloc[0] == pytest.approx(shocked.iloc[0], rel=1e-9)


def test_lstm_scaler_is_fitted_on_training_returns_only(random_walk):
    model = _model("lstm")
    model.forecast(random_walk, N_TRAIN)
    train_returns = np.diff(np.log(random_walk.to_numpy()[:N_TRAIN]))
    assert model.scaler.mean_ == pytest.approx(train_returns.mean())
    assert model.scaler.std_ == pytest.approx(train_returns.std())


def test_predictions_are_aligned_to_test_dates(random_walk):
    preds = _model("last_value").forecast(random_walk, N_TRAIN)
    assert preds.index.equals(random_walk.index[N_TRAIN:])
    np.testing.assert_array_equal(preds.to_numpy(), random_walk.to_numpy()[N_TRAIN - 1 : -1])


def test_moving_average_uses_previous_window(random_walk):
    preds = _model("moving_average").forecast(random_walk, N_TRAIN)
    expected = random_walk.iloc[N_TRAIN - 5 : N_TRAIN].mean()
    assert preds.iloc[0] == pytest.approx(expected)


def test_drift_predicts_the_mean_training_return(random_walk):
    preds = _model("drift").forecast(random_walk, N_TRAIN)
    mu = np.diff(np.log(random_walk.to_numpy()[:N_TRAIN])).mean()
    expected = random_walk.to_numpy()[N_TRAIN - 1 : -1] * np.exp(mu)
    np.testing.assert_allclose(preds.to_numpy(), expected)


def test_lstm_training_is_reproducible(random_walk):
    first = _model("lstm").forecast(random_walk, N_TRAIN)
    second = _model("lstm").forecast(random_walk, N_TRAIN)
    np.testing.assert_allclose(first, second)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        ForecasterFactory().create("prophet")
