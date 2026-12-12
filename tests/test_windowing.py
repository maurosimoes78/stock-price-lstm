import numpy as np
import pytest

from stocklstm.forecasting.windowing import StandardScaler1D, TemporalSplit, make_windows


def test_windows_pair_inputs_with_the_next_value():
    x, y = make_windows(np.arange(10.0), lookback=3)
    assert x.shape == (7, 3)
    assert y.shape == (7,)
    np.testing.assert_array_equal(x[0], [0, 1, 2])
    assert y[0] == 3
    np.testing.assert_array_equal(x[-1], [6, 7, 8])
    assert y[-1] == 9


def test_every_target_lies_strictly_after_its_inputs():
    series = np.arange(50.0)  # value == position, so values reveal time
    x, y = make_windows(series, lookback=7)
    assert np.all(x.max(axis=1) < y)
    np.testing.assert_array_equal(y - x[:, -1], np.ones_like(y))


def test_windows_are_independent_copies():
    series = np.arange(10.0)
    x, _ = make_windows(series, 3)
    x[0, 0] = 99
    assert series[0] == 0


@pytest.mark.parametrize("lookback", [0, 10, 11])
def test_invalid_lookback_raises(lookback):
    with pytest.raises(ValueError):
        make_windows(np.arange(10.0), lookback)


def test_temporal_split_keeps_the_most_recent_block_for_test():
    split = TemporalSplit(0.8)
    assert split.n_train(100) == 80


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
def test_temporal_split_rejects_degenerate_fractions(fraction):
    with pytest.raises(ValueError):
        TemporalSplit(fraction)


def test_scaler_roundtrip_and_train_only_statistics():
    train = np.array([1.0, 2.0, 3.0, 4.0])
    test = np.array([100.0, 200.0])
    scaler = StandardScaler1D().fit(train)
    assert scaler.mean_ == pytest.approx(2.5)
    scaled = scaler.transform(np.concatenate([train, test]))
    assert scaled[:4].mean() == pytest.approx(0.0)
    np.testing.assert_allclose(scaler.inverse_transform(scaled[4:]), test)


def test_unfitted_scaler_raises():
    with pytest.raises(RuntimeError):
        StandardScaler1D().transform(np.ones(3))
