from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SNAPSHOT = Path(__file__).parent / "data" / "prices_snapshot.csv"


@pytest.fixture
def snapshot_path() -> Path:
    return SNAPSHOT


@pytest.fixture
def random_walk() -> pd.Series:
    """Geometric random walk with a little autocorrelation, 600 business days."""
    rng = np.random.default_rng(0)
    shocks = rng.normal(0.0005, 0.015, 600)
    returns = shocks + 0.1 * np.concatenate(([0.0], shocks[:-1]))
    index = pd.bdate_range("2020-01-01", periods=600, name="date")
    return pd.Series(100 * np.exp(np.cumsum(returns)), index=index, name="SYN")
