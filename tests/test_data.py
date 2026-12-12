import pandas as pd
import pytest

from stocklstm.data.panel import PricePanel
from stocklstm.data.sources import CachedSource, CsvSource, PriceSource, YFinanceSource


class _CountingSource(PriceSource):
    def __init__(self, panel: PricePanel) -> None:
        self.panel, self.calls = panel, 0

    def load(self, tickers, start, end):
        self.calls += 1
        return self.panel.select(tickers)


def test_snapshot_loads_as_a_clean_panel(snapshot_path):
    panel = PricePanel.load_csv(snapshot_path)
    assert len(panel.tickers) >= 3
    assert panel.close.index.is_monotonic_increasing
    assert not panel.close.isna().any().any()
    assert (panel.close > 0).all().all()


def test_csv_roundtrip(tmp_path, snapshot_path):
    panel = PricePanel.load_csv(snapshot_path)
    panel.save_csv(tmp_path / "p.csv")
    again = PricePanel.load_csv(tmp_path / "p.csv")
    pd.testing.assert_frame_equal(panel.close, again.close, check_freq=False)


def test_csv_source_filters_tickers_and_dates(snapshot_path):
    panel = PricePanel.load_csv(snapshot_path)
    ticker = panel.tickers[0]
    sub = CsvSource(snapshot_path).load([ticker], "2024-01-01", "2024-02-01")
    assert sub.tickers == [ticker]
    assert sub.close.index.min() >= pd.Timestamp("2024-01-01")
    assert sub.close.index.max() < pd.Timestamp("2024-02-01")


def test_cached_source_hits_the_network_once(tmp_path, snapshot_path):
    inner = _CountingSource(PricePanel.load_csv(snapshot_path))
    cached = CachedSource(inner, tmp_path)
    tickers = inner.panel.tickers[:2]
    first = cached.load(tickers, "2023-01-01", "2025-01-01")
    second = cached.load(tickers, "2023-01-01", "2025-01-01")
    assert inner.calls == 1
    assert cached.cache_path(tickers, "2023-01-01", "2025-01-01").exists()
    pd.testing.assert_frame_equal(first.close, second.close, check_freq=False)


def test_panel_rejects_misaligned_frames():
    idx = pd.date_range("2024-01-01", periods=3)
    with pytest.raises(ValueError):
        PricePanel(pd.DataFrame({"A": [1, 2, 3]}, index=idx), pd.DataFrame({"A": [1, 2]}))


@pytest.mark.network
def test_yfinance_download():
    panel = YFinanceSource().load(["AAPL", "MSFT"], "2024-01-01", "2024-03-01")
    assert panel.tickers == ["AAPL", "MSFT"]
    assert len(panel.close) > 30
