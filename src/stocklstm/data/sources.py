"""Price sources.

Strategy: every source implements ``PriceSource.load`` and is interchangeable.
Adapter: ``YFinanceSource`` adapts the yfinance download format to ``PricePanel``.
Proxy: ``CachedSource`` wraps any source and serves repeated requests from disk.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from stocklstm.data.panel import PricePanel


class PriceSource(ABC):
    """Strategy interface for anything that can produce a ``PricePanel``."""

    @abstractmethod
    def load(self, tickers: list[str], start: str, end: str) -> PricePanel: ...


class YFinanceSource(PriceSource):
    """Adapter over the public Yahoo Finance endpoint (no login required)."""

    def load(self, tickers: list[str], start: str, end: str) -> PricePanel:
        import yfinance as yf  # imported lazily: tests and offline runs never need it

        raw = yf.download(
            tickers,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            group_by="column",
            threads=False,
        )
        if raw is None or raw.empty:
            raise RuntimeError(f"no data returned for {tickers} between {start} and {end}")
        close = raw["Close"][tickers].dropna(how="any")
        volume = raw["Volume"][tickers].loc[close.index]
        close.columns.name = None
        volume.columns.name = None
        close.index.name = volume.index.name = "date"
        return PricePanel(close.astype(float), volume.astype(float))


class CsvSource(PriceSource):
    """Reads a tidy CSV (date, ticker, close, volume), e.g. the test snapshot."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    def load(self, tickers: list[str], start: str, end: str) -> PricePanel:
        panel = PricePanel.load_csv(self._path).select(tickers)
        window = slice(pd.Timestamp(start), pd.Timestamp(end) - pd.Timedelta(days=1))
        return PricePanel(panel.close.loc[window], panel.volume.loc[window])


class CachedSource(PriceSource):
    """Proxy that stores each distinct request as a CSV file in ``cache_dir``."""

    def __init__(self, inner: PriceSource, cache_dir: Path) -> None:
        self._inner = inner
        self._cache_dir = Path(cache_dir)

    def cache_path(self, tickers: list[str], start: str, end: str) -> Path:
        key = "|".join([",".join(sorted(tickers)), start, end])
        digest = hashlib.sha1(key.encode()).hexdigest()[:12]
        return self._cache_dir / f"prices_{digest}.csv"

    def load(self, tickers: list[str], start: str, end: str) -> PricePanel:
        path = self.cache_path(tickers, start, end)
        if path.exists():
            return PricePanel.load_csv(path).select(tickers)
        panel = self._inner.load(tickers, start, end)
        panel.save_csv(path)
        return panel
