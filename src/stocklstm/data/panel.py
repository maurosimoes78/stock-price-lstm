"""Wide price panel (dates x tickers) shared by analysis and forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

_FIELDS = ("close", "volume")


@dataclass(frozen=True)
class PricePanel:
    """Adjusted close prices and volumes, one column per ticker, indexed by date."""

    close: pd.DataFrame
    volume: pd.DataFrame

    def __post_init__(self) -> None:
        if not self.close.index.equals(self.volume.index):
            raise ValueError("close and volume must share the same date index")
        if not self.close.index.is_monotonic_increasing:
            raise ValueError("dates must be sorted in ascending order")

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    def select(self, tickers: list[str]) -> PricePanel:
        missing = sorted(set(tickers) - set(self.tickers))
        if missing:
            raise KeyError(f"tickers not in panel: {missing}")
        return PricePanel(self.close[tickers], self.volume[tickers])

    def to_long(self) -> pd.DataFrame:
        """Tidy representation (date, ticker, close, volume) used for CSV storage."""
        frames = {name: getattr(self, name).stack().rename(name) for name in _FIELDS}
        long = pd.concat(frames.values(), axis=1).reset_index()
        long.columns = ["date", "ticker", *_FIELDS]
        return long

    @classmethod
    def from_long(cls, long: pd.DataFrame) -> PricePanel:
        long = long.copy()
        long["date"] = pd.to_datetime(long["date"])
        wide = {
            name: long.pivot(index="date", columns="ticker", values=name).sort_index()
            for name in _FIELDS
        }
        for frame in wide.values():
            frame.columns.name = None
        return cls(wide["close"], wide["volume"])

    def save_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_long().to_csv(path, index=False, float_format="%.6f")

    @classmethod
    def load_csv(cls, path: Path) -> PricePanel:
        return cls.from_long(pd.read_csv(path))
