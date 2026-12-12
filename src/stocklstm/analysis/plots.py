"""Matplotlib figures for the exploratory part. Every function returns the saved path."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to disk, never shown
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from stocklstm.analysis.returns import daily_returns, moving_averages  # noqa: E402
from stocklstm.analysis.risk import drawdown  # noqa: E402


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_normalized_prices(close: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    (close / close.iloc[0] * 100).plot(ax=ax, lw=1.2)
    ax.set_title("Growth of 100 invested (adjusted close)")
    ax.set_ylabel("Value")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_price_volume(close: pd.Series, volume: pd.Series, path: Path) -> Path:
    fig, (ax_p, ax_v) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    moving_averages(close).plot(ax=ax_p, lw=1.0)
    ax_p.set_title(f"{close.name}: price and simple moving averages")
    ax_p.grid(alpha=0.3)
    ax_v.bar(volume.index, volume.to_numpy(), width=1.0, color="0.5")
    ax_v.set_ylabel("Volume")
    return _save(fig, path)


def plot_return_distribution(close: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    daily_returns(close).plot.hist(ax=ax, bins=120, alpha=0.45, density=True)
    ax.set_title("Distribution of daily returns")
    ax.set_xlim(-0.12, 0.12)
    return _save(fig, path)


def plot_correlation(close: pd.DataFrame, path: Path) -> Path:
    corr = daily_returns(close).corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr.to_numpy(), vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45)
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", color="w")
    fig.colorbar(im, ax=ax)
    ax.set_title("Correlation of daily returns")
    return _save(fig, path)


def plot_drawdowns(close: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    close.apply(drawdown).plot(ax=ax, lw=1.0)
    ax.set_title("Drawdown from running peak")
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_forecasts(
    actual: pd.Series, predictions: pd.DataFrame, path: Path, last: int = 120
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    actual.iloc[-last:].plot(ax=ax, color="k", lw=2.0, label="actual")
    predictions.iloc[-last:].plot(ax=ax, lw=1.0, alpha=0.85)
    ax.set_title(f"{actual.name}: one-step-ahead forecasts (last {last} test days)")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, path)
