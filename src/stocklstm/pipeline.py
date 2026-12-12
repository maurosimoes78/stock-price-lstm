"""Pipeline: an ordered list of steps sharing one ``RunContext``.

Pipeline: each ``Step`` reads what earlier steps left in the context and adds its own
results, so ``analyze``, ``forecast`` and ``run`` are just different step lists.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from stocklstm.analysis import plots
from stocklstm.analysis.risk import risk_report
from stocklstm.data.panel import PricePanel
from stocklstm.data.sources import PriceSource
from stocklstm.forecasting.backtest import backtest
from stocklstm.forecasting.evaluation import evaluate
from stocklstm.forecasting.factory import ForecasterFactory
from stocklstm.forecasting.windowing import TemporalSplit

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunConfig:
    tickers: list[str]
    start: str
    end: str
    output_dir: Path
    models: list[str] = field(default_factory=lambda: ["last_value", "moving_average", "arima"])
    model_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    train_fraction: float = 0.8
    cost_bps: float = 5.0
    risk_free_rate: float = 0.0


@dataclass
class RunContext:
    config: RunConfig
    panel: PricePanel | None = None
    risk: pd.DataFrame | None = None
    metrics: pd.DataFrame | None = None
    backtests: pd.DataFrame | None = None
    predictions: dict[str, pd.DataFrame] = field(default_factory=dict)
    artifacts: list[Path] = field(default_factory=list)

    def require_panel(self) -> PricePanel:
        if self.panel is None:
            raise RuntimeError("no price data: the pipeline needs a LoadStep first")
        return self.panel


class Step(ABC):
    @abstractmethod
    def run(self, ctx: RunContext) -> None: ...


class Pipeline:
    def __init__(self, steps: list[Step]) -> None:
        self.steps = steps

    def run(self, ctx: RunContext) -> RunContext:
        for step in self.steps:
            log.info("running %s", type(step).__name__)
            step.run(ctx)
        return ctx


class LoadStep(Step):
    def __init__(self, source: PriceSource) -> None:
        self._source = source

    def run(self, ctx: RunContext) -> None:
        cfg = ctx.config
        ctx.panel = self._source.load(cfg.tickers, cfg.start, cfg.end)
        log.info(
            "loaded %d days for %s (%s .. %s)",
            len(ctx.panel.close),
            ctx.panel.tickers,
            ctx.panel.close.index[0].date(),
            ctx.panel.close.index[-1].date(),
        )


class RiskStep(Step):
    def run(self, ctx: RunContext) -> None:
        ctx.risk = risk_report(ctx.require_panel().close, ctx.config.risk_free_rate)


class ChartStep(Step):
    def run(self, ctx: RunContext) -> None:
        panel, out = ctx.require_panel(), ctx.config.output_dir / "figures"
        close = panel.close
        ctx.artifacts += [
            plots.plot_normalized_prices(close, out / "normalized_prices.png"),
            plots.plot_return_distribution(close, out / "return_distribution.png"),
            plots.plot_correlation(close, out / "correlation.png"),
            plots.plot_drawdowns(close, out / "drawdowns.png"),
        ]
        ctx.artifacts += [
            plots.plot_price_volume(close[t], panel.volume[t], out / f"price_volume_{t}.png")
            for t in panel.tickers
        ]


class ForecastStep(Step):
    def __init__(self, factory: ForecasterFactory) -> None:
        self._factory = factory

    def run(self, ctx: RunContext) -> None:
        cfg = ctx.config
        split = TemporalSplit(cfg.train_fraction)
        tables = []
        for ticker in ctx.require_panel().tickers:
            models = [self._factory.create(m, **cfg.model_params.get(m, {})) for m in cfg.models]
            result = evaluate(ctx.require_panel().close[ticker], models, split)
            ctx.predictions[ticker] = result.predictions
            tables.append(result.metrics.assign(ticker=ticker).reset_index())
            log.info("%s metrics:\n%s", ticker, result.metrics.round(4))
            figure = cfg.output_dir / "figures" / f"forecast_{ticker}.png"
            model_cols = [m.name for m in models]
            ctx.artifacts.append(
                plots.plot_forecasts(
                    result.predictions["actual"].rename(ticker),
                    result.predictions[model_cols],
                    figure,
                )
            )
        ctx.metrics = pd.concat(tables, ignore_index=True).set_index(["ticker", "model"])


class BacktestStep(Step):
    def run(self, ctx: RunContext) -> None:
        tables = []
        for ticker, frame in ctx.predictions.items():
            models = [c for c in frame.columns if c not in ("previous", "actual")]
            table = backtest(frame, models, ctx.config.cost_bps)
            tables.append(table.assign(ticker=ticker).reset_index())
        ctx.backtests = pd.concat(tables, ignore_index=True).set_index(["ticker", "strategy"])


def _markdown(frame: pd.DataFrame, digits: int = 4) -> str:
    """Minimal Markdown table writer (avoids an extra dependency on ``tabulate``)."""
    flat = frame.reset_index()
    header = "| " + " | ".join(map(str, flat.columns)) + " |"
    rule = "|" + "---|" * len(flat.columns)
    rows = [
        "| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row) + " |"
        for row in flat.itertuples(index=False)
    ]
    return "\n".join([header, rule, *rows])


class ReportStep(Step):
    """Writes every table produced so far as CSV, plus a Markdown summary."""

    def run(self, ctx: RunContext) -> None:
        out = ctx.config.output_dir
        out.mkdir(parents=True, exist_ok=True)
        sections = []
        tables = {"risk": ctx.risk, "forecast_metrics": ctx.metrics, "backtest": ctx.backtests}
        for name, table in tables.items():
            if table is None:
                continue
            table.to_csv(out / f"{name}.csv", float_format="%.6f")
            ctx.artifacts.append(out / f"{name}.csv")
            sections.append(f"## {name}\n\n{_markdown(table)}\n")
        if ctx.metrics is not None:
            mean = ctx.metrics.groupby(level="model").mean()
            sections.append(f"## forecast_metrics (mean over tickers)\n\n{_markdown(mean)}\n")
        summary = out / "summary.md"
        summary.write_text("\n".join(sections), encoding="utf-8")
        ctx.artifacts.append(summary)
