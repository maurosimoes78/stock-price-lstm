"""Command-line interface and composition root.

``build_pipeline`` is the only place where concrete sources, the model factory and the
pipeline steps are wired together.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from stocklstm.data.sources import CachedSource, CsvSource, PriceSource, YFinanceSource
from stocklstm.forecasting.factory import ForecasterFactory
from stocklstm.pipeline import (
    BacktestStep,
    ChartStep,
    ForecastStep,
    LoadStep,
    Pipeline,
    ReportStep,
    RiskStep,
    RunConfig,
    RunContext,
    Step,
)

DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"]
DEFAULT_MODELS = ["last_value", "drift", "moving_average", "arima", "lstm"]


def build_source(args: argparse.Namespace) -> PriceSource:
    if args.csv:
        return CsvSource(Path(args.csv))
    cache_dir = Path(args.cache_dir or os.environ.get("STOCKLSTM_CACHE", "data/cache"))
    return CachedSource(YFinanceSource(), cache_dir)


def build_pipeline(command: str, source: PriceSource) -> Pipeline:
    load, report = LoadStep(source), ReportStep()
    analysis: list[Step] = [RiskStep(), ChartStep()]
    forecasting: list[Step] = [ForecastStep(ForecasterFactory()), BacktestStep()]
    steps = {
        "analyze": [load, *analysis, report],
        "forecast": [load, *forecasting, report],
        "run": [load, *analysis, *forecasting, report],
    }
    return Pipeline(steps[command])


def build_config(args: argparse.Namespace) -> RunConfig:
    lstm = {
        "epochs": args.epochs,
        "lookback": args.lookback,
        "device": args.device,
        "seed": args.seed,
    }
    return RunConfig(
        tickers=args.tickers,
        start=args.start,
        end=args.end,
        output_dir=Path(args.output),
        models=args.models,
        model_params={"lstm": lstm, "moving_average": {"window": args.ma_window}},
        train_fraction=args.train_fraction,
        cost_bps=args.cost_bps,
        risk_free_rate=args.risk_free_rate,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="stocklstm", description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["analyze", "forecast", "run"])
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2026-01-01", help="exclusive end date")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--cache-dir", help="download cache (default: $STOCKLSTM_CACHE)")
    parser.add_argument("--csv", help="read prices from a tidy CSV instead of downloading")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--ma-window", type=int, default=5)
    parser.add_argument("--device", default="cpu", help="cpu, cuda or auto")
    parser.add_argument("--seed", type=int, default=42, help="LSTM initialisation seed")
    parser.add_argument("--cost-bps", type=float, default=5.0)
    parser.add_argument("--risk-free-rate", type=float, default=0.0)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    ctx = build_pipeline(args.command, build_source(args)).run(RunContext(build_config(args)))
    for path in ctx.artifacts:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
