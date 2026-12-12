# stock-price-lstm

Risk analysis of six large US tech stocks with pandas, and an honest one-day-ahead
price-forecasting study that pits a small PyTorch LSTM against naive, drift, moving-average
and ARIMA baselines.

> **Not financial advice.** This is an educational project. Daily stock prices are very close
> to a random walk, and the results below show that a neural network does **not** change that:
> the LSTM matches the trivial baselines and its "directional skill" is the market's upward
> drift. Nothing here should be used to make investment decisions.

![CI](https://github.com/maurosimoes78/stock-price-lstm/actions/workflows/ci.yml/badge.svg)

## What it does

| Part | Content |
|---|---|
| **1. Data and risk** | Adjusted daily prices from Yahoo Finance (public, no login) with a local CSV cache; growth curves, price + volume + 20/50/200-day moving averages, daily-return distributions, return correlation, drawdowns; annualised return and volatility, Sharpe ratio, maximum drawdown, one-day historical VaR and CVaR at 95 %. |
| **2. Forecasting** | Next-day close for each stock with a chronological 80/20 split. Models: last value (random walk), random walk with drift, 5-day moving average, ARIMA(1,0,1) on log returns, and a one-layer LSTM on sliding windows of log returns. Metrics: RMSE, MAE, MAPE, directional accuracy and the share of "up" calls. |
| **3. Backtest (optional)** | Long/flat strategy that holds the stock only when the model predicts a rise, with 5 bps per position change, compared with buy-and-hold. |

## Results (2015-01-02 to 2025-12-31, 2,766 trading days)

All numbers come from `stocklstm run` on the full history of AAPL, MSFT, GOOGL, AMZN, NVDA
and META (`--seed 42` unless stated otherwise).

### Risk profile

| ticker | annual return | annual volatility | Sharpe (rf = 0) | max drawdown | VaR 95 % (1 day) | CVaR 95 % |
|---|---|---|---|---|---|---|
| AAPL | 24.6 % | 28.8 % | 0.91 | -38.5 % | 2.72 % | 4.13 % |
| MSFT | 25.5 % | 26.9 % | 0.98 | -37.2 % | 2.61 % | 3.81 % |
| GOOGL | 25.3 % | 28.8 % | 0.93 | -44.3 % | 2.69 % | 4.10 % |
| AMZN | 28.0 % | 32.9 % | 0.91 | -56.2 % | 3.06 % | 4.61 % |
| NVDA | 72.1 % | 48.7 % | 1.36 | -66.3 % | 4.46 % | 6.57 % |
| META | 21.5 % | 37.5 % | 0.71 | -76.7 % | 3.32 % | 5.30 % |

NVDA is in a different league for both return and risk. META's -77 % drawdown (2021-2022)
is a good reminder that a high Sharpe over ten years can hide a near wipe-out on the way.

![Growth of 100](docs/figures/normalized_prices.png)
![Drawdowns](docs/figures/drawdowns.png)

Daily returns of the six names are strongly correlated (they share the same market and sector
factor), so holding all six diversifies much less than "six stocks" suggests:

![Correlation](docs/figures/correlation.png)
![NVDA price and volume](docs/figures/price_volume_NVDA.png)

### Forecasting: test period 2023-10-17 to 2025-12-31 (554 days per stock)

Mean over the six stocks:

| model | RMSE ($) | MAE ($) | MAPE | directional accuracy | share of "up" calls |
|---|---|---|---|---|---|
| last value (random walk) | 5.490 | 3.794 | 1.441 % | n/a (never calls a move) | 0 % |
| drift (random walk + mean return) | 5.486 | 3.783 | 1.437 % | 54.4 % | 100 % |
| moving average (5 days) | 7.967 | 5.934 | 2.248 % | 49.0 % | 42 % |
| ARIMA(1,0,1) | 5.494 | 3.790 | 1.439 % | 53.4 % | 87 % |
| **LSTM** | 5.486 | 3.784 | 1.437 % | 54.6 % | 98 % |

How to read this:

* **Price-error metrics are equal to three or four significant digits.** The LSTM is 0.004 $
  better than the random walk on RMSE and 0.001 $ worse than drift on MAE. The forecast plot
  shows why: every reasonable model ends up predicting "roughly yesterday's price", one day late.
* **The directional accuracy of about 54 % is the market drift, not skill.** In the test
  period the six stocks went up on 53 % to 56 % of the days. A model that always says "up"
  (drift) scores 54.4 %. The LSTM says "up" 98 % of the time and scores 54.6 %, a difference
  far inside the sampling noise (one standard error with 554 days is about 2.1 points).
* **The 5-day moving average is clearly worse**: it lags trends and its mean-reversion calls are
  wrong more often than right (49 %).
* **The LSTM is stable across seeds** (seeds 42 / 7 / 123): mean MAPE 1.4368 / 1.4366 / 1.4366 %,
  directional accuracy 54.6 / 54.1 / 54.7 %, "up" share 98 / 94 / 98 %. Validation loss
  stops improving after a few epochs because there is very little signal to fit.

![AAPL forecasts](docs/figures/forecast_AAPL.png)

### Backtest (test period, 5 bps per trade)

Because the LSTM almost always predicts a rise, the long/flat strategy is invested most of the
time and its result tracks buy-and-hold. Seed 42:

| ticker | buy & hold return | LSTM long/flat return | buy & hold Sharpe | LSTM Sharpe |
|---|---|---|---|---|
| AAPL | 53.8 % | 53.7 % | 0.86 | 0.86 |
| MSFT | 47.9 % | 57.1 % | 0.92 | 1.07 |
| GOOGL | 126.7 % | 126.6 % | 1.38 | 1.38 |
| AMZN | 74.1 % | 77.7 % | 0.96 | 1.01 |
| NVDA | 304.9 % | 304.6 % | 1.53 | 1.53 |
| META | 107.0 % | 135.8 % | 1.09 | 1.27 |

The few days on which the LSTM steps aside decide the difference, and they change with the
seed: across seeds 42 / 7 / 123 the META strategy returns between 77.9 % and 135.8 %, i.e.
anywhere from far worse to far better than buy-and-hold. That spread is noise, not an edge.

## Methodology and leakage controls

* **Chronological split, no shuffling.** The last 20 % of days is the test block. The LSTM is
  trained on mini-batches in time order, and early stopping uses the last 10 % of the
  *training* block.
* **Fit on train only.** Every model's `_fit` only receives the training prices; the LSTM's
  return scaler is fitted on training returns only.
* **One-step-ahead.** The prediction for day *t* uses prices up to *t-1* only. ARIMA parameters
  are frozen after training and the Kalman filter is re-run over the full series, which gives
  true one-step forecasts without refitting on the future.
* **Tested, not assumed.** `tests/test_leakage.py` runs every registered model twice, once on
  the original prices and once with all prices after day *k* distorted, and asserts that every
  prediction up to *k* is identical. It also asserts that the scaler statistics equal those of
  the training returns.
* **Returns, not prices.** ARIMA and the LSTM model daily log returns (stationary) and convert
  back with `p[t-1] * exp(r_hat)`; feeding raw prices to an LSTM mostly teaches it to copy
  the last value.

## Design

The code follows SOLID, and the GoF patterns are named in the docstrings where they are used:

| Pattern | Where |
|---|---|
| **Strategy** | `PriceSource` (yfinance or CSV) and `Forecaster` (each model); evaluation and backtest only see the interfaces. |
| **Template Method** | `Forecaster.forecast` fixes validate -> fit on train -> one-step predictions; `ReturnForecaster` adds the log-return to price mapping, so ARIMA, drift and LSTM only implement `_fit_returns` / `_predict_returns`. |
| **Factory** | `ForecasterFactory` builds models by name from a registry; `register` adds new ones without touching existing code. |
| **Adapter** | `YFinanceSource` turns the yfinance download into the project's `PricePanel`. |
| **Proxy** | `CachedSource` wraps any source and serves repeated requests from a CSV cache. |
| **Pipeline** | `Pipeline` runs `LoadStep`, `RiskStep`, `ChartStep`, `ForecastStep`, `BacktestStep` and `ReportStep` over a shared context; `analyze`, `forecast` and `run` are just different step lists. |

`cli.build_pipeline` is the single composition root.

```
src/stocklstm/
  data/          panel.py (PricePanel), sources.py (yfinance, CSV, cache)
  analysis/      returns.py, risk.py, plots.py
  forecasting/   windowing.py, metrics.py, evaluation.py, backtest.py, factory.py
    models/      base.py, naive.py (last value, drift, moving average), arima.py, lstm.py
  pipeline.py    steps and run context
  cli.py         argument parsing and wiring
tests/           pytest suite + a 2-year, 3-ticker price snapshot (offline)
```

## Usage

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU is enough
pip install -e ".[dev]"

stocklstm analyze                       # risk table + charts
stocklstm forecast --tickers AAPL MSFT  # models, metrics, backtest
stocklstm run -v                        # everything; outputs go to ./outputs
stocklstm run --csv tests/data/prices_snapshot.csv --tickers AAPL \
    --start 2023-01-01 --end 2025-01-01 --epochs 5   # offline, from the snapshot
```

Useful options: `--models last_value drift moving_average arima lstm`, `--train-fraction`,
`--lookback`, `--epochs`, `--seed`, `--device cpu|cuda|auto`, `--cost-bps`, `--cache-dir`
(or the `STOCKLSTM_CACHE` environment variable; default `data/cache`, ignored by git).

The LSTM is deliberately small (one layer, 32 hidden units, about 4.5 k parameters) and runs on
the CPU by default: the full `run` over six stocks (charts included) took 29 to 53 seconds on a desktop CPU. With
`--device cuda` the model is moved back to the CPU after training and the CUDA cache is
released, so it does not hold GPU memory that other jobs may need.

## Tests

```bash
pytest -m "not network"     # 48 tests, about 10 s, 95 % line coverage
pytest -m network           # also checks the live yfinance download
```

The suite covers sliding windows (shapes, targets strictly after inputs), the temporal split,
the train-only scaler, absence of look-ahead for every model, the metrics on hand-computed
values, the risk metrics, the data layer and cache, the backtest rules, and an end-to-end CLI
run on the offline snapshot. CI runs lint plus the tests on Linux and Windows with Python 3.10
and 3.12.

## Limitations

* One split and one horizon (next day). A rolling-origin evaluation would give confidence
  intervals on the metrics instead of a single test period.
* The test period (late 2023 to 2025) was a strong bull market for these names, which is why
  "always up" looks good. In a falling market the same models would score below 50 %.
* Survivorship bias: the six tickers were chosen because they are today's tech leaders.
* Univariate inputs only. Adding volume, other tickers or macro data is easy through the
  `Forecaster` interface, but there is no reason to expect it to change the conclusion much.

## License

MIT, see [LICENSE](LICENSE).
