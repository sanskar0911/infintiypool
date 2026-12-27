# IPM11.5 — Ready-made equity strategy backend

Supersedes IPM11.4's backend description. **No frontend, approved IPM8 engine, adapter, or historical dataset changes.** A long-only cash-equity research tool; no F&O, option legs, implied volatility, or live order placement. The new parameters are starting hypotheses, not optimized trading recommendations.

## Start
Extract the full archive into a separate folder (the existing internal project folder is named `ipm11_3`). From the directory containing `src`, `strategy_builder`, and `data3`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/server.py
```

Open the local URL printed by the server, usually http://localhost:8000.
If using the small patch instead, extract the update package elsewhere, then run its installer against the **IPM11.4** project directory. See the patch README.

## Catalogue
The prior 14 presets and their formula/condition defaults are preserved. Added 18:
| Category | Presets |
|---|---|
| Volatility-Based | Keltner Channel Breakout; Bollinger Squeeze Breakout; Normalized ATR Expansion |
| Volume-Based | OBV EMA Crossover; Chaikin Money Flow; Money Flow Index Recovery |
| Support & Resistance | Rolling Support Reclaim; Daily Pivot Reclaim; Range Midpoint Recovery |
| Price Action | Bullish Engulfing; Hammer Pullback; Inside Bar Breakout |
| Market Regime | ADX Trend Regime; Choppiness Trend Regime; Efficiency Ratio Regime |
| Multi-Indicator | EMA MACD RSI Confirmation; Trend CMF Pullback; Volume ADX Breakout |

Total: **32 presets, 10 categories, 25 indicator types**. New indicator types: KELTNER, NATR, BB_WIDTH, OBV, CMF, MFI, PIVOT, CANDLE_PATTERN, ADX, CHOP, EFFICIENCY. All exposed by the existing template/indicator endpoints with default parameter paths, market intent and limitations. The existing customize, validate, preview, generate, saved-run backtest and storage workflow remains available. New thresholds and periods are adjustable; fixed-source OHLCV indicators reject inappropriate source fields. Causal computations use prior-bar pivots and support ranges, and existing next-open execution. Keltner/ADX/NATR use Wilder smoothing with an SMA seed; unchanged existing indicators keep their original smoothing definitions. Hammer pattern is specifically a bullish-bodied hammer, not all hammer candles. Independent tests cover every added indicator family and all 32 presets' prefix invariance.

## Benchmark
`POST /api/strategy-builder/backtest`, saved-run backtest, performance preview, and dashboard-compatible validation return a structured comparison using the installed NIFTY50 Close price index. Backtests persist `benchmark.json`. Uses first executed entry to last executed exit, close-to-close (not an intraday or executable index fill), with capital rebased at the start. When all exact realized-event dates exist, the benchmark is sampled at those dates; return, CAGR (365 days), sampled drawdown, separate daily index drawdown and percentage-point return/CAGR differences are available. No dividends, index trading costs, daily MTM strategy risk comparisons, beta or alpha. A same-day comparison has no CAGR. Missing exact dates => UNAVAILABLE with coverage and missing dates; no forward fill and no fabricated index values. Local benchmark coverage: 2007-09-17 through 2026-12-03. Open and pending positions remain separate from completed-trade realized IPM8 backtesting.

## Performance
- Executor loops over typed row tuples instead of allocating a pandas Series each trading bar.
- Supertrend iterates NumPy arrays while preserving its original sequential rules. Direct reference checks on RELIANCE, HDFCBANK, INFY, TCS yielded identical line and direction arrays; indicative measured time fell from about 1.0–1.2s to 0.04–0.05s per full-history call in this environment. Not an end-to-end speed guarantee.
- Price loader uses a thread-safe bounded 128-symbol LRU cache, without altering the stored price files.

## Verification
- 19 strategy/execution/API integration tests, 9 existing indicator tests, 8 new formula/causality/benchmark tests: **36 passed**.
- Original 14 strategy counts exactly match IPM11.4 baseline (4 reference stocks, 2020-01-01 to 2026-12-04).
- All 32 strategy previews and backtests passed across the 4 reference equities (2020-01-01 to 2026-12-04). Benchmark available for 22 runs; 10 unavailable due to exact-date coverage gaps.
- All 32 presets passed generation plus IPM8 backtests across 50 locally available NIFTY50 constituents (2024-01-01 to 2025-12-31). Benchmark available for all 32.
- All 2,429 locally discovered symbols tested with SMA Crossover (2024-01-01 to 2025-12-31): 2,020 succeeded, 409 explicitly rejected (368 no bars in interval, 41 inconsistent OHLC). 8,781 completed signals, 389 active, 18 pending, 8,036 executed completed trades, 745 not executed. Status PARTIAL_SUCCESS. Not a claim of full NSE coverage. See `docs/ipm11_5/universe_data_issues.csv` for affected symbols. Correct the underlying data using an authorized reliable source; no price repair was applied. Data coverage and equity reconciliation were asserted.
- The stress test is not a full historical out-of-sample robustness study, investment suitability assessment or production load test. The full unrelated legacy test suite and browser UX were not evaluated. Run the focused commands:
```bash
PYTHONPATH=.:src python -m unittest discover -s tests -p 'test_strategy_builder*.py' -v
PYTHONPATH=.:src python -m unittest discover -s tests -p 'test_preset_indicators.py' -v
PYTHONPATH=.:src python -m unittest discover -s tests -p 'test_extended_presets.py' -v
PYTHONPATH=.:src python tests/manual/preset_regression.py
PYTHONPATH=.:src python -u tests/manual/extended_universe_regression.py
```
Reports: `docs/ipm11_5/`.

## Outstanding dependencies and policies
The NIFTY500 official list was not available to download in the execution environment. Its loader works but will remain unavailable until a verified constituent snapshot is placed in `data3/universe/NSE500.csv` (or NIFTY500.csv), with a Symbol column. Official source: https://www.niftyindices.com/indices/equity/broad-based-indices/NIFTY-500 (Index Constituent). Historical membership is not point-in-time; use a dated constituent history before making survivorship-bias-free claims. Fix the missing/inconsistent local bars and benchmark dates before relying on affected runs. Do not automatically widen dates or substitute other stocks. Existing approved IPM8 sizing, charges, and realized-event treatment are not changed. Manual statistical parameter validation, out-of-sample tests, universe/benchmark refresh, and final deployment monitoring remain separate work.
