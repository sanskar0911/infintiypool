# IPM11.4 — Ready-made Equity Strategy Builder integration

This is a revision of the supplied IPM11.3 project, not a replacement backtesting engine. All 14 preset formulas, trading conditions and default indicator values remain unchanged. The approved IPM8 engine and its adapter source are unchanged. The original criteria-based strategy/screener workflow is retained.

## Start the project

From the extracted project root (the top-level folder containing `src`, `strategy_builder`, `data3`):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/server.py
```

Open the local URL reported by the server (default `http://localhost:8000`). First page: Signal Generation. The navigation also has Strategy Builder and Equity Backtesting.

1. Open Strategy Builder; choose one of the 14 presets, grouped by the four existing categories.
2. Adjust indicator parameters, editable constant thresholds and trade rules. Initial capital defaults to ₹1 crore; allocation defaults to 5% of available cash and risk-free rate to 6%.
3. Preview with a symbol and date range. The API returns daily OHLC, aligned indicator series, raw condition events, generated trades, active entries, pending orders and optional IPM8 historical performance.
4. Use in Signal Generation, choose securities/date range, and generate. The one generation entry point accepts criteria or strategy mode. The criteria workflow is unchanged except for the corrected allowed sizing modes.
5. Download the run-specific signal CSV/audit JSON or view the buy/sell candlestick chart.
6. Send the exact completed-trade signal run to the backtester. IPM8 uses saved sizing and execution prices. Generated entries/exit prices are distinct from slippage-adjusted execution prices in the final trade ledger.

## Sizing and valuation contract
- The only advertised supported sizing mode is `pct_cash`: percent of currently available cash, including buy charges, whole shares, long-only.
- Existing saved `pct_init`, `pct_eq` and `legacy` labels normalize to `pct_cash`, matching previous IPM8 behavior; fixed quantity and fixed amount are rejected before backtesting. The criteria UI warns on an old fixed-sizing local config and resets it to available-cash allocation.
- Strategy defaults are next-bar open for entry and strategy exit; intraday stops/targets and gaps use the executor's existing rules. Same-close is an explicitly optimistic alternative.
- Active trades and pending orders are reported separately, excluded from the completed-trade IPM8 backtest. This is not mark-to-market or a claim that a real portfolio has no capital tied up in open positions.
- IPM8 realized-event metrics and approved costs are preserved. Legacy daily MTM volatility, rolling daily Sharpe, benchmark comparison and AI audit/insights are still not reconciled/enabled. No such values are fabricated.
- The old criteria workflow remains available. Its internal legacy three-strategy recommendation engine is not rewritten into the 14-preset engine. These modes intentionally retain distinct strategies but share one generation entry point.

## HTTP endpoints (local)
| Method | Endpoint | Purpose |
|---|---|---|
| GET | /api/strategy-builder/templates | 14 presets, defaults, category, market context, limitations and editable paths |
| GET | /api/strategy-builder/templates/{template_id} | Preset details |
| GET | /api/strategy-builder/indicators | Indicator and sizing capability metadata |
| GET | /api/strategy-builder/universes | Available stock universes and NSE500 membership coverage |
| POST | /api/strategy-builder/customize | Clone and validate template updates |
| POST | /api/strategy-builder/validate | Validate strategy configuration |
| POST | /api/strategy-builder/preview | Date-filtered OHLC, indicators, before-cost signals, optional IPM8 metrics |
| POST | /api/signal/generate | Unified entry point: mode=criteria or mode=strategy |
| POST | /api/strategy-builder/generate | Direct strategy generation (existing route) |
| GET | /api/strategy-builder/runs/{run_id} | Persisted run audit, completed/active/pending data |
| GET | /api/strategy-builder/runs/{run_id}/chart?symbol=RELIANCE | Historical bars/overlays and persisted trade markers |
| GET | /api/strategy-builder/runs/{run_id}/download?file=signals.csv | Run artifact (allowlisted filename) |
| POST | /api/strategy-builder/runs/{run_id}/backtest | Reuse exact persisted completed signal file |
| POST | /api/strategy-builder/backtest | Generate and backtest a new run |
| POST | /api/validate_signal | Dashboard-compatible run-ID handoff or existing legacy CSV mode |
| GET/POST/PUT/DELETE | /api/strategy-builder/strategies[/{id}] | Persistent strategy config CRUD |

Example requests:
```json
{"mode":"strategy","template_id":"SMA_CROSSOVER","symbols":["RELIANCE","TCS"],"start_date":"2020-01-01","end_date":"2026-12-04"}
```
You may use exactly one strategy source (template_id with optional updates, strategy_id, or full config). Instead of explicit symbols, pass universe=nifty50, nse500 or all. Optional sector filter works on the selected universe. Date format YYYY-MM-DD. Strategy mode rejects criteria-specific assignments/rules. The backend stores results under reports/strategy_builder/{run_id}. Backtests sourced from a saved run use the exact persisted signal records; unique backtest subdirectories prevent overwriting old runs. Chart data is read from the installed historical dataset bounded to the run's recorded per-stock date range, while markers are persisted from the run. If historical prices are revised later, candles/overlays may change; no immutable OHLC snapshot is stored.

## NSE500 membership — source still required
The bundled data contains 2,429 discovered equity symbols and 50 NIFTY50 members, but no NSE500 membership file. The earlier five-stock fallback was not a verified index constituent list. The loader now explicitly reports unavailable instead of misleadingly showing five stocks, and the UI disables that selection. To enable it, place a verified constituent snapshot with a Symbol column at `data3/universe/NSE500.csv` (alternative: NIFTY500.csv). Approximately 500 distinct symbols are required; unavailable local price coverage is reported separately. A verified historical folder may be used if present. Snapshot-based backtests do not eliminate survivorship bias. Do not create the membership list by selecting an arbitrary 500 NSE symbols.

## Verification performed (bundled snapshot)
- 10 existing strategy executor tests: passed.
- 9 existing indicator tests: passed.
- 8 new integration tests: passed (sizing, catalogue, NSE500 source handling, preview, saved-run reuse, zero/partial results, storage CRUD, HTTP handoff including legacy criteria generation).
- All 14 presets: completed/active/pending signal counts match pre-change audit across RELIANCE, HDFCBANK, INFY, TCS (2020-01-01 through 2026-12-04); all completed trades executed in the test, all previews serialized successfully.
- Actual local HTTP requests: generation, chart, downloadable CSV, persisted backtest, dashboard-compatible validation; response and artifact checks passed.
- Inline and external JavaScript syntax checks passed. A real headless browser launch was attempted but the environment's Chromium executable is missing. Visual browser QA and manual interactive confirmation remain outstanding. Full unrelated pytest suite was not run in this environment.

Run focused tests:
```bash
PYTHONPATH=.:src python -m unittest discover -s tests -p 'test_strategy_builder*.py' -v
PYTHONPATH=.:src python -m unittest discover -s tests -p 'test_preset_indicators.py' -v
PYTHONPATH=.:src python tests/manual/preset_regression.py
```

The existing four categories are preserved. Additional strategy categories and fully custom rule-building UI should be reviewed separately rather than adding unapproved trading rules. Custom strategy storage and API remain functional; this revision provides preset parameter editing and saving a custom copy, not a complete generic visual rule editor.
