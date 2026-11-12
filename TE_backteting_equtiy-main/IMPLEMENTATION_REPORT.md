# QUANTLAB — Architecture Refactoring & Signal Generation Implementation Report

## Executive Summary
This report documents the architectural refactoring, feature extension, and policy enforcement executed on the **QUANTLAB Indian Equity Backtesting** project.

The application has been organized into three decoupled layers:
1. `signal_generation` (ACTIVE)
2. `backtesting` (ACTIVE)
3. `fno` (DEFERRED / DISABLED)

---

## 1. Architectural Partitioning

```
QUANTLAB / TE_backteting_equtiy-main/
│
├── signal_generation/                 [ACTIVE LAYER]
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py                  (NSE 500 local CSV discovery, normalization, date indexing)
│   ├── strategies/
│   │   ├── __init__.py
│   │   └── adapter.py                 (Adapter to existing SMA, EMA, RSI strategy factory)
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluator.py               (Walk-forward 70/30 OOS testing, 5-trade min qualification)
│   ├── recommendation/
│   │   ├── __init__.py
│   │   └── recommender.py             (Composite multi-metric scoring & optimal strategy selection)
│   ├── signal_export/
│   │   ├── __init__.py
│   │   └── exporter.py                (Exact 5-column CSV export + JSON audit manifest)
│   ├── service.py                     (Unified facade for status, search, evaluate, export)
│   └── __init__.py
│
├── backtesting/                       [ACTIVE LAYER]
│   ├── service.py                     (Unified backtesting & LLM validation facade)
│   └── __init__.py
│
├── fno/                               [DEFERRED LAYER]
│   └── README.md                      (Architecture stub; derivatives logic fully disabled)
│
├── src/                               (Core engine, strategies, LLM auditor, and UI server)
│   ├── engine/                        (Event-driven simulation, cost model, position sizing)
│   ├── strategies/                    (SMA, EMA, RSI implementations)
│   ├── llm/                           (Quantitative LLM auditor & validator)
│   └── server.py                      (Interactive dark-mode web dashboard & API server)
│
├── tests/                             (Full automated test suite - 49 test cases)
└── reports/                           (Output directory for generated signals & audit logs)
```

---

## 2. Complete Removal of MetaTrader 5 (MT5)

All MT5 runtime dependencies, adapter classes, CLI conversion utilities, and test scripts have been permanently removed:
- Deleted: `check_mt5_sma.py`
- Deleted: `fix_mt5_volume.py`
- Deleted: `src/engine/mt5_adapter.py`
- Deleted: `tools/convert_mt5_csv_to_json.py`
- Deleted: `tools/convert_to_mt5.py`
- Deleted: `tests/test_convert_mt5_csv_to_json.py`
- Deleted: `tests/test_convert_to_mt5.py`
- Updated: `src/engine/__init__.py` to remove `MT5ReconciliationAdapter` and `MT5ExecutionRecord`.
- Updated: `data/metatrader5/README.md` and `validation/mt5/README.md` with deprecation and archive notices.
- Application now starts and runs completely independently of MT5.

---

## 3. Strict Execution Policy — SAME_BAR_CLOSE ONLY

### Policy Details
The application strictly enforces `SAME_BAR_CLOSE`:
- `ExecutionTiming` enum reduced strictly to `[SAME_BAR_CLOSE]`.
- All alternative execution timing options (`NEXT_BAR_OPEN`, `NEXT_BAR_CLOSE`) removed from configurations, function signatures, dropdowns, and execution models.
- If any invalid timing string is passed to `run_backtest()`, a `ValueError` is raised immediately.

### Optimistic Modeling Assumption
When signals are evaluated at the completed closing price of bar $T$, executing at that same closing price assumes zero delay between signal generation and order fill. This is documented explicitly across:
- The UI navigation and execution banner.
- Backtest summary reports and configuration comments.
- Signal export metadata and audit JSON files.

---

## 4. Signal Generation Layer Implementation

### 4.1 NSE 500 OHLCV Ingestion (`signal_generation/data/loader.py`)
- Ingests real local historical data from:
  - `data/raw/Data NSE500 26Feb24 without outstanding shares/*.NS.csv` (501 stocks)
  - `data/raw/*.csv` (`HDFCBANK.csv`, `ICICIBANK.csv`, `INFY.csv`, `RELIANCE.csv`, `TCS.csv`)
- Strict data hygiene: DatetimeIndex sorting, duplicate removal, NaN OHLCV filtering, `.NS` suffix stripping for display.
- Zero synthetic data and zero external paid market data APIs.

### 4.2 Strategy Adapter (`signal_generation/strategies/adapter.py`)
- Adapts existing strategy classes (`SMACrossoverStrategy`, `EMACrossoverStrategy`, `RSIStrategy`) via `StrategyFactory.get_strategy()`.
- Zero duplicated indicator code.

### 4.3 Walk-Forward Evaluation & Scoring (`signal_generation/evaluation/evaluator.py`)
- 70% In-Sample training / 30% Out-of-Sample (OOS) validation window split.
- Minimum trade qualification threshold: requires at least **5 completed trades** in the OOS validation window. Strategies with fewer than 5 trades are disqualified.
- Transparent multi-metric scoring formula:
  $$\text{Score} = 0.25 \times \text{Sharpe}_{\text{norm}} + 0.20 \times \text{CAGR}_{\text{norm}} + 0.20 \times (1 - \text{MaxDD}_{\text{norm}}) + 0.15 \times \text{WinRate} + 0.10 \times \text{PF}_{\text{norm}} + 0.10 \times \text{Sortino}_{\text{norm}}$$

### 4.4 Strategy Recommendation (`signal_generation/recommendation/recommender.py`)
- Determines the best performing strategy per stock based on the composite out-of-sample score.
- Returns explicit explanations and full metric breakdowns.

### 4.5 Standardized Signal Exporter (`signal_generation/signal_export/exporter.py`)
- Exactly 5 columns matching the backtesting engine specification:
  `Stock,Entry Date,Entry Price,Exit Date,Close Price`
- Strictly adheres to `SAME_BAR_CLOSE` pricing (entry and exit prices are the closing prices on the signal dates).
- Prevents overlapping positions (no duplicate entries while holding).
- Generates corresponding audit JSON manifest (`reports/audit_<run_id>.json`).

---

## 5. UI Integration & Multi-Tab Terminal (`src/server.py`)

The standalone dark-mode terminal provides 3 top-level navigation tabs:
1. **1. Signal Generation**:
   - Stock universe search & multi-select chips (500+ NSE 500 stocks).
   - "Top 5 Leaders", "Select Filtered", and "Clear All" quick-actions.
   - Walk-forward strategy evaluation & recommendation table with customizable strategy assignments (exactly one strategy per stock).
   - Date range selector, "Generate Signal File" button, and direct download links for CSV and JSON audit manifests.
   - "Send to Backtester ➔" handoff button.
2. **2. Equity Backtesting**:
   - SAME_BAR_CLOSE policy badge and disclaimer.
   - Signal file selector / upload preview.
   - Capital (₹1 Crore baseline), 5% position sizing, Indian statutory costs (STT, Stamp Duty, Brokerage, GST), and adverse slippage (0.05%).
   - Interactive metrics cards, daily mark-to-market equity curve, drawdown charts, trade ledger table, and year-by-year performance.
   - **LLM Validation Subtab**: Integrated quantitative auditor reconciling engine metrics with 20 algorithmic sanity assertions.
3. **3. F&O (Coming Soon)**:
   - Dedicated inactive notice explaining that derivatives calculations, options chains, and futures trading are intentionally disabled.

---

## 6. Verification & Automated Test Suite

Every unit and integration test passed with 100% success across 49 test cases:

```powershell
pytest tests/ -v
```

### Test Results Breakdown:
- `tests/test_signal_generation.py`: **14 / 14 PASSED** (Data loader, strategy adapter, no-lookahead check, evaluator, recommender, 5-column CSV export, non-overlapping trades)
- `tests/test_backtest.py`: **4 / 4 PASSED** (Signal generation, SAME_BAR_CLOSE simulation, metrics calculation, benchmark comparison)
- `tests/test_engine.py`: **10 / 10 PASSED** (Position sizing, slippage, statutory transaction costs, buy/sell portfolio updates, valuation identity, P&L separation)
- `tests/test_quantlab_v11.py`: **9 / 9 PASSED** (YAML baseline loading, cost schedules, adverse slippage, order sequencing, terminal liquidation, metrics formulas, signal backtest, SAME_BAR_CLOSE enforcement)
- `tests/test_agent.py`: **2 / 2 PASSED** (Workflow execution, iteration ceiling)
- `tests/test_rag.py`: **4 / 4 PASSED** (Knowledge base loader, chunker, retriever, retrieval evaluation)
- `tests/test_madrid_pipeline.py`: **5 / 5 PASSED** (Language detection, terminology encoding/decoding, token accounting, pipeline execution)
- `tests/test_finalsignal_metrics.py`: **1 / 1 PASSED** (264-trade benchmark validation)

**Total: 49 PASSED, 0 FAILED**

---

## 7. How to Run

### Start the Web Application
```powershell
python TE_backteting_equtiy-main/src/app.py
```
Open `http://localhost:8000` in any browser.

### Run the Test Suite
```powershell
python -m pytest TE_backteting_equtiy-main/tests/ -v
```

