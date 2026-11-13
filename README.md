# InfinityPool — Institutional Equity Quantitative Backtesting & RAG Framework

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-25%20passed-brightgreen.svg)](tests/)

A production-grade, modular Python framework for backtesting equity strategies on Indian Equities (NSE stock equities and Nifty 50 benchmark comparison), integrated with a Madrid Protocol AI RAG knowledge system and an interactive Streamlit UI dashboard.

---

## 🚀 Key Features

- **Order-Driven Backtesting Engine**:
  - Event-driven bar-by-bar simulation with point-in-time safe execution timing (`NEXT_BAR_OPEN`).
  - Realistic transaction cost models (basis points brokerage & fixed fees) and market slippage models.
  - Mark-to-market portfolio state tracking, cash position management, and trade logging.

- **Modular Strategy Engine**:
  - Strategy Factory Pattern supporting SMA Crossover, EMA Crossover, RSI, and custom quantitative strategies.
  - Parameter grid sweeps, walk-forward analysis, and out-of-sample split auditing for bias prevention (look-ahead bias, survivorship bias).

- **Quantitative Analytics & Risk Metrics**:
  - Total Return, CAGR, Annualized Volatility, Sharpe Ratio, Sortino Ratio, Maximum Drawdown, and Calmar Ratio.
  - Benchmark comparison against Nifty 50 index data.
  - Publication-grade chart generation for equity curves, drawdown plots, rolling Sharpe ratios, and returns distribution.

- **Madrid Pipeline & AI RAG Knowledge System**:
  - RAG chain powered by vector embeddings and TF-IDF fallback for financial & quantitative query retrieval.
  - Structured Madrid protocol decoder/encoder for strategy signal synthesis and natural language report generation.
  - Interactive LLM agent tools with local fallback execution.

- **Interactive Streamlit UI & Dashboard**:
  - Multi-page web dashboard for live backtesting, visualization, system diagnostics, and strategy fact sheet export.

---

## 📁 Repository Structure

```text
infinitypool/
├── README.md                          # Primary repository documentation
└── TE_backteting_equtiy-main/         # Core Quantitative Framework
    ├── README.md                      # Inner technical framework guide
    ├── requirements.txt               # Package dependencies
    ├── .env.example                   # Environment configuration template
    │
    ├── data/                          # Market datasets
    │   ├── raw/                       # Daily OHLCV data CSVs (INFY, RELIANCE, TCS, etc.)
    │   └── processed/                 # Cleaned benchmark & stock data (NIFTY50.csv)
    │
    ├── docs/                          # Architecture & Technical Documentation
    │   ├── backtesting_engine.md      # Modular Order-Driven Engine Architecture
    │   ├── execution_model.md         # Point-in-time safe execution mechanics
    │   ├── portfolio_state.md         # Portfolio state & P&L tracking specs
    │   ├── transaction_costs.md       # Fee & brokerage models
    │   ├── slippage.md                # Slippage models
    │   ├── madrid_pipeline.md         # Madrid RAG & encoding specs
    │   └── RAG_ARCHITECTURE.md        # Vector store & retriever architecture
    │
    ├── src/                           # Core Engine Source Code
    │   ├── engine/                    # Event-driven BacktestEngine package
    │   ├── rag/                       # RAG retriever, embeddings, vector store & Madrid decoder
    │   ├── agent/                     # Autonomous quantitative agent tools & loop
    │   ├── pages_ui/                  # Streamlit dashboard pages
    │   ├── backtester.py              # Engine entry wrapper
    │   ├── metrics.py                 # Risk & quantitative KPIs calculator
    │   ├── visualization.py           # Publication-grade chart generator
    │   └── server.py                  # Standalone API server
    │
    ├── knowledge_base/                # Structured Quant & Finance RAG Knowledge Base
    │   ├── 01_backtesting/            # Backtesting fundamentals & bar timing docs
    │   ├── 02_strategies/             # SMA, RSI, EMA strategy specifications
    │   ├── 03_metrics/                # CAGR, Sharpe, Drawdown metrics docs
    │   ├── 04_execution/              # Cost & slippage models
    │   ├── 05_risk/                   # Risk management rules
    │   ├── 06_biases/                 # Look-ahead & survivorship bias docs
    │   └── ...                        # Advanced research & AI guidelines
    │
    ├── results/                       # Generated charts & fact sheets
    ├── tests/                         # Pytest unit & integration test suite
    └── evaluation/                    # RAG evaluation scripts & query datasets
```

---

## 🛠️ Quickstart Guide

### 1. Environment Setup

Clone the repository and install the dependencies:

```bash
git clone https://github.com/sanskar0911/infintiypool.git
cd infintiypool/TE_backteting_equtiy-main
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Test Suite

Verify system integrity by executing the automated test suite:

```bash
python -m pytest
```

### 3. Launch Streamlit Web UI Dashboard

To launch the interactive quantitative backtesting dashboard:

```bash
streamlit run src/server.py
```

---

## 📊 Backtesting Workflow Example

```python
from src.engine.config import BacktestConfig, ExecutionTiming
from src.engine.engine import BacktestEngine
from src.strategies.sma_crossover import SMACrossoverStrategy
import pandas as pd

# Load stock dataset
df = pd.read_csv("data/processed/NIFTY50.csv", parse_dates=["Date"], index_col="Date")

# Configure Backtest Engine
config = BacktestConfig(
    initial_capital=100000.0,
    execution_timing=ExecutionTiming.NEXT_BAR_OPEN,
    slippage_bps=5.0      # 5 bps market slippage
)

# Instantiate strategy and run backtest
strategy = SMACrossoverStrategy(short_window=20, long_window=50)
engine = BacktestEngine(config=config, strategy=strategy)
result = engine.run(df)

# Print Summary Metrics
print(f"Total Return: {result.total_return:.2%}")
print(f"Sharpe Ratio: {result.sharpe_ratio:.2f}")
print(f"Max Drawdown: {result.max_drawdown:.2%}")
```

---

## 🧮 Signal-File Engine — Assumptions

Defaults live in `config.py` and can be overridden per run (`--capital`, `--allocation`, `--slippage`, `--buy-charge`, `--sell-charge`, `--risk-free`).

### Capital & Position Sizing

- Starting capital is ₹1,00,00,000 in a single shared cash pool across all stocks.
- Each entry is sized at **5% of current available cash**, not of total equity, so position size shrinks while capital is locked in open trades.
- Buy charges are reserved inside the allocation before sizing: `shares = floor(cash × 5% ÷ (1 + buy_charge) ÷ buy_price)`. Whole shares only.
- Long-only, no leverage, no shorting.
- One open position per symbol. A duplicate entry, or an entry where the allocation cannot buy one share, is skipped and logged in `skipped_trades.csv`.

### Execution & Costs

- Slippage is a flat 0.05% per side, always adverse: `buy = entry × 1.0005`, `sell = close × 0.9995`.
- Charges are flat rates on trade value: 0.0504% on buys and 0.1354% on sells. These are configured combined rates, not a specific broker's contract note.
- Every order fills in full at the slipped price; there are no volume limits or partial fills.
- Cash is debited on the entry date and credited on the exit date, with no settlement lag.

### Same-Date Event Order

1. Scheduled exits
2. Entries, alphabetical by symbol
3. Exits of positions opened that same day
4. Force-close of active trades (period-end date only)

- Exit proceeds are reusable by same-day entries.
- Alphabetical ordering decides who gets cash on crowded days, so results are order-dependent.

### Active Trades

- The period end is the latest date in the signal file.
- Trades still active are force-closed on that date at their supplied `Close Price`, with exit slippage and sell charges applied.
- No positions remain open after the run.

### Metrics

- **Equity & drawdown** are realized-event curves: equity changes only on exit dates. They are not daily mark-to-market, so drawdowns inside open positions are not captured.
- **Trade return** is net P&L ÷ buy cash outflow (return on deployed cost, not on total equity).
- **CAGR** uses calendar days (365), measured from the first entry to the last exit.
- **Calmar** = CAGR ÷ |max drawdown|, using the realized-event drawdown.
- **Sharpe / Sortino** are trade-level, not daily:
  - Risk-free rate is 6% annual, prorated per trade as `(1.06)^(holding days ÷ 365) − 1`.
  - Annualised by `√(365 ÷ mean holding days)`, which treats trades as independent and sequential even though they overlap and share capital.
  - Sortino downside deviation is the root mean square of negative excess returns over all trades.
- **Monthly / yearly returns** bucket P&L by exit date; return = period P&L ÷ realized equity at period start.
