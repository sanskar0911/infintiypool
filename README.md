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
    commission_bps=10.0,  # 10 bps transaction fee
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

