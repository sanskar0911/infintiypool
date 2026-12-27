"""Run defaults. Every value can be overridden for a single run from the command line (see main.py)."""
import os

# ---- primary (signal-file) engine ------------------------------------------------------------
INITIAL_CAPITAL = 10_000_000.0   # Rs 1,00,00,000
ALLOCATION_PCT = 0.05            # fraction of CURRENT available cash per entry
SLIPPAGE = 0.0005                # 0.05% per side
BUY_CHARGE = 0.000504            # 0.0504% of buy-side trade value
SELL_CHARGE = 0.001354           # 0.1354% of sell-side trade value
RISK_FREE_RATE = 0.06            # annual, for trade-level Sharpe / Sortino
DAYS_IN_YEAR = 365.0             # calendar-day annualisation

DEFAULT_SIGNAL_FILE = "data/finalsignal.csv"
DEFAULT_OUTPUT_DIR = "output"

# ---- optional, separate market-data verification tool (NOT used by the primary result) -------
OHLCV_DIR = os.environ.get("IPM8_OHLCV_DIR", "ohlcv_data")
SYMBOL_MAP = None
