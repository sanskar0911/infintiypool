"""
adapter.py — Adapter to existing src/strategies implementations.
Preserves existing strategies (SMA, EMA, RSI) without code duplication.
"""
import os
import sys
from typing import Dict, Any, Optional
import pandas as pd

_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SRC = os.path.join(_BASE_DIR, "src")
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from strategies.factory import StrategyFactory
from strategies.base import BaseStrategy

AVAILABLE_STRATEGIES = {
    "SMA": {
        "label": "SMA Crossover (20/50)",
        "default_params": {"short_window": 20, "long_window": 50}
    },
    "EMA": {
        "label": "EMA Crossover (12/26)",
        "default_params": {"short_window": 12, "long_window": 26}
    },
    "RSI": {
        "label": "RSI Mean-Reversion (14, 30/70)",
        "default_params": {"period": 14, "oversold": 30.0, "overbought": 70.0}
    }
}


def get_strategy(name: str, **params) -> BaseStrategy:
    """Return an instantiated strategy object using StrategyFactory."""
    return StrategyFactory.get_strategy(name, **params)


def run_strategy(name: str, df: pd.DataFrame, **params) -> pd.DataFrame:
    """Generate signals for a given strategy and OHLCV DataFrame."""
    strategy = get_strategy(name, **params)
    return strategy.generate_signals(df)
