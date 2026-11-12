"""
test_signal_generation.py

Comprehensive test suite for the signal_generation layer:
- Data loader (symbol discovery, caching, normalization)
- Strategy adapter (SMA, EMA, RSI)
- Evaluator (walk-forward validation, trade threshold)
- Recommender (composite score ranking, fallback handling)
- Signal exporter (5-column format, SAME_BAR_CLOSE policy, no overlapping trades)
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from signal_generation.data.loader import get_symbol_list, load_symbol, get_data_status
from signal_generation.strategies.adapter import run_strategy, AVAILABLE_STRATEGIES
from signal_generation.evaluation.evaluator import evaluate_stock, MIN_TRADES
from signal_generation.recommendation.recommender import recommend
from signal_generation.signal_export.exporter import generate_signals_for_stock, export_signals, SIGNAL_COLUMNS


@pytest.fixture
def synthetic_ohlcv():
    """200-day synthetic OHLCV DataFrame."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=200, freq="B")
    prices = 500.0 + np.cumsum(np.random.randn(200) * 3)
    prices = np.maximum(prices, 20.0)
    df = pd.DataFrame({
        "Open": prices * 0.998,
        "High": prices * 1.008,
        "Low": prices * 0.992,
        "Close": prices,
        "Adj Close": prices,
        "Volume": np.random.randint(50000, 500000, 200),
    }, index=dates)
    df.index.name = "Date"
    return df


# ─── Data Loader Tests ─────────────────────────────────────────────────────────

def test_symbol_list_not_empty():
    syms = get_symbol_list()
    assert len(syms) > 0, "Symbol list should contain discovered NSE 500 / raw stocks"


def test_symbol_list_sorted():
    syms = get_symbol_list()
    assert syms == sorted(syms), "Symbol list should be sorted alphabetically"


def test_load_known_symbol():
    for sym in ["INFY", "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK"]:
        df = load_symbol(sym)
        if df is not None:
            assert isinstance(df, pd.DataFrame)
            assert len(df) > 0
            for col in ["Open", "High", "Low", "Close"]:
                assert col in df.columns, f"{col} missing from loaded {sym}"
            assert df.index.is_monotonic_increasing, f"{sym} index not sorted chronologically"
            return
    pytest.skip("No individual raw CSVs found")


def test_data_status_summary():
    status = get_data_status()
    assert "total_symbols" in status
    assert status["total_symbols"] > 0
    assert "symbols" in status


# ─── Strategy Adapter Tests ────────────────────────────────────────────────────

@pytest.mark.parametrize("strat,params", [
    ("SMA", {"short_window": 10, "long_window": 30}),
    ("EMA", {"short_window": 10, "long_window": 30}),
    ("RSI", {"period": 14, "oversold": 30.0, "overbought": 70.0}),
])
def test_strategy_generates_signals(synthetic_ohlcv, strat, params):
    df_sig = run_strategy(strat, synthetic_ohlcv, **params)
    assert df_sig is not None
    assert "Signal" in df_sig.columns
    assert set(df_sig["Signal"].dropna().unique()).issubset({-1, 0, 1})


def test_sma_no_lookahead(synthetic_ohlcv):
    df_sig = run_strategy("SMA", synthetic_ohlcv, short_window=5, long_window=20)
    early = df_sig.iloc[:20]
    # No buy signals should occur before long window is populated
    assert not (early["Signal"] == 1).any()


# ─── Evaluator Tests ───────────────────────────────────────────────────────────

def test_evaluation_returns_candidates(synthetic_ohlcv):
    results = evaluate_stock("TEST", synthetic_ohlcv)
    assert isinstance(results, list)
    assert len(results) == len(AVAILABLE_STRATEGIES)
    for r in results:
        assert "strategy" in r
        assert "score" in r
        assert "qualified" in r
        assert "n_trades_val" in r


def test_evaluation_insufficient_data():
    df_tiny = pd.DataFrame({
        "Close": [100.0, 101.0, 102.0],
        "Open": [100.0, 101.0, 102.0],
        "High": [102.0, 103.0, 104.0],
        "Low": [99.0, 100.0, 101.0],
        "Volume": [1000, 1000, 1000]
    }, index=pd.date_range("2024-01-01", periods=3, freq="B"))
    results = evaluate_stock("TINY", df_tiny)
    assert len(results) == 0


# ─── Recommender Tests ─────────────────────────────────────────────────────────

def test_recommendation_structure(synthetic_ohlcv):
    rec = recommend("TEST", synthetic_ohlcv)
    assert rec["symbol"] == "TEST"
    assert "recommended_strategy" in rec
    assert "reason" in rec
    if rec["recommended_strategy"] is not None:
        assert rec["recommended_strategy"] in AVAILABLE_STRATEGIES


# ─── Signal Exporter Tests ────────────────────────────────────────────────────

def test_export_five_columns(synthetic_ohlcv):
    df_trades = generate_signals_for_stock("TEST", synthetic_ohlcv, "SMA", {"short_window": 10, "long_window": 30})
    assert list(df_trades.columns) == SIGNAL_COLUMNS


def test_export_no_overlapping_positions(synthetic_ohlcv):
    df_trades = generate_signals_for_stock("TEST", synthetic_ohlcv, "SMA", {"short_window": 10, "long_window": 30})
    if len(df_trades) < 2:
        return
    entry_dates = pd.to_datetime(df_trades["Entry Date"])
    exit_dates = pd.to_datetime(df_trades["Exit Date"])
    for i in range(len(df_trades) - 1):
        assert entry_dates.iloc[i+1] >= exit_dates.iloc[i], "Overlapping positions detected"


def test_export_multi_stock(synthetic_ohlcv, tmp_path):
    assignments = {
        "STOCK_A": {"strategy": "SMA", "params": {"short_window": 10, "long_window": 30}},
        "STOCK_B": {"strategy": "EMA", "params": {"short_window": 10, "long_window": 30}},
    }
    data_map = {"STOCK_A": synthetic_ohlcv, "STOCK_B": synthetic_ohlcv}

    import signal_generation.signal_export.exporter as exp_mod
    orig_dir = exp_mod.REPORTS_DIR
    exp_mod.REPORTS_DIR = str(tmp_path)
    try:
        res = export_signals(assignments, data_map, run_id="test_exp")
    finally:
        exp_mod.REPORTS_DIR = orig_dir

    assert os.path.isfile(res["csv_path"])
    assert os.path.isfile(res["audit_path"])
    df = pd.read_csv(res["csv_path"])
    assert list(df.columns) == SIGNAL_COLUMNS

