"""
service.py — Unified API Service for QUANTLAB Backtesting layer.
Coordinates event-driven simulation, metrics calculation, and LLM validation.
"""
import os
import sys
from typing import Dict, Any, Tuple, Optional
import pandas as pd

_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC = os.path.join(_BASE_DIR, "src")
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from engine.config import BacktestConfig, ExecutionTiming, get_default_baseline_config
from engine.signal_ingestion import (
    load_and_standardize_signals,
    run_signal_backtest,
    run_signal_backtest_with_plots
)
from engine.engine import BacktestEngine, run_backtest
from llm.llm_validator import QuantitativeLLMValidator, run_llm_validation_audit
from metrics import calculate_metrics


def run_signals(
    signal_source,
    initial_capital: float = 10000000.0,
    sizing_pct: float = 0.05,
    slippage_bps: float = 5.0,
    brokerage_bps: float = 3.0,
    stt_sell_bps: float = 10.0,
    stamp_duty_buy_bps: float = 1.5,
    gst_bps: float = 18.0,
    include_plots: bool = False,
    output_dir: Optional[str] = None
) -> Dict[str, Any]:
    """
    Run backtest on a signal file (CSV or DataFrame) with full event-driven ledger.
    Strictly follows SAME_BAR_CLOSE execution policy.
    """
    if include_plots and output_dir:
        return run_signal_backtest_with_plots(
            signal_file=signal_source,
            output_dir=output_dir,
            initial_capital=initial_capital,
            sizing_pct=sizing_pct,
            slippage_bps=slippage_bps,
            brokerage_bps=brokerage_bps,
            stt_sell_bps=stt_sell_bps,
            stamp_duty_buy_bps=stamp_duty_buy_bps,
            gst_bps=gst_bps
        )
    return run_signal_backtest(
        signal_file=signal_source,
        initial_capital=initial_capital,
        sizing_pct=sizing_pct,
        slippage_bps=slippage_bps,
        brokerage_bps=brokerage_bps,
        stt_sell_bps=stt_sell_bps,
        stamp_duty_buy_bps=stamp_duty_buy_bps,
        gst_bps=gst_bps
    )


def audit_backtest(
    metrics: Dict[str, Any],
    portfolio_df: pd.DataFrame,
    trade_log_df: pd.DataFrame,
    api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    Run Quantitative LLM audit & validation on backtest results.
    """
    validator = QuantitativeLLMValidator(api_key=api_key)
    return validator.audit(
        metrics=metrics,
        portfolio_df=portfolio_df,
        trades_df=trade_log_df
    )

