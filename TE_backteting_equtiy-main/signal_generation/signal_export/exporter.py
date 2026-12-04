"""
exporter.py — Generates signal CSV compatible with QUANTLAB backtesting engine.

Output format: Stock,Entry Date,Entry Price,Exit Date,Close Price
Execution convention: SAME_BAR_CLOSE (documented as optimistic assumption)

NOTE: Executing at the same bar's closing price at which the signal was
calculated is an optimistic modelling assumption. It assumes the signal
is known before the bar closes, which is a simplification. This is
documented per project policy.
"""
import os
import sys
import json
import logging
import uuid
from typing import Dict, Any, Optional
from datetime import datetime
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SRC = os.path.join(_BASE_DIR, "src")
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from signal_generation.strategies.adapter import run_strategy

SIGNAL_COLUMNS = ["Stock", "Entry Date", "Entry Price", "Exit Date", "Close Price"]
REPORTS_DIR = os.path.join(_BASE_DIR, "reports")


def generate_signals_for_stock(
    symbol: str,
    df: pd.DataFrame,
    strategy_name: str,
    params: dict,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> pd.DataFrame:
    """
    Generate BUY/SELL signals and build discrete non-overlapping trade pairs.
    Returns DataFrame matching SIGNAL_COLUMNS.
    SAME_BAR_CLOSE: entry and exit prices are the Close price on the signal date.
    """
    clean_sym = symbol.replace(".NS", "").strip().upper()
    df_signals = run_strategy(strategy_name, df, **params)
    if df_signals is None or "Signal" not in df_signals.columns:
        return pd.DataFrame(columns=SIGNAL_COLUMNS)

    # Filter date range if specified
    if start_date:
        df_signals = df_signals[df_signals.index >= pd.to_datetime(start_date)]
    if end_date:
        df_signals = df_signals[df_signals.index <= pd.to_datetime(end_date)]

    trades = []
    in_pos = False
    entry_price = None
    entry_date = None

    for date, row in df_signals.iterrows():
        sig = int(row.get("Signal", 0))
        close_col = "Close" if "Close" in row.index else ("Adj Close" if "Adj Close" in row.index else None)
        if close_col is None:
            continue
        price = row.get(close_col, None)
        if price is None or not np.isfinite(float(price)):
            continue
        price = float(price)

        if sig == 1 and not in_pos:
            in_pos = True
            entry_price = price
            entry_date = date
        elif sig == -1 and in_pos and entry_date is not None:
            trades.append({
                "Stock": clean_sym,
                "Entry Date": entry_date.strftime("%Y-%m-%d") if hasattr(entry_date, "strftime") else str(entry_date),
                "Entry Price": round(entry_price, 4),
                "Exit Date": date.strftime("%Y-%m-%d") if hasattr(date, "strftime") else str(date),
                "Close Price": round(price, 4),
            })
            in_pos = False

    # If position remains open at the end of the history
    if in_pos and entry_date is not None:
        last_date = df_signals.index[-1]
        last_price = float(df_signals.iloc[-1].get("Close", df_signals.iloc[-1].get("Adj Close", entry_price)))
        trades.append({
            "Stock": clean_sym,
            "Entry Date": entry_date.strftime("%Y-%m-%d") if hasattr(entry_date, "strftime") else str(entry_date),
            "Entry Price": round(entry_price, 4),
            "Exit Date": last_date.strftime("%Y-%m-%d") if hasattr(last_date, "strftime") else str(last_date),
            "Close Price": round(last_price, 4),
        })

    return pd.DataFrame(trades, columns=SIGNAL_COLUMNS)


def export_signals(
    assignments: Dict[str, Dict[str, Any]],
    data_map: Dict[str, pd.DataFrame],
    run_id: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> Dict[str, Any]:
    """
    assignments: {symbol: {"strategy": str, "params": dict}}
    data_map: {symbol: df_ohlcv}
    Generates standardized signal CSV file and an audit JSON report.
    """
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]

    os.makedirs(REPORTS_DIR, exist_ok=True)
    csv_path = os.path.join(REPORTS_DIR, f"signals_{run_id}.csv")
    audit_path = os.path.join(REPORTS_DIR, f"audit_{run_id}.json")

    all_trades: List[pd.DataFrame] = []
    errors: List[str] = []
    audit: Dict[str, Any] = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(),
        "execution_convention": "SAME_BAR_CLOSE",
        "modeling_assumption": "Signals execute at the closing price of the signal date (optimistic modeling assumption).",
        "assignments": {},
        "date_filter": {"start_date": start_date, "end_date": end_date}
    }

    for symbol, assignment in assignments.items():
        clean_sym = symbol.replace(".NS", "").strip().upper()
        strat = assignment.get("strategy", "SMA")
        params = assignment.get("params", {})
        df = data_map.get(clean_sym)
        if df is None:
            errors.append(f"{clean_sym}: No OHLCV data found")
            continue
        try:
            df_trades = generate_signals_for_stock(
                clean_sym, df, strat, params, start_date=start_date, end_date=end_date
            )
            all_trades.append(df_trades)
            audit["assignments"][clean_sym] = {
                "strategy": strat,
                "params": params,
                "trades_count": len(df_trades)
            }
        except Exception as e:
            errors.append(f"{clean_sym}: {str(e)}")
            logger.error(f"Error generating signals for {clean_sym}: {e}", exc_info=True)

    if all_trades:
        combined = pd.concat(all_trades, ignore_index=True)
        # Order by Entry Date, then Stock alphabetically
        combined["_sort_date"] = pd.to_datetime(combined["Entry Date"], errors="coerce")
        combined = combined.sort_values(by=["_sort_date", "Stock"]).drop(columns=["_sort_date"]).reset_index(drop=True)
    else:
        combined = pd.DataFrame(columns=SIGNAL_COLUMNS)

    combined.to_csv(csv_path, index=False)
    audit["total_trades"] = len(combined)
    audit["errors"] = errors

    with open(audit_path, "w") as f:
        json.dump(audit, f, indent=2)

    logger.info(f"Signal export complete: {len(combined)} trades saved to {csv_path}")
    return {
        "run_id": run_id,
        "csv_path": csv_path,
        "audit_path": audit_path,
        "n_trades": len(combined),
        "assignments": audit["assignments"],
        "preview_rows": combined.head(30).to_dict(orient="records"),
        "errors": errors
    }

