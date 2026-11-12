"""
service.py — Unified API Service for QUANTLAB Signal Generation layer.
"""
import logging
from typing import Dict, Any, Optional, List
import pandas as pd

from signal_generation.data.loader import (
    load_symbol,
    get_symbol_list,
    get_data_status,
    load_all
)
from signal_generation.evaluation.evaluator import evaluate_stock
from signal_generation.recommendation.recommender import recommend
from signal_generation.signal_export.exporter import export_signals

logger = logging.getLogger(__name__)


def get_status() -> Dict[str, Any]:
    """Retrieve market data status and inventory summary."""
    return get_data_status()


def search_symbols(query: str = "", limit: int = 50) -> List[str]:
    """Search and filter available stock symbols."""
    symbols = get_symbol_list()
    if query:
        q = query.strip().upper()
        symbols = [s for s in symbols if q in s]
    return symbols[:limit]


def evaluate(symbol: str) -> List[Dict[str, Any]]:
    """Run walk-forward evaluation on candidate strategies for a symbol."""
    df = load_symbol(symbol)
    if df is None:
        return []
    return evaluate_stock(symbol, df)


def get_recommendation(symbol: str) -> Dict[str, Any]:
    """Return the optimal recommended strategy for a given stock."""
    df = load_symbol(symbol)
    if df is None:
        return {
            "symbol": symbol,
            "recommended_strategy": None,
            "label": None,
            "params": {},
            "score": None,
            "reason": f"Stock {symbol} not found in historical data",
            "all_results": []
        }
    return recommend(symbol, df)


def generate_and_export(
    assignments: Dict[str, Dict[str, Any]],
    run_id: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> Dict[str, Any]:
    """
    Generate signals for selected stock-strategy assignments and export CSV.
    assignments: {symbol: {"strategy": str, "params": dict}}
    """
    data_map: Dict[str, pd.DataFrame] = {}
    for symbol in assignments:
        clean_sym = symbol.replace(".NS", "").strip().upper()
        df = load_symbol(clean_sym)
        if df is not None:
            data_map[clean_sym] = df

    return export_signals(
        assignments=assignments,
        data_map=data_map,
        run_id=run_id,
        start_date=start_date,
        end_date=end_date
    )

