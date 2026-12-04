"""
service.py — Unified API Service for QUANTLAB Signal Generation layer.
"""
import logging
from typing import Dict, Any, Optional, List
import pandas as pd

from signal_generation.data.loader import (
    load_symbol,
    get_symbol_list,
    get_nse500_symbols,
    get_nifty50_symbols,
    get_company_names,
    get_data_status,
    load_all
)
from signal_generation.evaluation.evaluator import evaluate_stock, evaluate_stock_loop_engineering
from signal_generation.recommendation.recommender import recommend
from signal_generation.signal_export.exporter import export_signals
from signal_generation.screening.fundamental_screener import (
    get_fundamentals_status,
    screen_stocks,
)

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


def get_recommendation(symbol: str, loop_engineering: bool = False) -> Dict[str, Any]:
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
            "loop_iterations": 0,
            "all_results": []
        }
    if loop_engineering:
        return evaluate_stock_loop_engineering(symbol, df)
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


def get_fundamentals_info() -> Dict[str, Any]:
    """Return fundamental dataset status and approved parameter metadata."""
    return get_fundamentals_status()


def run_fundamental_screen(
    scope: str = "universe",
    selected_symbols: Optional[List[str]] = None,
    conditions: Optional[List[Dict[str, Any]]] = None,
    logic: str = "AND",
) -> Dict[str, Any]:
    """Screen stocks using the approved fundamental parameters for the requested scope."""
    scope_clean = (scope or "universe").strip().lower()
    if scope_clean == "nifty50":
        candidates = get_nifty50_symbols()
    elif scope_clean == "nse500":
        candidates = get_nse500_symbols()
    elif scope_clean == "selected":
        candidates = [str(s).strip().upper() for s in (selected_symbols or []) if str(s).strip()]
    else:
        candidates = get_symbol_list()

    res = screen_stocks(
        candidate_symbols=candidates,
        conditions=conditions or [],
        company_names=get_company_names(),
        logic=logic,
    )
    res["scope"] = scope_clean
    return res

