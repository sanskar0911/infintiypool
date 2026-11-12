"""
recommender.py — Strategy recommendation based on out-of-sample evaluation.
"""
from typing import Dict, Any, List, Optional
import pandas as pd
from signal_generation.evaluation.evaluator import evaluate_stock


def recommend(symbol: str, df: pd.DataFrame, evaluation_results: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Returns the recommended strategy for a stock.
    If evaluation_results is None, runs evaluate_stock first.
    """
    clean_sym = symbol.replace(".NS", "").strip().upper()
    if evaluation_results is None:
        evaluation_results = evaluate_stock(clean_sym, df)

    if not evaluation_results:
        return {
            "symbol": clean_sym,
            "recommended_strategy": None,
            "label": None,
            "params": {},
            "score": None,
            "reason": "Insufficient historical data for strategy evaluation",
            "all_results": []
        }

    qualified = [r for r in evaluation_results if r.get("qualified", False)]
    if not qualified:
        return {
            "symbol": clean_sym,
            "recommended_strategy": None,
            "label": None,
            "params": {},
            "score": None,
            "reason": "No reliable strategy recommendation (fewer than 5 validated trades in out-of-sample period)",
            "all_results": evaluation_results
        }

    best = max(qualified, key=lambda r: r.get("score", -999.0))
    return {
        "symbol": clean_sym,
        "recommended_strategy": best["strategy"],
        "label": best["label"],
        "params": best["params"],
        "score": round(best["score"], 4),
        "metrics": best["metrics"],
        "n_trades_val": best["n_trades_val"],
        "reason": f"Optimal out-of-sample score ({best['score']:.4f}) balancing Sharpe, CAGR, Drawdown, and Win Rate",
        "all_results": evaluation_results
    }

