"""
evaluator.py — Walk-forward strategy evaluation for Indian Equities.

Scoring formula:
  score = 0.25*sharpe_norm + 0.20*cagr_norm + 0.20*(1 - maxdd_norm) + 0.15*winrate + 0.10*pf_norm + 0.10*sortino_norm

Constraint:
  Requires at least MIN_TRADES (default 5) completed trades in the out-of-sample validation window.
"""
import os
import sys
import logging
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SRC = os.path.join(_BASE_DIR, "src")
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from signal_generation.strategies.adapter import AVAILABLE_STRATEGIES, run_strategy

logger = logging.getLogger(__name__)

MIN_TRADES = 5
TRAIN_RATIO = 0.70


def _clamp(val: Any, lo: float = -5.0, hi: float = 5.0) -> float:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return 0.0
    return max(lo, min(hi, float(val)))


def _compute_composite_score(metrics: Dict[str, Any]) -> float:
    sharpe = _clamp(metrics.get("Sharpe Ratio", 0.0), -3.0, 3.0) / 3.0
    cagr = _clamp(metrics.get("CAGR", 0.0), -1.0, 1.0)
    maxdd = abs(_clamp(metrics.get("Maximum Drawdown", 0.0), -1.0, 0.0))
    winrate = _clamp(metrics.get("Win Rate", 0.0), 0.0, 1.0)
    pf = _clamp(metrics.get("Profit Factor", 0.0), 0.0, 4.0) / 4.0
    sortino = _clamp(metrics.get("Sortino Ratio", 0.0), -3.0, 3.0) / 3.0

    score = (
        0.25 * sharpe
        + 0.20 * cagr
        + 0.20 * (1.0 - maxdd)
        + 0.15 * winrate
        + 0.10 * pf
        + 0.10 * sortino
    )
    return float(score)


LOOP_PARAM_GRIDS: Dict[str, List[Dict[str, Any]]] = {
    "SMA": [
        {"short_window": 10, "long_window": 30},
        {"short_window": 15, "long_window": 45},
        {"short_window": 20, "long_window": 50},
        {"short_window": 20, "long_window": 100},
        {"short_window": 50, "long_window": 200},
    ],
    "EMA": [
        {"short_window": 8, "long_window": 21},
        {"short_window": 12, "long_window": 26},
        {"short_window": 15, "long_window": 50},
        {"short_window": 20, "long_window": 50},
    ],
    "RSI": [
        {"period": 10, "oversold": 25.0, "overbought": 75.0},
        {"period": 14, "oversold": 30.0, "overbought": 70.0},
        {"period": 14, "oversold": 35.0, "overbought": 65.0},
        {"period": 21, "oversold": 30.0, "overbought": 70.0},
    ],
}


def _eval_single_params(
    symbol: str,
    df: pd.DataFrame,
    split_idx: int,
    strat_name: str,
    label: str,
    params: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Evaluate one (strategy, params) tuple on the out-of-sample validation slice."""
    try:
        df_signals = run_strategy(strat_name, df, **params)
        if df_signals is None or "Signal" not in df_signals.columns:
            return None

        df_val_sig = df_signals.iloc[split_idx:]
        sigs = df_val_sig["Signal"].to_numpy()
        p_col = "Close" if "Close" in df_val_sig.columns else "Adj Close"
        prices = pd.to_numeric(df_val_sig[p_col], errors="coerce").to_numpy()
        idx_arr = df_val_sig.index

        trades = []
        in_pos = False
        entry_price = None
        entry_date = None

        for date, sig_raw, price in zip(idx_arr, sigs, prices):
            if not np.isfinite(price):
                continue
            sig = int(sig_raw)
            p_val = float(price)

            if sig == 1 and not in_pos:
                in_pos = True
                entry_price = p_val
                entry_date = date
            elif sig == -1 and in_pos and entry_price is not None:
                pnl = (p_val - entry_price) / entry_price
                trades.append({
                    "entry_date": entry_date,
                    "exit_date": date,
                    "entry_price": entry_price,
                    "exit_price": p_val,
                    "pnl": pnl,
                    "win": pnl > 0
                })
                in_pos = False

        n_trades = len(trades)
        if n_trades < MIN_TRADES:
            return {
                "strategy": strat_name,
                "label": label,
                "params": params,
                "n_trades_val": n_trades,
                "score": -999.0,
                "metrics": {
                    "Total Closed Trades": n_trades,
                    "Win Rate": 0.0,
                    "Sharpe Ratio": 0.0,
                    "CAGR": 0.0,
                    "Maximum Drawdown": 0.0,
                    "Profit Factor": 0.0,
                    "Sortino Ratio": 0.0
                },
                "qualified": False,
                "reason": f"Insufficient validation trades ({n_trades} < {MIN_TRADES})"
            }

        win_count = sum(1 for t in trades if t["win"])
        win_rate = win_count / n_trades
        pnls = [t["pnl"] for t in trades]
        avg_pnl = float(np.mean(pnls))
        std_pnl = float(np.std(pnls)) if len(pnls) > 1 else 1e-6

        sharpe = (avg_pnl / std_pnl * np.sqrt(252)) if std_pnl > 0 else 0.0
        cagr = avg_pnl * min(n_trades, 252)

        wins = [p for p in pnls if p > 0]
        losses = [-p for p in pnls if p < 0]
        pf = (sum(wins) / sum(losses)) if losses and sum(losses) > 0 else (5.0 if wins else 0.0)

        negatives = [p for p in pnls if p < 0]
        neg_std = float(np.std(negatives)) if len(negatives) > 1 else (std_pnl if negatives else 1e-6)
        sortino = (avg_pnl / neg_std * np.sqrt(252)) if neg_std > 0 else 0.0

        cum_pnl = np.cumsum(pnls)
        running_max = np.maximum.accumulate(cum_pnl)
        drawdowns = cum_pnl - running_max
        max_dd = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0.0

        metrics_dict = {
            "Total Closed Trades": n_trades,
            "Win Rate": round(win_rate, 4),
            "Sharpe Ratio": round(sharpe, 4),
            "CAGR": round(cagr, 4),
            "Maximum Drawdown": round(max_dd, 4),
            "Profit Factor": round(pf, 4),
            "Sortino Ratio": round(sortino, 4)
        }
        score = _compute_composite_score(metrics_dict)
        return {
            "strategy": strat_name,
            "label": label,
            "params": params,
            "n_trades_val": n_trades,
            "score": round(score, 4),
            "metrics": metrics_dict,
            "qualified": True,
            "reason": "Meets trade minimum threshold and evaluation criteria"
        }
    except Exception as e:
        logger.error(f"Error evaluating {strat_name} on {symbol}: {e}", exc_info=True)
        return {
            "strategy": strat_name,
            "label": label,
            "params": params,
            "n_trades_val": 0,
            "score": -999.0,
            "metrics": {},
            "qualified": False,
            "reason": f"Evaluation error: {str(e)}"
        }


def evaluate_stock(symbol: str, df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Evaluates candidate strategies on a stock using walk-forward train/val split.
    Returns evaluation results for each strategy.
    """
    results: List[Dict[str, Any]] = []
    n = len(df)
    if n < 50:
        logger.warning(f"Stock {symbol} has insufficient data ({n} bars). Skipping.")
        return results

    split_idx = int(n * TRAIN_RATIO)
    for strat_name, strat_meta in AVAILABLE_STRATEGIES.items():
        res = _eval_single_params(symbol, df, split_idx, strat_name, strat_meta["label"], strat_meta["default_params"])
        if res is not None:
            results.append(res)
    return results


def evaluate_stock_loop_engineering(symbol: str, df: pd.DataFrame) -> Dict[str, Any]:
    """
    Loop Engineering optimizer: sweeps parameter grids across all strategies on a stock
    and selects the highest-scoring (strategy, params) pair on the validation window.
    """
    n = len(df)
    if n < 50:
        return {
            "symbol": symbol,
            "recommended_strategy": None,
            "label": None,
            "params": {},
            "score": None,
            "reason": f"Insufficient data ({n} bars)",
            "loop_iterations": 0,
            "all_results": [],
        }

    split_idx = int(n * TRAIN_RATIO)
    all_runs: List[Dict[str, Any]] = []
    for strat_name, strat_meta in AVAILABLE_STRATEGIES.items():
        grid = LOOP_PARAM_GRIDS.get(strat_name, [strat_meta["default_params"]])
        for p in grid:
            param_tag = ", ".join(f"{k}={v}" for k, v in p.items())
            res = _eval_single_params(symbol, df, split_idx, strat_name, f"{strat_name} ({param_tag})", p)
            if res is not None:
                all_runs.append(res)

    qualified = [r for r in all_runs if r.get("qualified")]
    pool = qualified if qualified else all_runs
    if not pool:
        return {
            "symbol": symbol,
            "recommended_strategy": None,
            "label": None,
            "params": {},
            "score": None,
            "reason": "No strategy evaluations succeeded",
            "loop_iterations": len(all_runs),
            "all_results": [],
        }

    best = max(pool, key=lambda r: (float(r.get("score", -999.0)), r.get("n_trades_val", 0)))
    return {
        "symbol": symbol,
        "recommended_strategy": best["strategy"],
        "label": best["label"],
        "params": best["params"],
        "score": best["score"],
        "metrics": best.get("metrics", {}),
        "qualified": best.get("qualified", False),
        "reason": f"Loop Engineering swept {len(all_runs)} parameter sets -> Best: {best['label']} (score {best['score']})",
        "loop_iterations": len(all_runs),
        "all_results": sorted(all_runs, key=lambda r: float(r.get("score", -999.0)), reverse=True)[:10],
    }

