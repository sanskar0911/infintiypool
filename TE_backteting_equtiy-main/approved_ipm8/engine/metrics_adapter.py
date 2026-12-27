"""Layer 5 glue - calls the supplied metrics.py (kept byte-identical) and
handles the degenerate inputs that metrics.full_report cannot:

  * empty returns  -> tail_ratio() would raise IndexError (np.percentile of [])
  * empty equity   -> no timestamps exist (no valid signals at all)

Formulas are NOT reimplemented here. Return-based metrics that are undefined
without any returns are reported as NaN (same convention as metrics.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as m

_RETURN_BASED = ["Annualized Vol", "Sharpe", "Sortino", "VaR 95%", "CVaR 95%",
                 "Tail Ratio", "Skew", "Excess Kurtosis"]


def compute_metrics(equity: pd.Series, returns: pd.Series, trade_pnls: list,
                    transaction_costs: list, starting_capital: float,
                    fill_notionals: list) -> dict:
    kwargs = dict(trade_pnls=list(trade_pnls),
                  transaction_costs=list(transaction_costs),
                  starting_cash=starting_capital,
                  fill_notionals=list(fill_notionals))

    if len(equity) == 0:
        # no valid signals -> nothing was ever valued; portfolio = initial capital
        flat = pd.Series([starting_capital] * 2,
                         index=pd.to_datetime(["2000-01-03", "2000-01-04"]))
        report = m.full_report(flat, pd.Series([0.0, 0.0]), **kwargs)
        for k in _RETURN_BASED + ["CAGR", "Calmar"]:
            report[k] = np.nan
        report["Turnover"] = 0.0
        return report

    if len(returns.dropna()) == 0:
        # single equity point: run full_report with a dummy return, then mask
        report = m.full_report(equity, pd.Series([0.0, 0.0]), **kwargs)
        for k in _RETURN_BASED:
            report[k] = np.nan
        return report

    return m.full_report(equity, returns, **kwargs)
