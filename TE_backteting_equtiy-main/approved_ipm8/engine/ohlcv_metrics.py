"""Metrics for the OHLCV engine. Trade statistics come from the trades log (net of slippage and
charges); volatility, Sharpe, Sortino, CAGR and drawdown come from the DAILY mark-to-market
equity curve with the 252-day convention and the 6% annual risk-free rate.

  daily excess      = r_t - rf/252
  Sharpe            = mean(excess) / std(excess, ddof=1) * sqrt(252)
  Downside dev      = sqrt(mean(min(0, excess)^2)) * sqrt(252)     (all days)
  Sortino           = mean(excess) * 252 / Downside dev
  Annual volatility = std(r_t, ddof=1) * sqrt(252)
  CAGR              = (Final / Initial) ** (252 / N) - 1           (N = daily return observations)
  Calmar            = CAGR / |Max drawdown fraction|
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import report_metrics as rm
from .ohlcv_model import OHLCVConfig


def daily_risk_metrics(equity: pd.Series, cfg: OHLCVConfig) -> dict:
    nan = {"Annualized Volatility (%)": np.nan, "Sharpe Ratio": np.nan, "Sortino Ratio": np.nan,
           "CAGR (%)": np.nan, "Daily Return Observations": 0}
    if len(equity) < 3:
        return nan
    r = equity.pct_change().dropna()
    n = len(r)
    td = cfg.trading_days
    ex = r - cfg.risk_free_rate / td
    sd = ex.std(ddof=1)
    dsd = float(np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)) * np.sqrt(td))
    vol = r.std(ddof=1) * np.sqrt(td)
    total = equity.iloc[-1] / equity.iloc[0]
    cagr = total ** (td / n) - 1 if total > 0 else np.nan
    return {
        "Annualized Volatility (%)": float(vol * 100),
        "Sharpe Ratio": float(ex.mean() / sd * np.sqrt(td)) if sd > 0 else np.nan,
        "Sortino Ratio": float(ex.mean() * td / dsd) if dsd > 0 else np.nan,
        "CAGR (%)": float(cagr * 100) if cagr == cagr else np.nan,
        "Daily Return Observations": int(n),
    }


def compute_ohlcv_report(trades: pd.DataFrame, equity: pd.Series, cfg: OHLCVConfig, counts: dict) -> dict:
    """counts: rows_loaded, verified, unverified, skipped, duplicates, active_closed, end_date."""
    if trades.empty:
        rep = {"Total Trades": 0, "Initial Capital": cfg.initial_capital, "Final Equity": cfg.initial_capital}
    else:
        rep = rm.compute_report(trades, cfg)             # trade statistics (net P&L)
        dd = rm.drawdown_curve(equity)
        ddd = rm.drawdown_details(dd)
        risk = daily_risk_metrics(equity, cfg)
        cagr = risk["CAGR (%)"]
        mdd = ddd["Maximum Drawdown (%)"]
        rep.update(risk)
        rep.update(ddd)
        rep["Calmar Ratio"] = (cagr / abs(mdd)) if cagr == cagr and mdd < 0 else np.nan
        rep["Start Date"], rep["End Date"] = equity.index[1], equity.index[-1]
        rep["Trading Period (days)"] = int((equity.index[-1] - equity.index[1]).days)
        rep["Final Equity"] = float(equity.iloc[-1])
        rep["Total Return (%)"] = (rep["Final Equity"] / cfg.initial_capital - 1) * 100
    rep.update({
        "Signal Rows Loaded": counts["rows_loaded"],
        "Verified Trades": counts["verified"],
        "Unverified Trades": counts["unverified"],
        "Skipped Trades": counts["skipped"],
        "Duplicates Skipped": counts["duplicates"],
        "Active Trades Closed at End of Period": counts["active_closed"],
        "End of Signal Period": counts["end_date"],
        "Allocation Fraction (%)": cfg.allocation_pct * 100,
        "Slippage per side (%)": cfg.slippage * 100,
        "Buy-Side Charge (%)": cfg.buy_charge * 100,
        "Sell-Side Charge (%)": cfg.sell_charge * 100,
        "Risk-Free Rate (annual %)": cfg.risk_free_rate * 100,
        "Annual Trading Days": cfg.trading_days,
    })
    return rep


# ---- period returns from the DAILY mark-to-market curve (optional verification tool only) ----
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def mtm_monthly_returns(eq: pd.Series, initial_capital: float) -> pd.DataFrame:
    """Rows = years, Jan..Dec + Year (percent), from month-end / year-end daily equity."""
    me = eq.groupby([eq.index.year, eq.index.month]).last()
    prev = me.shift(1); prev.iloc[0] = initial_capital
    tbl = ((me / prev - 1) * 100).unstack().reindex(columns=range(1, 13))
    tbl.columns = MONTHS
    ye = eq.groupby(eq.index.year).last()
    yprev = ye.shift(1); yprev.iloc[0] = initial_capital
    tbl["Year"] = (ye / yprev - 1) * 100
    tbl.index.name = "Calendar Year"
    return tbl


def mtm_yearly_returns(eq: pd.Series, initial_capital: float) -> pd.DataFrame:
    t = mtm_monthly_returns(eq, initial_capital)
    return pd.DataFrame({"year": t.index.astype(int), "return_pct": t["Year"].to_numpy()})
