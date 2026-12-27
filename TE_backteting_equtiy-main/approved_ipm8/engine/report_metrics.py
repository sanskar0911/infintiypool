"""Metrics for the primary signal-file engine (formulas follow README section 5).

  * Equity curve = REALIZED-EVENT curve: initial capital, then a point on each exit date.
  * Sharpe / Sortino are trade-level (net return on buy cost), rf prorated per holding period,
    annualised by sqrt(365 / mean holding days).
  * Sortino downside deviation = sqrt(mean(min(excess, 0)^2)) over ALL trades.
  * Skewness = adjusted Fisher-Pearson on trade net P&L.
  * Annualised volatility is NOT computed (no daily mark-to-market series exists for this input).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sf_model import SFConfig as FixedAllocConfig

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ---------------------------------------------------------------- curves --
def equity_curve(trades: pd.DataFrame, cfg: FixedAllocConfig) -> pd.Series:
    """Realized-event equity: initial capital at the first entry date, then one point per exit date."""
    if trades.empty:
        return pd.Series(dtype=float, name="equity")
    start = trades["EntryDate"].min()
    by_exit = trades.groupby("ExitDate")["PnL"].sum().sort_index()
    eq = cfg.initial_capital + by_exit.cumsum()
    s = pd.concat([pd.Series([cfg.initial_capital], index=[start]), eq])
    s = s[~s.index.duplicated(keep="last")]
    s.index.name = "date"; s.name = "equity"
    return s


def drawdown_curve(eq: pd.Series) -> pd.DataFrame:
    """Drawdown at each realized-equity event point."""
    if eq.empty:
        return pd.DataFrame(columns=["equity", "running_peak", "drawdown", "drawdown_pct"])
    peak = eq.cummax()
    dd = eq - peak
    return pd.DataFrame({"equity": eq, "running_peak": peak, "drawdown": dd, "drawdown_pct": dd / peak * 100})


def drawdown_details(dd: pd.DataFrame) -> dict:
    """Largest drawdown on the realized-event curve, its peak / trough / recovery dates, and duration
    in calendar days (peak -> first later date equity is back at the prior peak, else -> last point)."""
    out = {"Maximum Drawdown (%)": 0.0, "Maximum Drawdown (Rs)": 0.0, "Max DD Duration (days)": 0,
           "Drawdown Peak Date": None, "Drawdown Peak Equity": None, "Drawdown Trough Date": None,
           "Drawdown Trough Equity": None, "Drawdown Recovery Date": None, "Drawdown Recovered": False}
    if dd.empty or dd["drawdown"].min() >= 0:
        return out
    trough = dd["drawdown_pct"].idxmin()
    peak_level = dd.loc[trough, "running_peak"]
    before = dd.loc[:trough]
    peak_date = before.index[before["equity"].to_numpy() >= peak_level][0]   # when that peak was set
    after = dd.loc[trough:]
    rec = after[after["equity"] >= peak_level]
    recovery = rec.index[0] if len(rec) else None
    end = recovery if recovery is not None else dd.index[-1]
    out.update({"Maximum Drawdown (%)": float(dd.loc[trough, "drawdown_pct"]),
                "Maximum Drawdown (Rs)": float(dd.loc[trough, "drawdown"]),
                "Max DD Duration (days)": int((end - peak_date).days),
                "Drawdown Peak Date": peak_date, "Drawdown Peak Equity": float(peak_level),
                "Drawdown Trough Date": trough, "Drawdown Trough Equity": float(dd.loc[trough, "equity"]),
                "Drawdown Recovery Date": recovery, "Drawdown Recovered": recovery is not None})
    return out


# -------------------------------------------------------- period summaries --
def _period_table(trades: pd.DataFrame, cfg: FixedAllocConfig, freq: str) -> pd.DataFrame:
    """P&L of trades exiting in each calendar period; return = period P&L / realized equity at the
    period start. Every period between the first and last trade date is listed (zeros if no exits)."""
    cols = ["period", "trade_exits", "pnl", "start_equity", "end_equity", "return_pct"]
    if trades.empty:
        return pd.DataFrame(columns=cols)
    first, last = trades["EntryDate"].min(), trades["ExitDate"].max()
    idx = pd.period_range(first, last, freq=freq)
    per = trades["ExitDate"].dt.to_period(freq)
    pnl = trades.groupby(per)["PnL"].sum().reindex(idx, fill_value=0.0)
    cnt = trades.groupby(per).size().reindex(idx, fill_value=0)
    end_eq = cfg.initial_capital + pnl.cumsum()
    start_eq = end_eq.shift(1).fillna(cfg.initial_capital)
    return pd.DataFrame({"period": idx.astype(str), "trade_exits": cnt.to_numpy(), "pnl": pnl.to_numpy(),
                         "start_equity": start_eq.to_numpy(), "end_equity": end_eq.to_numpy(),
                         "return_pct": (pnl / start_eq * 100).to_numpy()})


def monthly_returns(trades: pd.DataFrame, cfg: FixedAllocConfig) -> pd.DataFrame:
    return _period_table(trades, cfg, "M")


def yearly_returns(trades: pd.DataFrame, cfg: FixedAllocConfig) -> pd.DataFrame:
    return _period_table(trades, cfg, "Y")


# ----------------------------------------------------------------- stats --
def _streak(flags) -> int:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def trade_sharpe_sortino(trades: pd.DataFrame, cfg: FixedAllocConfig):
    if len(trades) < 2:
        return np.nan, np.nan
    r = trades["ReturnPct"].to_numpy() / 100.0
    h = trades["DurationDays"].to_numpy(dtype=float)
    rf = (1 + cfg.risk_free_rate) ** (h / cfg.days_in_year) - 1
    ex = r - rf
    ann = np.sqrt(cfg.days_in_year / h.mean()) if h.mean() > 0 else np.nan
    sd = ex.std(ddof=1)
    dsd = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2))
    sharpe = ex.mean() / sd * ann if sd > 0 else np.nan
    sortino = ex.mean() / dsd * ann if dsd > 0 else np.nan
    return float(sharpe), float(sortino)


def compute_report(trades: pd.DataFrame, cfg: FixedAllocConfig) -> dict:
    n = len(trades)
    pnl = trades["PnL"] if n else pd.Series(dtype=float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    n_w, n_l = len(wins), len(losses)
    total = float(pnl.sum()) if n else 0.0
    eq = equity_curve(trades, cfg)
    dd = drawdown_curve(eq)
    ddd = drawdown_details(dd)

    start = trades["EntryDate"].min() if n else None
    end = trades["ExitDate"].max() if n else None
    final_eq = cfg.initial_capital + total
    years = (end - start).days / cfg.days_in_year if n else np.nan
    cagr = ((final_eq / cfg.initial_capital) ** (1 / years) - 1
            if n and years > 0 and final_eq > 0 else np.nan)

    win_rate = n_w / n if n else np.nan
    loss_rate = n_l / n if n else np.nan
    avg_win = float(wins.mean()) if n_w else np.nan
    avg_loss = float(losses.mean()) if n_l else np.nan      # negative number
    gross_p, gross_l = float(wins.sum()), float(-losses.sum())
    expectancy = (np.nan if not n else
                  (win_rate * avg_win if n_w else 0.0) + (loss_rate * avg_loss if n_l else 0.0))
    sharpe, sortino = trade_sharpe_sortino(trades, cfg)
    max_dd_pct = ddd["Maximum Drawdown (%)"]

    rep = {
        # period
        "Trading Period (days)": int((end - start).days) if n else 0,
        "Start Date": start, "End Date": end,
        # trade statistics
        "Total Trades": n, "Win Trades": n_w, "Loss Trades": n_l,
        "Breakeven Trades": n - n_w - n_l,
        # returns
        "Initial Capital": cfg.initial_capital, "Final Equity": final_eq,
        "Total P&L": total, "Realized P&L": total,        # every trade is closed (active rows force-closed)
        "Total Return (%)": total / cfg.initial_capital * 100,
        "Average P&L per Trade": float(pnl.mean()) if n else np.nan,
        "Median P&L": float(pnl.median()) if n else np.nan,
        "CAGR (%)": cagr * 100 if cagr == cagr else np.nan,
        "Skewness": float(pnl.skew()) if n >= 3 and pnl.std(ddof=1) > 0 else np.nan,
        # risk metrics
        "Win Rate (%)": win_rate * 100 if n else np.nan,
        "Loss Rate (%)": loss_rate * 100 if n else np.nan,
        "Average Win": avg_win, "Average Loss": avg_loss,
        "Gross Profit": gross_p, "Gross Loss": gross_l,
        "Profit Factor (Gross Profit / Gross Loss)": gross_p / gross_l if gross_l > 0 else np.nan,
        "Risk/Reward Ratio (Avg Win / |Avg Loss|)":
            avg_win / abs(avg_loss) if n_w and n_l and avg_loss != 0 else np.nan,
        "Expectancy Value": expectancy,
        "Sharpe Ratio": sharpe, "Sortino Ratio": sortino,
        "Calmar Ratio": (cagr * 100 / abs(max_dd_pct)) if cagr == cagr and max_dd_pct < 0 else np.nan,
        # streaks (trades sorted by exit date; a breakeven trade resets both)
        "Max Win Streak": _streak(pnl > 0) if n else 0,
        "Max Loss Streak": _streak(pnl < 0) if n else 0,
    }
    rep.update(ddd)
    return rep
