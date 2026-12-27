"""Date-aligned NIFTY 50 price-index comparison. Never changes IPM8 results."""
from pathlib import Path
import math
import pandas as pd
from approved_ipm8.config import DAYS_IN_YEAR

BENCHMARK_PATH = Path(__file__).resolve().parents[1] / "data/processed/NIFTY50.csv"


def finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def compare_realized_benchmark(metrics, portfolio, initial_capital, path=None):
    result = {
        "status": "UNAVAILABLE", "name": "NIFTY 50", "index_type": "PRICE_INDEX",
        "method": "Close-to-close index return over executed-trade dates; sampled at IPM8 realized equity events",
        "dates": [], "equity": [], "metrics": {},
        "limitations": ["No dividend reinvestment or index implementation costs.",
                        "Portfolio is realized-only, not daily mark-to-market. Daily Sharpe delta, beta, alpha and tracking error are unsupported.",
                        "Sampled drawdown excludes intervening daily index moves."]
    }
    try:
        index = pd.read_csv(path or BENCHMARK_PATH, usecols=["Date", "Close"])
        index["Date"] = pd.to_datetime(index["Date"], errors="raise").dt.normalize()
        index["Close"] = pd.to_numeric(index["Close"], errors="raise")
        index = index.set_index("Date")["Close"].sort_index()
        if index.empty or index.index.has_duplicates or not index.map(lambda n: math.isfinite(n) and n > 0).all():
            raise ValueError("Invalid or duplicate benchmark data")
        result["coverage"] = {"start": str(index.index.min().date()), "end": str(index.index.max().date())}
        if not metrics.get("Total Trades") or portfolio.empty:
            raise ValueError("No executed completed trades")
        start, end = (pd.Timestamp(metrics[k]).normalize() for k in ("Start Date","End Date"))
        events = pd.DatetimeIndex(pd.to_datetime(portfolio.index)).normalize()
        result["start_date"], result["end_date"] = str(start.date()), str(end.date())
        if start not in index.index or end not in index.index or not events.isin(index.index).all():
            missing = pd.DatetimeIndex([start, end]).union(events).difference(index.index)
            result["missing_dates"] = missing.strftime("%Y-%m-%d").tolist()
            raise ValueError("Benchmark lacks exact start, end or realized-equity event dates; no interpolation used")
        if events.min() < start or events.max() > end:
            raise ValueError("Equity event dates outside executed trade period")
        if not math.isfinite(initial_capital) or initial_capital <= 0:
            raise ValueError("Invalid initial capital")
        daily = index.loc[start:end]/index.loc[start]*initial_capital
        sampled = index.reindex(events)/index.loc[start]*initial_capital
        total = (index.loc[end]/index.loc[start]-1)*100
        days = (end-start).days
        cagr = (math.pow(index.loc[end]/index.loc[start], DAYS_IN_YEAR/days)-1)*100 if days else None
        sampled_dd = (sampled/sampled.cummax()-1).min()*100
        daily_dd = (daily/daily.cummax()-1).min()*100
        strategy_return = finite(metrics.get("Total Return (%)"))
        strategy_cagr = finite(metrics.get("CAGR (%)"))
        result.update(status="SUCCESS", dates=events.strftime("%Y-%m-%d").tolist(),
                      equity=sampled.tolist(), metrics={
                          "benchmark_total_return": total, "benchmark_cagr": finite(cagr),
                          "benchmark_max_dd": finite(sampled_dd),
                          "benchmark_daily_max_dd": finite(daily_dd),
                          "return_difference_pp": strategy_return-total if strategy_return is not None else None,
                          "cagr_difference_pp": strategy_cagr-cagr if strategy_cagr is not None and cagr is not None else None,
                          "benchmark_sharpe": None, "beta": None, "alpha": None})
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        result["reason"] = str(exc)
    return result
