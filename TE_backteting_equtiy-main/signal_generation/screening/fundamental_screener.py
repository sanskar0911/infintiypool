"""
fundamental_screener.py

Point-in-time Fundamental & Technical Screening Engine for InfinityPool.
Supports all Trendlyne-approved ("Is Backtesting allowed? = Yes") parameters
downloaded by fetch_all_backtestable_data.py:
  - data2/fundamentals/all_backtestable_fundamentals.csv (hot-reloaded)
  - data2/fundamentals/history/<SYMBOL>.csv (12+ yrs annual Income, BS, CF, Ratios)
  - data2/fundamentals/all_backtestable_technicals.csv (daily OHLCV & Price/Volume)
  - Legacy fallback: data2/fundamentals/nse_fundamentals.csv
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from signal_generation.screening.extended_parameters import (
    EXTENDED_FUNDAMENTAL_IDS,
    EXTENDED_FUNDAMENTAL_PARAMETERS,
    compute_symbol_extended_metrics,
)
from signal_generation.screening.technical_screener import (
    TECHNICAL_PARAMETERS,
    TECHNICAL_PARAM_IDS,
    get_technical_snapshot_map,
)

BASE_DIR = Path(__file__).resolve().parents[2]
FUNDAMENTALS_DIR = BASE_DIR / "data2" / "fundamentals"
ALL_FUND_CSV = FUNDAMENTALS_DIR / "all_backtestable_fundamentals.csv"
ALL_TECH_CSV = FUNDAMENTALS_DIR / "all_backtestable_technicals.csv"
HISTORY_DIR = FUNDAMENTALS_DIR / "history"
LEGACY_FUND_CSV = FUNDAMENTALS_DIR / "nse_fundamentals.csv"
MANIFEST_JSON = FUNDAMENTALS_DIR / "all_backtestable_manifest.json"
LEGACY_MANIFEST_JSON = FUNDAMENTALS_DIR / "fundamentals_manifest.json"

ALL_TECHNICAL_EXTRA_PARAMETERS = [
    {"id": "day_open", "category": "Price & Volume", "subCategory": "Price", "sub_category": "Price", "label": "Day Open", "unit": "INR"},
    {"id": "day_high", "category": "Price & Volume", "subCategory": "Price", "sub_category": "Price", "label": "Day High", "unit": "INR"},
    {"id": "day_low", "category": "Price & Volume", "subCategory": "Price", "sub_category": "Price", "label": "Day Low", "unit": "INR"},
    {"id": "current_price", "category": "Price & Volume", "subCategory": "Price", "sub_category": "Price", "label": "Current Price (Close)", "unit": "INR"},
    {"id": "prev_day_open", "category": "Price & Volume", "subCategory": "Price", "sub_category": "Price", "label": "Prev Day Open", "unit": "INR"},
    {"id": "prev_day_high", "category": "Price & Volume", "subCategory": "Price", "sub_category": "Price", "label": "Prev Day High", "unit": "INR"},
    {"id": "prev_day_low", "category": "Price & Volume", "subCategory": "Price", "sub_category": "Price", "label": "Prev Day Low", "unit": "INR"},
    {"id": "prev_day_close", "category": "Price & Volume", "subCategory": "Price", "sub_category": "Price", "label": "Prev Day Close", "unit": "INR"},
    {"id": "day_change", "category": "Price & Volume", "subCategory": "Returns", "sub_category": "Returns", "label": "Day Change (INR)", "unit": "INR"},
    {"id": "day_change_pct", "category": "Price & Volume", "subCategory": "Returns", "sub_category": "Returns", "label": "Day Change %", "unit": "%"},
    {"id": "day_rsi", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Day RSI (14)", "unit": ""},
    {"id": "prev_day_rsi", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Prev Day RSI (14)", "unit": ""},
    {"id": "day_rsi_9", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Day RSI (9)", "unit": ""},
    {"id": "day_rsi_21", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Day RSI (21)", "unit": ""},
    {"id": "day_atr", "category": "Technicals - Daily OHLC", "subCategory": "Volatility", "sub_category": "Volatility", "label": "Day ATR (14)", "unit": "INR"},
    {"id": "day_atr_pct", "category": "Technicals - Daily OHLC", "subCategory": "Volatility", "sub_category": "Volatility", "label": "Day ATR % of Price", "unit": "%"},
    {"id": "day_macd", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Day MACD", "unit": ""},
    {"id": "prev_day_macd", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Prev Day MACD", "unit": ""},
    {"id": "day_macd_signal", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Day MACD Signal", "unit": ""},
    {"id": "day_macd_hist", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Day MACD Histogram", "unit": ""},
    {"id": "day_adx", "category": "Technicals - Daily OHLC", "subCategory": "Trend", "sub_category": "Trend", "label": "Day ADX (14)", "unit": ""},
    {"id": "day_plus_di", "category": "Technicals - Daily OHLC", "subCategory": "Trend", "sub_category": "Trend", "label": "Day +DI (14)", "unit": ""},
    {"id": "day_minus_di", "category": "Technicals - Daily OHLC", "subCategory": "Trend", "sub_category": "Trend", "label": "Day -DI (14)", "unit": ""},
    {"id": "day_cci", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Day CCI (20)", "unit": ""},
    {"id": "day_mfi", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Day MFI (14)", "unit": ""},
    {"id": "day_williams_r", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Day Williams %R (14)", "unit": "%"},
    {"id": "prev_day_williams_r", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Prev Day Williams %R (14)", "unit": "%"},
    {"id": "day_stoch_k", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Day Stochastic %K (14,3)", "unit": "%"},
    {"id": "day_stoch_d", "category": "Technicals - Daily OHLC", "subCategory": "Oscillators", "sub_category": "Oscillators", "label": "Day Stochastic %D (3)", "unit": "%"},
    {"id": "bb_upper", "category": "Technicals - Daily OHLC", "subCategory": "Bollinger Bands", "sub_category": "Bollinger Bands", "label": "Bollinger Upper (20,2)", "unit": "INR"},
    {"id": "bb_middle", "category": "Technicals - Daily OHLC", "subCategory": "Bollinger Bands", "sub_category": "Bollinger Bands", "label": "Bollinger Middle (20)", "unit": "INR"},
    {"id": "bb_lower", "category": "Technicals - Daily OHLC", "subCategory": "Bollinger Bands", "sub_category": "Bollinger Bands", "label": "Bollinger Lower (20,2)", "unit": "INR"},
    {"id": "bb_width_pct", "category": "Technicals - Daily OHLC", "subCategory": "Bollinger Bands", "sub_category": "Bollinger Bands", "label": "Bollinger Bandwidth %", "unit": "%"},
    {"id": "day_roc5", "category": "Technicals - Daily OHLC", "subCategory": "Momentum", "sub_category": "Momentum", "label": "Day ROC (5D) %", "unit": "%"},
    {"id": "day_roc10", "category": "Technicals - Daily OHLC", "subCategory": "Momentum", "sub_category": "Momentum", "label": "Day ROC (10D) %", "unit": "%"},
    {"id": "day_roc21", "category": "Technicals - Daily OHLC", "subCategory": "Momentum", "sub_category": "Momentum", "label": "Day ROC (21D) %", "unit": "%"},
    {"id": "day_roc63", "category": "Technicals - Daily OHLC", "subCategory": "Momentum", "sub_category": "Momentum", "label": "Day ROC (63D) %", "unit": "%"},
    {"id": "day_roc125", "category": "Technicals - Daily OHLC", "subCategory": "Momentum", "sub_category": "Momentum", "label": "Day ROC (125D) %", "unit": "%"},
    {"id": "day_roc252", "category": "Technicals - Daily OHLC", "subCategory": "Momentum", "sub_category": "Momentum", "label": "Day ROC (252D) %", "unit": "%"},
    {"id": "ret_1w_pct", "category": "Price & Volume", "subCategory": "Returns", "sub_category": "Returns", "label": "1W Return %", "unit": "%"},
    {"id": "ret_2w_pct", "category": "Price & Volume", "subCategory": "Returns", "sub_category": "Returns", "label": "2W Return %", "unit": "%"},
    {"id": "ret_3m_pct", "category": "Price & Volume", "subCategory": "Returns", "sub_category": "Returns", "label": "3M Return %", "unit": "%"},
    {"id": "ret_6m_pct", "category": "Price & Volume", "subCategory": "Returns", "sub_category": "Returns", "label": "6M Return %", "unit": "%"},
    {"id": "ret_2y_pct", "category": "Price & Volume", "subCategory": "Returns", "sub_category": "Returns", "label": "2Y Return %", "unit": "%"},
    {"id": "ret_3y_pct", "category": "Price & Volume", "subCategory": "Returns", "sub_category": "Returns", "label": "3Y Return %", "unit": "%"},
    {"id": "ret_5y_pct", "category": "Price & Volume", "subCategory": "Returns", "sub_category": "Returns", "label": "5Y Return %", "unit": "%"},
    {"id": "ret_max_pct", "category": "Price & Volume", "subCategory": "Returns", "sub_category": "Returns", "label": "Max Duration Return %", "unit": "%"},
    {"id": "high_52w", "category": "Price & Volume", "subCategory": "52W Range", "sub_category": "52W Range", "label": "52W High", "unit": "INR"},
    {"id": "low_52w", "category": "Price & Volume", "subCategory": "52W Range", "sub_category": "52W Range", "label": "52W Low", "unit": "INR"},
    {"id": "ath_price", "category": "Price & Volume", "subCategory": "All-Time Range", "sub_category": "All-Time Range", "label": "All-Time High (ATH)", "unit": "INR"},
    {"id": "atl_price", "category": "Price & Volume", "subCategory": "All-Time Range", "sub_category": "All-Time Range", "label": "All-Time Low (ATL)", "unit": "INR"},
    {"id": "discount_to_52w_high_pct", "category": "Price & Volume", "subCategory": "52W Range", "sub_category": "52W Range", "label": "Discount to 52W High %", "unit": "%"},
    {"id": "premium_to_52w_low_pct", "category": "Price & Volume", "subCategory": "52W Range", "sub_category": "52W Range", "label": "Premium to 52W Low %", "unit": "%"},
    {"id": "discount_to_ath_pct", "category": "Price & Volume", "subCategory": "All-Time Range", "sub_category": "All-Time Range", "label": "Discount to ATH %", "unit": "%"},
    {"id": "day_volume", "category": "Price & Volume", "subCategory": "Volume", "sub_category": "Volume", "label": "Day Volume", "unit": "Shares"},
    {"id": "prev_day_volume", "category": "Price & Volume", "subCategory": "Volume", "sub_category": "Volume", "label": "Prev Day Volume", "unit": "Shares"},
    {"id": "avg_vol_week", "category": "Price & Volume", "subCategory": "Volume", "sub_category": "Volume", "label": "Avg Volume (1W)", "unit": "Shares"},
    {"id": "avg_vol_2w", "category": "Price & Volume", "subCategory": "Volume", "sub_category": "Volume", "label": "Avg Volume (2W)", "unit": "Shares"},
    {"id": "avg_vol_month", "category": "Price & Volume", "subCategory": "Volume", "sub_category": "Volume", "label": "Avg Volume (1M)", "unit": "Shares"},
    {"id": "avg_vol_3m", "category": "Price & Volume", "subCategory": "Volume", "sub_category": "Volume", "label": "Avg Volume (3M)", "unit": "Shares"},
    {"id": "avg_vol_6m", "category": "Price & Volume", "subCategory": "Volume", "sub_category": "Volume", "label": "Avg Volume (6M)", "unit": "Shares"},
    {"id": "avg_vol_1y", "category": "Price & Volume", "subCategory": "Volume", "sub_category": "Volume", "label": "Avg Volume (1Y)", "unit": "Shares"},
    {"id": "vol_ratio_1m", "category": "Price & Volume", "subCategory": "Volume", "sub_category": "Volume", "label": "Volume Ratio (Day / 1M Avg)", "unit": "x"},
    {"id": "turnover_cr", "category": "Price & Volume", "subCategory": "Volume", "sub_category": "Volume", "label": "Day Turnover (Cr)", "unit": "Cr"},
    {"id": "vol_1m_ann_pct", "category": "Price & Volume", "subCategory": "Risk / Volatility", "sub_category": "Risk / Volatility", "label": "1M Annualized Volatility %", "unit": "%"},
    {"id": "vol_1y_ann_pct", "category": "Price & Volume", "subCategory": "Risk / Volatility", "sub_category": "Risk / Volatility", "label": "1Y Annualized Volatility %", "unit": "%"},
    {"id": "var_1m_pct", "category": "Price & Volume", "subCategory": "Risk / VaR", "sub_category": "Risk / VaR", "label": "1M Value at Risk (95%) %", "unit": "%"},
    {"id": "var_3m_pct", "category": "Price & Volume", "subCategory": "Risk / VaR", "sub_category": "Risk / VaR", "label": "3M Value at Risk (95%) %", "unit": "%"},
    {"id": "var_1y_pct", "category": "Price & Volume", "subCategory": "Risk / VaR", "sub_category": "Risk / VaR", "label": "1Y Value at Risk (95%) %", "unit": "%"},
    {"id": "max_dd_1y_pct", "category": "Price & Volume", "subCategory": "Risk / Drawdown", "sub_category": "Risk / Drawdown", "label": "1Y Max Drawdown %", "unit": "%"},
    {"id": "sharpe_1y", "category": "Price & Volume", "subCategory": "Risk / Return", "sub_category": "Risk / Return", "label": "1Y Sharpe Proxy", "unit": ""},
]
for _p_win in (5, 10, 20, 30, 50, 100, 150, 200):
    ALL_TECHNICAL_EXTRA_PARAMETERS.extend([
        {"id": f"day_sma{_p_win}", "category": "Technicals - Daily OHLC", "subCategory": "Moving Averages - Day", "sub_category": "Moving Averages - Day", "label": f"Day SMA {_p_win}", "unit": "INR"},
        {"id": f"prev_day_sma{_p_win}", "category": "Technicals - Daily OHLC", "subCategory": "Moving Averages - Prev Day", "sub_category": "Moving Averages - Prev Day", "label": f"Prev Day SMA {_p_win}", "unit": "INR"},
        {"id": f"day_ema{_p_win}", "category": "Technicals - Daily OHLC", "subCategory": "Moving Averages - Day", "sub_category": "Moving Averages - Day", "label": f"Day EMA {_p_win}", "unit": "INR"},
        {"id": f"prev_day_ema{_p_win}", "category": "Technicals - Daily OHLC", "subCategory": "Moving Averages - Prev Day", "sub_category": "Moving Averages - Prev Day", "label": f"Prev Day EMA {_p_win}", "unit": "INR"},
        {"id": f"pct_above_sma{_p_win}", "category": "Technicals - Daily OHLC", "subCategory": "Moving Averages - Distance", "sub_category": "Moving Averages - Distance", "label": f"% LTP Above {_p_win}D SMA", "unit": "%"},
    ])
ALL_TECHNICAL_EXTRA_PARAMETERS.extend([
    {"id": "day_ema12", "category": "Technicals - Daily OHLC", "subCategory": "Moving Averages - Day", "sub_category": "Moving Averages - Day", "label": "Day EMA 12", "unit": "INR"},
    {"id": "prev_day_ema12", "category": "Technicals - Daily OHLC", "subCategory": "Moving Averages - Prev Day", "sub_category": "Moving Averages - Prev Day", "label": "Prev Day EMA 12", "unit": "INR"},
    {"id": "day_ema26", "category": "Technicals - Daily OHLC", "subCategory": "Moving Averages - Day", "sub_category": "Moving Averages - Day", "label": "Day EMA 26", "unit": "INR"},
    {"id": "prev_day_ema26", "category": "Technicals - Daily OHLC", "subCategory": "Moving Averages - Prev Day", "sub_category": "Moving Averages - Prev Day", "label": "Prev Day EMA 26", "unit": "INR"},
])

FUNDAMENTAL_CORE_PARAMETERS = [
    # Income Statement
    {"id": "total_revenue_annual_cr", "category": "Income Statement", "subCategory": "Revenue", "sub_category": "Revenue", "label": "Total Revenue Annual (Cr)", "unit": "Cr"},
    {"id": "revenue_growth_yoy_pct", "category": "Income Statement", "subCategory": "Growth", "sub_category": "Growth", "label": "Revenue Growth YoY %", "unit": "%"},
    {"id": "operating_profit_annual_cr", "category": "Income Statement", "subCategory": "Profitability", "sub_category": "Profitability", "label": "Operating Profit Annual (Cr)", "unit": "Cr"},
    {"id": "opm_annual_pct", "category": "Income Statement", "subCategory": "Margins", "sub_category": "Margins", "label": "Operating Profit Margin (OPM) %", "unit": "%"},
    {"id": "net_profit_annual_cr", "category": "Income Statement", "subCategory": "Profitability", "sub_category": "Profitability", "label": "Net Profit Annual (Cr)", "unit": "Cr"},
    {"id": "net_profit_yoy_pct", "category": "Income Statement", "subCategory": "Growth", "sub_category": "Growth", "label": "Net Profit Growth YoY %", "unit": "%"},
    {"id": "npm_annual_pct", "category": "Income Statement", "subCategory": "Margins", "sub_category": "Margins", "label": "Net Profit Margin (NPM) %", "unit": "%"},
    {"id": "basic_eps_annual", "category": "Income Statement", "subCategory": "Per Share", "sub_category": "Per Share", "label": "Basic EPS Annual (INR)", "unit": "INR"},
    {"id": "qtr_revenue_cr", "category": "Income Statement", "subCategory": "Quarterly", "sub_category": "Quarterly", "label": "Quarterly Revenue (Cr)", "unit": "Cr"},
    {"id": "qtr_net_profit_cr", "category": "Income Statement", "subCategory": "Quarterly", "sub_category": "Quarterly", "label": "Quarterly Net Profit (Cr)", "unit": "Cr"},
    # Balance Sheet
    {"id": "total_debt_annual", "category": "Balance Sheet", "subCategory": "Liabilities", "sub_category": "Liabilities", "label": "Total Debt Annual (Cr)", "unit": "Cr"},
    {"id": "shareholders_funds_cr", "category": "Balance Sheet", "subCategory": "Equity", "sub_category": "Equity", "label": "Shareholders Funds / Net Worth (Cr)", "unit": "Cr"},
    {"id": "total_assets_annual_cr", "category": "Balance Sheet", "subCategory": "Assets", "sub_category": "Assets", "label": "Total Assets Annual (Cr)", "unit": "Cr"},
    # Cash Flow (including multi-year historical lags)
    {"id": "cfo_annual_cr", "category": "Cash Flow", "subCategory": "Operating", "sub_category": "Operating", "label": "Cash From Operating Activity (Cr)", "unit": "Cr"},
    {"id": "fcf_annual_cr", "category": "Cash Flow", "subCategory": "Free Cash Flow", "sub_category": "Free Cash Flow", "label": "Free Cash Flow Annual Cr", "unit": "Cr"},
    {"id": "fcf_1y_ago_cr", "category": "Cash Flow", "subCategory": "Free Cash Flow", "sub_category": "Free Cash Flow", "label": "Free Cash Flow Annual 1Y Ago Cr", "unit": "Cr"},
    {"id": "fcf_2y_ago_cr", "category": "Cash Flow", "subCategory": "Free Cash Flow", "sub_category": "Free Cash Flow", "label": "Free Cash Flow Annual 2Y Ago Cr", "unit": "Cr"},
    {"id": "fcf_3y_ago_cr", "category": "Cash Flow", "subCategory": "Free Cash Flow", "sub_category": "Free Cash Flow", "label": "Free Cash Flow Annual 3Y Ago Cr", "unit": "Cr"},
    {"id": "fcf_4y_ago_cr", "category": "Cash Flow", "subCategory": "Free Cash Flow", "sub_category": "Free Cash Flow", "label": "Free Cash Flow Annual 4Y Ago Cr", "unit": "Cr"},
    {"id": "fcf_5y_ago_cr", "category": "Cash Flow", "subCategory": "Free Cash Flow", "sub_category": "Free Cash Flow", "label": "Free Cash Flow Annual 5Y Ago Cr", "unit": "Cr"},
    # Financial Ratios & Valuation
    {"id": "roe_annual_pct", "category": "Financial Ratios", "subCategory": "Return Ratios", "sub_category": "Return Ratios", "label": "ROE Annual %", "unit": "%"},
    {"id": "roce_annual_pct", "category": "Financial Ratios", "subCategory": "Return Ratios", "sub_category": "Return Ratios", "label": "ROCE Annual %", "unit": "%"},
    {"id": "roa_annual_pct", "category": "Financial Ratios", "subCategory": "Return Ratios", "sub_category": "Return Ratios", "label": "ROA Annual %", "unit": "%"},
    {"id": "debt_to_equity", "category": "Financial Ratios", "subCategory": "Leverage", "sub_category": "Leverage", "label": "Debt to Equity", "unit": "x"},
    {"id": "interest_coverage_ratio", "category": "Financial Ratios", "subCategory": "Coverage", "sub_category": "Coverage", "label": "Interest Coverage Ratio", "unit": "x"},
    {"id": "pe_ttm", "category": "Ratios", "subCategory": "Valuation", "sub_category": "Valuation", "label": "P/E Ratio (TTM)", "unit": "x"},
    {"id": "pb_ratio", "category": "Ratios", "subCategory": "Valuation", "sub_category": "Valuation", "label": "Price to Book (P/B)", "unit": "x"},
    {"id": "market_cap_cr", "category": "Ratios", "subCategory": "Valuation", "sub_category": "Valuation", "label": "Market Cap (Cr)", "unit": "Cr"},
    {"id": "ev_to_ebitda", "category": "Ratios", "subCategory": "Valuation", "sub_category": "Valuation", "label": "EV / EBITDA", "unit": "x"},
    {"id": "dividend_yield_pct", "category": "Ratios", "subCategory": "Dividend", "sub_category": "Dividend", "label": "Dividend Yield %", "unit": "%"},
    # Shareholding
    {"id": "promoter_holding_pct", "category": "Shareholding", "subCategory": "Ownership", "sub_category": "Ownership", "label": "Promoter Holding %", "unit": "%"},
    {"id": "fii_holding_pct", "category": "Shareholding", "subCategory": "Ownership", "sub_category": "Ownership", "label": "FII / FPI Holding %", "unit": "%"},
    {"id": "dii_holding_pct", "category": "Shareholding", "subCategory": "Ownership", "sub_category": "Ownership", "label": "DII Holding %", "unit": "%"},
    {"id": "public_holding_pct", "category": "Shareholding", "subCategory": "Ownership", "sub_category": "Ownership", "label": "Public Holding %", "unit": "%"},
]

# Deduplicate parameter list preserving order
_seen_pids = set()
APPROVED_PARAMETERS: List[Dict[str, Any]] = []
for _p in FUNDAMENTAL_CORE_PARAMETERS + EXTENDED_FUNDAMENTAL_PARAMETERS + [
    {**p, "subCategory": p.get("sub_category", "")} for p in TECHNICAL_PARAMETERS
] + ALL_TECHNICAL_EXTRA_PARAMETERS:
    if _p["id"] not in _seen_pids:
        _seen_pids.add(_p["id"])
        APPROVED_PARAMETERS.append(_p)

APPROVED_PARAM_IDS = {p["id"] for p in APPROVED_PARAMETERS}
ALL_TECH_PARAM_IDS = TECHNICAL_PARAM_IDS | {p["id"] for p in ALL_TECHNICAL_EXTRA_PARAMETERS}
LAG_FCF_IDS = {"fcf_1y_ago_cr", "fcf_2y_ago_cr", "fcf_3y_ago_cr", "fcf_4y_ago_cr", "fcf_5y_ago_cr"}

_FUND_MTIME: float = 0.0
_FUND_CACHE_DF: Optional[pd.DataFrame] = None
_TECH_MTIME: float = 0.0
_TECH_CACHE_MAP: Optional[Dict[str, Dict[str, Any]]] = None


def load_fundamentals_df() -> pd.DataFrame:
    """Load all_backtestable_fundamentals.csv (with mtime hot-reload) and legacy fallback."""
    global _FUND_MTIME, _FUND_CACHE_DF
    src_path = ALL_FUND_CSV if ALL_FUND_CSV.is_file() else LEGACY_FUND_CSV
    if not src_path.is_file():
        return pd.DataFrame()

    mtime = src_path.stat().st_mtime
    if _FUND_CACHE_DF is not None and mtime == _FUND_MTIME:
        return _FUND_CACHE_DF

    try:
        df = pd.read_csv(src_path)
        if "symbol" in df.columns:
            df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
        # Alias total_debt_annual_cr -> total_debt_annual for backward compatibility
        if "total_debt_annual_cr" in df.columns and "total_debt_annual" not in df.columns:
            df["total_debt_annual"] = df["total_debt_annual_cr"]
        for col in APPROVED_PARAM_IDS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        _FUND_CACHE_DF = df
        _FUND_MTIME = mtime
        return df
    except Exception:
        return _FUND_CACHE_DF if _FUND_CACHE_DF is not None else pd.DataFrame()


def load_all_technicals_map() -> Dict[str, Dict[str, Any]]:
    """Load precomputed all_backtestable_technicals.csv (4,904+ stocks) with fallback to technical_screener."""
    global _TECH_MTIME, _TECH_CACHE_MAP
    if ALL_TECH_CSV.is_file():
        mtime = ALL_TECH_CSV.stat().st_mtime
        if _TECH_CACHE_MAP is not None and mtime == _TECH_MTIME:
            return _TECH_CACHE_MAP
        try:
            df = pd.read_csv(ALL_TECH_CSV)
            out: Dict[str, Dict[str, Any]] = {}
            for _, row in df.iterrows():
                sym = str(row.get("symbol", "")).strip().upper()
                if not sym:
                    continue
                d = row.to_dict()
                # Provide aliases expected by legacy UI/API columns
                if d.get("last_close") is None and d.get("current_price") is not None:
                    d["last_close"] = d.get("current_price")
                if d.get("rsi_14") is None and d.get("prev_day_rsi") is not None:
                    d["rsi_14"] = d.get("prev_day_rsi")
                if d.get("pct_from_52w_high") is None and d.get("discount_to_52w_high_pct") is not None:
                    d["pct_from_52w_high"] = -float(d["discount_to_52w_high_pct"])
                if d.get("avg_vol_20d") is None and d.get("avg_vol_month") is not None:
                    d["avg_vol_20d"] = d.get("avg_vol_month")
                if d.get("ret_1m_pct") is None and d.get("day_roc21") is not None:
                    d["ret_1m_pct"] = d.get("day_roc21")
                if d.get("ret_1y_pct") is None and d.get("day_roc125") is not None:
                    d["ret_1y_pct"] = d.get("day_roc125")
                out[sym] = d
            _TECH_CACHE_MAP = out
            _TECH_MTIME = mtime
            return out
        except Exception:
            pass
    return get_technical_snapshot_map()


def _get_lag_fcf_values(symbol: str) -> Dict[str, Optional[float]]:
    """Read multi-year historical FCF lags from data2/fundamentals/history/<SYMBOL>.csv."""
    fp = HISTORY_DIR / f"{symbol}.csv"
    if not fp.is_file():
        return {}
    try:
        hdf = pd.read_csv(fp)
        if hdf.empty or "fcf_cr" not in hdf.columns:
            return {}
        # Drop TTM row if present so 1Y..5Y ago align to fiscal years
        if "fy" in hdf.columns:
            hdf = hdf[hdf["fy"].astype(str).str.upper() != "TTM"]
        vals = pd.to_numeric(hdf["fcf_cr"], errors="coerce").dropna().tolist()
        out: Dict[str, Optional[float]] = {}
        for k, col in enumerate(["fcf_1y_ago_cr", "fcf_2y_ago_cr", "fcf_3y_ago_cr", "fcf_4y_ago_cr", "fcf_5y_ago_cr"], start=2):
            if len(vals) >= k:
                out[col] = round(float(vals[-k]), 2)
        return out
    except Exception:
        return {}


def get_fundamentals_status() -> Dict[str, Any]:
    """Return live status of downloaded fundamental + technical datasets."""
    df = load_fundamentals_df()
    manifest: Dict[str, Any] = {}
    m_path = MANIFEST_JSON if MANIFEST_JSON.is_file() else LEGACY_MANIFEST_JSON
    if m_path.is_file():
        try:
            with open(m_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}

    downloaded = int(len(df)) if not df.empty else 0
    latest_fy = ""
    if not df.empty and "latest_fy" in df.columns:
        mode_vals = df["latest_fy"].dropna().astype(str)
        mode_vals = mode_vals[mode_vals != ""]
        if not mode_vals.empty:
            latest_fy = str(mode_vals.mode().iloc[0])

    tech_cnt = len(load_all_technicals_map()) if ALL_TECH_CSV.is_file() else 0
    return {
        "available": downloaded > 0 or tech_cnt > 0,
        "downloaded_symbols": downloaded,
        "technical_symbols": tech_cnt,
        "total_universe_symbols": manifest.get("total_universe_symbols", max(downloaded, tech_cnt, 4956)),
        "in_progress": bool(manifest.get("in_progress", downloaded < 4000)),
        "latest_fy": latest_fy or "FY2025-26 / TTM",
        "source": "screener.in (12+ yrs annual) + Yahoo Finance max-duration OHLCV",
        "updated_at": manifest.get("updated_at", ""),
        "approved_parameters": APPROVED_PARAMETERS,
    }


def _eval_condition(val: Any, operator: str, threshold1: float, threshold2: Optional[float] = None) -> bool:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return False
    v = float(val)
    if operator == "gt":
        return v > threshold1
    if operator == "gte":
        return v >= threshold1
    if operator == "lt":
        return v < threshold1
    if operator == "lte":
        return v <= threshold1
    if operator == "eq":
        return abs(v - threshold1) < 1e-6
    if operator == "between":
        if threshold2 is None:
            return False
        lo, hi = (threshold1, threshold2) if threshold1 <= threshold2 else (threshold2, threshold1)
        return lo <= v <= hi
    return False


def screen_stocks(
    candidate_symbols: List[str],
    conditions: List[Dict[str, Any]],
    company_names: Optional[Dict[str, str]] = None,
    logic: str = "AND",
    max_rows: int = 500,
) -> Dict[str, Any]:
    """Evaluate all approved fundamental & technical screening conditions over candidate_symbols."""
    df = load_fundamentals_df()
    tech_map = load_all_technicals_map()
    company_names = company_names or {}

    if df.empty and not tech_map:
        return {
            "status": "UNAVAILABLE",
            "message": "Historical fundamental & technical data unavailable.",
            "total_before": len(candidate_symbols),
            "passing_count": 0,
            "excluded_count": 0,
            "missing_data_count": len(candidate_symbols),
            "passing_symbols": [],
            "results": [],
        }

    active_conds = []
    for c in conditions or []:
        if not c.get("enabled", True):
            continue
        pid = c.get("paramId") or c.get("param_id")
        if pid not in APPROVED_PARAM_IDS:
            continue
        op = c.get("operator", "gt")
        try:
            v1 = float(c.get("value"))
        except (TypeError, ValueError):
            continue
        v2 = None
        if op == "between":
            try:
                v2 = float(c.get("value2"))
            except (TypeError, ValueError):
                continue
        active_conds.append({"paramId": pid, "operator": op, "v1": v1, "v2": v2})

    cand_set = [str(s).strip().upper() for s in candidate_symbols]
    sub_map: Dict[str, Any] = {}
    if not df.empty:
        sub = df[df["symbol"].isin(cand_set)].copy()
        sub_map = {row["symbol"]: row for _, row in sub.iterrows()}

    need_lag_fcf = any(c["paramId"] in LAG_FCF_IDS for c in active_conds)
    need_ext = any(c["paramId"] in EXTENDED_FUNDAMENTAL_IDS for c in active_conds)
    passing_symbols: List[str] = []
    results_rows: List[Dict[str, Any]] = []
    missing_data_count = 0
    excluded_count = 0
    use_or = str(logic).upper() == "OR"

    def _clean(x: Any) -> Optional[float]:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return None
        return round(float(x), 2)

    for sym in cand_set:
        row = sub_map.get(sym)
        tech_row = tech_map.get(sym, {})
        lag_map = _get_lag_fcf_values(sym) if (need_lag_fcf and row is not None) else {}
        ext_map = compute_symbol_extended_metrics(sym, row.to_dict() if row is not None else {}, tech_row) if need_ext else {}

        if not active_conds:
            passed = True
            if row is None and not tech_row:
                missing_data_count += 1
        else:
            checks = []
            missing_req = False
            for c in active_conds:
                pid = c["paramId"]
                if pid in ALL_TECH_PARAM_IDS:
                    val = tech_row.get(pid)
                elif pid in LAG_FCF_IDS:
                    val = lag_map.get(pid) if lag_map else (row.get(pid) if row is not None else None)
                elif pid in EXTENDED_FUNDAMENTAL_IDS:
                    val = ext_map.get(pid)
                else:
                    val = row.get(pid) if row is not None else None
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    missing_req = True
                checks.append(_eval_condition(val, c["operator"], c["v1"], c["v2"]))
            if missing_req:
                missing_data_count += 1
            passed = any(checks) if use_or else all(checks)

        if passed:
            passing_symbols.append(sym)
            if len(results_rows) < max_rows:
                results_rows.append({
                    "symbol": sym,
                    "company_name": company_names.get(sym, ""),
                    "latest_fy": str(row.get("latest_fy", "") or "") if row is not None else "",
                    "reporting_date": str(row.get("reporting_date", "") or "") if row is not None else "",
                    "publication_date": str(row.get("publication_date", "") or "") if row is not None else "",
                    "statement_type": str(row.get("statement_type", "") or "") if row is not None else "",
                    "total_debt_annual": _clean(row.get("total_debt_annual")) if row is not None else None,
                    "fcf_annual_cr": _clean(row.get("fcf_annual_cr")) if row is not None else None,
                    "pe_ttm": _clean(row.get("pe_ttm")) if row is not None else None,
                    "roe_annual_pct": _clean(row.get("roe_annual_pct")) if row is not None else None,
                    "roce_annual_pct": _clean(row.get("roce_annual_pct")) if row is not None else None,
                    "last_close": _clean(tech_row.get("last_close") or tech_row.get("current_price")),
                    "pct_above_sma50": _clean(tech_row.get("pct_above_sma50")),
                    "pct_above_sma200": _clean(tech_row.get("pct_above_sma200")),
                    "rsi_14": _clean(tech_row.get("rsi_14") or tech_row.get("day_rsi")),
                    "ret_1y_pct": _clean(tech_row.get("ret_1y_pct") or tech_row.get("day_roc125")),
                })
        else:
            excluded_count += 1

    return {
        "status": "SUCCESS",
        "total_before": len(cand_set),
        "passing_count": len(passing_symbols),
        "excluded_count": excluded_count,
        "missing_data_count": missing_data_count,
        "active_conditions_count": len(active_conds),
        "logic": "OR" if use_or else "AND",
        "passing_symbols": passing_symbols,
        "results": results_rows,
        "truncated": len(passing_symbols) > max_rows,
    }
