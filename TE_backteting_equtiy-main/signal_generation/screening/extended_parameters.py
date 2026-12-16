"""
extended_parameters.py

Programmatically generates and evaluates all computable Trendlyne-approved
("Is Backtesting allowed? = Yes") fundamental, ratio, score, and multi-year
historical parameters from:
  - data2/fundamentals/all_backtestable_fundamentals.csv
  - data2/fundamentals/history/<SYMBOL>.csv (up to 13 fiscal years)
  - data2/fundamentals/all_backtestable_technicals.csv
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
HISTORY_DIR = BASE_DIR / "data2" / "fundamentals" / "history"

# (history_csv_col, id_prefix, category, sub_category, label_prefix, unit)
ANNUAL_HISTORY_SERIES = [
    ("revenue_cr", "revenue", "Income Statement", "Annual Revenue", "Total Revenue", "Cr"),
    ("operating_profit_cr", "op_profit", "Income Statement", "Operating Profit", "Operating Profit", "Cr"),
    ("opm_pct", "opm", "Income Statement", "Margins", "OPM %", "%"),
    ("net_profit_cr", "net_profit", "Income Statement", "Net Profit", "Net Profit", "Cr"),
    ("eps_rs", "eps", "Income Statement", "Per Share", "Basic EPS", "INR"),
    ("total_debt_cr", "total_debt", "Balance Sheet", "Liabilities", "Total Debt", "Cr"),
    ("shareholders_funds_cr", "net_worth", "Balance Sheet", "Equity", "Shareholders Funds", "Cr"),
    ("total_assets_cr", "total_assets", "Balance Sheet", "Assets", "Total Assets", "Cr"),
    ("cfo_cr", "cfo", "Cash Flow", "Operating Cash Flow", "CFO", "Cr"),
    ("cfi_cr", "cfi", "Cash Flow", "Investing Cash Flow", "CFI", "Cr"),
    ("cff_cr", "cff", "Cash Flow", "Financing Cash Flow", "CFF", "Cr"),
    ("net_cash_flow_cr", "ncf", "Cash Flow", "Net Cash Flow", "Net Cash Flow", "Cr"),
    ("fcf_cr", "fcf", "Cash Flow", "Free Cash Flow", "Free Cash Flow", "Cr"),
    ("roce_pct", "roce", "Financial Ratios", "Return Ratios", "ROCE %", "%"),
    ("roe_pct", "roe", "Financial Ratios", "Return Ratios", "ROE %", "%"),
]

GROWTH_SERIES = [
    ("revenue_cr", "revenue", "Income Statement", "Revenue Growth", "Revenue"),
    ("operating_profit_cr", "op_profit", "Income Statement", "Operating Profit Growth", "Operating Profit"),
    ("net_profit_cr", "net_profit", "Income Statement", "Net Profit Growth", "Net Profit"),
    ("eps_rs", "eps", "Income Statement", "EPS Growth", "EPS"),
    ("cfo_cr", "cfo", "Cash Flow", "CFO Growth", "CFO"),
    ("fcf_cr", "fcf", "Cash Flow", "FCF Growth", "FCF"),
    ("total_debt_cr", "total_debt", "Balance Sheet", "Debt Growth", "Total Debt"),
    ("shareholders_funds_cr", "net_worth", "Balance Sheet", "Net Worth Growth", "Shareholders Funds"),
    ("total_assets_cr", "total_assets", "Balance Sheet", "Asset Growth", "Total Assets"),
]

AVG_SERIES = [
    ("opm_pct", "opm", "Income Statement", "Margins Average", "OPM %", "%"),
    ("roce_pct", "roce", "Financial Ratios", "Return Ratios Average", "ROCE %", "%"),
    ("roe_pct", "roe", "Financial Ratios", "Return Ratios Average", "ROE %", "%"),
]

DERIVED_RATIO_SPECS = [
    ("piotroski_score", "Scores", "Fundamental Score", "Piotroski F-Score (0-9)", ""),
    ("graham_number", "Scores", "Valuation Score", "Graham Number (INR)", "INR"),
    ("earnings_yield_pct", "Ratios", "Valuation", "Earnings Yield %", "%"),
    ("fcf_yield_pct", "Ratios", "Valuation", "Free Cash Flow Yield %", "%"),
    ("ev_cr", "Ratios", "Valuation", "Enterprise Value (Cr)", "Cr"),
    ("price_to_sales", "Ratios", "Valuation", "Price to Sales (P/S)", "x"),
    ("price_to_cfo", "Ratios", "Valuation", "Price to CFO", "x"),
    ("price_to_fcf", "Ratios", "Valuation", "Price to FCF", "x"),
    ("peg_ratio", "Ratios", "Valuation", "PEG Ratio (P/E / Profit Growth)", "x"),
    ("roic_pct", "Financial Ratios", "Return Ratios", "ROIC %", "%"),
    ("cfo_to_net_profit", "Financial Ratios", "Earnings Quality", "CFO / Net Profit", "x"),
    ("fcf_to_net_profit", "Financial Ratios", "Earnings Quality", "FCF / Net Profit", "x"),
    ("debt_to_assets", "Financial Ratios", "Leverage", "Debt / Total Assets", "x"),
    ("asset_turnover", "Financial Ratios", "Efficiency", "Asset Turnover (Rev / Assets)", "x"),
    ("equity_multiplier", "Financial Ratios", "Leverage", "Equity Multiplier (Assets / Equity)", "x"),
]

# Derived annual ratio lags (1Y..5Y ago)
DERIVED_LAG_SPECS = [
    ("npm", "Income Statement", "Margins", "Net Profit Margin (NPM) %", "%"),
    ("roa", "Financial Ratios", "Return Ratios", "ROA %", "%"),
    ("debt_to_equity", "Financial Ratios", "Leverage", "Debt to Equity", "x"),
    ("debt_to_assets", "Financial Ratios", "Leverage", "Debt to Assets", "x"),
    ("asset_turnover", "Financial Ratios", "Efficiency", "Asset Turnover", "x"),
    ("cfo_to_np", "Financial Ratios", "Earnings Quality", "CFO / Net Profit", "x"),
]


def build_extended_fundamental_catalog() -> List[Dict[str, Any]]:
    """Build metadata list for all multi-year lags, YoY/CAGR growth, averages, ratios, and scores."""
    params: List[Dict[str, Any]] = []

    # 1. Scores & Derived Ratios
    for pid, cat, sub, lbl, unit in DERIVED_RATIO_SPECS:
        params.append({
            "id": pid, "category": cat, "subCategory": sub, "sub_category": sub,
            "label": lbl, "unit": unit,
        })

    # 2. Annual Lags (1Y..10Y ago) across 15 core financial statement series (150 params)
    for _, prefix, cat, sub, lbl, unit in ANNUAL_HISTORY_SERIES:
        for yr in range(1, 11):
            params.append({
                "id": f"{prefix}_{yr}y_ago",
                "category": cat,
                "subCategory": sub,
                "sub_category": sub,
                "label": f"{lbl} {yr}Y Ago ({unit})" if unit else f"{lbl} {yr}Y Ago",
                "unit": unit,
            })

    # 3. YoY % (1Y..5Y ago) & 3Y/5Y/10Y CAGR % (9*5 + 9*3 = 72 params)
    for _, prefix, cat, sub, lbl in GROWTH_SERIES:
        for yr in range(1, 6):
            params.append({
                "id": f"{prefix}_yoy_{yr}y_ago_pct",
                "category": cat,
                "subCategory": sub,
                "sub_category": sub,
                "label": f"{lbl} YoY Growth % ({yr}Y Ago)" if yr > 1 else f"{lbl} YoY Growth % (1Y Ago)",
                "unit": "%",
            })
        for win in (3, 5, 10):
            params.append({
                "id": f"{prefix}_{win}y_cagr_pct",
                "category": cat,
                "subCategory": sub,
                "sub_category": sub,
                "label": f"{lbl} {win}Y CAGR %",
                "unit": "%",
            })

    # 4. 3Y/5Y/10Y Averages (9 params)
    for _, prefix, cat, sub, lbl, unit in AVG_SERIES:
        for win in (3, 5, 10):
            params.append({
                "id": f"{prefix}_{win}y_avg",
                "category": cat,
                "subCategory": sub,
                "sub_category": sub,
                "label": f"{lbl} {win}Y Avg",
                "unit": unit,
            })

    # 5. Derived Annual Ratio Lags (1Y..5Y ago, 30 params)
    for prefix, cat, sub, lbl, unit in DERIVED_LAG_SPECS:
        for yr in range(1, 6):
            params.append({
                "id": f"{prefix}_{yr}y_ago",
                "category": cat,
                "subCategory": sub,
                "sub_category": sub,
                "label": f"{lbl} ({yr}Y Ago)",
                "unit": unit,
            })

    return params


EXTENDED_FUNDAMENTAL_PARAMETERS = build_extended_fundamental_catalog()
EXTENDED_FUNDAMENTAL_IDS = {p["id"] for p in EXTENDED_FUNDAMENTAL_PARAMETERS}

# Per-symbol in-memory cache for history-derived metrics
_HIST_METRICS_CACHE: Dict[str, Dict[str, Optional[float]]] = {}


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _compute_cagr(latest: Optional[float], older: Optional[float], years: int) -> Optional[float]:
    if latest is None or older is None or older <= 0 or latest <= 0 or years <= 0:
        return None
    try:
        return round((((latest / older) ** (1.0 / years)) - 1.0) * 100.0, 2)
    except Exception:
        return None


def _compute_yoy(curr: Optional[float], prev: Optional[float]) -> Optional[float]:
    if curr is None or prev is None or prev == 0:
        return None
    return round(((curr - prev) / abs(prev)) * 100.0, 2)


def compute_symbol_extended_metrics(
    symbol: str,
    snap_row: Optional[Dict[str, Any]] = None,
    tech_row: Optional[Dict[str, Any]] = None,
) -> Dict[str, Optional[float]]:
    """
    Compute all extended multi-year historical parameters, CAGRs, ratios, and scores
    for one symbol using data2/fundamentals/history/<SYMBOL>.csv + snapshot row.
    """
    sym = symbol.strip().upper()
    if sym in _HIST_METRICS_CACHE:
        base = dict(_HIST_METRICS_CACHE[sym])
    else:
        base = {}
        fp = HISTORY_DIR / f"{sym}.csv"
        if fp.is_file():
            try:
                hdf = pd.read_csv(fp)
                if not hdf.empty:
                    if "fy" in hdf.columns:
                        hdf = hdf[hdf["fy"].astype(str).str.upper() != "TTM"]
                    # Clean numeric columns
                    series_map: Dict[str, List[Optional[float]]] = {}
                    for col, prefix, *_ in ANNUAL_HISTORY_SERIES:
                        if col in hdf.columns:
                            vals = [_safe_float(x) for x in pd.to_numeric(hdf[col], errors="coerce").tolist()]
                            series_map[col] = vals
                            n = len(vals)
                            # 1Y..10Y ago (vals[-1] is latest FY, vals[-2] is 1Y ago, etc.)
                            for yr in range(1, 11):
                                idx = n - 1 - yr
                                if 0 <= idx < n and vals[idx] is not None:
                                    base[f"{prefix}_{yr}y_ago"] = round(vals[idx], 2)

                    # Growth YoY (1Y..5Y ago) & 3Y/5Y/10Y CAGR
                    for col, prefix, *_ in GROWTH_SERIES:
                        vals = series_map.get(col, [])
                        n = len(vals)
                        for yr in range(1, 6):
                            c_idx = n - 1 - yr
                            p_idx = c_idx - 1
                            if 0 <= p_idx and c_idx < n:
                                yv = _compute_yoy(vals[c_idx], vals[p_idx])
                                if yv is not None:
                                    base[f"{prefix}_yoy_{yr}y_ago_pct"] = yv
                        if n >= 1 and vals[-1] is not None:
                            for win in (3, 5, 10):
                                if n > win:
                                    cg = _compute_cagr(vals[-1], vals[-1 - win], win)
                                    if cg is not None:
                                        base[f"{prefix}_{win}y_cagr_pct"] = cg

                    # 3Y/5Y/10Y Averages
                    for col, prefix, *_ in AVG_SERIES:
                        vals = [v for v in series_map.get(col, []) if v is not None]
                        for win in (3, 5, 10):
                            if len(vals) >= win:
                                base[f"{prefix}_{win}y_avg"] = round(sum(vals[-win:]) / win, 2)

                    # Derived annual ratio lags (1Y..5Y ago)
                    rev = series_map.get("revenue_cr", [])
                    np_l = series_map.get("net_profit_cr", [])
                    debt_l = series_map.get("total_debt_cr", [])
                    eq_l = series_map.get("shareholders_funds_cr", [])
                    ast_l = series_map.get("total_assets_cr", [])
                    cfo_l = series_map.get("cfo_cr", [])
                    opm_l = series_map.get("opm_pct", [])
                    n = len(rev)

                    def _at(arr: List[Optional[float]], k: int) -> Optional[float]:
                        idx = len(arr) - 1 - k
                        return arr[idx] if 0 <= idx < len(arr) else None

                    for yr in range(1, 6):
                        r_v, np_v = _at(rev, yr), _at(np_l, yr)
                        d_v, e_v = _at(debt_l, yr), _at(eq_l, yr)
                        a_v, c_v = _at(ast_l, yr), _at(cfo_l, yr)
                        if np_v is not None and r_v and r_v > 0:
                            base[f"npm_{yr}y_ago"] = round((np_v / r_v) * 100.0, 2)
                        if np_v is not None and a_v and a_v > 0:
                            base[f"roa_{yr}y_ago"] = round((np_v / a_v) * 100.0, 2)
                        if d_v is not None and e_v and e_v > 0:
                            base[f"debt_to_equity_{yr}y_ago"] = round(d_v / e_v, 3)
                        if d_v is not None and a_v and a_v > 0:
                            base[f"debt_to_assets_{yr}y_ago"] = round(d_v / a_v, 3)
                        if r_v is not None and a_v and a_v > 0:
                            base[f"asset_turnover_{yr}y_ago"] = round(r_v / a_v, 3)
                        if c_v is not None and np_v and np_v > 0:
                            base[f"cfo_to_np_{yr}y_ago"] = round(c_v / np_v, 2)

                    # Piotroski F-Score (0-9) using latest FY (k=0) vs prior FY (k=1)
                    if n >= 2:
                        np0, np1 = _at(np_l, 0), _at(np_l, 1)
                        a0, a1 = _at(ast_l, 0), _at(ast_l, 1)
                        cfo0 = _at(cfo_l, 0)
                        d0, d1 = _at(debt_l, 0), _at(debt_l, 1)
                        r0, r1 = _at(rev, 0), _at(rev, 1)
                        opm0, opm1 = _at(opm_l, 0), _at(opm_l, 1)
                        eq0, eq1 = _at(eq_l, 0), _at(eq_l, 1)

                        score = 0
                        roa0 = (np0 / a0) if (np0 is not None and a0 and a0 > 0) else None
                        roa1 = (np1 / a1) if (np1 is not None and a1 and a1 > 0) else None
                        if roa0 is not None and roa0 > 0:
                            score += 1
                        if cfo0 is not None and cfo0 > 0:
                            score += 1
                        if roa0 is not None and roa1 is not None and roa0 > roa1:
                            score += 1
                        if cfo0 is not None and np0 is not None and cfo0 > np0:
                            score += 1
                        lev0 = (d0 / a0) if (d0 is not None and a0 and a0 > 0) else None
                        lev1 = (d1 / a1) if (d1 is not None and a1 and a1 > 0) else None
                        if lev0 is not None and lev1 is not None and lev0 <= lev1:
                            score += 1
                        if eq0 is not None and eq1 is not None and eq0 >= eq1:
                            score += 1  # proxy for no equity dilution / retained growth
                        if opm0 is not None and opm1 is not None and opm0 > opm1:
                            score += 1
                        at0 = (r0 / a0) if (r0 is not None and a0 and a0 > 0) else None
                        at1 = (r1 / a1) if (r1 is not None and a1 and a1 > 0) else None
                        if at0 is not None and at1 is not None and at0 > at1:
                            score += 1
                        # +1 if net profit positive & debt < equity
                        if np0 is not None and np0 > 0 and d0 is not None and eq0 is not None and d0 <= eq0:
                            score += 1
                        base["piotroski_score"] = float(score)
            except Exception:
                pass
        _HIST_METRICS_CACHE[sym] = dict(base)

    # Snapshot + Tech derived valuation/efficiency ratios
    snap = snap_row or {}
    tech = tech_row or {}
    pe = _safe_float(snap.get("pe_ttm"))
    pb = _safe_float(snap.get("pb_ratio"))
    mcap = _safe_float(snap.get("market_cap_cr"))
    debt = _safe_float(snap.get("total_debt_annual") or snap.get("total_debt_annual_cr"))
    eq = _safe_float(snap.get("shareholders_funds_cr"))
    assets = _safe_float(snap.get("total_assets_annual_cr"))
    rev0 = _safe_float(snap.get("total_revenue_annual_cr"))
    op0 = _safe_float(snap.get("operating_profit_annual_cr"))
    np0 = _safe_float(snap.get("net_profit_annual_cr"))
    np_yoy = _safe_float(snap.get("net_profit_yoy_pct"))
    cfo0 = _safe_float(snap.get("cfo_annual_cr"))
    fcf0 = _safe_float(snap.get("fcf_annual_cr"))
    eps = _safe_float(snap.get("basic_eps_annual"))
    price = _safe_float(tech.get("current_price") or tech.get("last_close"))

    if pe and pe > 0:
        base["earnings_yield_pct"] = round(100.0 / pe, 2)
    if fcf0 is not None and mcap and mcap > 0:
        base["fcf_yield_pct"] = round((fcf0 / mcap) * 100.0, 2)
        if fcf0 > 0:
            base["price_to_fcf"] = round(mcap / fcf0, 2)
    if mcap is not None and debt is not None:
        base["ev_cr"] = round(mcap + debt, 2)
    if mcap and rev0 and rev0 > 0:
        base["price_to_sales"] = round(mcap / rev0, 2)
    if mcap and cfo0 and cfo0 > 0:
        base["price_to_cfo"] = round(mcap / cfo0, 2)
    if pe and pe > 0 and np_yoy and np_yoy > 0:
        base["peg_ratio"] = round(pe / np_yoy, 2)
    if op0 is not None and debt is not None and eq is not None and (debt + eq) > 0:
        base["roic_pct"] = round((op0 / (debt + eq)) * 100.0, 2)
    if cfo0 is not None and np0 and np0 > 0:
        base["cfo_to_net_profit"] = round(cfo0 / np0, 2)
    if fcf0 is not None and np0 and np0 > 0:
        base["fcf_to_net_profit"] = round(fcf0 / np0, 2)
    if debt is not None and assets and assets > 0:
        base["debt_to_assets"] = round(debt / assets, 3)
    if rev0 is not None and assets and assets > 0:
        base["asset_turnover"] = round(rev0 / assets, 3)
    if assets is not None and eq and eq > 0:
        base["equity_multiplier"] = round(assets / eq, 3)
    if eps and eps > 0 and price and pb and pb > 0:
        bvps = price / pb
        base["graham_number"] = round(math.sqrt(22.5 * eps * bvps), 2)

    return base
