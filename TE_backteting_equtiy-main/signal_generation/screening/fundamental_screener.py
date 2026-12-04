"""
fundamental_screener.py

Point-in-time Fundamental Screening Engine for InfinityPool.
Implements strictly the 7 approved fundamental parameters:

  Balance Sheet — Liabilities:
    1. total_debt_annual  -> Total Debt Annual (INR Cr)

  Cash Flow — Free Cash Flow:
    2. fcf_annual_cr      -> Free Cash Flow Annual Cr
    3. fcf_1y_ago_cr      -> Free Cash Flow Annual one Year Ago Cr
    4. fcf_2y_ago_cr      -> Free Cash Flow Annual two Years Ago Cr
    5. fcf_3y_ago_cr      -> Free Cash Flow Annual three Years Ago Cr
    6. fcf_4y_ago_cr      -> Free Cash Flow Annual four Years Ago Cr
    7. fcf_5y_ago_cr      -> Free Cash Flow Annual five Years Ago Cr

All data is read from real downloaded annual financials in:
  data2/fundamentals/nse_fundamentals.csv
"""

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from signal_generation.screening.technical_screener import (
    TECHNICAL_PARAMETERS,
    TECHNICAL_PARAM_IDS,
    get_technical_snapshot_map,
)

BASE_DIR = Path(__file__).resolve().parents[2]
FUNDAMENTALS_DIR = BASE_DIR / "data2" / "fundamentals"
FUNDAMENTALS_CSV = FUNDAMENTALS_DIR / "nse_fundamentals.csv"
MANIFEST_JSON = FUNDAMENTALS_DIR / "fundamentals_manifest.json"

APPROVED_PARAMETERS = [
    {
        "id": "total_debt_annual",
        "category": "Balance Sheet",
        "sub_category": "Liabilities",
        "label": "Total Debt Annual",
        "unit": "Cr",
    },
    {
        "id": "fcf_annual_cr",
        "category": "Cash Flow",
        "sub_category": "Free Cash Flow",
        "label": "Free Cash Flow Annual Cr",
        "unit": "Cr",
    },
    {
        "id": "fcf_1y_ago_cr",
        "category": "Cash Flow",
        "sub_category": "Free Cash Flow",
        "label": "Free Cash Flow Annual one Year Ago Cr",
        "unit": "Cr",
    },
    {
        "id": "fcf_2y_ago_cr",
        "category": "Cash Flow",
        "sub_category": "Free Cash Flow",
        "label": "Free Cash Flow Annual two Years Ago Cr",
        "unit": "Cr",
    },
    {
        "id": "fcf_3y_ago_cr",
        "category": "Cash Flow",
        "sub_category": "Free Cash Flow",
        "label": "Free Cash Flow Annual three Years Ago Cr",
        "unit": "Cr",
    },
    {
        "id": "fcf_4y_ago_cr",
        "category": "Cash Flow",
        "sub_category": "Free Cash Flow",
        "label": "Free Cash Flow Annual four Years Ago Cr",
        "unit": "Cr",
    },
    {
        "id": "fcf_5y_ago_cr",
        "category": "Cash Flow",
        "sub_category": "Free Cash Flow",
        "label": "Free Cash Flow Annual five Years Ago Cr",
        "unit": "Cr",
    },
] + TECHNICAL_PARAMETERS

APPROVED_PARAM_IDS = {p["id"] for p in APPROVED_PARAMETERS}

_CACHE_MTIME: float = 0.0
_CACHE_DF: Optional[pd.DataFrame] = None


def load_fundamentals_df() -> pd.DataFrame:
    """Load fundamentals CSV with mtime-based hot reload so live download progress is reflected."""
    global _CACHE_MTIME, _CACHE_DF
    if not FUNDAMENTALS_CSV.is_file():
        return pd.DataFrame()
    mtime = FUNDAMENTALS_CSV.stat().st_mtime
    if _CACHE_DF is not None and mtime == _CACHE_MTIME:
        return _CACHE_DF
    try:
        df = pd.read_csv(FUNDAMENTALS_CSV)
        if "symbol" in df.columns:
            df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
        for col in APPROVED_PARAM_IDS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        _CACHE_DF = df
        _CACHE_MTIME = mtime
        return df
    except Exception:
        return _CACHE_DF if _CACHE_DF is not None else pd.DataFrame()


def get_fundamentals_status() -> Dict[str, Any]:
    """Return live status of downloaded fundamental dataset."""
    df = load_fundamentals_df()
    manifest: Dict[str, Any] = {}
    if MANIFEST_JSON.is_file():
        try:
            with open(MANIFEST_JSON, "r", encoding="utf-8") as f:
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

    return {
        "available": downloaded > 0,
        "downloaded_symbols": downloaded,
        "total_universe_symbols": manifest.get("total_universe_symbols", 0),
        "in_progress": bool(manifest.get("in_progress", False)),
        "latest_fy": latest_fy,
        "source": manifest.get("source", "screener.in (INR Crores, annual Balance Sheet & Cash Flow)"),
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
    """
    Evaluate approved fundamental screening conditions over candidate_symbols.
    Never fabricates values; symbols missing fundamental records are tracked separately
    in missing_data_count and excluded from passing_symbols when active conditions exist.
    """
    df = load_fundamentals_df()
    company_names = company_names or {}

    if df.empty:
        return {
            "status": "UNAVAILABLE",
            "message": "Historical fundamental data unavailable.",
            "total_before": len(candidate_symbols),
            "passing_count": 0,
            "excluded_count": 0,
            "missing_data_count": len(candidate_symbols),
            "passing_symbols": [],
            "results": [],
        }

    # Filter to valid, enabled, approved conditions only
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

    need_tech = any(c["paramId"] in TECHNICAL_PARAM_IDS for c in active_conds) or not active_conds
    tech_map = get_technical_snapshot_map() if need_tech else {}

    passing_symbols: List[str] = []
    results_rows: List[Dict[str, Any]] = []
    missing_data_count = 0
    excluded_count = 0
    use_or = str(logic).upper() == "OR"

    for sym in cand_set:
        row = sub_map.get(sym)
        tech_row = tech_map.get(sym, {})

        if not active_conds:
            passed = True
            if row is None and not tech_row:
                missing_data_count += 1
        else:
            checks = []
            missing_req = False
            for c in active_conds:
                pid = c["paramId"]
                if pid in TECHNICAL_PARAM_IDS:
                    val = tech_row.get(pid)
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
                def _clean(x: Any) -> Optional[float]:
                    if x is None or (isinstance(x, float) and math.isnan(x)):
                        return None
                    return round(float(x), 2)

                results_rows.append({
                    "symbol": sym,
                    "company_name": company_names.get(sym, ""),
                    "latest_fy": str(row.get("latest_fy", "") or "") if row is not None else "",
                    "reporting_date": str(row.get("reporting_date", "") or "") if row is not None else "",
                    "publication_date": str(row.get("publication_date", "") or "") if row is not None else "",
                    "statement_type": str(row.get("statement_type", "") or "") if row is not None else "",
                    "total_debt_annual": _clean(row.get("total_debt_annual")) if row is not None else None,
                    "fcf_annual_cr": _clean(row.get("fcf_annual_cr")) if row is not None else None,
                    "fcf_1y_ago_cr": _clean(row.get("fcf_1y_ago_cr")) if row is not None else None,
                    "fcf_2y_ago_cr": _clean(row.get("fcf_2y_ago_cr")) if row is not None else None,
                    "fcf_3y_ago_cr": _clean(row.get("fcf_3y_ago_cr")) if row is not None else None,
                    "fcf_4y_ago_cr": _clean(row.get("fcf_4y_ago_cr")) if row is not None else None,
                    "fcf_5y_ago_cr": _clean(row.get("fcf_5y_ago_cr")) if row is not None else None,
                    "last_close": _clean(tech_row.get("last_close")),
                    "pct_above_sma50": _clean(tech_row.get("pct_above_sma50")),
                    "pct_above_sma200": _clean(tech_row.get("pct_above_sma200")),
                    "dist_sma50_over_200": _clean(tech_row.get("dist_sma50_over_200")),
                    "rsi_14": _clean(tech_row.get("rsi_14")),
                    "pct_from_52w_high": _clean(tech_row.get("pct_from_52w_high")),
                    "avg_vol_20d": _clean(tech_row.get("avg_vol_20d")),
                    "ret_1m_pct": _clean(tech_row.get("ret_1m_pct")),
                    "ret_1y_pct": _clean(tech_row.get("ret_1y_pct")),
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
