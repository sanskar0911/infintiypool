"""
screener_380.py — Dynamic 380-Parameter Stock Screening Engine backed by data3/.

Connects the completed 2,429-stock NSE EQ historical database (data3/metadata/ +
data3/processed/) to the InfinityPool backend API and terminal UI.

Key guarantees:
  - Dynamic parameter registry loaded strictly from data3/metadata/ready_380_parameter_register.csv
    and ready_380_implementation_status.csv (never hardcoded).
  - Fast pre-indexed Parquet snapshot (data3/processed/screener_snapshot_latest.parquet)
    for sub-50ms screening across all 2,429 EQ stocks, plus on-demand per-symbol
    point-in-time (as_of_date) and historical preview lookups.
  - Strict data quality: missing values are never converted to 0 and never pass
    numeric conditions; industrial-only ratios are marked NOT_APPLICABLE for Banks/NBFCs;
    NEEDS_VALIDATION stocks are excluded by default on OHLC/technical parameters;
    supplementary yfinance data is explicitly labeled and never called official NSE data.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA3_DIR = BASE_DIR / "data3"
METADATA_DIR = DATA3_DIR / "metadata"
PROCESSED_DIR = DATA3_DIR / "processed"
UNIVERSE_DIR = DATA3_DIR / "universe"

REGISTER_CSV = METADATA_DIR / "ready_380_parameter_register.csv"
IMPL_STATUS_CSV = METADATA_DIR / "ready_380_implementation_status.csv"
SYM_COV_CSV = METADATA_DIR / "full_universe_symbol_coverage.csv"
DQ_REPORT_CSV = METADATA_DIR / "full_universe_data_quality_report.csv"
PROVENANCE_CSV = METADATA_DIR / "full_universe_source_provenance.csv"
EQUITY_L_CSV = UNIVERSE_DIR / "EQUITY_L.csv"
NIFTY50_CSV = UNIVERSE_DIR / "NIFTY50.csv"

SNAPSHOT_PARQUET = PROCESSED_DIR / "screener_snapshot_latest.parquet"

NUMERIC_OPERATORS = ["gt", "gte", "lt", "lte", "eq", "neq", "between", "outside", "is_available", "is_unavailable"]
DATE_OPERATORS = ["gte", "lte", "eq", "is_available", "is_unavailable"]

_REGISTRY_CACHE: Optional[List[Dict[str, Any]]] = None
_REGISTRY_BY_ID: Dict[str, Dict[str, Any]] = {}
_REGISTRY_BY_NAME: Dict[str, Dict[str, Any]] = {}
_REGISTRY_MTIME: float = 0.0

_SNAPSHOT_CACHE: Optional[pd.DataFrame] = None
_SNAPSHOT_MTIME: float = 0.0


def _slugify(name: str) -> str:
    s = name.lower().replace("%", "pct").replace("&", "and")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def _dataset_for_param(category: str, freq: str, name: str) -> str:
    if category in ("Price & Volume", "Technicals - Daily OHLC"):
        return "technical_indicators"
    if category == "Shareholding":
        return "shareholding_granular"
    if category == "Others":
        return "statements_meta"
    if category in ("Financial Ratios", "Scores"):
        # Check whether it's in xbrl quarterly/annual or ratios
        n = name.lower()
        if any(k in n for k in ("qtr", "qoq", "ttm")):
            return "xbrl_quarterly_features"
        if any(k in n for k in ("growth %", "cagr")):
            return "xbrl_annual_features"
        return "financial_ratios"
    if freq == "quarterly":
        return "xbrl_quarterly_features"
    return "xbrl_annual_features"


def _source_label_for_dataset(ds: str) -> str:
    if ds == "technical_indicators":
        return "yfinance (supplementary; NOT official NSE)"
    if ds == "shareholding_granular":
        return "NSE_SHP_XBRL (Official NSE)"
    if ds in ("xbrl_quarterly_features", "xbrl_annual_features", "statements_meta"):
        return "NSE_CORP_FILINGS_XBRL (Official NSE)"
    return "NSE_CORP_FILINGS_XBRL + yfinance (supplementary)"


def get_parameter_registry(force_reload: bool = False) -> List[Dict[str, Any]]:
    """Load the dynamic 380-parameter registry from authoritative data3/metadata CSVs."""
    global _REGISTRY_CACHE, _REGISTRY_BY_ID, _REGISTRY_BY_NAME, _REGISTRY_MTIME

    if not REGISTER_CSV.is_file():
        return []

    mtime = REGISTER_CSV.stat().st_mtime
    if not force_reload and _REGISTRY_CACHE is not None and mtime == _REGISTRY_MTIME:
        return _REGISTRY_CACHE

    reg_df = pd.read_csv(REGISTER_CSV)
    impl_df = pd.read_csv(IMPL_STATUS_CSV) if IMPL_STATUS_CSV.is_file() else pd.DataFrame()
    impl_map = {str(r["Parameter_Name"]): r for _, r in impl_df.iterrows()} if not impl_df.empty else {}

    total_eq = 2429
    if SYM_COV_CSV.is_file():
        try:
            total_eq = len(pd.read_csv(SYM_COV_CSV, usecols=["symbol"]))
        except Exception:
            pass

    items: List[Dict[str, Any]] = []
    seen_ids: Dict[str, int] = {}

    for _, row in reg_df.iterrows():
        name = str(row["Parameter_Name"]).strip()
        cat = str(row["Category"]).strip()
        sub = str(row["Subcategory"]).strip()
        freq = str(row["Frequency"]).strip()
        unit = str(row["Unit"]).strip()
        desc = str(row["Original_Approved_Definition"]).strip() if pd.notna(row["Original_Approved_Definition"]) else ""
        formula = str(row["Calculation_Formula"]).strip() if pd.notna(row["Calculation_Formula"]) else ""
        app_types = str(row["Applicable_Stock_Types"]).strip()
        is_non_fin = "NOT_APPLICABLE" in app_types
        is_date = "date" in unit.lower() or "date" in name.lower()

        pid = _slugify(name)
        if pid in seen_ids:
            seen_ids[pid] += 1
            pid = f"{pid}_{seen_ids[pid]}"
        else:
            seen_ids[pid] = 1

        imp = impl_map.get(name, {})
        r_cnt = int(imp.get("READY_Stocks", 0)) if isinstance(imp, (dict, pd.Series)) else 0
        p_cnt = int(imp.get("PARTIAL_Stocks", 0)) if isinstance(imp, (dict, pd.Series)) else 0
        u_cnt = int(imp.get("UNAVAILABLE_Stocks", 0)) if isinstance(imp, (dict, pd.Series)) else 0
        na_cnt = int(imp.get("NOT_APPLICABLE_Stocks", 0)) if isinstance(imp, (dict, pd.Series)) else 0
        nv_cnt = int(imp.get("NEEDS_VALIDATION_Stocks", 0)) if isinstance(imp, (dict, pd.Series)) else 0

        eligible = max(1, total_eq - na_cnt)
        cov_pct = round(100.0 * (r_cnt + p_cnt) / eligible, 1)
        ds = _dataset_for_param(cat, freq, name)

        if r_cnt > 0:
            avail_status = "READY"
        elif p_cnt > 0:
            avail_status = "PARTIAL"
        elif nv_cnt > 0:
            avail_status = "NEEDS_VALIDATION"
        else:
            avail_status = "UNAVAILABLE"

        items.append({
            "parameter_id": pid,
            "name": name,
            "category": cat,
            "subcategory": sub,
            "description": desc or f"{cat} — {sub}: {name}",
            "unit": unit,
            "frequency": freq,
            "data_type": "date" if is_date else "numeric",
            "supports_numeric": not is_date,
            "operators": DATE_OPERATORS if is_date else NUMERIC_OPERATORS,
            "source_dataset": ds,
            "source_provenance": _source_label_for_dataset(ds),
            "formula": formula,
            "historical_availability": str(row.get("Historical_Availability_Requirement", "")),
            "applicable_stock_types": app_types,
            "is_non_financial_only": is_non_fin,
            "validation_status": avail_status,
            "ready_stocks": r_cnt,
            "partial_stocks": p_cnt,
            "unavailable_stocks": u_cnt,
            "not_applicable_stocks": na_cnt,
            "needs_validation_stocks": nv_cnt,
            "coverage_pct": cov_pct,
        })

    _REGISTRY_CACHE = items
    _REGISTRY_BY_ID = {x["parameter_id"]: x for x in items}
    _REGISTRY_BY_NAME = {x["name"]: x for x in items}
    _REGISTRY_MTIME = mtime
    return items


def get_parameter_by_id(param_id: str) -> Optional[Dict[str, Any]]:
    get_parameter_registry()
    if param_id in _REGISTRY_BY_ID:
        return _REGISTRY_BY_ID[param_id]
    if param_id in _REGISTRY_BY_NAME:
        return _REGISTRY_BY_NAME[param_id]
    return None


def build_latest_snapshot(force: bool = False) -> pd.DataFrame:
    """
    Build a fast, compact Parquet snapshot (2,429 EQ stocks x 380 parameters + metadata)
    from data3/processed/ without modifying any raw datasets.
    """
    global _SNAPSHOT_CACHE, _SNAPSHOT_MTIME
    if not force and SNAPSHOT_PARQUET.is_file():
        return load_latest_snapshot()

    registry = get_parameter_registry()
    param_names = [p["name"] for p in registry]
    param_set = set(param_names)

    sym_cov = pd.read_csv(SYM_COV_CSV)
    dq_df = pd.read_csv(DQ_REPORT_CSV).set_index("symbol") if DQ_REPORT_CSV.is_file() else pd.DataFrame()
    prov_df = pd.read_csv(PROVENANCE_CSV).set_index("symbol") if PROVENANCE_CSV.is_file() else pd.DataFrame()

    comp_map: Dict[str, str] = {}
    if EQUITY_L_CSV.is_file():
        eq = pd.read_csv(EQUITY_L_CSV)
        eq.columns = [c.strip() for c in eq.columns]
        comp_map = dict(zip(eq["SYMBOL"].astype(str).str.strip().str.upper(), eq["NAME OF COMPANY"].astype(str).str.strip()))

    tech_dir = PROCESSED_DIR / "technical_indicators"
    ratios_dir = PROCESSED_DIR / "financial_ratios"
    fund_dir = PROCESSED_DIR / "fundamental_features"

    rows: List[Dict[str, Any]] = []
    for _, srow in sym_cov.iterrows():
        sym = str(srow["symbol"]).strip().upper()
        rec: Dict[str, Any] = {
            "symbol": sym,
            "company_name": comp_map.get(sym, ""),
            "sector": str(srow.get("sector", "Other / Unclassified")),
            "is_financial_sector": bool(srow.get("is_financial_sector", False)),
            "dq_status": str(dq_df.loc[sym, "dq_status"]) if sym in dq_df.index else "UNKNOWN",
            "ohlc_anomalies_2000_2026": int(dq_df.loc[sym, "ohlc_anomalies_2000_2026"]) if sym in dq_df.index else 0,
            "price_source": str(prov_df.loc[sym, "price_source"]) if sym in prov_df.index else "",
            "financials_source": str(prov_df.loc[sym, "financials_source"]) if sym in prov_df.index else "",
            "shareholding_source": str(prov_df.loc[sym, "shareholding_source"]) if sym in prov_df.index else "",
            "latest_price_date": str(srow.get("price_latest", "") or ""),
            "latest_xbrl_qtr_end": "",
            "latest_xbrl_qtr_pub": "",
            "latest_xbrl_ann_end": "",
            "latest_xbrl_ann_pub": "",
            "latest_sh_as_on": "",
            "latest_sh_filing": "",
        }

        def _extract_last_row(fp: Path, dt_col: str, pub_col: Optional[str], end_key: Optional[str], pub_key: Optional[str]) -> None:
            if not fp.is_file():
                return
            try:
                d = pd.read_csv(fp)
                if d.empty:
                    return
                last = d.iloc[-1]
                if end_key and dt_col in d.columns and pd.notna(last[dt_col]):
                    rec[end_key] = str(last[dt_col])
                if pub_key and pub_col and pub_col in d.columns and pd.notna(last[pub_col]):
                    rec[pub_key] = str(last[pub_col])
                for col in d.columns:
                    if col in param_set and col not in rec:
                        val = last[col]
                        if pd.notna(val):
                            try:
                                rec[col] = float(val)
                            except (TypeError, ValueError):
                                rec[col] = str(val)
            except Exception:
                pass

        _extract_last_row(tech_dir / f"{sym}_technicals.csv", "date", None, "latest_price_date", None)
        _extract_last_row(fund_dir / f"{sym}_shareholding_granular.csv", "as_on_date", "filing_date", "latest_sh_as_on", "latest_sh_filing")
        _extract_last_row(fund_dir / f"{sym}_xbrl_quarterly_features.csv", "period_end", "publication_date", "latest_xbrl_qtr_end", "latest_xbrl_qtr_pub")
        _extract_last_row(fund_dir / f"{sym}_xbrl_annual_features.csv", "period_end", "publication_date", "latest_xbrl_ann_end", "latest_xbrl_ann_pub")
        _extract_last_row(ratios_dir / f"{sym}_ratios.csv", "period_end", "publication_date", None, None)

        # Latest Balance Sheet Date metadata
        if rec["latest_xbrl_ann_end"]:
            rec["Latest Balance Sheet Date"] = rec["latest_xbrl_ann_end"]
        elif (fund_dir / f"{sym}_statements.csv").is_file():
            try:
                st = pd.read_csv(fund_dir / f"{sym}_statements.csv", usecols=["period_end"])
                if not st.empty:
                    rec["Latest Balance Sheet Date"] = str(st["period_end"].max())
            except Exception:
                pass

        rows.append(rec)

    df_snap = pd.DataFrame(rows)
    # Ensure every single one of the 380 parameters exists as a column (NaN where unavailable)
    for p in param_names:
        if p not in df_snap.columns:
            df_snap[p] = np.nan

    df_snap.to_parquet(SNAPSHOT_PARQUET, index=False)
    _SNAPSHOT_CACHE = df_snap
    _SNAPSHOT_MTIME = SNAPSHOT_PARQUET.stat().st_mtime
    return df_snap


def load_latest_snapshot() -> pd.DataFrame:
    global _SNAPSHOT_CACHE, _SNAPSHOT_MTIME
    if not SNAPSHOT_PARQUET.is_file():
        return build_latest_snapshot(force=True)
    mtime = SNAPSHOT_PARQUET.stat().st_mtime
    if _SNAPSHOT_CACHE is not None and mtime == _SNAPSHOT_MTIME:
        return _SNAPSHOT_CACHE
    _SNAPSHOT_CACHE = pd.read_parquet(SNAPSHOT_PARQUET)
    _SNAPSHOT_MTIME = mtime
    return _SNAPSHOT_CACHE


def get_screener_coverage_summary() -> Dict[str, Any]:
    """Return universe coverage, category counts, DQ warnings, and latest dates."""
    reg = get_parameter_registry()
    snap = load_latest_snapshot()

    cat_counts: Dict[str, int] = {}
    for p in reg:
        cat_counts[p["category"]] = cat_counts.get(p["category"], 0) + 1

    dq_flagged = int((snap["dq_status"] == "FLAGGED_OHLC_2000+").sum()) if "dq_status" in snap.columns else 0
    fin_sector = int(snap["is_financial_sector"].sum()) if "is_financial_sector" in snap.columns else 0
    latest_dt = str(snap["latest_price_date"].replace("", pd.NA).dropna().max() or "") if not snap.empty else ""

    return {
        "total_parameters": len(reg),
        "queryable_parameters": sum(1 for p in reg if p["ready_stocks"] > 0 or p["partial_stocks"] > 0),
        "category_counts": cat_counts,
        "total_universe_symbols": len(snap),
        "financial_sector_symbols": fin_sector,
        "dq_flagged_ohlc_symbols": dq_flagged,
        "latest_market_date": latest_dt,
        "snapshot_ready": SNAPSHOT_PARQUET.is_file(),
        "provenance_note": "Daily OHLCV & technicals use yfinance (supplementary; NOT official NSE). Financials & shareholding use Official NSE XBRL filings.",
    }


def _eval_numeric_op(val: float, op: str, v1: Optional[float], v2: Optional[float]) -> bool:
    if op == "gt":
        return val > v1
    if op == "gte":
        return val >= v1
    if op == "lt":
        return val < v1
    if op == "lte":
        return val <= v1
    if op == "eq":
        return abs(val - v1) < 1e-6
    if op == "neq":
        return abs(val - v1) >= 1e-6
    if op == "between":
        lo, hi = (v1, v2) if v1 <= v2 else (v2, v1)
        return lo <= val <= hi
    if op == "outside":
        lo, hi = (v1, v2) if v1 <= v2 else (v2, v1)
        return val < lo or val > hi
    return False


def _eval_date_op(val_str: str, op: str, v1_str: str) -> bool:
    if op == "gte":
        return val_str >= v1_str
    if op == "lte":
        return val_str <= v1_str
    if op == "eq":
        return val_str == v1_str
    return False


def _load_technicals_df(symbol: str) -> Optional[pd.DataFrame]:
    """Load precomputed technicals CSV if present, else compute on-the-fly from prices_daily (saves 10+ GB disk)."""
    tech_fp = PROCESSED_DIR / "technical_indicators" / f"{symbol}_technicals.csv"
    if tech_fp.is_file():
        return pd.read_csv(tech_fp)
    price_fp = PROCESSED_DIR / "prices_daily" / f"{symbol}.csv"
    if not price_fp.is_file():
        return None
    try:
        from data3_pipeline.derived_calculator import compute_symbol_technicals
        compute_symbol_technicals(symbol)
        if tech_fp.is_file():
            df = pd.read_csv(tech_fp)
            # Keep disk lean: remove transient cache for non-RELIANCE symbols
            if symbol != "RELIANCE":
                try:
                    tech_fp.unlink()
                except Exception:
                    pass
            return df
    except Exception:
        return None
    return None


def _get_pit_value_for_symbol(
    symbol: str,
    param_meta: Dict[str, Any],
    as_of_date: str,
    basis: str = "consolidated",
) -> Tuple[Any, str, str]:
    """
    Point-in-time value lookup for a single symbol as of `as_of_date`.
    Returns (value, observation_date, publication_date). Never backdates!
    """
    ds = param_meta["source_dataset"]
    col = param_meta["name"]
    tech_dir = PROCESSED_DIR / "technical_indicators"
    ratios_dir = PROCESSED_DIR / "financial_ratios"
    fund_dir = PROCESSED_DIR / "fundamental_features"

    if ds == "technical_indicators":
        df = _load_technicals_df(symbol)
        if df is None or col not in df.columns:
            return None, "", ""
        sub = df[df["date"].astype(str) <= as_of_date]
        if sub.empty:
            return None, "", ""
        row = sub.iloc[-1]
        v = row[col]
        return (None if pd.isna(v) else float(v)), str(row["date"]), str(row["date"])

    if ds == "shareholding_granular":
        fp = fund_dir / f"{symbol}_shareholding_granular.csv"
        if not fp.is_file():
            return None, "", ""
        df = pd.read_csv(fp)
        if col not in df.columns:
            return None, "", ""
        # PIT filter strictly on filing_date <= as_of_date
        fdt = df["filing_date"].fillna("").astype(str).str.strip()
        sub = df[(fdt != "") & (fdt <= as_of_date)]
        if sub.empty:
            return None, "", ""
        row = sub.iloc[-1]
        v = row[col]
        return (None if pd.isna(v) else float(v)), str(row["as_on_date"]), str(row["filing_date"])

    # Financial datasets (xbrl_quarterly_features, xbrl_annual_features, financial_ratios)
    fp_map = {
        "xbrl_quarterly_features": fund_dir / f"{symbol}_xbrl_quarterly_features.csv",
        "xbrl_annual_features": fund_dir / f"{symbol}_xbrl_annual_features.csv",
        "financial_ratios": ratios_dir / f"{symbol}_ratios.csv",
    }
    fp = fp_map.get(ds)
    if fp is None or not fp.is_file():
        return None, "", ""
    df = pd.read_csv(fp)
    if col not in df.columns:
        return None, "", ""
    if basis and "statement_type" in df.columns:
        bsub = df[df["statement_type"].astype(str).str.lower() == basis.lower()]
        if not bsub.empty:
            df = bsub
    pdt = df["publication_date"].fillna("").astype(str).str.strip()
    sub = df[(pdt != "") & (pdt <= as_of_date)]
    if sub.empty:
        return None, "", ""
    row = sub.iloc[-1]
    v = row[col]
    return (None if pd.isna(v) else float(v)), str(row["period_end"]), str(row["publication_date"])


def screen_380_stocks(
    candidate_symbols: Optional[List[str]] = None,
    conditions: Optional[List[Dict[str, Any]]] = None,
    logic: str = "AND",
    as_of_date: Optional[str] = None,
    basis: str = "consolidated",
    exclude_needs_validation: bool = True,
    missing_policy: str = "exclude",
    search_query: str = "",
    sort_by: str = "symbol",
    sort_dir: str = "asc",
    page: int = 1,
    page_size: int = 50,
    include_all_evaluated: bool = False,
) -> Dict[str, Any]:
    """
    Execute dynamic 380-parameter stock screening with strict data quality,
    sector applicability (NOT_APPLICABLE for Banks/NBFCs), point-in-time support,
    and per-stock pass/fail/missing explanations.
    """
    snap = load_latest_snapshot()
    if snap.empty:
        return {"status": "UNAVAILABLE", "message": "data3 screener snapshot is unavailable."}

    # Resolve candidate universe
    if candidate_symbols is not None and len(candidate_symbols) > 0:
        cand_set = {str(s).strip().upper() for s in candidate_symbols if str(s).strip()}
        df = snap[snap["symbol"].isin(cand_set)].copy()
    else:
        df = snap.copy()

    # Validate & normalize active conditions
    active_conds: List[Dict[str, Any]] = []
    invalid_conds: List[str] = []
    for c in conditions or []:
        if not c.get("enabled", True):
            continue
        pid = str(c.get("parameter_id") or c.get("paramId") or c.get("parameter") or "").strip()
        meta = get_parameter_by_id(pid)
        if meta is None:
            invalid_conds.append(f"Unknown parameter: {pid}")
            continue
        op = str(c.get("operator", "gt")).strip().lower()
        if op not in meta["operators"]:
            invalid_conds.append(f"Invalid operator '{op}' for {meta['name']}")
            continue

        is_date = meta["data_type"] == "date"
        v1, v2 = None, None
        if op not in ("is_available", "is_unavailable"):
            raw_v1 = c.get("value")
            if is_date:
                v1 = str(raw_v1 or "").strip()
                if not v1:
                    invalid_conds.append(f"Missing date threshold for {meta['name']}")
                    continue
            else:
                try:
                    v1 = float(raw_v1)
                except (TypeError, ValueError):
                    invalid_conds.append(f"Invalid numeric threshold for {meta['name']}")
                    continue
                if op in ("between", "outside"):
                    try:
                        v2 = float(c.get("value2"))
                    except (TypeError, ValueError):
                        invalid_conds.append(f"Missing second threshold for {meta['name']}")
                        continue
        active_conds.append({"meta": meta, "operator": op, "v1": v1, "v2": v2})

    use_or = str(logic).strip().upper() == "OR"
    use_pit = bool(as_of_date and str(as_of_date).strip())
    as_of_clean = str(as_of_date).strip() if use_pit else ""

    passing_symbols: List[str] = []
    passing_rows: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []

    failing_count = 0
    missing_data_count = 0
    excluded_dq_count = 0
    not_applicable_count = 0

    for _, srow in df.iterrows():
        sym = str(srow["symbol"])
        is_fin = bool(srow.get("is_financial_sector", False))
        dq_st = str(srow.get("dq_status", "PASS"))

        metric_values: Dict[str, Any] = {}
        failed_reasons: List[str] = []
        missing_reasons: List[str] = []
        na_reasons: List[str] = []
        dq_reasons: List[str] = []
        cond_results: List[bool] = []
        obs_dates: List[str] = []

        for cond in active_conds:
            meta = cond["meta"]
            pname = meta["name"]
            pid = meta["parameter_id"]
            op = cond["operator"]

            # 1. Sector applicability check (Banks / Financial Services)
            if is_fin and meta["is_non_financial_only"]:
                metric_values[pid] = None
                na_reasons.append(f"{pname}: NOT_APPLICABLE for {srow.get('sector', 'Financials')}")
                cond_results.append(False)
                continue

            # 2. Data-quality NEEDS_VALIDATION exclusion for OHLC/Technical parameters
            if exclude_needs_validation and meta["source_dataset"] == "technical_indicators" and dq_st == "FLAGGED_OHLC_2000+":
                metric_values[pid] = None
                dq_reasons.append(f"{pname}: Excluded (NEEDS_VALIDATION — post-2000 OHLC anomaly flagged)")
                cond_results.append(False)
                continue

            # 3. Value lookup (fast latest snapshot vs historical PIT lookup)
            if use_pit:
                val, odt, _ = _get_pit_value_for_symbol(sym, meta, as_of_clean, basis=basis)
                if odt:
                    obs_dates.append(odt)
            else:
                raw_val = srow.get(pname)
                if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)) or str(raw_val).strip() == "":
                    val = None
                elif meta["data_type"] == "date":
                    val = str(raw_val).strip()
                else:
                    try:
                        val = float(raw_val)
                    except (TypeError, ValueError):
                        val = None
                if meta["source_dataset"] == "technical_indicators" and srow.get("latest_price_date"):
                    obs_dates.append(str(srow["latest_price_date"]))
                elif meta["source_dataset"] == "shareholding_granular" and srow.get("latest_sh_as_on"):
                    obs_dates.append(str(srow["latest_sh_as_on"]))
                elif meta["source_dataset"] == "xbrl_quarterly_features" and srow.get("latest_xbrl_qtr_end"):
                    obs_dates.append(str(srow["latest_xbrl_qtr_end"]))
                elif srow.get("latest_xbrl_ann_end"):
                    obs_dates.append(str(srow["latest_xbrl_ann_end"]))

            metric_values[pid] = round(val, 4) if isinstance(val, float) else val

            if op == "is_available":
                ok = val is not None
                if not ok:
                    missing_reasons.append(f"{pname}: Unavailable")
                cond_results.append(ok)
            elif op == "is_unavailable":
                ok = val is None
                if not ok:
                    failed_reasons.append(f"{pname}: Value is available ({val})")
                cond_results.append(ok)
            elif val is None:
                missing_reasons.append(f"{pname}: Missing / Unavailable")
                cond_results.append(False)
            elif meta["data_type"] == "date":
                ok = _eval_date_op(str(val), op, str(cond["v1"]))
                if not ok:
                    failed_reasons.append(f"{pname}: {val} failed {op} {cond['v1']}")
                cond_results.append(ok)
            else:
                ok = _eval_numeric_op(float(val), op, cond["v1"], cond["v2"])
                if not ok:
                    rng_txt = f"{cond['v1']}..{cond['v2']}" if cond["v2"] is not None else f"{cond['v1']}"
                    failed_reasons.append(f"{pname}: {round(float(val), 2)} failed {op} {rng_txt}")
                cond_results.append(ok)

        if not active_conds:
            passed = True
        else:
            passed = any(cond_results) if use_or else all(cond_results)

        if passed:
            passing_symbols.append(sym)
            row_status = "PASS"
        else:
            if dq_reasons:
                excluded_dq_count += 1
                row_status = "EXCLUDED_DQ"
            elif na_reasons and not failed_reasons:
                not_applicable_count += 1
                row_status = "NOT_APPLICABLE"
            elif missing_reasons and not failed_reasons:
                missing_data_count += 1
                row_status = "MISSING_DATA"
            else:
                failing_count += 1
                row_status = "FAIL"

        # Determine availability badge
        if dq_reasons:
            avail_badge = "NEEDS_VALIDATION"
        elif na_reasons:
            avail_badge = "NOT_APPLICABLE"
        elif missing_reasons:
            avail_badge = "PARTIAL" if any(v is not None for v in metric_values.values()) else "UNAVAILABLE"
        else:
            avail_badge = "READY"

        rec_out = {
            "symbol": sym,
            "company_name": str(srow.get("company_name", "")),
            "sector": str(srow.get("sector", "")),
            "latest_date": max(obs_dates) if obs_dates else str(srow.get("latest_price_date", "")),
            "status": row_status,
            "availability": avail_badge,
            "dq_status": dq_st,
            "metrics": metric_values,
            "reasons": dq_reasons + na_reasons + missing_reasons + failed_reasons,
            "sources": {
                "price": str(srow.get("price_source", "")),
                "financials": str(srow.get("financials_source", "")),
                "shareholding": str(srow.get("shareholding_source", "")),
            },
        }
        if passed:
            passing_rows.append(rec_out)
        if include_all_evaluated:
            all_rows.append(rec_out)

    display_rows = all_rows if include_all_evaluated else passing_rows

    # Search filter within results
    if search_query and search_query.strip():
        q = search_query.strip().upper()
        display_rows = [
            r for r in display_rows
            if q in r["symbol"].upper() or q in r["company_name"].upper() or q in r["sector"].upper()
        ]

    # Sorting
    reverse = str(sort_dir).lower() == "desc"
    if sort_by in ("symbol", "company_name", "sector", "latest_date", "status"):
        display_rows.sort(key=lambda r: str(r.get(sort_by, "")), reverse=reverse)
    else:
        def _metric_key(r: Dict[str, Any]):
            v = r["metrics"].get(sort_by)
            if v is None:
                return (1, 0.0)
            try:
                return (0, float(v))
            except (TypeError, ValueError):
                return (0, str(v))
        display_rows.sort(key=_metric_key, reverse=reverse)

    total_display = len(display_rows)
    page = max(1, int(page))
    page_size = max(1, min(500, int(page_size)))
    start_idx = (page - 1) * page_size
    paged_rows = display_rows[start_idx : start_idx + page_size]

    return {
        "status": "SUCCESS",
        "as_of_date": as_of_clean or "LATEST_AVAILABLE",
        "basis": basis,
        "logic": "OR" if use_or else "AND",
        "exclude_needs_validation": exclude_needs_validation,
        "active_conditions": [
            {
                "parameter_id": c["meta"]["parameter_id"],
                "name": c["meta"]["name"],
                "unit": c["meta"]["unit"],
                "operator": c["operator"],
                "value": c["v1"],
                "value2": c["v2"],
            }
            for c in active_conds
        ],
        "invalid_conditions": invalid_conds,
        "summary": {
            "total_selected": len(df),
            "evaluated": len(df),
            "passing_count": len(passing_symbols),
            "failing_count": failing_count,
            "missing_data_count": missing_data_count,
            "excluded_dq_count": excluded_dq_count,
            "not_applicable_count": not_applicable_count,
        },
        "pagination": {
            "page": page,
            "page_size": page_size,
            "total_rows": total_display,
            "total_pages": max(1, math.ceil(total_display / page_size)),
        },
        "passing_symbols": passing_symbols,
        "results": paged_rows,
    }


def get_parameter_history(
    symbol: str,
    parameter_id: str,
    basis: str = "consolidated",
    limit: int = 40,
) -> Dict[str, Any]:
    """Return historical observations for a symbol + parameter with PIT publication dates & provenance."""
    sym = str(symbol).strip().upper()
    meta = get_parameter_by_id(parameter_id)
    if meta is None:
        return {"status": "ERROR", "message": f"Unknown parameter_id: {parameter_id}"}

    ds = meta["source_dataset"]
    col = meta["name"]
    tech_dir = PROCESSED_DIR / "technical_indicators"
    ratios_dir = PROCESSED_DIR / "financial_ratios"
    fund_dir = PROCESSED_DIR / "fundamental_features"

    snap = load_latest_snapshot()
    s_info = snap[snap["symbol"] == sym]
    dq_st = str(s_info.iloc[0]["dq_status"]) if not s_info.empty else "UNKNOWN"
    is_fin = bool(s_info.iloc[0]["is_financial_sector"]) if not s_info.empty else False

    if is_fin and meta["is_non_financial_only"]:
        return {
            "status": "NOT_APPLICABLE",
            "symbol": sym,
            "parameter": meta,
            "dq_status": dq_st,
            "message": f"{col} is NOT_APPLICABLE for Financial/Banking sector companies.",
            "history": [],
        }

    fp_map = {
        "technical_indicators": (tech_dir / f"{sym}_technicals.csv", "date", None),
        "shareholding_granular": (fund_dir / f"{sym}_shareholding_granular.csv", "as_on_date", "filing_date"),
        "xbrl_quarterly_features": (fund_dir / f"{sym}_xbrl_quarterly_features.csv", "period_end", "publication_date"),
        "xbrl_annual_features": (fund_dir / f"{sym}_xbrl_annual_features.csv", "period_end", "publication_date"),
        "financial_ratios": (ratios_dir / f"{sym}_ratios.csv", "period_end", "publication_date"),
        "statements_meta": (fund_dir / f"{sym}_statements.csv", "period_end", "publication_date"),
    }
    if ds == "technical_indicators":
        df = _load_technicals_df(sym)
        if df is None:
            return {"status": "UNAVAILABLE", "symbol": sym, "parameter": meta, "dq_status": dq_st, "history": []}
        dt_col, pub_col = "date", None
    else:
        fp, dt_col, pub_col = fp_map.get(ds, (None, "date", None))
        if fp is None or not fp.is_file():
            return {"status": "UNAVAILABLE", "symbol": sym, "parameter": meta, "dq_status": dq_st, "history": []}
        df = pd.read_csv(fp)
    if ds == "statements_meta":
        series_col = "period_end"
    elif col in df.columns:
        series_col = col
    else:
        return {"status": "UNAVAILABLE", "symbol": sym, "parameter": meta, "dq_status": dq_st, "history": []}

    if basis and "statement_type" in df.columns:
        bsub = df[df["statement_type"].astype(str).str.lower() == basis.lower()]
        if not bsub.empty:
            df = bsub

    df = df[df[series_col].notna()].tail(limit)
    hist = []
    for _, r in df.iterrows():
        v = r[series_col]
        try:
            v_clean = round(float(v), 4) if meta["data_type"] == "numeric" else str(v)
        except (TypeError, ValueError):
            v_clean = str(v)
        hist.append({
            "observation_date": str(r.get(dt_col, "")),
            "publication_date": str(r.get(pub_col, "")) if pub_col and pd.notna(r.get(pub_col)) else (str(r.get(dt_col, "")) if ds == "technical_indicators" else ""),
            "value": v_clean,
            "statement_type": str(r.get("statement_type", "N/A")),
        })

    return {
        "status": "SUCCESS",
        "symbol": sym,
        "parameter": meta,
        "dq_status": dq_st,
        "source_provenance": meta["source_provenance"],
        "history": hist,
    }
