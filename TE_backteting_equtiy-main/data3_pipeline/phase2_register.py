"""Phase 2 Steps 1-3: Build the exact 380 READY parameter register and validate the 2,429 EQ universe."""

from __future__ import annotations

import re
from typing import Dict, List
import pandas as pd

from data3_pipeline.config import (
    METADATA_DIR,
    SECTOR_MAP_CSV,
    ensure_directories,
    load_universe,
    utc_now_iso,
)

# Parameters that are meaningful for Non-Financial corporates but NOT_APPLICABLE for Banks/NBFCs
NON_FINANCIAL_ONLY_KEYWORDS = (
    "current ratio",
    "quick ratio",
    "current assets",
    "current liabilities",
    "working capital",
    "inventories",
    "inventory",
    "raw material",
    "trade receivables",
    "trade payables",
    "purchase of traded goods",
    "stock adjustments",
    "ebitda",
    "interest coverage",
)


def is_non_financial_only_param(param_name: str) -> bool:
    p = param_name.lower()
    return any(k in p for k in NON_FINANCIAL_ONLY_KEYWORDS)


def _shared_dataset_group(category: str, param_name: str) -> str:
    if category in ("Price & Volume", "Technicals - Daily OHLC"):
        return "DS1_DAILY_OHLCV"
    if category == "Shareholding":
        return "DS4_SHAREHOLDING_XBRL"
    if category == "Others":
        return "DS2_FINANCIAL_FILINGS_META"
    if category in ("Income Statement", "Balance Sheet", "Cash Flow"):
        return "DS3_FINANCIAL_XBRL_STATEMENTS"
    if category in ("Financial Ratios", "Ratios", "Scores"):
        return "DS3_FINANCIAL_XBRL_STATEMENTS + DS1_DAILY_OHLCV"
    return "DS3_FINANCIAL_XBRL_STATEMENTS"


def _validation_rule(category: str, param_name: str) -> str:
    if category in ("Price & Volume", "Technicals - Daily OHLC"):
        return "No invalid OHLC (2000+); >=200 warmup bars for SMA200; no future dates > 2026-12-04"
    if category == "Shareholding":
        return "0 <= holding % <= 100; preserve as_on_date and filing_date; no look-ahead"
    return "Verify publication_date >= period_end; no standalone/consolidated mixing; no fabricated nulls"


def build_ready_380_register() -> Dict[str, object]:
    """
    Extract the exact 380 READY parameters from data3/metadata/parameter_coverage_report.csv,
    join with master/dependency/dictionary metadata, and write data3/metadata/ready_380_parameter_register.csv.
    """
    ensure_directories()
    cov = pd.read_csv(METADATA_DIR / "parameter_coverage_report.csv")
    ready = cov[cov["Coverage_Status"] == "READY"].copy()
    assert len(ready) == 380, f"Expected exactly 380 READY parameters, got {len(ready)}"

    master = pd.read_csv(METADATA_DIR / "parameter_master.csv")
    dep = pd.read_csv(METADATA_DIR / "parameter_dependency_map.csv")
    dd = pd.read_csv(METADATA_DIR / "data_dictionary.csv")

    m = (
        ready.merge(master[["Parameter", "Unit_Type", "Currency_Or_Symbol", "Frequency"]], on="Parameter", how="left")
        .merge(dep[["Parameter", "Underlying_Fields", "Dependencies", "Formula"]], on="Parameter", how="left")
        .merge(dd[["Parameter", "Details"]], on="Parameter", how="left")
    )
    assert len(m) == 380 and m["Parameter"].nunique() == 380

    rows: List[Dict[str, object]] = []
    for _, r in m.iterrows():
        param = str(r["Parameter"])
        cat = str(r["Category"])
        non_fin = is_non_financial_only_param(param)
        rows.append({
            "Parameter_Name": param,
            "Category": cat,
            "Subcategory": str(r["Subcategory"]),
            "Original_Approved_Definition": str(r["Details"]) if pd.notna(r["Details"]) else "",
            "Current_READY_Evidence_NIFTY50": f"{r['Validation_Status']} ({r['Historical_Coverage_Pct']})",
            "Shared_Dataset_Group": _shared_dataset_group(cat, param),
            "Required_Raw_Input_Fields": str(r["Underlying_Fields"]) if pd.notna(r["Underlying_Fields"]) else "",
            "Required_Data_Source": str(r["Source"]),
            "Calculation_Formula": str(r["Formula"]) if pd.notna(r["Formula"]) else "Direct normalized field",
            "Dependencies": str(r["Dependencies"]) if pd.notna(r["Dependencies"]) else "",
            "Frequency": str(r["Frequency"]),
            "Unit": f"{r['Unit_Type']} ({r['Currency_Or_Symbol']})",
            "Historical_Availability_Requirement": "2000-01-01 to 2026-12-04 (max genuine; warm-up preserved)" if cat in ("Price & Volume", "Technicals - Daily OHLC") else "2015-01-01 to 2026-12-04 (electronic NSE XBRL era)",
            "Applicable_Stock_Types": "Non-Financial Corporates Only (NOT_APPLICABLE for Banks/NBFCs)" if non_fin else "All NSE EQ Stocks",
            "Validation_Rules": _validation_rule(cat, param),
            "Implementation_Status": "READY_FOR_UNIVERSE_ROLLOUT",
        })

    reg_df = pd.DataFrame(rows)
    reg_df.to_csv(METADATA_DIR / "ready_380_parameter_register.csv", index=False)

    return {
        "ready_count": len(reg_df),
        "by_dataset_group": reg_df["Shared_Dataset_Group"].value_counts().to_dict(),
        "non_financial_only_count": int((reg_df["Applicable_Stock_Types"].str.contains("NOT_APPLICABLE")).sum()),
    }


def validate_eq_universe() -> Dict[str, object]:
    """Validate the full NSE EQ stock universe from data3/universe/EQUITY_L.csv."""
    df_all = load_universe(series_filter=None)
    df_eq = load_universe(series_filter=["EQ"])

    isin_pattern = re.compile(r"^INE[A-Z0-9]{9}$")
    invalid_isins = df_eq[~df_eq["ISIN NUMBER"].astype(str).str.match(isin_pattern)]

    sec_df = pd.read_csv(SECTOR_MAP_CSV) if SECTOR_MAP_CSV.exists() else pd.DataFrame()
    sec_map = {}
    if not sec_df.empty:
        col = next((c for c in ("FINAL_SECTOR", "SECTOR_GUESS", "SECTOR") if c in sec_df.columns), None)
        if col:
            sec_map = dict(zip(sec_df["SYMBOL"].astype(str).str.strip().str.upper(), sec_df[col].astype(str).str.strip()))

    df_eq["SECTOR"] = df_eq["SYMBOL"].map(lambda s: sec_map.get(s, "Other / Unclassified"))
    df_eq["IS_FINANCIAL_SECTOR"] = df_eq["SECTOR"].isin(["Banks", "Financial Services"])

    return {
        "total_universe_all_series": len(df_all),
        "total_eq_symbols": len(df_eq),
        "excluded_be_bz_count": len(df_all) - len(df_eq),
        "duplicate_eq_symbols": int(df_eq["SYMBOL"].duplicated().sum()),
        "invalid_isin_count": len(invalid_isins),
        "financial_sector_eq_count": int(df_eq["IS_FINANCIAL_SECTOR"].sum()),
        "sector_counts": df_eq["SECTOR"].value_counts().head(12).to_dict(),
    }


def select_stratified_pilot_100() -> List[str]:
    """
    Select a stratified 100-stock pilot batch across all sectors, listing eras (old & recent),
    and including 10 NIFTY 50 reference stocks for parity validation + 90 non-NIFTY50 EQ stocks.
    """
    from data3_pipeline.config import load_nifty50_symbols

    df_eq = load_universe(series_filter=["EQ"])
    sec_df = pd.read_csv(SECTOR_MAP_CSV) if SECTOR_MAP_CSV.exists() else pd.DataFrame()
    sec_map = {}
    if not sec_df.empty:
        col = next((c for c in ("FINAL_SECTOR", "SECTOR_GUESS", "SECTOR") if c in sec_df.columns), None)
        if col:
            sec_map = dict(zip(sec_df["SYMBOL"].astype(str).str.strip().str.upper(), sec_df[col].astype(str).str.strip()))

    df_eq["SECTOR"] = df_eq["SYMBOL"].map(lambda s: sec_map.get(s, "Other / Unclassified"))
    df_eq["LIST_DT"] = pd.to_datetime(df_eq.get("DATE OF LISTING"), errors="coerce")

    n50 = load_nifty50_symbols()
    # 10 NIFTY 50 reference stocks (banks, NBFC, IT, pharma, manufacturing, oil & gas, FMCG)
    ref_n50 = [s for s in ["HDFCBANK", "SBIN", "BAJFINANCE", "TCS", "INFY", "SUNPHARMA", "RELIANCE", "MARUTI", "HINDUNILVR", "LT"] if s in set(df_eq["SYMBOL"])]

    non_n50 = df_eq[~df_eq["SYMBOL"].isin(set(n50))].copy()
    pilot = list(ref_n50)
    sectors = sorted(non_n50["SECTOR"].unique().tolist())

    # Round-robin across sectors, alternating oldest and newest listings so pilot spans all eras
    per_sector = max(1, 90 // max(1, len(sectors)))
    picked = set(pilot)
    for sec in sectors:
        sub = non_n50[non_n50["SECTOR"] == sec].sort_values("LIST_DT")
        if sub.empty:
            continue
        half = max(1, per_sector // 2)
        oldest = sub.head(half)["SYMBOL"].tolist()
        newest = sub.tail(per_sector - half)["SYMBOL"].tolist()
        for sym in oldest + newest:
            if sym not in picked and len(pilot) < 100:
                pilot.append(sym)
                picked.add(sym)

    # Fill any remaining slots up to 100
    for sym in non_n50["SYMBOL"].tolist():
        if len(pilot) >= 100:
            break
        if sym not in picked:
            pilot.append(sym)
            picked.add(sym)

    return pilot[:100]


if __name__ == "__main__":
    print("=== 380 REGISTER ===")
    print(build_ready_380_register())
    print("\n=== 2,429 EQ UNIVERSE AUDIT ===")
    print(validate_eq_universe())
    p100 = select_stratified_pilot_100()
    print(f"\n=== PILOT 100 ({len(p100)} symbols) ===")
    print(p100[:15], "...", p100[-5:])
