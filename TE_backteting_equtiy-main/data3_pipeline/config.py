"""Configuration, universe loading, and logging utilities for data3_pipeline."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA3_DIR = BASE_DIR / "data3"

UNIVERSE_DIR = DATA3_DIR / "universe"
EQUITY_L_CSV = UNIVERSE_DIR / "EQUITY_L.csv"
NIFTY50_CSV = UNIVERSE_DIR / "NIFTY50.csv"
SECTOR_MAP_CSV = UNIVERSE_DIR / "sector_map.csv"

METADATA_DIR = DATA3_DIR / "metadata"
APPROVED_PARAMS_CSV = METADATA_DIR / "InfinityPool_776_Approved_Parameters.csv"
INPUT_SOURCE_MAP_CSV = METADATA_DIR / "parameter_source_map_776.csv"

START_DATE = "2000-01-01"
END_DATE = "2026-12-04"
UNIVERSE_NAME = "NIFTY50"
MAXIMUM_SYMBOLS = 50
DATA_SOURCE_MODE = "FREE"

RAW_DIR = DATA3_DIR / "raw"
RAW_PRICES_DIR = RAW_DIR / "prices_daily"
RAW_NSE_BHAVCOPY_DIR = RAW_PRICES_DIR / "nse_bhavcopy"
RAW_NSE_UDIFF_DIR = RAW_PRICES_DIR / "nse_udiff"
RAW_SUPPLEMENTARY_PRICES_DIR = RAW_PRICES_DIR / "supplementary"
RAW_INCOME_DIR = RAW_DIR / "income_statement"
RAW_BALANCE_DIR = RAW_DIR / "balance_sheet"
RAW_CASHFLOW_DIR = RAW_DIR / "cash_flow"
RAW_SHAREHOLDING_DIR = RAW_DIR / "shareholding"
RAW_INSIDER_DIR = RAW_DIR / "insider_trades"
RAW_CORP_ACTIONS_DIR = RAW_DIR / "corporate_actions"

PROCESSED_DIR = DATA3_DIR / "processed"
PROC_TECH_DIR = PROCESSED_DIR / "technical_indicators"
PROC_RATIOS_DIR = PROCESSED_DIR / "financial_ratios"
PROC_FUND_DIR = PROCESSED_DIR / "fundamental_features"
PROC_PRICES_DIR = PROCESSED_DIR / "prices_daily"

LOGS_DIR = DATA3_DIR / "logs"
DOWNLOAD_LOG_CSV = LOGS_DIR / "download_log.csv"
VALIDATION_LOG_CSV = LOGS_DIR / "validation_log.csv"
ERROR_LOG_CSV = LOGS_DIR / "error_log.csv"
CHECKPOINT_JSON = LOGS_DIR / "execution_checkpoint.json"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}


def ensure_directories() -> None:
    """Ensure all required data3 subdirectories exist without overwriting files."""
    for d in (
        METADATA_DIR,
        LOGS_DIR,
        RAW_PRICES_DIR,
        RAW_NSE_BHAVCOPY_DIR,
        RAW_NSE_UDIFF_DIR,
        RAW_SUPPLEMENTARY_PRICES_DIR,
        RAW_INCOME_DIR,
        RAW_BALANCE_DIR,
        RAW_CASHFLOW_DIR,
        RAW_SHAREHOLDING_DIR,
        RAW_INSIDER_DIR,
        RAW_CORP_ACTIONS_DIR,
        PROC_TECH_DIR,
        PROC_RATIOS_DIR,
        PROC_FUND_DIR,
        PROC_PRICES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_universe(series_filter: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Dynamically load valid NSE symbols from data3/universe/EQUITY_L.csv.
    Strips leading/trailing whitespace from column names and string values.
    """
    df = pd.read_csv(EQUITY_L_CSV)
    df.columns = [c.strip() for c in df.columns]
    for col in ("SYMBOL", "NAME OF COMPANY", "SERIES", "ISIN NUMBER"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    df = df[df["SYMBOL"].notna() & (df["SYMBOL"] != "") & (df["SYMBOL"] != "nan")].copy()
    if series_filter is not None and "SERIES" in df.columns:
        allowed = {s.strip().upper() for s in series_filter}
        df = df[df["SERIES"].str.upper().isin(allowed)].copy()
    df = df.drop_duplicates(subset=["SYMBOL"], keep="first").reset_index(drop=True)
    return df


def load_nifty50_symbols() -> List[str]:
    """Load NIFTY 50 symbols dynamically from data3/universe/NIFTY50.csv."""
    df = pd.read_csv(NIFTY50_CSV)
    df.columns = [c.strip() for c in df.columns]
    col = "Symbol" if "Symbol" in df.columns else "SYMBOL"
    return sorted(df[col].dropna().astype(str).str.strip().str.upper().unique().tolist())


def append_log_row(csv_path: Path, fieldnames: List[str], row: Dict[str, object]) -> None:
    """Append a structured log row to a CSV log file, creating header if needed."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def log_download(
    category: str,
    symbol: str,
    source: str,
    status: str,
    rows_count: int = 0,
    file_path: str = "",
    message: str = "",
) -> None:
    append_log_row(
        DOWNLOAD_LOG_CSV,
        ["timestamp", "category", "symbol", "source", "status", "rows_count", "file_path", "message"],
        {
            "timestamp": utc_now_iso(),
            "category": category,
            "symbol": symbol,
            "source": source,
            "status": status,
            "rows_count": rows_count,
            "file_path": file_path,
            "message": message,
        },
    )


def log_error(category: str, symbol: str, source: str, error_type: str, message: str) -> None:
    append_log_row(
        ERROR_LOG_CSV,
        ["timestamp", "category", "symbol", "source", "error_type", "message"],
        {
            "timestamp": utc_now_iso(),
            "category": category,
            "symbol": symbol,
            "source": source,
            "error_type": error_type,
            "message": message,
        },
    )


def log_validation(
    dataset: str,
    symbol: str,
    check_name: str,
    severity: str,
    issue_count: int,
    details: str,
) -> None:
    append_log_row(
        VALIDATION_LOG_CSV,
        ["timestamp", "dataset", "symbol", "check_name", "severity", "issue_count", "details"],
        {
            "timestamp": utc_now_iso(),
            "dataset": dataset,
            "symbol": symbol,
            "check_name": check_name,
            "severity": severity,
            "issue_count": issue_count,
            "details": details,
        },
    )
