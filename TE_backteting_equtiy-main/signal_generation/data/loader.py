"""
loader.py — NSE 500 OHLCV Data Loader for QUANTLAB Signal Generation.

Loads historical NSE 500 OHLCV data from:
  - data/raw/Data NSE500 26Feb24 without outstanding shares/<SYMBOL>.NS.csv
  - data/raw/<SYMBOL>.csv (HDFCBANK, ICICIBANK, INFY, RELIANCE, TCS)

Assumptions:
- Files have columns: Date, Open, High, Low, Close, Adj Close, Volume
- Dates are parseable by pandas
- No external market-data API is used — strictly local files

Returns:
- dict mapping symbol (WITHOUT .NS suffix) -> pd.DataFrame with DatetimeIndex
"""
import os
import glob
import logging
from typing import Dict, List, Optional
import pandas as pd

logger = logging.getLogger(__name__)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NSE500_DIR = os.path.join(BASE_DIR, "data", "raw", "Data NSE500 26Feb24 without outstanding shares")
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")

_CACHE: Dict[str, pd.DataFrame] = {}
_SYMBOL_LIST: Optional[List[str]] = None


def _normalize_df(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Parse dates, sort chronologically, validate required columns, drop invalid rows."""
    df = df.copy()
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"])
        df = df.set_index("Date")
    elif not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce")
        df = df[df.index.notna()]

    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Adj Close" not in df.columns and "Close" in df.columns:
        df["Adj Close"] = df["Close"]
    elif "Adj Close" in df.columns:
        df["Adj Close"] = pd.to_numeric(df["Adj Close"], errors="coerce")

    # Drop rows with NaN in key price fields
    ohlc_cols = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]
    df = df.dropna(subset=ohlc_cols)
    return df


def get_symbol_list() -> List[str]:
    """Return sorted list of all available symbols (without .NS suffix)."""
    global _SYMBOL_LIST
    if _SYMBOL_LIST is not None:
        return _SYMBOL_LIST

    symbols = []
    # NSE500 folder
    if os.path.isdir(NSE500_DIR):
        for fp in glob.glob(os.path.join(NSE500_DIR, "*.NS.csv")):
            sym = os.path.basename(fp).replace(".NS.csv", "")
            symbols.append(sym)

    # Individual raw CSVs
    for fname in ["HDFCBANK.csv", "ICICIBANK.csv", "INFY.csv", "RELIANCE.csv", "TCS.csv"]:
        fp = os.path.join(RAW_DIR, fname)
        if os.path.isfile(fp):
            sym = fname.replace(".csv", "")
            if sym not in symbols:
                symbols.append(sym)

    _SYMBOL_LIST = sorted(set(symbols))
    return _SYMBOL_LIST


def load_symbol(symbol: str) -> Optional[pd.DataFrame]:
    """Load OHLCV data for a single symbol. Returns None if not found."""
    clean_sym = symbol.replace(".NS", "").strip().upper()
    if clean_sym in _CACHE:
        return _CACHE[clean_sym]

    fp_ns = os.path.join(NSE500_DIR, f"{clean_sym}.NS.csv")
    fp_raw = os.path.join(RAW_DIR, f"{clean_sym}.csv")

    if os.path.isfile(fp_ns):
        df = pd.read_csv(fp_ns)
    elif os.path.isfile(fp_raw):
        df = pd.read_csv(fp_raw)
    else:
        logger.warning(f"Symbol {symbol} not found in {NSE500_DIR} or {RAW_DIR}")
        return None

    df = _normalize_df(df, clean_sym)
    _CACHE[clean_sym] = df
    return df


def load_all(min_bars: int = 50) -> Dict[str, pd.DataFrame]:
    """Load all available symbols meeting the minimum bar length requirement."""
    result = {}
    for sym in get_symbol_list():
        df = load_symbol(sym)
        if df is not None and len(df) >= min_bars:
            result[sym] = df
    return result


def get_data_status() -> dict:
    """Return summary of available data for the UI."""
    syms = get_symbol_list()
    samples = {}
    for sym in syms[:10]:
        df = load_symbol(sym)
        if df is not None and len(df) > 0:
            samples[sym] = {
                "start": str(df.index[0].date()),
                "end": str(df.index[-1].date()),
                "rows": len(df)
            }

    return {
        "total_symbols": len(syms),
        "symbols": syms,
        "sample_date_ranges": samples,
        "nse500_dir_exists": os.path.isdir(NSE500_DIR),
        "nse500_dir": NSE500_DIR
    }

