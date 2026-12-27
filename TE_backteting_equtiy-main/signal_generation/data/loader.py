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
PROCESSED_YAHOO_INDIA_DIR = os.path.join(BASE_DIR, "data", "processed", "yahoo_india")
YAHOO_INDIA_DIR = os.path.join(BASE_DIR, "data", "raw", "yahoo_india")
NSE500_DIR = os.path.join(BASE_DIR, "data", "raw", "Data NSE500 26Feb24 without outstanding shares")
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
UNIVERSE_META_CSV = os.path.join(BASE_DIR, "data2", "universe", "EQUITY_L.csv")
NIFTY50_CSV = os.path.join(BASE_DIR, "data2", "universe", "NIFTY50.csv")

_CACHE: Dict[str, pd.DataFrame] = {}
_SYMBOL_LIST: Optional[List[str]] = None
_NSE500_LIST: Optional[List[str]] = None
_NIFTY50_LIST: Optional[List[str]] = None
_COMPANY_NAMES: Optional[Dict[str, str]] = None


def get_company_names() -> Dict[str, str]:
    """Load symbol -> company name metadata from data2/universe/EQUITY_L.csv if available."""
    global _COMPANY_NAMES
    if _COMPANY_NAMES is not None:
        return _COMPANY_NAMES
    names: Dict[str, str] = {}
    if os.path.isfile(UNIVERSE_META_CSV):
        try:
            meta = pd.read_csv(UNIVERSE_META_CSV, dtype=str)
            sym_col = next((c for c in meta.columns if c.strip().upper() == "SYMBOL"), None)
            name_col = next((c for c in meta.columns if "NAME OF COMPANY" in c.strip().upper() or c.strip().upper() == "NAME"), None)
            if sym_col and name_col:
                for _, row in meta.iterrows():
                    s = str(row.get(sym_col, "")).strip().upper()
                    n = str(row.get(name_col, "")).strip()
                    if s and s != "NAN":
                        names[s] = n
        except Exception as exc:
            logger.warning(f"Failed loading company names from {UNIVERSE_META_CSV}: {exc}")
    _COMPANY_NAMES = names
    return _COMPANY_NAMES


def get_nse500_symbols() -> List[str]:
    """Return sorted list of NSE 500 symbols available locally."""
    global _NSE500_LIST
    if _NSE500_LIST is not None:
        return _NSE500_LIST
    syms: List[str] = []
    if os.path.isdir(NSE500_DIR):
        for fp in glob.glob(os.path.join(NSE500_DIR, "*.NS.csv")):
            syms.append(os.path.basename(fp).replace(".NS.csv", ""))
    _NSE500_LIST = sorted(set(syms))
    return _NSE500_LIST


def get_nifty50_symbols() -> List[str]:
    """Return NIFTY 50 constituent symbols available in the local dataset."""
    global _NIFTY50_LIST
    if _NIFTY50_LIST is not None:
        return _NIFTY50_LIST
    available = set(get_symbol_list())
    syms: List[str] = []
    if os.path.isfile(NIFTY50_CSV):
        try:
            df_n50 = pd.read_csv(NIFTY50_CSV, dtype=str)
            sym_col = next((c for c in df_n50.columns if "SYMBOL" in c.strip().upper()), None)
            if sym_col:
                for val in df_n50[sym_col].dropna().tolist():
                    s = str(val).strip().upper().replace(".NS", "")
                    if s in available and s not in syms:
                        syms.append(s)
        except Exception as exc:
            logger.warning(f"Failed loading NIFTY50 list from {NIFTY50_CSV}: {exc}")
    _NIFTY50_LIST = syms
    return _NIFTY50_LIST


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
    """Return sorted list of all available symbols (without .NS suffix; .BO kept for BSE-exclusive)."""
    global _SYMBOL_LIST
    if _SYMBOL_LIST is not None:
        return _SYMBOL_LIST

    symbols = []
    # Universal Yahoo India folder (NSE .NS + BSE-exclusive .BO)
    if os.path.isdir(YAHOO_INDIA_DIR):
        for fp in glob.glob(os.path.join(YAHOO_INDIA_DIR, "*.csv")):
            fname = os.path.basename(fp)
            if fname.startswith("_"):
                continue
            if fname.endswith(".NS.csv"):
                symbols.append(fname[:-7])
            elif fname.endswith(".BO.csv"):
                symbols.append(fname[:-4])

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
    raw_sym = symbol.strip().upper()
    clean_sym = raw_sym.replace(".NS", "")
    if clean_sym in _CACHE:
        return _CACHE[clean_sym]

    fp_proc_ns = os.path.join(PROCESSED_YAHOO_INDIA_DIR, f"{clean_sym}.NS.csv")
    fp_proc_bo = os.path.join(PROCESSED_YAHOO_INDIA_DIR, f"{clean_sym}.csv" if clean_sym.endswith(".BO") else f"{clean_sym}.BO.csv")
    fp_yahoo_ns = os.path.join(YAHOO_INDIA_DIR, f"{clean_sym}.NS.csv")
    fp_yahoo_bo = os.path.join(YAHOO_INDIA_DIR, f"{clean_sym}.csv" if clean_sym.endswith(".BO") else f"{clean_sym}.BO.csv")
    fp_ns = os.path.join(NSE500_DIR, f"{clean_sym}.NS.csv")
    fp_raw = os.path.join(RAW_DIR, f"{clean_sym}.csv")

    if os.path.isfile(fp_proc_ns):
        df = pd.read_csv(fp_proc_ns)
    elif os.path.isfile(fp_proc_bo):
        df = pd.read_csv(fp_proc_bo)
    elif os.path.isfile(fp_yahoo_ns):
        df = pd.read_csv(fp_yahoo_ns)
    elif os.path.isfile(fp_yahoo_bo):
        df = pd.read_csv(fp_yahoo_bo)
    elif os.path.isfile(fp_ns):
        df = pd.read_csv(fp_ns)
    elif os.path.isfile(fp_raw):
        df = pd.read_csv(fp_raw)
    else:
        logger.warning(f"Symbol {symbol} not found in {YAHOO_INDIA_DIR}, {NSE500_DIR}, or {RAW_DIR}")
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
    min_start = None
    max_end = None
    for sym in syms[:10]:
        df = load_symbol(sym)
        if df is not None and len(df) > 0:
            s_d = str(df.index[0].date())
            e_d = str(df.index[-1].date())
            samples[sym] = {"start": s_d, "end": e_d, "rows": len(df)}
            if min_start is None or s_d < min_start:
                min_start = s_d
            if max_end is None or e_d > max_end:
                max_end = e_d

    fund_status = {}
    try:
        from signal_generation.screening.fundamental_screener import get_fundamentals_status
        fund_status = get_fundamentals_status()
    except Exception:
        fund_status = {"available": False}

    return {
        "total_symbols": len(syms),
        "symbols": syms,
        "nse500_symbols": get_nse500_symbols(),
        "nifty50_symbols": get_nifty50_symbols(),
        "company_names": get_company_names(),
        "sample_date_ranges": samples,
        "historical_coverage": {"start": min_start or "1996-01-01", "end": max_end or "2026-12-01"},
        "execution_convention": "SAME_BAR_CLOSE",
        "execution_assumptions": {
            "slippage_pct": 0.05,
            "buy_cost_pct": 0.11,
            "sell_cost_pct": 0.11,
            "risk_free_rate_pct": 6.0,
        },
        "fundamental_data_available": bool(fund_status.get("available", False)),
        "fundamental_status": fund_status,
        "fundamental_data_reason": "" if fund_status.get("available") else "Historical fundamental data unavailable.",
        "nse500_dir_exists": os.path.isdir(NSE500_DIR),
        "nse500_dir": NSE500_DIR
    }



# --- IPM11.5 Strategy Builder sector & NSE500 status helpers ---
NSE500_CSV = os.path.join(BASE_DIR, "data3", "universe", "NSE500.csv")
NIFTY500_CSV = os.path.join(BASE_DIR, "data3", "universe", "NIFTY500.csv")
SECTOR_MAP_CSV = os.path.join(BASE_DIR, "data3", "universe", "sector_map.csv")
SECTORS = [
    "Banks", "Financial Services", "IT & Tech", "Auto & Ancillaries",
    "Pharma & Healthcare", "FMCG & Consumer", "Oil, Gas & Power",
    "Metals & Mining", "Capital Goods & Infra", "Chemicals",
    "Cement & Realty", "Telecom & Media",
]
UNCLASSIFIED = "Other / Unclassified"
_SECTOR_MAP: Optional[Dict[str, str]] = None


def get_sector_map() -> Dict[str, str]:
    global _SECTOR_MAP
    if _SECTOR_MAP is not None:
        return _SECTOR_MAP
    mapping: Dict[str, str] = {}
    if os.path.isfile(SECTOR_MAP_CSV):
        try:
            df = pd.read_csv(SECTOR_MAP_CSV)
            col = next((c for c in ("FINAL_SECTOR", "SECTOR_GUESS", "SECTOR") if c in df.columns), None)
            if col is None:
                raise ValueError("no sector column in sector_map.csv")
            for sym, sec in zip(df["SYMBOL"], df[col]):
                sym_u = str(sym).strip().upper()
                sec_s = str(sec).strip()
                mapping[sym_u] = sec_s if sec_s in SECTORS else UNCLASSIFIED
        except Exception as e:
            logger.warning(f"Failed to load sector map {SECTOR_MAP_CSV}: {e}")
    _SECTOR_MAP = mapping
    return _SECTOR_MAP


def filter_by_sector(symbols: List[str], sector: Optional[str]) -> List[str]:
    if not sector or sector.strip().upper() in ("ALL", "ALL / CUSTOM"):
        return list(symbols)
    smap = get_sector_map()
    return [s for s in symbols if smap.get(s, UNCLASSIFIED) == sector]


def get_sector_counts(symbols: List[str]) -> List[Dict[str, object]]:
    smap = get_sector_map()
    counts: Dict[str, int] = {}
    for s in symbols:
        sec = smap.get(s, UNCLASSIFIED)
        counts[sec] = counts.get(sec, 0) + 1
    out = [{"sector": sec, "count": counts.get(sec, 0)} for sec in SECTORS]
    if counts.get(UNCLASSIFIED):
        out.append({"sector": UNCLASSIFIED, "count": counts[UNCLASSIFIED]})
    return out


def get_nse500_status() -> dict:
    available = set(get_symbol_list())
    for path in (NSE500_CSV, NIFTY500_CSV):
        if not os.path.isfile(path):
            continue
        try:
            frame = pd.read_csv(path)
            column = next((c for c in frame.columns if str(c).strip().lower() == "symbol"), None)
            if column is None:
                raise ValueError("Missing Symbol column")
            members = {str(v).strip().upper().removesuffix(".NS") for v in frame[column].dropna()}
            members.discard("")
            if not 450 <= len(members) <= 550:
                raise ValueError(f"Expected approximately 500 distinct constituents, got {len(members)}")
            symbols = sorted(members & available)
            return {
                "available": bool(symbols), "source": os.path.basename(path),
                "constituent_count": len(members), "symbols": symbols,
                "missing_count": len(members - available),
                "reason": "" if symbols else "No constituents have local price data",
                "membership_policy": "Supplied snapshot; not point-in-time",
            }
        except (ValueError, OSError, pd.errors.ParserError) as exc:
            return {
                "available": False, "source": os.path.basename(path),
                "constituent_count": 0, "symbols": [], "missing_count": None,
                "reason": f"Invalid NSE500 constituent file: {exc}",
            }
    if os.path.isdir(NSE500_DIR):
        members = {os.path.basename(fp).removesuffix(".NS.csv").strip().upper()
                   for fp in glob.glob(os.path.join(NSE500_DIR, "*.NS.csv"))}
        if 450 <= len(members) <= 550:
            symbols = sorted(members & available)
            return {
                "available": bool(symbols), "source": "Historical NSE500 folder",
                "constituent_count": len(members), "symbols": symbols,
                "missing_count": len(members - available),
                "reason": "" if symbols else "No constituents have local price data",
                "membership_policy": "Historical folder snapshot; not point-in-time",
            }
    return {
        "available": False, "source": None, "constituent_count": 0, "symbols": [],
        "missing_count": None, "reason": "Add a verified NSE500.csv or NIFTY500.csv with a Symbol column to data3/universe/.",
    }
