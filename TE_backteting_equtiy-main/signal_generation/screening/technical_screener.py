"""
technical_screener.py

Computes Trendlyne-approved ("Is Backtesting allowed? = Yes") Daily OHLCV &
Price/Volume screening metrics across the universal NSE/BSE dataset:
  - last_close         : Current / Latest Close Price (INR)
  - pct_above_sma50    : % LTP Above 50D SMA
  - pct_above_sma200   : % LTP Above 200D SMA
  - dist_sma50_over_200: % Distance 50D SMA over 200D SMA
  - rsi_14             : Prev Day RSI (14)
  - pct_from_52w_high  : % Distance from 52W High
  - avg_vol_20d        : 20-Day Average Volume
  - ret_1m_pct         : 1-Month (21-bar) Return %
  - ret_1y_pct         : 1-Year (252-bar) Return %

Uses an mtime-validated JSON cache in data/processed/_screener_tech_cache.json
so screening 4,900+ stocks is fast after the first build.
"""
import io
import json
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from signal_generation.data.loader import (
    BASE_DIR,
    PROCESSED_YAHOO_INDIA_DIR,
    YAHOO_INDIA_DIR,
    NSE500_DIR,
    RAW_DIR,
    get_symbol_list,
)

TECH_CACHE_FILE = Path(BASE_DIR) / "data" / "processed" / "_screener_tech_cache.json"

TECHNICAL_PARAMETERS = [
    {"id": "last_close", "category": "Price & Volume", "sub_category": "Price", "label": "Current Price (Close)", "unit": "INR"},
    {"id": "pct_above_sma50", "category": "Technicals - Daily OHLC", "sub_category": "Moving Averages - Day", "label": "% LTP Above 50D SMA", "unit": "%"},
    {"id": "pct_above_sma200", "category": "Technicals - Daily OHLC", "sub_category": "Moving Averages - Day", "label": "% LTP Above 200D SMA", "unit": "%"},
    {"id": "dist_sma50_over_200", "category": "Technicals - Daily OHLC", "sub_category": "Moving Averages - Day", "label": "% Distance 50D SMA over 200D SMA", "unit": "%"},
    {"id": "rsi_14", "category": "Technicals - Daily OHLC", "sub_category": "Oscillators - Prev Day", "label": "Prev Day RSI (14)", "unit": ""},
    {"id": "pct_from_52w_high", "category": "Price & Volume", "sub_category": "Price", "label": "% Distance from 52W High", "unit": "%"},
    {"id": "avg_vol_20d", "category": "Price & Volume", "sub_category": "Volume", "label": "20D Average Volume", "unit": "Shares"},
    {"id": "ret_1m_pct", "category": "Price & Volume", "sub_category": "Returns", "label": "1M Return %", "unit": "%"},
    {"id": "ret_1y_pct", "category": "Price & Volume", "sub_category": "Returns", "label": "1Y Return %", "unit": "%"},
]

TECHNICAL_PARAM_IDS = {p["id"] for p in TECHNICAL_PARAMETERS}

_MEMORY_CACHE: Optional[Dict[str, Dict[str, Any]]] = None
_MEMORY_CACHE_TS: float = 0.0


def _resolve_csv_path(symbol: str) -> Optional[str]:
    clean = symbol.strip().upper().replace(".NS", "")
    candidates = [
        os.path.join(PROCESSED_YAHOO_INDIA_DIR, f"{clean}.NS.csv"),
        os.path.join(PROCESSED_YAHOO_INDIA_DIR, f"{clean}.csv" if clean.endswith(".BO") else f"{clean}.BO.csv"),
        os.path.join(YAHOO_INDIA_DIR, f"{clean}.NS.csv"),
        os.path.join(YAHOO_INDIA_DIR, f"{clean}.csv" if clean.endswith(".BO") else f"{clean}.BO.csv"),
        os.path.join(NSE500_DIR, f"{clean}.NS.csv"),
        os.path.join(RAW_DIR, f"{clean}.csv"),
    ]
    for fp in candidates:
        if os.path.isfile(fp):
            return fp
    return None


def _compute_rsi_last(close: pd.Series, period: int = 14) -> Optional[float]:
    if len(close) < period + 2:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    g = float(avg_gain.iloc[-1])
    l = float(avg_loss.iloc[-1])
    if not np.isfinite(g) or not np.isfinite(l):
        return None
    if l == 0:
        return 100.0 if g > 0 else 50.0
    rs = g / l
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def _compute_symbol_snapshot(symbol: str) -> Optional[Dict[str, Any]]:
    fp = _resolve_csv_path(symbol)
    if not fp:
        return None
    try:
        with open(fp, "r", encoding="utf-8", errors="replace") as f:
            header = f.readline()
            if not header:
                return None
            tail_lines = list(deque(f, maxlen=265))
        if not tail_lines:
            return None
        df = pd.read_csv(io.StringIO(header + "".join(tail_lines)), usecols=lambda c: c in {"Date", "Close", "High", "Volume"})
        if df.empty or "Close" not in df.columns:
            return None
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df.dropna(subset=["Close"])
        if len(df) < 25:
            return None
        tail = df.tail(260)
        close = tail["Close"].astype(float)
        last_close = float(close.iloc[-1])
        if last_close <= 0 or not np.isfinite(last_close):
            return None

        sma50 = float(close.tail(50).mean()) if len(close) >= 50 else None
        sma200 = float(close.tail(200).mean()) if len(close) >= 200 else None

        pct_above_50 = round(((last_close / sma50) - 1.0) * 100.0, 2) if sma50 and sma50 > 0 else None
        pct_above_200 = round(((last_close / sma200) - 1.0) * 100.0, 2) if sma200 and sma200 > 0 else None
        dist_50_200 = round(((sma50 / sma200) - 1.0) * 100.0, 2) if sma50 and sma200 and sma200 > 0 else None

        high_col = pd.to_numeric(tail["High"], errors="coerce").dropna() if "High" in tail.columns else close
        high_52w = float(high_col.tail(252).max()) if len(high_col) > 0 else last_close
        pct_from_52w_high = round(((last_close / high_52w) - 1.0) * 100.0, 2) if high_52w > 0 else None

        avg_vol_20d = None
        if "Volume" in tail.columns:
            vol = pd.to_numeric(tail["Volume"], errors="coerce").dropna()
            if len(vol) > 0:
                avg_vol_20d = round(float(vol.tail(20).mean()), 0)

        ret_1m = round(((last_close / float(close.iloc[-22])) - 1.0) * 100.0, 2) if len(close) >= 22 and float(close.iloc[-22]) > 0 else None
        ret_1y = round(((last_close / float(close.iloc[-252])) - 1.0) * 100.0, 2) if len(close) >= 252 and float(close.iloc[-252]) > 0 else None
        rsi_14 = _compute_rsi_last(close, 14)

        last_date = str(tail["Date"].iloc[-1])[:10] if "Date" in tail.columns else ""
        return {
            "last_date": last_date,
            "last_close": round(last_close, 2),
            "pct_above_sma50": pct_above_50,
            "pct_above_sma200": pct_above_200,
            "dist_sma50_over_200": dist_50_200,
            "rsi_14": rsi_14,
            "pct_from_52w_high": pct_from_52w_high,
            "avg_vol_20d": avg_vol_20d,
            "ret_1m_pct": ret_1m,
            "ret_1y_pct": ret_1y,
        }
    except Exception:
        return None


def get_technical_snapshot_map(force_refresh: bool = False) -> Dict[str, Dict[str, Any]]:
    """
    Load or compute technical snapshot map for all universal symbols.
    Caches to disk so subsequent screener queries execute in milliseconds.
    """
    global _MEMORY_CACHE, _MEMORY_CACHE_TS
    if _MEMORY_CACHE is not None and not force_refresh and (time.time() - _MEMORY_CACHE_TS < 3600):
        return _MEMORY_CACHE

    if not force_refresh and TECH_CACHE_FILE.is_file():
        try:
            age = time.time() - TECH_CACHE_FILE.stat().st_mtime
            if age < 21600:  # 6 hours
                with open(TECH_CACHE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and len(data) > 100:
                    _MEMORY_CACHE = data
                    _MEMORY_CACHE_TS = time.time()
                    return _MEMORY_CACHE
        except Exception:
            pass

    symbols = get_symbol_list()
    out: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for sym, snap in zip(symbols, pool.map(_compute_symbol_snapshot, symbols)):
            if snap is not None:
                out[sym] = snap

    try:
        TECH_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(TECH_CACHE_FILE) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(out, f)
        os.replace(tmp, TECH_CACHE_FILE)
    except Exception:
        pass

    _MEMORY_CACHE = out
    _MEMORY_CACHE_TS = time.time()
    return out
