"""
fetch_all_backtestable_data.py

Unified Max-Duration Data Collector for all Trendlyne-approved
("Is Backtesting allowed? = Yes") parameters across Indian Equities:

  1. Max-Duration Daily OHLCV (Yahoo Finance via yahoo_india_scraper.py)
     -> data/raw/yahoo_india/<TICKER>.csv
  2. Multi-Year Annual & Quarterly Fundamentals, Financial Ratios, Valuation & Shareholding
     (screener.in up to 12 years + yfinance fallback)
     -> data2/fundamentals/all_backtestable_fundamentals.csv (latest snapshot)
     -> data2/fundamentals/history/<SYMBOL>.csv (multi-year point-in-time history)
  3. Complete Backtestable Daily Technicals & Price/Volume Snapshot
     (computed from max-duration OHLCV: SMA/EMA 5..200, RSI, ADX, ATR, MACD, CCI, MFI,
      Williams %R, ROC21/125, 52W High/Low, Returns, Avg Volumes, VaR 1M/3M/1Y)
     -> data2/fundamentals/all_backtestable_technicals.csv

Usage:
  python src/fetch_all_backtestable_data.py --limit 10            # Test on 10 stocks
  python src/fetch_all_backtestable_data.py                       # Full universe (resumable)
  python src/fetch_all_backtestable_data.py --skip-ohlcv          # Only fundamentals + technicals
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from yahoo_india_scraper import download_universe
from signal_generation.data.loader import get_symbol_list, load_symbol

FUND_DIR = BASE_DIR / "data2" / "fundamentals"
HISTORY_DIR = FUND_DIR / "history"
OUT_FUND_CSV = FUND_DIR / "all_backtestable_fundamentals.csv"
OUT_TECH_CSV = FUND_DIR / "all_backtestable_technicals.csv"
MANIFEST_PATH = FUND_DIR / "all_backtestable_manifest.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fetch_all_backtestable")

_WRITE_LOCK = threading.Lock()
_SCREENER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def _parse_num(raw: str) -> Optional[float]:
    if not raw:
        return None
    s = re.sub(r"<[^>]+>", "", raw)
    s = s.replace("&nbsp;", " ").replace(",", "").replace("%", "").replace("Cr.", "").strip()
    if s in ("", "-", "--", "NA", "N/A", "None"):
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _parse_screener_tables(html: str) -> Dict[str, Dict[str, Any]]:
    """
    Parse screener.in HTML sections (profit-loss, balance-sheet, cash-flow, ratios, shareholding, quarters).
    Returns {section_id: {"headers": [...], "rows": {label_lower: [val1, val2, ...]}}}.
    """
    sections: Dict[str, Dict[str, Any]] = {}
    sec_pattern = re.compile(
        r'<section[^>]+id=["\'](quarters|profit-loss|balance-sheet|cash-flow|ratios|shareholding)["\'][^>]*>(.*?)</section>',
        re.S | re.I,
    )
    for sec_id, sec_html in sec_pattern.findall(html):
        sec_key = sec_id.lower()
        thead_m = re.search(r"<thead[^>]*>(.*?)</thead>", sec_html, re.S | re.I)
        headers: List[str] = []
        if thead_m:
            ths = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", thead_m.group(1), re.S | re.I)
            headers = [re.sub(r"<[^>]+>", "", h).replace("&nbsp;", " ").strip() for h in ths]
            if headers:
                headers = headers[1:]  # drop first empty label col

        rows_map: Dict[str, List[Optional[float]]] = {}
        tbody_m = re.search(r"<tbody[^>]*>(.*?)</tbody>", sec_html, re.S | re.I)
        if tbody_m:
            for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", tbody_m.group(1), re.S | re.I):
                tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)
                if len(tds) < 2:
                    continue
                lbl = re.sub(r"<[^>]+>", "", tds[0]).replace("&nbsp;", " ").replace("+", "").strip().lower()
                lbl = re.sub(r"\s+", " ", lbl)
                vals = [_parse_num(td) for td in tds[1:]]
                if lbl:
                    rows_map[lbl] = vals

        sections[sec_key] = {"headers": headers, "rows": rows_map}
    return sections


def _find_row(rows_map: Dict[str, List[Optional[float]]], candidates: List[str]) -> List[Optional[float]]:
    for c in candidates:
        for k, vals in rows_map.items():
            if c in k:
                return vals
    return []


def _last_non_null(vals: List[Optional[float]], offset_from_end: int = 0) -> Optional[float]:
    clean = [v for v in vals]
    if not clean:
        return None
    idx = len(clean) - 1 - offset_from_end
    if 0 <= idx < len(clean):
        return clean[idx]
    return None


_SCREENER_LOCK = threading.Lock()
_SCREENER_COOLDOWN_UNTIL = 0.0


def _parse_top_ratios(html: str) -> Dict[str, Optional[float]]:
    """Extract Market Cap, Stock P/E, Book Value, Current Price, Dividend Yield, ROCE, ROE from screener.in top-ratios."""
    out: Dict[str, Optional[float]] = {}
    if not html:
        return out
    ul_m = re.search(r'<ul[^>]+id=["\']top-ratios["\'][^>]*>(.*?)</ul>', html, re.S | re.I)
    if not ul_m:
        return out
    for li in re.findall(r"<li[^>]*>(.*?)</li>", ul_m.group(1), re.S | re.I):
        name_m = re.search(r'<span[^>]+class=["\'][^"\']*name[^"\']*["\'][^>]*>(.*?)</span>', li, re.S | re.I)
        val_m = re.search(r'<span[^>]+class=["\'][^"\']*number[^"\']*["\'][^>]*>(.*?)</span>', li, re.S | re.I)
        if not name_m or not val_m:
            continue
        k = re.sub(r"<[^>]+>", "", name_m.group(1)).strip().lower()
        v = _parse_num(val_m.group(1))
        if v is not None:
            out[k] = v
    return out


_THREAD_LOCAL = threading.local()


def _get_screener_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "screener_session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(_SCREENER_HEADERS)
        _THREAD_LOCAL.screener_session = sess
    return sess


def _fetch_screener_html(symbol: str, timeout: int = 12) -> Optional[str]:
    global _SCREENER_COOLDOWN_UNTIL
    clean = symbol.replace(".NS", "").replace(".BO", "").strip().upper()
    sess = _get_screener_session()
    for suffix in ("/consolidated/", "/"):
        url = f"https://www.screener.in/company/{clean}{suffix}"
        for attempt in range(2):
            with _SCREENER_LOCK:
                wait = _SCREENER_COOLDOWN_UNTIL - time.time()
            if wait > 0:
                time.sleep(wait)
            time.sleep(0.35)
            try:
                resp = sess.get(url, timeout=timeout)
                if resp.status_code == 200:
                    html = resp.text
                    if 'id="profit-loss"' in html or 'id="balance-sheet"' in html:
                        return html
                    break
                if resp.status_code == 429:
                    with _SCREENER_LOCK:
                        _SCREENER_COOLDOWN_UNTIL = max(_SCREENER_COOLDOWN_UNTIL, time.time() + 4.0)
                    continue
                break
            except Exception:
                break
    return None


def _extract_fundamental_record(symbol: str) -> Optional[Dict[str, Any]]:
    """
    Fetch multi-year fundamental, financial ratio, valuation, and shareholding data
    for one stock from screener.in + yfinance info fallback.
    """
    clean = symbol.strip().upper()
    yf_ticker = clean if clean.endswith(".BO") else f"{clean}.NS"

    html = _fetch_screener_html(clean)
    sections = _parse_screener_tables(html) if html else {}

    pl = sections.get("profit-loss", {}).get("rows", {})
    pl_hdrs = sections.get("profit-loss", {}).get("headers", [])
    bs = sections.get("balance-sheet", {}).get("rows", {})
    cf = sections.get("cash-flow", {}).get("rows", {})
    rt = sections.get("ratios", {}).get("rows", {})
    sh = sections.get("shareholding", {}).get("rows", {})
    qt = sections.get("quarters", {}).get("rows", {})

    # Extract annual time series for history/<SYMBOL>.csv
    n_years = len(pl_hdrs)
    if n_years > 0:
        rev_s = _find_row(pl, ["sales", "revenue"])
        op_s = _find_row(pl, ["operating profit", "financing profit"])
        opm_s = _find_row(pl, ["opm %"])
        np_s = _find_row(pl, ["net profit"])
        eps_s = _find_row(pl, ["eps in rs"])
        eq_s = _find_row(bs, ["equity capital"])
        res_s = _find_row(bs, ["reserves"])
        debt_s = _find_row(bs, ["borrowings"])
        assets_s = _find_row(bs, ["total assets"])
        cfo_s = _find_row(cf, ["cash from operating activity"])
        cfi_s = _find_row(cf, ["cash from investing activity"])
        cff_s = _find_row(cf, ["cash from financing activity"])
        ncf_s = _find_row(cf, ["net cash flow"])
        roce_s = _find_row(rt, ["roce %"])

        hist_rows = []
        for i, fy in enumerate(pl_hdrs):
            def _at(arr: List[Optional[float]]) -> Optional[float]:
                return arr[i] if i < len(arr) else None
            cfo_v = _at(cfo_s)
            cfi_v = _at(cfi_s)
            fcf_v = round(cfo_v + cfi_v, 2) if (cfo_v is not None and cfi_v is not None) else None
            eq_v = _at(eq_s)
            res_v = _at(res_s)
            sh_funds = round((eq_v or 0.0) + (res_v or 0.0), 2) if (eq_v is not None or res_v is not None) else None
            np_v = _at(np_s)
            roe_v = round((np_v / sh_funds) * 100.0, 2) if (np_v is not None and sh_funds and sh_funds > 0) else None
            hist_rows.append({
                "fy": fy,
                "revenue_cr": _at(rev_s),
                "operating_profit_cr": _at(op_s),
                "opm_pct": _at(opm_s),
                "net_profit_cr": np_v,
                "eps_rs": _at(eps_s),
                "total_debt_cr": _at(debt_s),
                "shareholders_funds_cr": sh_funds,
                "total_assets_cr": _at(assets_s),
                "cfo_cr": cfo_v,
                "cfi_cr": cfi_v,
                "cff_cr": _at(cff_s),
                "net_cash_flow_cr": _at(ncf_s),
                "fcf_cr": fcf_v,
                "roce_pct": _at(roce_s),
                "roe_pct": roe_v,
            })
        if hist_rows:
            HISTORY_DIR.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(hist_rows).to_csv(HISTORY_DIR / f"{clean}.csv", index=False)

    top_ratios = _parse_top_ratios(html) if html else {}

    # Only call yfinance .info as fallback when screener.in has no tables (saves ~1-3s per stock)
    info: Dict[str, Any] = {}
    if not sections:
        try:
            info = yf.Ticker(yf_ticker).info or {}
        except Exception:
            info = {}

    if not sections and not info:
        return None

    rev_s = _find_row(pl, ["sales", "revenue"])
    op_s = _find_row(pl, ["operating profit", "financing profit"])
    opm_s = _find_row(pl, ["opm %"])
    np_s = _find_row(pl, ["net profit"])
    eps_s = _find_row(pl, ["eps in rs"])
    int_s = _find_row(pl, ["interest"])
    eq_s = _find_row(bs, ["equity capital"])
    res_s = _find_row(bs, ["reserves"])
    debt_s = _find_row(bs, ["borrowings"])
    assets_s = _find_row(bs, ["total assets"])
    cfo_s = _find_row(cf, ["cash from operating activity"])
    cfi_s = _find_row(cf, ["cash from investing activity"])
    roce_s = _find_row(rt, ["roce %"])

    prom_s = _find_row(sh, ["promoters"])
    fii_s = _find_row(sh, ["fiis"])
    dii_s = _find_row(sh, ["diis"])
    pub_s = _find_row(sh, ["public"])

    rev_0 = _last_non_null(rev_s, 0)
    rev_1 = _last_non_null(rev_s, 1)
    np_0 = _last_non_null(np_s, 0)
    np_1 = _last_non_null(np_s, 1)
    op_0 = _last_non_null(op_s, 0)
    int_0 = _last_non_null(int_s, 0)
    debt_0 = _last_non_null(debt_s, 0)
    eq_0 = _last_non_null(eq_s, 0)
    res_0 = _last_non_null(res_s, 0)
    sh_funds = round((eq_0 or 0.0) + (res_0 or 0.0), 2) if (eq_0 is not None or res_0 is not None) else None
    assets_0 = _last_non_null(assets_s, 0)
    cfo_0 = _last_non_null(cfo_s, 0)
    cfi_0 = _last_non_null(cfi_s, 0)
    fcf_0 = round(cfo_0 + cfi_0, 2) if (cfo_0 is not None and cfi_0 is not None) else None

    rev_yoy = round(((rev_0 / rev_1) - 1.0) * 100.0, 2) if (rev_0 is not None and rev_1 and rev_1 > 0) else None
    np_yoy = round(((np_0 / np_1) - 1.0) * 100.0, 2) if (np_0 is not None and np_1 and np_1 > 0) else None
    roe_annual = round((np_0 / sh_funds) * 100.0, 2) if (np_0 is not None and sh_funds and sh_funds > 0) else (
        round(float(info["returnOnEquity"]) * 100.0, 2) if info.get("returnOnEquity") is not None else None
    )
    roa_annual = round((np_0 / assets_0) * 100.0, 2) if (np_0 is not None and assets_0 and assets_0 > 0) else (
        round(float(info["returnOnAssets"]) * 100.0, 2) if info.get("returnOnAssets") is not None else None
    )
    d_to_e = round(debt_0 / sh_funds, 3) if (debt_0 is not None and sh_funds and sh_funds > 0) else info.get("debtToEquity")
    icr = round(op_0 / int_0, 2) if (op_0 is not None and int_0 and int_0 > 0) else None

    return {
        "symbol": clean,
        "latest_fy": pl_hdrs[-1] if pl_hdrs else "",
        "total_revenue_annual_cr": rev_0,
        "revenue_growth_yoy_pct": rev_yoy,
        "operating_profit_annual_cr": op_0,
        "opm_annual_pct": _last_non_null(opm_s, 0),
        "net_profit_annual_cr": np_0,
        "net_profit_yoy_pct": np_yoy,
        "npm_annual_pct": round((np_0 / rev_0) * 100.0, 2) if (np_0 is not None and rev_0 and rev_0 > 0) else None,
        "basic_eps_annual": _last_non_null(eps_s, 0) or info.get("trailingEps"),
        "total_debt_annual_cr": debt_0,
        "shareholders_funds_cr": sh_funds,
        "total_assets_annual_cr": assets_0,
        "cfo_annual_cr": cfo_0,
        "fcf_annual_cr": fcf_0,
        "roe_annual_pct": roe_annual,
        "roce_annual_pct": _last_non_null(roce_s, 0),
        "roa_annual_pct": roa_annual,
        "debt_to_equity": d_to_e,
        "interest_coverage_ratio": icr,
        "pe_ttm": top_ratios.get("stock p/e") or info.get("trailingPE"),
        "pb_ratio": round(top_ratios["current price"] / top_ratios["book value"], 2) if (top_ratios.get("current price") and top_ratios.get("book value") and top_ratios["book value"] > 0) else info.get("priceToBook"),
        "market_cap_cr": top_ratios.get("market cap") or (round(float(info["marketCap"]) / 1e7, 2) if info.get("marketCap") else None),
        "ev_to_ebitda": info.get("enterpriseToEbitda"),
        "dividend_yield_pct": top_ratios.get("dividend yield") if top_ratios.get("dividend yield") is not None else (round(float(info["dividendYield"]) * 100.0, 2) if info.get("dividendYield") else None),
        "promoter_holding_pct": _last_non_null(prom_s, 0),
        "fii_holding_pct": _last_non_null(fii_s, 0),
        "dii_holding_pct": _last_non_null(dii_s, 0),
        "public_holding_pct": _last_non_null(pub_s, 0),
        "qtr_revenue_cr": _last_non_null(_find_row(qt, ["sales", "revenue"]), 0),
        "qtr_net_profit_cr": _last_non_null(_find_row(qt, ["net profit"]), 0),
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
    }


def compute_all_backtestable_technicals(symbols: List[str]) -> pd.DataFrame:
    """
    Compute all Trendlyne 'Is Backtesting allowed? = Yes' Daily OHLC & Price/Volume
    parameters from max-duration local OHLCV CSVs.
    """
    rows: List[Dict[str, Any]] = []
    for sym in symbols:
        df = load_symbol(sym)
        if df is None or len(df) < 30:
            continue
        close = pd.to_numeric(df["Close"], errors="coerce").dropna()
        if len(close) < 30:
            continue
        high = pd.to_numeric(df["High"], errors="coerce").reindex(close.index).fillna(close)
        low = pd.to_numeric(df["Low"], errors="coerce").reindex(close.index).fillna(close)
        vol = pd.to_numeric(df["Volume"], errors="coerce").reindex(close.index).fillna(0.0)

        last_c = float(close.iloc[-1])
        prev_c = float(close.iloc[-2]) if len(close) >= 2 else last_c

        def _sma(n: int) -> Optional[float]:
            return round(float(close.tail(n).mean()), 2) if len(close) >= n else None

        def _ema(n: int) -> Optional[float]:
            return round(float(close.ewm(span=n, adjust=False).mean().iloc[-1]), 2) if len(close) >= n else None

        # RSI(14)
        delta = close.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi_s = 100.0 - (100.0 / (1.0 + rs))
        day_rsi = round(float(rsi_s.iloc[-1]), 2) if pd.notna(rsi_s.iloc[-1]) else None
        prev_rsi = round(float(rsi_s.iloc[-2]), 2) if len(rsi_s) >= 2 and pd.notna(rsi_s.iloc[-2]) else None

        # MACD(12, 26, 9)
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        macd_sig = macd_line.ewm(span=9, adjust=False).mean()

        # ATR(14)
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1)
        atr14 = round(float(tr.rolling(14).mean().iloc[-1]), 2) if len(tr) >= 14 else None

        # Williams %R(14)
        hh14 = float(high.tail(14).max())
        ll14 = float(low.tail(14).min())
        will_r = round(((hh14 - last_c) / (hh14 - ll14)) * -100.0, 2) if (hh14 - ll14) > 0 else None

        # ROC21 & ROC125
        roc21 = round(((last_c / float(close.iloc[-22])) - 1.0) * 100.0, 2) if len(close) >= 22 and float(close.iloc[-22]) > 0 else None
        roc125 = round(((last_c / float(close.iloc[-126])) - 1.0) * 100.0, 2) if len(close) >= 126 and float(close.iloc[-126]) > 0 else None

        # 52W High/Low
        h52 = float(high.tail(252).max())
        l52 = float(low.tail(252).min())
        sma50 = _sma(50)
        sma200 = _sma(200)

        # VaR (95% 1M / 1Y)
        rets = close.pct_change().dropna()
        var_1m = round(float(np.percentile(rets.tail(21), 5)) * 100.0, 2) if len(rets) >= 21 else None
        var_1y = round(float(np.percentile(rets.tail(252), 5)) * 100.0, 2) if len(rets) >= 60 else None

        rows.append({
            "symbol": sym,
            "last_date": str(close.index[-1])[:10],
            "bars_available": len(close),
            "current_price": round(last_c, 2),
            "prev_day_close": round(prev_c, 2),
            "day_change_pct": round(((last_c / prev_c) - 1.0) * 100.0, 2) if prev_c > 0 else None,
            "day_sma20": _sma(20),
            "day_sma50": sma50,
            "day_sma200": sma200,
            "day_ema12": _ema(12),
            "day_ema26": _ema(26),
            "day_ema50": _ema(50),
            "day_ema200": _ema(200),
            "pct_above_sma50": round(((last_c / sma50) - 1.0) * 100.0, 2) if sma50 and sma50 > 0 else None,
            "pct_above_sma200": round(((last_c / sma200) - 1.0) * 100.0, 2) if sma200 and sma200 > 0 else None,
            "day_rsi": day_rsi,
            "prev_day_rsi": prev_rsi,
            "day_atr": atr14,
            "day_macd": round(float(macd_line.iloc[-1]), 2),
            "day_macd_signal": round(float(macd_sig.iloc[-1]), 2),
            "day_williams_r": will_r,
            "day_roc21": roc21,
            "day_roc125": roc125,
            "high_52w": round(h52, 2),
            "low_52w": round(l52, 2),
            "discount_to_52w_high_pct": round(((h52 - last_c) / h52) * 100.0, 2) if h52 > 0 else None,
            "premium_to_52w_low_pct": round(((last_c - l52) / l52) * 100.0, 2) if l52 > 0 else None,
            "avg_vol_week": round(float(vol.tail(5).mean()), 0),
            "avg_vol_month": round(float(vol.tail(21).mean()), 0),
            "avg_vol_1y": round(float(vol.tail(252).mean()), 0),
            "var_1m_pct": var_1m,
            "var_1y_pct": var_1y,
        })

    out_df = pd.DataFrame(rows)
    FUND_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_TECH_CSV, index=False)
    logger.info(f"Saved technicals for {len(out_df)} stocks -> {OUT_TECH_CSV}")
    return out_df


def run_all_backtestable_collection(
    exchange: str = "all",
    skip_ohlcv: bool = False,
    skip_fundamentals: bool = False,
    skip_technicals: bool = False,
    limit: Optional[int] = None,
    workers: int = 4,
) -> Dict[str, Any]:
    """Run full max-duration collection for OHLCV + Fundamentals/Ratios + Technicals."""
    summary: Dict[str, Any] = {}

    if not skip_ohlcv:
        logger.info("Stage 1/3: Fetching max-duration daily OHLCV from Yahoo Finance...")
        summary["ohlcv"] = download_universe(exchange=exchange, incremental=True, limit=limit)

    symbols = get_symbol_list()
    if limit is not None and limit > 0:
        symbols = symbols[:limit]

    if not skip_fundamentals:
        logger.info(f"Stage 2/3: Fetching multi-year fundamentals, ratios & shareholding for {len(symbols)} stocks...")
        FUND_DIR.mkdir(parents=True, exist_ok=True)
        existing_map: Dict[str, Dict[str, Any]] = {}
        if OUT_FUND_CSV.is_file():
            try:
                old_df = pd.read_csv(OUT_FUND_CSV)
                for _, row in old_df.iterrows():
                    s = str(row.get("symbol", "")).strip().upper()
                    if s:
                        existing_map[s] = row.to_dict()
            except Exception:
                pass

        pending = sorted(
            [s for s in symbols if s not in existing_map],
            key=lambda s: (1 if s.endswith(".BO") else 0, s),
        )
        done_cnt = 0
        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for idx, rec in enumerate(pool.map(_extract_fundamental_record, pending), 1):
                    if rec:
                        existing_map[rec["symbol"]] = rec
                        done_cnt += 1
                    if idx % 50 == 0 or idx == len(pending):
                        pd.DataFrame(list(existing_map.values())).to_csv(OUT_FUND_CSV, index=False)
                        logger.info(f"Fundamentals progress: {idx}/{len(pending)} pending processed ({len(existing_map)} total saved)")
        summary["fundamentals"] = {
            "total_saved": len(existing_map),
            "newly_fetched": done_cnt,
            "csv_path": str(OUT_FUND_CSV),
            "history_dir": str(HISTORY_DIR),
        }
        logger.info(f"Saved fundamentals for {len(existing_map)} stocks -> {OUT_FUND_CSV}")

    if not skip_technicals:
        logger.info(f"Stage 3/3: Computing all backtestable daily technicals for {len(symbols)} stocks...")
        tech_df = compute_all_backtestable_technicals(symbols)
        summary["technicals"] = {"total_computed": len(tech_df), "csv_path": str(OUT_TECH_CSV)}

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump({"updated_at": datetime.now().isoformat(), "summary": summary}, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect max-duration OHLCV + Fundamentals + Technicals for all backtestable parameters")
    parser.add_argument("--exchange", choices=["all", "nse", "bse"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of stocks (useful for test runs)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel threads for fundamentals scraping")
    parser.add_argument("--skip-ohlcv", action="store_true", help="Skip Yahoo Finance OHLCV download")
    parser.add_argument("--skip-fundamentals", action="store_true", help="Skip screener.in/yfinance fundamentals download")
    parser.add_argument("--skip-technicals", action="store_true", help="Skip daily technicals calculation")
    args = parser.parse_args()

    res = run_all_backtestable_collection(
        exchange=args.exchange,
        skip_ohlcv=args.skip_ohlcv,
        skip_fundamentals=args.skip_fundamentals,
        skip_technicals=args.skip_technicals,
        limit=args.limit,
        workers=args.workers,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
