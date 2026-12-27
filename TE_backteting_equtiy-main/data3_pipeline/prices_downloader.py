"""Stage D: Resumable daily historical price, delivery, and corporate-action downloader."""

from __future__ import annotations

import io
import time
from urllib.parse import quote
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import requests
import yfinance as yf

from data3_pipeline.config import (
    DEFAULT_HEADERS,
    END_DATE,
    PROC_PRICES_DIR,
    RAW_CORP_ACTIONS_DIR,
    RAW_NSE_BHAVCOPY_DIR,
    RAW_NSE_UDIFF_DIR,
    RAW_PRICES_DIR,
    RAW_SUPPLEMENTARY_PRICES_DIR,
    ensure_directories,
    load_universe,
    log_download,
    log_error,
    utc_now_iso,
)

BHAVCOPY_RAW_DIR = RAW_NSE_BHAVCOPY_DIR


def _nse_session(timeout: int = 12) -> requests.Session:
    sess = requests.Session()
    sess.headers.update(DEFAULT_HEADERS)
    try:
        sess.get("https://www.nseindia.com", timeout=timeout)
        time.sleep(0.8)
    except Exception:
        pass
    return sess


def download_nse_bhavcopy_range(
    start_date: date,
    end_date: date,
    delay_sec: float = 1.0,
    max_retries: int = 2,
) -> Dict[str, int]:
    """
    Download NSE sec_bhavdata_full (includes Delivery Qty & %) and UDiFF BhavCopy
    for trading days in [start_date, end_date]. Skips weekends & existing files.
    Preserves original exchange CSV/ZIP files untouched under data3/raw/prices_daily/nse_bhavcopy/.
    """
    ensure_directories()
    BHAVCOPY_RAW_DIR.mkdir(parents=True, exist_ok=True)
    sess = _nse_session()

    stats = {"downloaded": 0, "skipped_existing": 0, "holiday_or_404": 0, "failed": 0}
    cur = start_date
    while cur <= end_date:
        if cur.weekday() >= 5:
            cur += timedelta(days=1)
            continue

        ddmmyyyy = cur.strftime("%d%m%Y")
        yyyymmdd = cur.strftime("%Y%m%d")
        sec_path = BHAVCOPY_RAW_DIR / f"sec_bhavdata_full_{ddmmyyyy}.csv"
        udiff_path = RAW_NSE_UDIFF_DIR / f"BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv"

        if sec_path.exists() and sec_path.stat().st_size > 100:
            stats["skipped_existing"] += 1
            cur += timedelta(days=1)
            continue

        sec_url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"
        udiff_url = f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv.zip"

        got_any = False
        for attempt in range(max_retries + 1):
            try:
                r = sess.get(sec_url, timeout=12, headers={**DEFAULT_HEADERS, "Referer": "https://www.nseindia.com/"})
                if r.status_code == 200 and b"SYMBOL" in r.content[:500]:
                    sec_path.write_bytes(r.content)
                    rows = max(0, len(r.text.splitlines()) - 1)
                    log_download("prices_bhavcopy", yyyymmdd, "NSE_SEC_BHAVDATA", "SUCCESS", rows, str(sec_path))
                    stats["downloaded"] += 1
                    got_any = True
                    break
                elif r.status_code == 404:
                    stats["holiday_or_404"] += 1
                    got_any = True
                    break
                elif r.status_code in (403, 429):
                    log_error("prices_bhavcopy", yyyymmdd, "NSE_SEC_BHAVDATA", f"HTTP_{r.status_code}", "Access restricted/rate limited")
                    if attempt == max_retries:
                        stats["failed"] += 1
                    time.sleep(2.0 * (attempt + 1))
                else:
                    time.sleep(1.0)
            except Exception as e:
                if attempt == max_retries:
                    log_error("prices_bhavcopy", yyyymmdd, "NSE_SEC_BHAVDATA", "EXCEPTION", str(e))
                    stats["failed"] += 1
                time.sleep(1.5)

        # Also attempt UDiFF Bhavcopy (contains ISIN) if not present
        if not udiff_path.exists():
            try:
                r2 = sess.get(udiff_url, timeout=12, headers={**DEFAULT_HEADERS, "Referer": "https://www.nseindia.com/"})
                if r2.status_code == 200 and r2.content[:2] == b"PK":
                    with zipfile.ZipFile(io.BytesIO(r2.content)) as zf:
                        for name in zf.namelist():
                            if name.lower().endswith(".csv"):
                                udiff_path.write_bytes(zf.read(name))
                                log_download("prices_udiff", yyyymmdd, "NSE_UDIFF_BHAVCOPY", "SUCCESS", 0, str(udiff_path))
                                break
            except Exception:
                pass

        time.sleep(delay_sec)
        cur += timedelta(days=1)

    return stats


def download_symbol_ohlcv_yfinance(
    symbol: str,
    isin: str = "",
    series: str = "EQ",
    force: bool = False,
    max_retries: int = 3,
    delay_sec: float = 0.5,
) -> Dict[str, object]:
    """
    Download full historical unadjusted OHLCV + corporate actions (dividends & splits)
    for a single NSE symbol via yfinance (.NS). Preserves raw CSVs untouched.
    """
    ensure_directories()
    sym = symbol.strip().upper()
    raw_csv = RAW_SUPPLEMENTARY_PRICES_DIR / f"{sym}.csv"
    legacy_raw_csv = RAW_PRICES_DIR / f"{sym}.csv"
    ca_csv = RAW_CORP_ACTIONS_DIR / f"{sym}_yfinance.csv"
    proc_csv = PROC_PRICES_DIR / f"{sym}.csv"

    if not force and (raw_csv.exists() or legacy_raw_csv.exists()) and proc_csv.exists():
        return {"symbol": sym, "status": "SKIPPED_EXISTING"}

    for attempt in range(max_retries + 1):
        try:
            ticker = yf.Ticker(f"{sym}.NS")
            hist = ticker.history(period="max", interval="1d", auto_adjust=False, actions=True)
            if hist is None or hist.empty:
                if attempt == max_retries:
                    log_error("prices_daily", sym, "YFINANCE_NS", "EMPTY_DATA", "No OHLCV rows returned")
                    return {"symbol": sym, "status": "EMPTY"}
                time.sleep(1.5 * (attempt + 1))
                continue

            hist = hist.copy()
            hist.index = pd.to_datetime(hist.index).tz_localize(None)
            hist.index.name = "Date"
            hist = hist.sort_index()
            # Enforce requested historical end date (never include future dates)
            hist = hist[hist.index <= pd.to_datetime(END_DATE)].copy()

            # Save raw untouched yfinance output
            hist_reset = hist.reset_index()
            hist_reset["Symbol"] = sym
            hist_reset["ISIN"] = isin
            hist_reset["Series"] = series
            hist_reset["Source"] = "YFINANCE_NS"
            hist_reset["Downloaded_At"] = utc_now_iso()
            hist_reset.to_csv(raw_csv, index=False)

            # Save corporate actions separately (Dividends & Stock Splits)
            ca_cols = [c for c in ("Dividends", "Stock Splits") if c in hist_reset.columns]
            if ca_cols:
                ca_df = hist_reset[["Date", "Symbol", "ISIN"] + ca_cols].copy()
                mask = False
                for c in ca_cols:
                    mask = mask | (pd.to_numeric(ca_df[c], errors="coerce").fillna(0.0) != 0.0)
                ca_df = ca_df[mask].copy()
                ca_df["Source"] = "YFINANCE_NS"
                ca_df["Downloaded_At"] = utc_now_iso()
                ca_df.to_csv(ca_csv, index=False)

            # Build normalized processed daily dataset (preserving NaNs, never filling missing with 0)
            norm = pd.DataFrame({
                "symbol": sym,
                "isin": isin if isin else pd.NA,
                "series": series,
                "date": pd.to_datetime(hist_reset["Date"]).dt.strftime("%Y-%m-%d"),
                "open": pd.to_numeric(hist_reset.get("Open"), errors="coerce"),
                "high": pd.to_numeric(hist_reset.get("High"), errors="coerce"),
                "low": pd.to_numeric(hist_reset.get("Low"), errors="coerce"),
                "close": pd.to_numeric(hist_reset.get("Close"), errors="coerce"),
                "adj_close": pd.to_numeric(hist_reset.get("Adj Close"), errors="coerce"),
                "prev_close": pd.to_numeric(hist_reset.get("Close"), errors="coerce").shift(1),
                "volume": pd.to_numeric(hist_reset.get("Volume"), errors="coerce"),
                "delivery_qty": pd.NA,
                "delivery_pct": pd.NA,
                "vwap": pd.NA,
                "no_of_trades": pd.NA,
                "source": "YFINANCE_NS",
            })
            norm.to_csv(proc_csv, index=False)
            log_download("prices_daily", sym, "YFINANCE_NS", "SUCCESS", len(norm), str(raw_csv))
            time.sleep(delay_sec)
            return {"symbol": sym, "status": "SUCCESS", "rows": len(norm)}
        except Exception as e:
            if attempt == max_retries:
                log_error("prices_daily", sym, "YFINANCE_NS", "EXCEPTION", str(e))
                return {"symbol": sym, "status": "FAILED", "error": str(e)}
            time.sleep(2.0 * (attempt + 1))

    return {"symbol": sym, "status": "FAILED"}


def run_batch_prices(symbols: Optional[List[str]] = None, limit: Optional[int] = None, force: bool = False) -> Dict[str, int]:
    """Run resumable daily price downloads for universe or a specified symbol list."""
    univ = load_universe(series_filter=["EQ"])
    if symbols:
        target = {s.strip().upper() for s in symbols}
        univ = univ[univ["SYMBOL"].isin(target)].copy()
    if limit is not None:
        univ = univ.head(limit)

    summary = {"total": len(univ), "success": 0, "skipped": 0, "empty": 0, "failed": 0}
    for _, row in univ.iterrows():
        res = download_symbol_ohlcv_yfinance(
            symbol=row["SYMBOL"],
            isin=row.get("ISIN NUMBER", ""),
            series=row.get("SERIES", "EQ"),
            force=force,
        )
        st = res.get("status", "FAILED")
        if st == "SUCCESS":
            summary["success"] += 1
        elif st == "SKIPPED_EXISTING":
            summary["skipped"] += 1
        elif st == "EMPTY":
            summary["empty"] += 1
        else:
            summary["failed"] += 1
    return summary


def download_nse_corporate_actions(
    symbol: str,
    sess: Optional[requests.Session] = None,
    force: bool = False,
) -> Dict[str, object]:
    """Download official NSE corporate actions (splits, bonuses, dividends, rights) for a symbol."""
    ensure_directories()
    sym = symbol.strip().upper()
    raw_json = RAW_CORP_ACTIONS_DIR / f"{sym}_nse_actions.json"
    norm_csv = RAW_CORP_ACTIONS_DIR / f"{sym}_nse_actions.csv"
    if not force and norm_csv.exists() and norm_csv.stat().st_size > 20:
        return {"symbol": sym, "status": "SKIPPED_EXISTING"}

    if sess is None:
        sess = _nse_session()

    url = f"https://www.nseindia.com/api/corporates-corporateActions?index=equities&symbol={quote(sym, safe='')}"
    try:
        r = sess.get(url, timeout=12, headers={**DEFAULT_HEADERS, "Referer": "https://www.nseindia.com/"})
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list):
                import json
                raw_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
                if data:
                    rows = []
                    now_iso = utc_now_iso()
                    for item in data:
                        rows.append({
                            "symbol": sym,
                            "isin": item.get("isin", ""),
                            "series": item.get("series", ""),
                            "ex_date": item.get("exDate", ""),
                            "record_date": item.get("recDate", ""),
                            "bc_start_date": item.get("bcStartDate", ""),
                            "bc_end_date": item.get("bcEndDate", ""),
                            "purpose": item.get("subject", ""),
                            "face_val": item.get("faceVal", ""),
                            "source": "NSE_CORP_ACTIONS",
                            "extraction_timestamp": now_iso,
                        })
                    pd.DataFrame(rows).to_csv(norm_csv, index=False)
                log_download("corporate_actions", sym, "NSE_CORP_ACTIONS", "SUCCESS", len(data), str(raw_json))
                time.sleep(0.35)
                return {"symbol": sym, "status": "SUCCESS", "rows": len(data)}
        log_error("corporate_actions", sym, "NSE_CORP_ACTIONS", f"HTTP_{r.status_code}", "Corporate actions request failed")
        return {"symbol": sym, "status": f"HTTP_{r.status_code}"}
    except Exception as e:
        log_error("corporate_actions", sym, "NSE_CORP_ACTIONS", "EXCEPTION", str(e))
        return {"symbol": sym, "status": "FAILED", "error": str(e)}


def download_nse_historical_era_benchmark(sess: Optional[requests.Session] = None) -> Dict[str, object]:
    """
    Download official NSE Bhavcopy files across representative trading days from 2000 to 2026
    to verify multi-era official archive availability and NSE vs supplementary price parity.
    """
    ensure_directories()
    if sess is None:
        sess = _nse_session()

    hdr = {**DEFAULT_HEADERS, "Referer": "https://www.nseindia.com/"}
    legacy_dates = [
        ("2000-01-03", "https://nsearchives.nseindia.com/content/historical/EQUITIES/2000/JAN/cm03JAN2000bhav.csv.zip"),
        ("2005-01-03", "https://nsearchives.nseindia.com/content/historical/EQUITIES/2005/JAN/cm03JAN2005bhav.csv.zip"),
        ("2010-01-04", "https://nsearchives.nseindia.com/content/historical/EQUITIES/2010/JAN/cm04JAN2010bhav.csv.zip"),
        ("2015-01-01", "https://nsearchives.nseindia.com/content/historical/EQUITIES/2015/JAN/cm01JAN2015bhav.csv.zip"),
        ("2020-01-01", "https://nsearchives.nseindia.com/content/historical/EQUITIES/2020/JAN/cm01JAN2020bhav.csv.zip"),
    ]
    udiff_dates = [
        ("2024-07-08", "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip"),
        ("2026-12-02", "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_20261202_F_0000.csv.zip"),
    ]

    results: Dict[str, str] = {}
    for dt_str, url in legacy_dates:
        out_csv = RAW_NSE_BHAVCOPY_DIR / f"cm_{dt_str}_bhav.csv"
        if out_csv.exists() and out_csv.stat().st_size > 100:
            results[dt_str] = "SKIPPED_EXISTING"
            continue
        try:
            r = sess.get(url, timeout=12, headers=hdr)
            if r.status_code == 200 and r.content[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    for name in zf.namelist():
                        if name.lower().endswith(".csv"):
                            out_csv.write_bytes(zf.read(name))
                            log_download("prices_bhavcopy_era", dt_str, "NSE_HISTORICAL_BHAVCOPY", "SUCCESS", 0, str(out_csv))
                            results[dt_str] = "SUCCESS"
                            break
            else:
                results[dt_str] = f"HTTP_{r.status_code}"
        except Exception as e:
            results[dt_str] = f"ERROR:{e}"
        time.sleep(0.4)

    for dt_str, url in udiff_dates:
        out_csv = RAW_NSE_UDIFF_DIR / f"udiff_{dt_str}_bhav.csv"
        if out_csv.exists() and out_csv.stat().st_size > 100:
            results[dt_str] = "SKIPPED_EXISTING"
            continue
        try:
            r = sess.get(url, timeout=12, headers=hdr)
            if r.status_code == 200 and r.content[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    for name in zf.namelist():
                        if name.lower().endswith(".csv"):
                            out_csv.write_bytes(zf.read(name))
                            log_download("prices_udiff_era", dt_str, "NSE_UDIFF_BHAVCOPY", "SUCCESS", 0, str(out_csv))
                            results[dt_str] = "SUCCESS"
                            break
            else:
                results[dt_str] = f"HTTP_{r.status_code}"
        except Exception as e:
            results[dt_str] = f"ERROR:{e}"
        time.sleep(0.4)

    return results
