"""Task 4: Resumable Date-Chunked NSE Delivery Volume Downloader & Metrics Builder."""

from __future__ import annotations

import time
from datetime import date, timedelta
from typing import Any, Dict, List, Optional
import pandas as pd
import requests

from data3_pipeline.config import (
    DEFAULT_HEADERS,
    METADATA_DIR,
    PROC_PRICES_DIR,
    RAW_NSE_BHAVCOPY_DIR,
    ensure_directories,
    load_nifty50_symbols,
    log_download,
    log_error,
)


def download_delivery_chunk(
    start_date: date,
    end_date: date,
    delay_sec: float = 0.4,
) -> Dict[str, int]:
    """Download NSE sec_bhavdata_full_DDMMYYYY.csv files for trading days in [start_date, end_date]."""
    ensure_directories()
    sess = requests.Session()
    sess.headers.update(DEFAULT_HEADERS)
    try:
        sess.get("https://www.nseindia.com", timeout=12)
        time.sleep(0.5)
    except Exception:
        pass

    hdr = {**DEFAULT_HEADERS, "Referer": "https://www.nseindia.com/"}
    stats = {"downloaded": 0, "skipped_existing": 0, "holiday_or_404": 0, "failed": 0}
    cur = start_date
    while cur <= end_date:
        if cur.weekday() >= 5:
            cur += timedelta(days=1)
            continue
        ddmmyyyy = cur.strftime("%d%m%Y")
        out_fp = RAW_NSE_BHAVCOPY_DIR / f"sec_bhavdata_full_{ddmmyyyy}.csv"
        if out_fp.exists() and out_fp.stat().st_size > 100:
            stats["skipped_existing"] += 1
            cur += timedelta(days=1)
            continue

        url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"
        try:
            r = sess.get(url, timeout=12, headers=hdr)
            if r.status_code == 200 and b"SYMBOL" in r.content[:500]:
                out_fp.write_bytes(r.content)
                stats["downloaded"] += 1
                log_download("delivery_bhavdata", cur.strftime("%Y-%m-%d"), "NSE_SEC_BHAVDATA", "SUCCESS", 0, str(out_fp))
            elif r.status_code == 404:
                stats["holiday_or_404"] += 1
            else:
                stats["failed"] += 1
                log_error("delivery_bhavdata", cur.strftime("%Y-%m-%d"), "NSE_SEC_BHAVDATA", f"HTTP_{r.status_code}", url)
        except Exception as e:
            stats["failed"] += 1
            log_error("delivery_bhavdata", cur.strftime("%Y-%m-%d"), "NSE_SEC_BHAVDATA", "EXCEPTION", str(e))
        time.sleep(delay_sec)
        cur += timedelta(days=1)

    return stats


def build_nifty50_delivery_datasets(symbols: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Aggregate all downloaded official NSE sec_bhavdata_full CSVs into per-symbol
    delivery datasets under data3/processed/prices_daily/<SYMBOL>_delivery.csv
    and generate data3/metadata/delivery_coverage_report.csv.
    """
    ensure_directories()
    if symbols is None:
        symbols = load_nifty50_symbols()
    sym_set = set(symbols)

    files = sorted(RAW_NSE_BHAVCOPY_DIR.glob("sec_bhavdata_full_*.csv"))
    frames: List[pd.DataFrame] = []
    for fp in files:
        try:
            df = pd.read_csv(fp, low_memory=False)
            df.columns = [c.strip() for c in df.columns]
            if "SYMBOL" not in df.columns or "DELIV_QTY" not in df.columns:
                continue
            df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip().str.upper()
            if "SERIES" in df.columns:
                df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
            df = df[df["SYMBOL"].isin(sym_set)].copy()
            if df.empty:
                continue
            df["date"] = pd.to_datetime(df["DATE1"].astype(str).str.strip(), errors="coerce").dt.strftime("%Y-%m-%d")
            frames.append(df[["SYMBOL", "date", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE", "AVG_PRICE", "TTL_TRD_QNTY", "NO_OF_TRADES", "DELIV_QTY", "DELIV_PER"]])
        except Exception:
            continue

    if not frames:
        pd.DataFrame(columns=["symbol", "delivery_days", "earliest_date", "latest_date"]).to_csv(
            METADATA_DIR / "delivery_coverage_report.csv", index=False
        )
        return {"files_parsed": 0, "symbols_covered": 0}

    all_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["SYMBOL", "date"]).sort_values(["SYMBOL", "date"])
    rep_rows: List[Dict[str, Any]] = []

    for sym in symbols:
        sub = all_df[all_df["SYMBOL"] == sym].sort_values("date").reset_index(drop=True)
        if sub.empty:
            rep_rows.append({"symbol": sym, "delivery_days": 0, "earliest_date": "", "latest_date": "", "non_null_deliv_qty": 0, "non_null_deliv_pct": 0})
            continue

        dq = pd.to_numeric(sub["DELIV_QTY"], errors="coerce")
        dp = pd.to_numeric(sub["DELIV_PER"], errors="coerce")
        out = pd.DataFrame({
            "symbol": sym,
            "date": sub["date"],
            "nse_close": pd.to_numeric(sub["CLOSE_PRICE"], errors="coerce"),
            "nse_vwap": pd.to_numeric(sub["AVG_PRICE"], errors="coerce"),
            "nse_volume": pd.to_numeric(sub["TTL_TRD_QNTY"], errors="coerce"),
            "nse_trades": pd.to_numeric(sub["NO_OF_TRADES"], errors="coerce"),
            "Delivery volume end of day": dq,
            "Delivery volume Prev end of day": dq.shift(1),
            "Delivery volume Avg Week": dq.rolling(5).mean(),
            "Delivery volume Avg Month": dq.rolling(21).mean(),
            "Delivery% volume end of day": dp,
            "Delivery% volume Prev end of day": dp.shift(1),
            "Delivery% volume Avg Week": dp.rolling(5).mean(),
            "Delivery% volume Avg Month": dp.rolling(21).mean(),
            "source": "NSE_SEC_BHAVDATA",
        })
        out.to_csv(PROC_PRICES_DIR / f"{sym}_delivery.csv", index=False)
        rep_rows.append({
            "symbol": sym,
            "delivery_days": len(out),
            "earliest_date": str(out["date"].min()),
            "latest_date": str(out["date"].max()),
            "non_null_deliv_qty": int(dq.notna().sum()),
            "non_null_deliv_pct": int(dp.notna().sum()),
        })

    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(METADATA_DIR / "delivery_coverage_report.csv", index=False)
    return {
        "files_parsed": len(files),
        "symbols_covered": int((rep_df["delivery_days"] > 0).sum()),
        "total_delivery_symbol_days": int(rep_df["delivery_days"].sum()),
    }


def run_delivery_pipeline(days_back: int = 45) -> Dict[str, Any]:
    end_dt = date(2026, 12, 4)
    start_dt = end_dt - timedelta(days=days_back)
    dl = download_delivery_chunk(start_dt, end_dt)
    agg = build_nifty50_delivery_datasets()
    return {"download": dl, "aggregation": agg}


if __name__ == "__main__":
    print(run_delivery_pipeline())
