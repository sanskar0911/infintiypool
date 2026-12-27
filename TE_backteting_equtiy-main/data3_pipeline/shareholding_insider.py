"""Stage F: NSE Shareholding Pattern, Insider (PIT), and SAST Reg 29 extractor."""

from __future__ import annotations

import json
import time
from urllib.parse import quote
from typing import Any, Dict, List, Optional
import pandas as pd
import requests

from data3_pipeline.config import (
    DEFAULT_HEADERS,
    RAW_INSIDER_DIR,
    RAW_SHAREHOLDING_DIR,
    ensure_directories,
    log_download,
    log_error,
    utc_now_iso,
)


def _nse_session(timeout: int = 12) -> requests.Session:
    sess = requests.Session()
    sess.headers.update(DEFAULT_HEADERS)
    try:
        sess.get("https://www.nseindia.com", timeout=timeout)
        time.sleep(0.8)
    except Exception:
        pass
    return sess


def extract_symbol_shareholding(
    symbol: str,
    sess: Optional[requests.Session] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Download and normalize NSE quarterly shareholding pattern for a symbol."""
    ensure_directories()
    sym = symbol.strip().upper()
    raw_json = RAW_SHAREHOLDING_DIR / f"{sym}_shareholding.json"
    norm_csv = RAW_SHAREHOLDING_DIR / f"{sym}_shareholding.csv"

    if not force and norm_csv.exists() and norm_csv.stat().st_size > 50:
        return {"symbol": sym, "status": "SKIPPED_EXISTING"}

    if sess is None:
        sess = _nse_session()

    url = f"https://www.nseindia.com/api/corporate-share-holdings-master?index=equities&symbol={quote(sym, safe='')}"
    try:
        r = sess.get(url, timeout=12, headers={**DEFAULT_HEADERS, "Referer": "https://www.nseindia.com/"})
        if r.status_code != 200:
            log_error("shareholding", sym, "NSE_SHAREHOLDING_XBRL", f"HTTP_{r.status_code}", "Shareholding request failed")
            return {"symbol": sym, "status": f"HTTP_{r.status_code}"}

        data = r.json()
        raw_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
        if not isinstance(data, list) or not data:
            return {"symbol": sym, "status": "EMPTY", "rows": 0}

        rows: List[Dict[str, Any]] = []
        now_iso = utc_now_iso()
        for item in data:
            as_on = item.get("date", "")
            filed = item.get("submissionDate") or item.get("broadCastDate") or ""
            rows.append({
                "symbol": sym,
                "as_on_date": pd.to_datetime(as_on, errors="coerce").strftime("%Y-%m-%d") if as_on else "",
                "filing_date": pd.to_datetime(filed, errors="coerce").strftime("%Y-%m-%d") if filed else "",
                "promoter_pct": pd.to_numeric(item.get("pr_and_prgrp"), errors="coerce"),
                "public_pct": pd.to_numeric(item.get("publicVal"), errors="coerce"),
                "employee_trusts_pct": pd.to_numeric(item.get("employeeTrusts"), errors="coerce"),
                "xbrl_url": item.get("xbrl", ""),
                "source": "NSE_SHAREHOLDING_XBRL",
                "extraction_timestamp": now_iso,
            })

        df = pd.DataFrame(rows).sort_values("as_on_date").reset_index(drop=True)
        df["promoter_change_qoq_pct"] = df["promoter_pct"].diff(1)
        df["promoter_change_4q_pct"] = df["promoter_pct"].diff(4)
        df["promoter_change_8q_pct"] = df["promoter_pct"].diff(8)
        df["public_change_qoq_pct"] = df["public_pct"].diff(1)
        df["public_change_4q_pct"] = df["public_pct"].diff(4)
        df["public_change_8q_pct"] = df["public_pct"].diff(8)
        df.to_csv(norm_csv, index=False)

        log_download("shareholding", sym, "NSE_SHAREHOLDING_XBRL", "SUCCESS", len(df), str(norm_csv))
        time.sleep(0.7)
        return {"symbol": sym, "status": "SUCCESS", "rows": len(df)}
    except Exception as e:
        log_error("shareholding", sym, "NSE_SHAREHOLDING_XBRL", "EXCEPTION", str(e))
        return {"symbol": sym, "status": "FAILED", "error": str(e)}


def extract_symbol_insider_and_sast(
    symbol: str,
    sess: Optional[requests.Session] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Download NSE PIT insider trades and SAST Reg 29 disclosures, preserving transaction vs disclosure dates."""
    ensure_directories()
    sym = symbol.strip().upper()
    pit_json = RAW_INSIDER_DIR / f"{sym}_pit.json"
    sast_json = RAW_INSIDER_DIR / f"{sym}_sast.json"
    events_csv = RAW_INSIDER_DIR / f"{sym}_events.csv"

    if not force and events_csv.exists() and events_csv.stat().st_size > 30:
        return {"symbol": sym, "status": "SKIPPED_EXISTING"}

    if sess is None:
        sess = _nse_session()

    events: List[Dict[str, Any]] = []
    now_iso = utc_now_iso()

    # 1. PIT Insider Trades
    try:
        r_pit = sess.get(
            f"https://www.nseindia.com/api/corporates-pit?index=equities&symbol={quote(sym, safe='')}",
            timeout=12,
            headers={**DEFAULT_HEADERS, "Referer": "https://www.nseindia.com/"},
        )
        if r_pit.status_code == 200:
            payload = r_pit.json()
            pit_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            records = payload.get("data", []) if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
            for rec in records:
                events.append({
                    "symbol": sym,
                    "disclosure_type": "PIT_INSIDER",
                    "transaction_date": rec.get("acqfromDt") or rec.get("tdpTransactionDate") or "",
                    "disclosure_date": rec.get("date") or rec.get("intimDt") or "",
                    "acquirer_name": rec.get("acqName", ""),
                    "person_category": rec.get("personCategory", ""),
                    "transaction_type": rec.get("tdpTransactionType", ""),
                    "quantity": pd.to_numeric(rec.get("secAcq"), errors="coerce"),
                    "value_inr": pd.to_numeric(rec.get("secVal"), errors="coerce"),
                    "after_pct": pd.to_numeric(rec.get("afterAcqSharesPer"), errors="coerce"),
                    "source": "NSE_PIT",
                    "extraction_timestamp": now_iso,
                })
            log_download("insider_pit", sym, "NSE_PIT", "SUCCESS", len(records), str(pit_json))
    except Exception as e:
        log_error("insider_pit", sym, "NSE_PIT", "EXCEPTION", str(e))

    time.sleep(0.7)

    # 2. SAST Reg 29 Disclosures
    try:
        r_sast = sess.get(
            f"https://www.nseindia.com/api/corporate-sast-reg29?index=equities&symbol={quote(sym, safe='')}",
            timeout=12,
            headers={**DEFAULT_HEADERS, "Referer": "https://www.nseindia.com/"},
        )
        if r_sast.status_code == 200:
            payload = r_sast.json()
            sast_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            records = payload.get("data", []) if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
            for rec in records:
                events.append({
                    "symbol": sym,
                    "disclosure_type": "SAST_REG29",
                    "transaction_date": rec.get("acqDate") or rec.get("dateOfAcq") or "",
                    "disclosure_date": rec.get("time") or rec.get("broadCastDate") or "",
                    "acquirer_name": rec.get("acquirerName", ""),
                    "person_category": rec.get("promoterType", ""),
                    "transaction_type": rec.get("acquisitionMode") or rec.get("type", ""),
                    "quantity": pd.to_numeric(rec.get("noOfShareAcq") or rec.get("totalShareAcq"), errors="coerce"),
                    "value_inr": pd.NA,
                    "after_pct": pd.to_numeric(rec.get("afterAcqPer"), errors="coerce"),
                    "source": "NSE_SAST_REG29",
                    "extraction_timestamp": now_iso,
                })
            log_download("sast_reg29", sym, "NSE_SAST_REG29", "SUCCESS", len(records), str(sast_json))
    except Exception as e:
        log_error("sast_reg29", sym, "NSE_SAST_REG29", "EXCEPTION", str(e))

    if events:
        pd.DataFrame(events).to_csv(events_csv, index=False)
    return {"symbol": sym, "status": "SUCCESS", "events": len(events)}
