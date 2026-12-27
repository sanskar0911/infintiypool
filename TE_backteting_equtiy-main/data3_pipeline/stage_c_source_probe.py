"""Stage C: Polite probe of free official NSE/BSE and public fallback data sources."""

from __future__ import annotations

import time
from typing import Any, Dict, List
import requests
import yfinance as yf

from data3_pipeline.config import DEFAULT_HEADERS, log_download, log_error


def probe_nse_session(timeout: int = 12) -> Dict[str, Any]:
    """Establish a polite NSE session via homepage and test public JSON endpoints."""
    sess = requests.Session()
    sess.headers.update(DEFAULT_HEADERS)
    results: Dict[str, Any] = {"session_cookie": False, "endpoints": {}}

    try:
        r0 = sess.get("https://www.nseindia.com", timeout=timeout)
        results["homepage_status"] = r0.status_code
        results["session_cookie"] = len(sess.cookies) > 0
        time.sleep(1.0)
    except Exception as e:
        results["homepage_error"] = str(e)
        return results

    test_urls = {
        "financial_results": "https://www.nseindia.com/api/corporates-financial-results?index=equities&symbol=RELIANCE",
        "shareholding": "https://www.nseindia.com/api/corporate-share-holdings-master?index=equities&symbol=RELIANCE",
        "insider_pit": "https://www.nseindia.com/api/corporates-pit?index=equities&symbol=RELIANCE",
        "sast_reg29": "https://www.nseindia.com/api/corporate-sast-reg29?index=equities&symbol=RELIANCE",
        "corporate_actions": "https://www.nseindia.com/api/corporates-corporateActions?index=equities&symbol=RELIANCE",
        "udiff_bhavcopy_sample": "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_20261202_F_0000.csv.zip",
        "sec_bhavdata_sample": "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_02122026.csv",
    }

    for name, url in test_urls.items():
        try:
            r = sess.get(url, timeout=timeout, headers={**DEFAULT_HEADERS, "Referer": "https://www.nseindia.com/"})
            ct = r.headers.get("Content-Type", "")
            info: Dict[str, Any] = {"status": r.status_code, "content_type": ct, "bytes": len(r.content)}
            if r.status_code == 200 and "json" in ct.lower():
                data = r.json()
                info["records"] = len(data) if isinstance(data, list) else len(data.keys()) if isinstance(data, dict) else 0
            results["endpoints"][name] = info
        except Exception as e:
            results["endpoints"][name] = {"status": "ERROR", "error": str(e)}
        time.sleep(0.8)

    return results


def probe_screener_and_bse(timeout: int = 12) -> Dict[str, Any]:
    """Probe BSE public API and Screener.in."""
    out: Dict[str, Any] = {}
    try:
        r_bse = requests.get(
            "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w?Group=&Scripcode=&industry=&segment=Equity&status=Active",
            headers={**DEFAULT_HEADERS, "Referer": "https://www.bseindia.com/"},
            timeout=timeout,
        )
        out["bse_scrip_list"] = {"status": r_bse.status_code, "bytes": len(r_bse.content)}
    except Exception as e:
        out["bse_scrip_list"] = {"status": "ERROR", "error": str(e)}

    try:
        r_scr = requests.get(
            "https://www.screener.in/company/RELIANCE/consolidated/",
            headers=DEFAULT_HEADERS,
            timeout=timeout,
        )
        out["screener_reliance"] = {"status": r_scr.status_code, "bytes": len(r_scr.content)}
    except Exception as e:
        out["screener_reliance"] = {"status": "ERROR", "error": str(e)}
    return out


def probe_yfinance(symbols: List[str] = ("RELIANCE", "TCS", "INFY")) -> Dict[str, Any]:
    """Probe yfinance for historical OHLCV, corporate actions, and financial statements."""
    out: Dict[str, Any] = {}
    for sym in symbols:
        try:
            t = yf.Ticker(f"{sym}.NS")
            hist = t.history(period="1mo", auto_adjust=False)
            inc = t.income_stmt
            bs = t.balance_sheet
            cf = t.cashflow
            out[sym] = {
                "ohlcv_rows_1mo": int(len(hist)),
                "income_stmt_cols": int(inc.shape[1]) if inc is not None else 0,
                "balance_sheet_cols": int(bs.shape[1]) if bs is not None else 0,
                "cashflow_cols": int(cf.shape[1]) if cf is not None else 0,
            }
        except Exception as e:
            out[sym] = {"error": str(e)}
    return out


if __name__ == "__main__":
    print("=== NSE PROBE ===")
    print(probe_nse_session())
    print("\n=== BSE & SCREENER PROBE ===")
    print(probe_screener_and_bse())
    print("\n=== YFINANCE PROBE ===")
    print(probe_yfinance())
