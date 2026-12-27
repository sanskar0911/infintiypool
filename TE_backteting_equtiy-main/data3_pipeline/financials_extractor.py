"""Stage E: Financial statement & NSE XBRL/filing metadata extractor (Income, Balance Sheet, Cash Flow)."""

from __future__ import annotations

import json
import time
from urllib.parse import quote
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import requests
import yfinance as yf

from data3_pipeline.config import (
    DEFAULT_HEADERS,
    PROC_FUND_DIR,
    RAW_BALANCE_DIR,
    RAW_CASHFLOW_DIR,
    RAW_INCOME_DIR,
    ensure_directories,
    log_download,
    log_error,
    utc_now_iso,
)

# Mapping of normalized field names -> yfinance row label candidates
INCOME_MAP = {
    "total_revenue": ["Total Revenue", "Operating Revenue"],
    "operating_revenue": ["Operating Revenue", "Total Revenue"],
    "other_income": ["Other Income Expense", "Other Non Operating Income Expenses"],
    "operating_expenses": ["Operating Expense", "Total Expenses"],
    "employee_expenses": ["Salaries And Wages"],
    "depreciation": ["Depreciation And Amortization In Income Statement", "Reconciled Depreciation"],
    "interest_expense": ["Interest Expense", "Interest Expense Non Operating"],
    "ebit": ["EBIT", "Operating Income"],
    "ebitda": ["EBITDA", "Normalized EBITDA"],
    "profit_before_tax": ["Pretax Income"],
    "tax_expense": ["Tax Provision"],
    "net_profit": ["Net Income", "Net Income Common Stockholders"],
    "basic_eps": ["Basic EPS"],
    "diluted_eps": ["Diluted EPS"],
    "shares_basic": ["Basic Average Shares"],
    "shares_diluted": ["Diluted Average Shares"],
}

BALANCE_MAP = {
    "total_assets": ["Total Assets"],
    "current_assets": ["Current Assets"],
    "non_current_assets": ["Total Non Current Assets"],
    "fixed_assets": ["Net PPE", "Properties"],
    "trade_receivables": ["Accounts Receivable", "Receivables"],
    "inventories": ["Inventory"],
    "cash_and_equivalents": ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"],
    "total_liabilities": ["Total Liabilities Net Minority Interest"],
    "current_liabilities": ["Current Liabilities"],
    "non_current_liabilities": ["Total Non Current Liabilities Net Minority Interest"],
    "trade_payables": ["Accounts Payable", "Payables"],
    "total_debt": ["Total Debt"],
    "long_term_debt": ["Long Term Debt"],
    "short_term_debt": ["Current Debt"],
    "shareholders_equity": ["Stockholders Equity", "Total Equity Gross Minority Interest"],
    "equity_share_capital": ["Common Stock", "Share Capital"],
    "retained_earnings_reserves": ["Retained Earnings"],
    "minority_interest": ["Minority Interest"],
    "ordinary_shares_number": ["Ordinary Shares Number", "Share Issued"],
}

CASHFLOW_MAP = {
    "cfo": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
    "cfi": ["Investing Cash Flow", "Cash Flow From Continuing Investing Activities"],
    "cff": ["Financing Cash Flow", "Cash Flow From Continuing Financing Activities"],
    "capex": ["Capital Expenditure"],
    "free_cash_flow": ["Free Cash Flow"],
    "dividends_paid": ["Cash Dividends Paid", "Common Stock Dividend Paid"],
    "net_cash_flow": ["Changes In Cash"],
    "cash_begin": ["Beginning Cash Position"],
    "cash_end": ["End Cash Position"],
}


def _nse_session(timeout: int = 12) -> requests.Session:
    sess = requests.Session()
    sess.headers.update(DEFAULT_HEADERS)
    try:
        sess.get("https://www.nseindia.com", timeout=timeout)
        time.sleep(0.8)
    except Exception:
        pass
    return sess


def fetch_nse_filing_metadata(symbol: str, sess: Optional[requests.Session] = None, force: bool = False) -> List[Dict[str, Any]]:
    """
    Fetch official NSE Quarterly, Annual, and Integrated financial result filings for a symbol.
    Preserves period_end, filing_date, broadcast/publication_date, consolidation basis, and XBRL URL.
    """
    ensure_directories()
    sym = symbol.strip().upper()
    meta_json = RAW_INCOME_DIR / f"{sym}_nse_filings_full.json"
    if not force and meta_json.exists() and meta_json.stat().st_size > 10:
        try:
            return json.loads(meta_json.read_text(encoding="utf-8"))
        except Exception:
            pass

    if sess is None:
        sess = _nse_session()

    hdr = {**DEFAULT_HEADERS, "Referer": "https://www.nseindia.com/"}
    endpoints = [
        ("Quarterly", f"https://www.nseindia.com/api/corporates-financial-results?index=equities&symbol={quote(sym, safe='')}&period=Quarterly"),
        ("Annual", f"https://www.nseindia.com/api/corporates-financial-results?index=equities&symbol={quote(sym, safe='')}&period=Annual"),
        ("Integrated", f"https://www.nseindia.com/api/integrated-filing-results?index=equities&symbol={quote(sym, safe='')}"),
    ]
    combined: List[Dict[str, Any]] = []
    for label, url in endpoints:
        try:
            r = sess.get(url, timeout=12, headers=hdr)
            if r.status_code == 200:
                d = r.json()
                recs = d.get("data", []) if isinstance(d, dict) else (d if isinstance(d, list) else [])
                for rec in recs:
                    if isinstance(rec, dict):
                        rec["_nse_endpoint"] = label
                        combined.append(rec)
            else:
                log_error("financial_filings_meta", sym, f"NSE_{label}", f"HTTP_{r.status_code}", "Failed NSE filings fetch")
        except Exception as e:
            log_error("financial_filings_meta", sym, f"NSE_{label}", "EXCEPTION", str(e))
        time.sleep(0.35)

    if combined:
        meta_json.write_text(json.dumps(combined, indent=2), encoding="utf-8")
        log_download("financial_filings_meta", sym, "NSE_CORP_FILINGS_XBRL", "SUCCESS", len(combined), str(meta_json))
    return combined


def _extract_stmt_rows(
    df_stmt: Optional[pd.DataFrame],
    field_map: Dict[str, List[str]],
    symbol: str,
    period_type: str,
    statement_type: str,
    filing_dates_by_period: Dict[str, str],
    scale_to_cr: float = 1e-7,
) -> List[Dict[str, Any]]:
    """Convert a yfinance statement DataFrame into normalized point-in-time rows (INR Crores, except EPS/shares)."""
    if df_stmt is None or df_stmt.empty:
        return []

    rows: List[Dict[str, Any]] = []
    now_iso = utc_now_iso()
    for col_dt in df_stmt.columns:
        period_end = pd.to_datetime(col_dt).strftime("%Y-%m-%d")
        # Look up actual NSE filing/broadcast date if available; otherwise leave blank (never backdate)
        meta_match = filing_dates_by_period.get(period_end, {})
        pub_date = meta_match.get("publication_date", "") if isinstance(meta_match, dict) else str(meta_match or "")
        filing_date = meta_match.get("filing_date", "") if isinstance(meta_match, dict) else ""
        source_url = meta_match.get("source_url", "") if isinstance(meta_match, dict) else ""
        rec: Dict[str, Any] = {
            "symbol": symbol,
            "period_end": period_end,
            "filing_date": filing_date,
            "publication_date": pub_date,
            "source_url": source_url,
            "period_type": period_type,
            "statement_type": statement_type,
            "unit": "INR_Crores",
            "currency": "INR",
            "source": "YFINANCE_NS+NSE_FILING_META",
            "extraction_timestamp": now_iso,
        }
        for norm_key, candidates in field_map.items():
            val = pd.NA
            for cand in candidates:
                if cand in df_stmt.index:
                    raw_v = df_stmt.loc[cand, col_dt]
                    if pd.notna(raw_v):
                        num = float(raw_v)
                        if norm_key in ("basic_eps", "diluted_eps", "shares_basic", "shares_diluted", "ordinary_shares_number"):
                            val = num
                        else:
                            val = round(num * scale_to_cr, 4)
                        break
            rec[norm_key] = val
        rows.append(rec)
    return rows


def extract_symbol_financials(symbol: str, sess: Optional[requests.Session] = None, force: bool = False) -> Dict[str, int]:
    """Extract annual & quarterly Income Statement, Balance Sheet, Cash Flow for a symbol."""
    ensure_directories()
    sym = symbol.strip().upper()

    raw_inc_csv = RAW_INCOME_DIR / f"{sym}_yfinance.csv"
    raw_bs_csv = RAW_BALANCE_DIR / f"{sym}_yfinance.csv"
    raw_cf_csv = RAW_CASHFLOW_DIR / f"{sym}_yfinance.csv"
    norm_csv = PROC_FUND_DIR / f"{sym}_statements.csv"

    if not force and norm_csv.exists() and norm_csv.stat().st_size > 100:
        return {"symbol": sym, "status": "SKIPPED_EXISTING", "rows": 0}

    filings = fetch_nse_filing_metadata(sym, sess=sess, force=force)
    # Map NSE period_end -> earliest verified broadCastDate / filingDate + XBRL URL
    filing_dates: Dict[str, Dict[str, str]] = {}
    for f in filings:
        to_dt = f.get("toDate") or f.get("qe_Date")
        pub_dt = f.get("broadCastDate") or f.get("broadcast_Date") or f.get("filingDate")
        fil_dt = f.get("filingDate") or pub_dt
        xbrl_url = f.get("xbrl") or ""
        if isinstance(xbrl_url, str) and xbrl_url.endswith("/-"):
            xbrl_url = ""
        if to_dt and pub_dt:
            try:
                p_end = pd.to_datetime(to_dt, dayfirst=True).strftime("%Y-%m-%d")
                p_pub = pd.to_datetime(pub_dt, dayfirst=True).strftime("%Y-%m-%d")
                p_fil = pd.to_datetime(fil_dt, dayfirst=True).strftime("%Y-%m-%d") if fil_dt else p_pub
                if p_pub < p_end:
                    continue
                if p_end not in filing_dates or p_pub < filing_dates[p_end]["publication_date"]:
                    filing_dates[p_end] = {
                        "publication_date": p_pub,
                        "filing_date": p_fil,
                        "source_url": xbrl_url,
                    }
            except Exception:
                pass

    try:
        t = yf.Ticker(f"{sym}.NS")
        inc_a = t.income_stmt
        inc_q = t.quarterly_income_stmt
        bs_a = t.balance_sheet
        bs_q = t.quarterly_balance_sheet
        cf_a = t.cashflow
        cf_q = t.quarterly_cashflow

        # Save raw statement CSVs separately
        if inc_a is not None and not inc_a.empty:
            inc_a.to_csv(raw_inc_csv)
            log_download("income_statement", sym, "YFINANCE_NS", "SUCCESS", inc_a.shape[1], str(raw_inc_csv))
        if bs_a is not None and not bs_a.empty:
            bs_a.to_csv(raw_bs_csv)
            log_download("balance_sheet", sym, "YFINANCE_NS", "SUCCESS", bs_a.shape[1], str(raw_bs_csv))
        if cf_a is not None and not cf_a.empty:
            cf_a.to_csv(raw_cf_csv)
            log_download("cash_flow", sym, "YFINANCE_NS", "SUCCESS", cf_a.shape[1], str(raw_cf_csv))

        all_rows: List[Dict[str, Any]] = []
        all_rows.extend(_extract_stmt_rows(inc_a, INCOME_MAP, sym, "annual", "consolidated", filing_dates))
        all_rows.extend(_extract_stmt_rows(inc_q, INCOME_MAP, sym, "quarterly", "consolidated", filing_dates))
        all_rows.extend(_extract_stmt_rows(bs_a, BALANCE_MAP, sym, "annual", "consolidated", filing_dates))
        all_rows.extend(_extract_stmt_rows(bs_q, BALANCE_MAP, sym, "quarterly", "consolidated", filing_dates))
        all_rows.extend(_extract_stmt_rows(cf_a, CASHFLOW_MAP, sym, "annual", "consolidated", filing_dates))
        all_rows.extend(_extract_stmt_rows(cf_q, CASHFLOW_MAP, sym, "quarterly", "consolidated", filing_dates))

        if all_rows:
            df_all = pd.DataFrame(all_rows)
            # Merge rows sharing (symbol, period_end, period_type, statement_type)
            key_cols = ["symbol", "period_end", "period_type", "statement_type"]
            df_merged = df_all.groupby(key_cols, as_index=False).first()
            df_merged.to_csv(norm_csv, index=False)
            return {"symbol": sym, "status": "SUCCESS", "rows": len(df_merged)}
        return {"symbol": sym, "status": "EMPTY", "rows": 0}
    except Exception as e:
        log_error("financials", sym, "YFINANCE_NS", "EXCEPTION", str(e))
        return {"symbol": sym, "status": "FAILED", "rows": 0, "error": str(e)}
