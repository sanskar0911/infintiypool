"""Task 2: Resumable Historical NSE XBRL Financial Statement Extraction Pipeline."""

from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import requests

from data3_pipeline.config import (
    DEFAULT_HEADERS,
    METADATA_DIR,
    PROC_FUND_DIR,
    RAW_INCOME_DIR,
    ensure_directories,
    load_nifty50_symbols,
    log_download,
    log_error,
    utc_now_iso,
)

XBRL_RAW_DIR = RAW_INCOME_DIR / "xbrl"

# Concept tag mapping (local XML tag name -> normalized column name)
XBRL_CONCEPT_MAP: Dict[str, List[str]] = {
    # Income Statement
    "operating_revenue": ["RevenueFromOperations", "InterestEarned", "TotalRevenueFromOperations"],
    "other_income": ["OtherIncome"],
    "total_revenue": ["Income", "TotalIncome", "TotalRevenue"],
    "cost_of_materials_consumed": ["CostOfMaterialsConsumed"],
    "purchase_of_traded_goods": ["PurchasesOfStockInTrade"],
    "stock_adjustments": ["ChangesInInventoriesOfFinishedGoodsWorkInProgressAndStockInTrade"],
    "employee_expenses": ["EmployeeBenefitExpense", "PaymentsToAndProvisionsForEmployees"],
    "interest_expense": ["FinanceCosts", "InterestExpended"],
    "depreciation": ["DepreciationDepletionAndAmortisationExpense", "DepreciationAndAmortisationExpense"],
    "other_expenses": ["OtherExpenses", "OtherOperatingExpenses"],
    "total_expenses": ["Expenses", "TotalExpenses", "ExpenditureExcludingProvisionsAndContingencies"],
    "profit_before_exceptional_tax": ["ProfitBeforeExceptionalItemsAndTax"],
    "exceptional_items": ["ExceptionalItemsBeforeTax", "ExceptionalItems"],
    "profit_before_tax": ["ProfitBeforeTax", "ProfitLossFromOrdinaryActivitiesBeforeTax"],
    "current_tax": ["CurrentTax"],
    "deferred_tax": ["DeferredTax"],
    "tax_expense": ["TaxExpense", "TotalTaxExpense"],
    "net_profit": [
        "ProfitLossForPeriod",
        "ProfitOrLossForThePeriod",
        "NetProfitLossForThePeriod",
        "ProfitLossForThePeriodFromContinuingOperations",
    ],
    "profit_continuing_ops": ["ProfitLossForPeriodFromContinuingOperations", "ProfitLossFromContinuingOperations"],
    "profit_discontinuing_ops": ["ProfitLossFromDiscontinuedOperationsAfterTax", "ProfitLossFromDiscontinuedOperationsBeforeTax"],
    "minority_interest_income": ["ProfitOrLossAttributableToNonControllingInterests"],
    "share_of_pl_associates": ["ShareOfProfitLossOfAssociatesAndJointVenturesAccountedForUsingEquityMethod"],
    "basic_eps": [
        "BasicEarningsLossPerShareFromContinuingAndDiscontinuedOperations",
        "BasicEarningsLossPerShareFromContinuingOperations",
        "BasicEarningsPerShareBeforeExtraordinaryItems",
    ],
    "diluted_eps": [
        "DilutedEarningsLossPerShareFromContinuingAndDiscontinuedOperations",
        "DilutedEarningsLossPerShareFromContinuingOperations",
        "DilutedEarningsPerShareBeforeExtraordinaryItems",
    ],
    "paid_up_equity_capital": ["PaidUpValueOfEquityShareCapital", "EquityShareCapital"],
    "face_value": ["FaceValueOfEquityShareCapital"],
    # Balance Sheet
    "total_assets": ["Assets", "TotalAssets"],
    "current_assets": ["CurrentAssets", "TotalCurrentAssets"],
    "non_current_assets": ["NoncurrentAssets", "TotalNoncurrentAssets"],
    "fixed_assets": ["PropertyPlantAndEquipment", "FixedAssets"],
    "capital_work_in_progress": ["CapitalWorkInProgress"],
    "intangible_assets": ["OtherIntangibleAssets", "IntangibleAssets"],
    "inventories": ["Inventories"],
    "trade_receivables": ["TradeReceivablesCurrent", "TradeReceivables"],
    "cash_and_equivalents": ["CashAndCashEquivalents"],
    "total_equity": ["Equity", "TotalEquity", "EquityAttributableToOwnersOfParent"],
    "reserves_and_surplus": ["OtherEquity", "ReservesExcludingRevaluationReserve"],
    "total_liabilities": ["Liabilities", "TotalLiabilities"],
    "current_liabilities": ["CurrentLiabilities", "TotalCurrentLiabilities"],
    "non_current_liabilities": ["NoncurrentLiabilities", "TotalNoncurrentLiabilities"],
    "trade_payables": ["TradePayablesCurrent", "TradePayables"],
    "long_term_debt": ["BorrowingsNoncurrent", "LongTermBorrowings"],
    "short_term_debt": ["BorrowingsCurrent", "ShortTermBorrowings"],
    "deferred_tax_liabilities": ["DeferredTaxLiabilitiesNet"],
    # Cash Flow
    "cfo": ["CashFlowsFromUsedInOperatingActivities"],
    "cfi": ["CashFlowsFromUsedInInvestingActivities"],
    "cff": ["CashFlowsFromUsedInFinancingActivities"],
    "capex": ["PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities", "PurchaseOfPropertyPlantAndEquipment"],
    "dividends_paid": ["DividendsPaidClassifiedAsFinancingActivities"],
    "net_cash_flow": ["IncreaseDecreaseInCashAndCashEquivalents"],
    "cash_begin": ["CashAndCashEquivalentsCashFlowStatementOpening", "CashAndCashEquivalentsAtBeginningOfPeriod"],
    "cash_end": ["CashAndCashEquivalentsCashFlowStatementClosing", "CashAndCashEquivalentsAtEndOfPeriod"],
}

PER_SHARE_FIELDS = {"basic_eps", "diluted_eps", "face_value"}


def parse_financial_xbrl_xml(xml_bytes: bytes) -> Dict[str, Any]:
    """
    Parse an NSE IndAS / Banking financial result XBRL XML document.
    Extracts normalized fields in INR Crores (except per-share fields in INR).
    Never fabricates missing values.
    """
    root = ET.fromstring(xml_bytes)

    # Collect all text values by local tag name (preferring primary context OneD / MainI / current period)
    tag_vals: Dict[str, List[tuple]] = {}
    for el in root:
        if el.text is None or not el.text.strip():
            continue
        local = el.tag.split("}")[-1]
        ctx = el.attrib.get("contextRef", "")
        dec = el.attrib.get("decimals", "")
        tag_vals.setdefault(local, []).append((ctx, dec, el.text.strip()))

    def _pick_num(candidates: List[str], is_per_share: bool = False) -> Optional[float]:
        for tag in candidates:
            entries = tag_vals.get(tag)
            if not entries:
                continue
            # Prefer OneD / FourD / OneI contexts over prior-period contexts
            entries_sorted = sorted(
                entries,
                key=lambda x: (0 if any(k in x[0] for k in ("OneD", "FourD", "OneI", "Main")) else 1, len(x[0])),
            )
            for ctx, dec, raw_txt in entries_sorted:
                try:
                    val = float(raw_txt.replace(",", ""))
                    if not is_per_share:
                        # NSE XBRL monetary values are reported in absolute INR (scale 1e-7 -> INR Crores)
                        val = round(val * 1e-7, 4)
                    return val
                except ValueError:
                    continue
        return None

    out: Dict[str, Any] = {}
    for norm_key, cands in XBRL_CONCEPT_MAP.items():
        out[norm_key] = _pick_num(cands, is_per_share=(norm_key in PER_SHARE_FIELDS))

    # Derive total_debt and free_cash_flow only when underlying inputs exist
    ltd, std = out.get("long_term_debt"), out.get("short_term_debt")
    if ltd is not None or std is not None:
        out["total_debt"] = round((ltd or 0.0) + (std or 0.0), 4)
    else:
        out["total_debt"] = None

    cfo, capex = out.get("cfo"), out.get("capex")
    if cfo is not None and capex is not None:
        out["free_cash_flow"] = round(cfo - abs(capex), 4)
    else:
        out["free_cash_flow"] = None

    pbt, intr, dep = out.get("profit_before_tax"), out.get("interest_expense"), out.get("depreciation")
    if pbt is not None and intr is not None:
        out["ebit"] = round(pbt + abs(intr), 4)
        if dep is not None:
            out["ebitda"] = round(out["ebit"] + abs(dep), 4)
        else:
            out["ebitda"] = None
    else:
        out["ebit"] = None
        out["ebitda"] = None

    return out


def extract_symbol_xbrl_financials(
    symbol: str,
    sess: Optional[requests.Session] = None,
    max_annual: Optional[int] = None,
    max_quarterly: Optional[int] = 16,
    delay_sec: float = 0.15,
) -> Dict[str, Any]:
    """
    Download and parse official NSE XBRL financial filings for a symbol.
    Preserves raw XMLs untouched, separates standalone vs consolidated and annual vs quarterly,
    handles duplicates/revisions by keeping latest seqNumber/broadcastDate.
    """
    ensure_directories()
    sym = symbol.strip().upper()
    meta_json = RAW_INCOME_DIR / f"{sym}_nse_filings_full.json"
    if not meta_json.exists():
        return {"symbol": sym, "status": "MISSING_FILINGS_META", "xbrl_parsed": 0}

    filings = json.loads(meta_json.read_text(encoding="utf-8"))
    sym_xbrl_dir = XBRL_RAW_DIR / sym
    sym_xbrl_dir.mkdir(parents=True, exist_ok=True)

    # Filter & deduplicate XBRL filings (prioritizing 2015-2026)
    candidates: List[Dict[str, Any]] = []
    for f in filings:
        url = str(f.get("xbrl") or "").strip()
        if not url.endswith(".xml"):
            continue
        to_dt = f.get("toDate") or f.get("qe_Date")
        pub_dt = f.get("broadCastDate") or f.get("broadcast_Date") or f.get("filingDate")
        fil_dt = f.get("filingDate") or pub_dt
        if not to_dt:
            continue
        try:
            p_end = pd.to_datetime(to_dt, dayfirst=True).strftime("%Y-%m-%d")
        except Exception:
            continue
        if p_end < "2015-01-01":
            continue
        p_pub = ""
        p_fil = ""
        if pub_dt:
            try:
                p_pub = pd.to_datetime(pub_dt, dayfirst=True).strftime("%Y-%m-%d")
            except Exception:
                pass
        if fil_dt:
            try:
                p_fil = pd.to_datetime(fil_dt, dayfirst=True).strftime("%Y-%m-%d")
            except Exception:
                pass

        ep = str(f.get("_nse_endpoint") or "")
        period_type = "annual" if ep == "Annual" else "quarterly"
        cons_raw = str(f.get("consolidated") or "").strip().lower()
        stmt_type = "consolidated" if cons_raw == "consolidated" else "standalone"
        seq = str(f.get("seqNumber") or "")
        candidates.append({
            "period_end": p_end,
            "filing_date": p_fil,
            "publication_date": p_pub,
            "period_type": period_type,
            "statement_type": stmt_type,
            "revision_seq": seq,
            "source_url": url,
        })

    # Deduplicate by (period_end, period_type, statement_type) keeping latest publication_date/revision_seq
    dedup: Dict[tuple, Dict[str, Any]] = {}
    for c in candidates:
        key = (c["period_end"], c["period_type"], c["statement_type"])
        if key not in dedup or (c["publication_date"], c["revision_seq"]) > (dedup[key]["publication_date"], dedup[key]["revision_seq"]):
            dedup[key] = c

    ann_list = sorted([v for v in dedup.values() if v["period_type"] == "annual"], key=lambda x: x["period_end"], reverse=True)
    qtr_list = sorted([v for v in dedup.values() if v["period_type"] == "quarterly"], key=lambda x: x["period_end"], reverse=True)
    if max_annual is not None:
        ann_list = ann_list[:max_annual]
    if max_quarterly is not None:
        qtr_list = qtr_list[:max_quarterly]

    selected = ann_list + qtr_list
    if sess is None:
        sess = requests.Session()
        sess.headers.update(DEFAULT_HEADERS)

    hdr = {**DEFAULT_HEADERS, "Referer": "https://www.nseindia.com/"}
    rows: List[Dict[str, Any]] = []
    downloaded_new = 0
    reused = 0
    failed = 0
    now_iso = utc_now_iso()

    for item in selected:
        fname = item["source_url"].split("/")[-1]
        raw_fp = sym_xbrl_dir / fname
        xml_bytes: Optional[bytes] = None

        if raw_fp.exists() and raw_fp.stat().st_size > 200:
            xml_bytes = raw_fp.read_bytes()
            reused += 1
        else:
            try:
                r = sess.get(item["source_url"], timeout=15, headers=hdr)
                if r.status_code == 200 and b"<" in r.content[:200]:
                    raw_fp.write_bytes(r.content)
                    xml_bytes = r.content
                    downloaded_new += 1
                else:
                    failed += 1
                    log_error("xbrl_financial", sym, "NSE_XBRL", f"HTTP_{r.status_code}", item["source_url"])
            except Exception as e:
                failed += 1
                log_error("xbrl_financial", sym, "NSE_XBRL", "EXCEPTION", f"{item['source_url']}: {e}")
            time.sleep(delay_sec)

        if xml_bytes:
            try:
                parsed = parse_financial_xbrl_xml(xml_bytes)
                rows.append({
                    "symbol": sym,
                    "period_end": item["period_end"],
                    "filing_date": item["filing_date"],
                    "publication_date": item["publication_date"],
                    "period_type": item["period_type"],
                    "statement_type": item["statement_type"],
                    "revision_seq": item["revision_seq"],
                    "unit": "INR_Crores",
                    "currency": "INR",
                    "source": "NSE_CORP_FILINGS_XBRL",
                    "source_url": item["source_url"],
                    "raw_xbrl_file": f"data3/raw/income_statement/xbrl/{sym}/{fname}",
                    "extraction_timestamp": now_iso,
                    **parsed,
                })
            except Exception as e:
                failed += 1
                log_error("xbrl_financial_parse", sym, "NSE_XBRL", "PARSE_ERROR", f"{fname}: {e}")

    out_csv = PROC_FUND_DIR / f"{sym}_xbrl_statements.csv"
    if rows:
        df_out = pd.DataFrame(rows).sort_values(["period_type", "statement_type", "period_end"]).reset_index(drop=True)
        df_out.to_csv(out_csv, index=False)
        log_download("xbrl_financial", sym, "NSE_CORP_FILINGS_XBRL", "SUCCESS", len(df_out), str(out_csv))

    return {
        "symbol": sym,
        "selected": len(selected),
        "parsed": len(rows),
        "downloaded_new": downloaded_new,
        "reused": reused,
        "failed": failed,
        "annual_rows": sum(1 for r in rows if r["period_type"] == "annual"),
        "quarterly_rows": sum(1 for r in rows if r["period_type"] == "quarterly"),
        "consolidated_rows": sum(1 for r in rows if r["statement_type"] == "consolidated"),
        "standalone_rows": sum(1 for r in rows if r["statement_type"] == "standalone"),
    }


def run_nifty50_xbrl_extraction(max_annual: Optional[int] = None, max_quarterly: Optional[int] = 16) -> Dict[str, Any]:
    """Run resumable NSE XBRL financial extraction across all 50 NIFTY 50 symbols."""
    syms = load_nifty50_symbols()
    sess = requests.Session()
    sess.headers.update(DEFAULT_HEADERS)
    report_rows: List[Dict[str, Any]] = []

    for i, sym in enumerate(syms, start=1):
        res = extract_symbol_xbrl_financials(sym, sess=sess, max_annual=max_annual, max_quarterly=max_quarterly)
        report_rows.append(res)
        if i % 10 == 0 or i == len(syms):
            print(f"[XBRL Financial {i}/{len(syms)}] {sym}: parsed={res.get('parsed')} (ann={res.get('annual_rows')}, qtr={res.get('quarterly_rows')})", flush=True)

    rep_df = pd.DataFrame(report_rows)
    rep_df.to_csv(METADATA_DIR / "xbrl_extraction_coverage_report.csv", index=False)
    return {
        "symbols_processed": len(rep_df),
        "total_xbrl_parsed": int(rep_df["parsed"].sum()),
        "total_annual_rows": int(rep_df["annual_rows"].sum()),
        "total_quarterly_rows": int(rep_df["quarterly_rows"].sum()),
        "total_consolidated_rows": int(rep_df["consolidated_rows"].sum()),
        "total_standalone_rows": int(rep_df["standalone_rows"].sum()),
        "total_failed": int(rep_df["failed"].sum()),
    }


if __name__ == "__main__":
    print(run_nifty50_xbrl_extraction())
