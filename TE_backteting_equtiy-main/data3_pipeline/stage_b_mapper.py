"""Stage B: Validate 776 approved parameters and generate all metadata & mapping CSVs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd

from data3_pipeline.config import (
    APPROVED_PARAMS_CSV,
    METADATA_DIR,
    ensure_directories,
    utc_now_iso,
)

SOURCE_REGISTRY = [
    {
        "source_id": "NSE_UDIFF_BHAVCOPY",
        "name": "NSE UDiFF Daily Bhavcopy & Sec Bhavdata Full",
        "type": "Official Exchange Archive",
        "base_url": "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip",
        "secondary_url": "https://archives.nseindia.com/products/content/sec_bhavdata_full_DDMMYYYY.csv",
        "auth_required": "No (Akamai WAF may require browser session cookies)",
        "rate_limit_policy": "Polite >= 1.0s delay; no WAF bypass",
        "coverage": "Daily EOD OHLCV, Series, ISIN, Prev Close, Last, VWAP/Avg, Trades, Delivery Qty & %",
    },
    {
        "source_id": "NSE_CORP_FILINGS_XBRL",
        "name": "NSE Corporate Financial Results & Integrated Filings (XBRL)",
        "type": "Official Exchange Filing",
        "base_url": "https://www.nseindia.com/api/corporates-financial-results?index=equities&symbol=SYMBOL",
        "secondary_url": "https://www.nseindia.com/companies-listing/corporate-filings-financial-results",
        "auth_required": "No (Session cookie from nseindia.com)",
        "rate_limit_policy": "Polite >= 1.0s delay",
        "coverage": "Quarterly & Annual Income Statement, Balance Sheet, Cash Flow, Filing/Broadcast Date",
    },
    {
        "source_id": "NSE_SHAREHOLDING_XBRL",
        "name": "NSE Corporate Shareholding Pattern (XBRL)",
        "type": "Official Exchange Filing",
        "base_url": "https://www.nseindia.com/api/corporate-share-holdings-master?index=equities&symbol=SYMBOL",
        "secondary_url": "https://www.nseindia.com/companies-listing/corporate-filings-shareholding-pattern",
        "auth_required": "No (Session cookie from nseindia.com)",
        "rate_limit_policy": "Polite >= 1.0s delay",
        "coverage": "Quarterly Promoter, Public, FII/FPI, DII, MF, Pledge % with As-On & Submission Dates",
    },
    {
        "source_id": "NSE_PIT_SAST",
        "name": "NSE Insider Trading (PIT) & SAST Disclosures",
        "type": "Official Exchange Filing",
        "base_url": "https://www.nseindia.com/api/corporates-pit?index=equities&symbol=SYMBOL",
        "secondary_url": "https://www.nseindia.com/api/corporate-sast-reg29?index=equities&symbol=SYMBOL",
        "auth_required": "No (Session cookie from nseindia.com)",
        "rate_limit_policy": "Polite >= 1.0s delay",
        "coverage": "Event-based transaction date, disclosure/broadcast date, acquirer category, qty, value",
    },
    {
        "source_id": "NSE_CORP_ACTIONS",
        "name": "NSE Corporate Actions (Splits, Bonuses, Dividends, Rights)",
        "type": "Official Exchange Filing",
        "base_url": "https://www.nseindia.com/api/corporates-corporateActions?index=equities&symbol=SYMBOL",
        "secondary_url": "https://www.nseindia.com/companies-listing/corporate-filings-actions",
        "auth_required": "No (Session cookie from nseindia.com)",
        "rate_limit_policy": "Polite >= 1.0s delay",
        "coverage": "Ex-date, Record date, Purpose (Dividend, Split, Bonus, Rights)",
    },
    {
        "source_id": "BSE_PUBLIC_API",
        "name": "BSE India Public Corporate Filings & Financial Results",
        "type": "Official Exchange Fallback",
        "base_url": "https://api.bseindia.com/BseIndiaAPI/api/ComHeadernew/w",
        "secondary_url": "https://www.bseindia.com/corporates/Comp_Resultsnew.aspx",
        "auth_required": "No",
        "rate_limit_policy": "Polite >= 1.0s delay",
        "coverage": "Fallback financial results, shareholding, corporate actions, SAST",
    },
    {
        "source_id": "YFINANCE_NS",
        "name": "Yahoo Finance (.NS) Historical OHLCV, Corporate Actions & Financial Statements",
        "type": "Free Public Aggregator Fallback",
        "base_url": "https://query1.finance.yahoo.com/v8/finance/chart/SYMBOL.NS",
        "secondary_url": "yfinance Python library",
        "auth_required": "No",
        "rate_limit_policy": "Polite >= 0.5s delay with retry backoff",
        "coverage": "Daily OHLCV (1995-present), Splits/Dividends, Annual & Quarterly Statements (last ~4-5 periods)",
    },
    {
        "source_id": "SCREENER_IN",
        "name": "Screener.in Public Consolidated/Standalone Annual & Quarterly Tables",
        "type": "Free Public Aggregator Fallback",
        "base_url": "https://www.screener.in/company/SYMBOL/consolidated/",
        "secondary_url": "https://www.screener.in/company/SYMBOL/",
        "auth_required": "No",
        "rate_limit_policy": "Polite >= 1.5s delay",
        "coverage": "10-12 years annual & quarterly P&L, Balance Sheet, Cash Flow, Shareholding (no filing timestamp)",
    },
]


def _infer_frequency(category: str, param: str) -> str:
    p = param.lower()
    if category in ("Price & Volume", "Technicals - Daily OHLC"):
        return "daily"
    if category == "Insider Trades" or "sast " in p:
        return "event-based"
    if category == "Shareholding":
        return "quarterly"
    if any(k in p for k in ("qtr", "quarter", "qoq", "ttm")):
        return "quarterly"
    if any(k in p for k in ("annual", "yr", "year", "fy", "5y", "3y", "2y", "1y")):
        return "annual"
    if category in ("Income Statement", "Balance Sheet", "Cash Flow", "Financial Ratios", "Ratios", "Scores"):
        return "annual"
    return "event-based"


def _infer_unit(category: str, param: str) -> Tuple[str, str]:
    p = param.lower()
    if "%" in param or "margin" in p or "growth" in p or "yield" in p or "ratio" in p or "roe" in p or "roce" in p or "roa" in p or "roic" in p or "nim" in p or "casa" in p or "retention" in p or "turnover" in p or "distance" in p or "spread" in p or "discount" in p or "premium" in p or "above" in p:
        if "ratio" in p and "%" not in param and "coverage" in p or "debt to equity" in p or "current ratio" in p or "quick ratio" in p or "pe " in p or "peg " in p or "price to" in p or "ev per" in p or "market cap per" in p or "graham ratio" in p:
            return "ratio", "N/A"
        if "%" in param or "margin" in p or "growth" in p or "yield" in p or "roe" in p or "roce" in p or "roa" in p or "roic" in p or "nim" in p or "casa" in p or "retention" in p or "above" in p or "distance" in p or "spread" in p or "discount" in p or "premium" in p:
            return "percentage", "%"
    if "date" in p:
        return "date", "YYYY-MM-DD"
    if "number of" in p or "shares" in p or "atms" in p or "volume" in p or "buys" in p or "sells" in p:
        if "volume" in p:
            return "shares", "count"
        return "count", "count"
    if "eps" in p or "per share" in p or "price" in p or "high" in p or "low" in p or "close" in p or "open" in p or "change" in p or "graham number" in p or "sma" in p or "ema" in p:
        if "change %" in p:
            return "percentage", "%"
        return "INR_per_share", "INR"
    if category == "Scores":
        return "score", "points"
    if category == "Technicals - Daily OHLC":
        if any(k in p for k in ("sma", "ema", "atr", "macd")):
            return "price_or_points", "INR"
        if any(k in p for k in ("adx", "rsi", "mfi", "cci", "commodity channel", "williams", "roc")):
            return "oscillator", "index"
        return "signal_flag", "int (-1/0/1)"
    if category in ("Income Statement", "Balance Sheet", "Cash Flow", "Financial Ratios", "Ratios"):
        return "INR_Crores", "INR Cr"
    return "numeric", "unitless"


def _classify_and_map(row: pd.Series) -> Dict[str, str]:
    sno = str(row["S. No"]).strip()
    cat = str(row["Category"]).strip()
    sub = str(row["Sub-Category"]).strip()
    param = str(row["Parameter"]).strip()
    p_low = param.lower()

    freq = _infer_frequency(cat, param)
    unit, currency = _infer_unit(cat, param)

    # Default fields
    classification = "RAW_DOWNLOADABLE"
    underlying = param
    primary_src = "NSE_CORP_FILINGS_XBRL"
    secondary_src = "BSE_PUBLIC_API; YFINANCE_NS; SCREENER_IN"
    endpoint = "https://www.nseindia.com/api/corporates-financial-results"
    coverage = "2015-present (XBRL); 1995-present (Price)"
    formula = ""
    deps = ""
    limitations = ""
    pit = "Yes (with filing/broadcast date)"

    # 1. Price & Volume
    if cat == "Price & Volume":
        is_raw_bar = p_low in ("current price", "day low", "day high", "day open", "day volume", "prev day close", "delivery volume end of day", "delivery% volume end of day")
        classification = "RAW_DOWNLOADABLE" if is_raw_bar else "DERIVED_CALCULATED"
        primary_src = "NSE_UDIFF_BHAVCOPY"
        secondary_src = "YFINANCE_NS (OHLCV only; no NSE delivery qty)"
        endpoint = "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip"
        coverage = "1995-present (OHLCV); 2002-present (NSE Delivery)"
        deps = "prices_daily: [open, high, low, close, volume, prev_close, delivery_qty, delivery_pct]"
        underlying = "Daily OHLCV + Delivery"
        if "consolidated" in p_low or "nse+bse" in str(row.get("Details", "")).lower():
            limitations = "NSE+BSE consolidated volume requires BSE bhavcopy merge; NSE-only available directly"
        else:
            limitations = "Delivery volume/percentage requires NSE sec_bhavdata_full (not in yfinance)"
        if not is_raw_bar:
            formula = f"Rolling/window aggregation on daily OHLCV/delivery bars for '{param}'"
        pit = "Yes"

    # 2. Technicals - Daily OHLC
    elif cat == "Technicals - Daily OHLC":
        classification = "DERIVED_CALCULATED"
        primary_src = "NSE_UDIFF_BHAVCOPY"
        secondary_src = "YFINANCE_NS"
        endpoint = "Derived from data3/processed/prices_daily/"
        coverage = "1995-present (after indicator warmup window)"
        deps = "prices_daily: [open, high, low, close, volume]"
        underlying = "Adjusted Daily OHLCV"
        if "candlestick" in sub.lower():
            formula = f"Standard OHLC candlestick pattern rule for '{param}' (parity vs Trendlyne to be validated)"
            limitations = "Candlestick pattern thresholds may differ slightly across vendors"
        else:
            formula = f"Standard technical indicator formula for '{param}'"
            limitations = "Requires corporate-action adjusted OHLC for multi-year indicators (200D SMA/EMA)"
        pit = "Yes"

    # 3. Insider Trades & SAST
    elif cat == "Insider Trades" or "sast " in p_low:
        classification = "FILING_EVENT_DERIVED"
        primary_src = "NSE_PIT_SAST"
        secondary_src = "BSE_PUBLIC_API"
        endpoint = "https://www.nseindia.com/api/corporate-sast-reg29"
        coverage = "2015-present (PIT/SAST electronic filings)"
        underlying = "SAST Reg 29 transaction disclosures (transaction_date, disclosure_date, qty, total_shares)"
        deps = "insider_trades: [symbol, transaction_date, disclosure_date, trans_type, qty, post_holding_pct]"
        formula = f"Rolling window sum of SAST {'Buys' if 'buy' in p_low else 'Sells'} relative to disclosure_date"
        limitations = "Relative labels ('Today', 'Last Week') are rolling point-in-time windows; requires disclosure_date"
        pit = "Yes (if indexed by disclosure_date)"

    # 4. Shareholding
    elif cat == "Shareholding":
        is_raw_sh = "current" in p_low or "latest" in p_low or "percentage % qtr" in p_low
        classification = "RAW_DOWNLOADABLE" if is_raw_sh else "DERIVED_CALCULATED"
        primary_src = "NSE_SHAREHOLDING_XBRL"
        secondary_src = "BSE_PUBLIC_API; SCREENER_IN"
        endpoint = "https://www.nseindia.com/api/corporate-share-holdings-master"
        coverage = "2015-present (quarterly XBRL)"
        underlying = "Promoter, Public, FII/FPI, MF, Institutional, Pledge share counts & %"
        deps = "shareholding: [as_on_date, filing_date, promoter_pct, public_pct, fii_pct, mf_pct, inst_pct, pledge_pct]"
        if not is_raw_sh:
            formula = f"Quarter-over-quarter / 4Q / 8Q change in shareholding category for '{param}'"
        limitations = "Requires XBRL/filing submission date to avoid look-ahead bias"
        pit = "Yes (with submission_date)"

    # 5. Scores
    elif cat == "Scores":
        classification = "DERIVED_CALCULATED"
        primary_src = "NSE_CORP_FILINGS_XBRL"
        secondary_src = "YFINANCE_NS; SCREENER_IN"
        endpoint = "Derived from normalized financial statements"
        deps = "income_statement, balance_sheet, cash_flow, shares_outstanding"
        if "piotroski" in p_low:
            formula = "Piotroski F-Score (0-9): 9 binary criteria across Profitability (4), Leverage/Liquidity (3), Operating Efficiency (2)"
            limitations = "Requires 2 consecutive annual periods of ROA, CFO, Debt, Current Ratio, Shares, Gross Margin, Asset Turnover"
        elif "graham" in p_low:
            formula = "Graham Number = sqrt(22.5 * EPS_Annual * BVPS_Annual)"
            limitations = "Undefined (NaN) when EPS <= 0 or BVPS <= 0"
        pit = "Yes (from filing availability date)"

    # 6. Others (Latest Balance Sheet Date)
    elif cat == "Others":
        classification = "METADATA"
        primary_src = "NSE_CORP_FILINGS_XBRL"
        secondary_src = "BSE_PUBLIC_API; YFINANCE_NS"
        endpoint = "https://www.nseindia.com/api/corporates-financial-results"
        deps = "balance_sheet: [period_end, publication_date]"
        formula = "MAX(period_end) of published balance sheet as of backtest date"
        limitations = "Must distinguish period_end from publication_date"
        pit = "Yes"

    # 7. Financial Ratios & Ratios
    elif cat in ("Financial Ratios", "Ratios"):
        classification = "DERIVED_CALCULATED"
        primary_src = "NSE_CORP_FILINGS_XBRL"
        secondary_src = "NSE_UDIFF_BHAVCOPY; YFINANCE_NS; SCREENER_IN"
        endpoint = "Derived from normalized statements + daily market price"
        deps = "income_statement, balance_sheet, cash_flow, prices_daily, shares_outstanding"
        if any(k in p_low for k in ("per employee", "per branch", "casa", "nim", "earning assets")):
            limitations = "Bank/sector-specific denominator (employees, branches, earning assets, CASA) often only in Annual Report PDFs"
            if "employee" in p_low or "branch" in p_low:
                classification = "NEEDS_DEFINITION"
        elif "cratio_a_my_1" in p_low:
            formula = "Current Ratio Annual (1Yr Ago) = Current_Assets[t-1] / Current_Liabilities[t-1]"
        else:
            formula = f"Standard financial ratio formula for '{param}' using PIT-aligned statement inputs"
        pit = "Yes (using latest published filing as of trading date)"

    # 8. Cash Flow
    elif cat == "Cash Flow":
        if "free cash flow" in p_low:
            classification = "DERIVED_CALCULATED"
            formula = "FCF = Operating Cash Flow - Capital Expenditure (Purchase of PPE/Fixed Assets)"
            deps = "cash_flow: [cfo, capex]"
        elif "dividend" in p_low:
            classification = "FILING_EVENT_DERIVED"
            primary_src = "NSE_CORP_ACTIONS"
            secondary_src = "YFINANCE_NS"
            endpoint = "https://www.nseindia.com/api/corporates-corporateActions"
            formula = f"Rolling/annual sum of dividends from corporate actions for '{param}'"
            deps = "corporate_actions: [ex_date, dividend_amount], cash_flow: [dividend_paid]"
        elif "working capital turnover" in p_low:
            classification = "DERIVED_CALCULATED"
            formula = "Revenue / (Current Assets - Current Liabilities)"
            deps = "income_statement: [revenue], balance_sheet: [current_assets, current_liabilities]"
        else:
            classification = "RAW_DOWNLOADABLE"
            deps = "cash_flow: [cfo, cfi, cff, net_cash_flow, cash_begin, cash_end]"
        pit = "Yes (with filing/ex-date)"

    # 9. Income Statement & Balance Sheet
    elif cat in ("Income Statement", "Balance Sheet"):
        if any(k in p_low for k in ("margin", "growth", "roa ", "working capital", "cash eps", "cash accruals")):
            classification = "DERIVED_CALCULATED"
            formula = f"Derived from normalized statement line items for '{param}'"
            deps = "income_statement, balance_sheet, cash_flow"
        elif any(k in p_low for k in ("atms", "cif value", "aircraft", "mining development", "service line contribution")):
            classification = "RAW_DOWNLOADABLE"
            limitations = "Sector/notes-to-accounts specific disclosure; not present in standard XBRL summary"
        elif any(k in p_low for k in ("bank ", "npa", "balances with rbi", "deposits annual")):
            classification = "RAW_DOWNLOADABLE"
            limitations = "Banking/NBFC taxonomy only (IndAS/RBI format); NaN for non-financial corporates"
        else:
            classification = "RAW_DOWNLOADABLE"
            deps = f"{cat.lower().replace(' ', '_')}: [{sub}]"
        pit = "Yes (with filing/broadcast date)"

    return {
        "S. No": sno,
        "Category": cat,
        "Sub-Category": sub,
        "Parameter": param,
        "Classification": classification,
        "Frequency": freq,
        "Unit_Type": unit,
        "Currency_Or_Symbol": currency,
        "Underlying_Fields": underlying,
        "Primary_Source": primary_src,
        "Secondary_Source": secondary_src,
        "Official_Endpoint": endpoint,
        "Historical_Coverage": coverage,
        "Formula": formula,
        "Dependencies": deps,
        "Availability_Limitations": limitations,
        "Point_In_Time_Capable": pit,
    }


def generate_stage_b_metadata() -> Dict[str, int]:
    """Read authoritative 776 parameter list, validate it, and emit all Stage B metadata files."""
    ensure_directories()
    df = pd.read_csv(APPROVED_PARAMS_CSV)
    df.columns = [c.strip() for c in df.columns]

    assert len(df) == 776, f"Expected 776 rows, got {len(df)}"
    assert df["Parameter"].nunique() == 776, "Duplicate parameter names detected"
    assert df["S. No"].nunique() == 776, "Duplicate S. No detected"

    rows = [_classify_and_map(row) for _, row in df.iterrows()]
    master_df = pd.DataFrame(rows)

    # 1. parameter_master.csv
    master_cols = [
        "S. No", "Category", "Sub-Category", "Parameter", "Classification",
        "Frequency", "Unit_Type", "Currency_Or_Symbol", "Point_In_Time_Capable",
    ]
    master_df[master_cols].to_csv(METADATA_DIR / "parameter_master.csv", index=False)

    # 2. parameter_source_map.csv
    src_cols = [
        "S. No", "Category", "Sub-Category", "Parameter", "Classification",
        "Primary_Source", "Secondary_Source", "Official_Endpoint",
        "Historical_Coverage", "Availability_Limitations",
    ]
    master_df[src_cols].to_csv(METADATA_DIR / "parameter_source_map.csv", index=False)

    # 3. parameter_dependency_map.csv
    dep_cols = [
        "S. No", "Category", "Parameter", "Classification",
        "Underlying_Fields", "Dependencies", "Formula",
    ]
    master_df[dep_cols].to_csv(METADATA_DIR / "parameter_dependency_map.csv", index=False)

    # 4. data_dictionary.csv
    dict_df = master_df[["S. No", "Category", "Sub-Category", "Parameter", "Frequency", "Unit_Type", "Currency_Or_Symbol"]].copy()
    dict_df["Details"] = df["Details"].fillna("")
    dict_df.to_csv(METADATA_DIR / "data_dictionary.csv", index=False)

    # 5. parameter_coverage_report.csv (776 rows)
    cov_df = master_df[["S. No", "Category", "Sub-Category", "Parameter", "Classification", "Primary_Source"]].copy()
    cov_df["Status"] = cov_df["Classification"].apply(
        lambda c: "NEEDS_DEFINITION" if c == "NEEDS_DEFINITION" else "NOT_IMPLEMENTED"
    )
    cov_df["Coverage_Symbols"] = 0
    cov_df["Date_Range"] = ""
    cov_df["Last_Updated"] = utc_now_iso()
    cov_df["Notes"] = master_df["Availability_Limitations"]
    cov_df.to_csv(METADATA_DIR / "parameter_coverage_report.csv", index=False)

    # 6. source_registry.csv
    pd.DataFrame(SOURCE_REGISTRY).to_csv(METADATA_DIR / "source_registry.csv", index=False)

    counts = master_df["Classification"].value_counts().to_dict()
    return {"total": len(master_df), **counts}


if __name__ == "__main__":
    summary = generate_stage_b_metadata()
    print("Stage B Metadata Generated:", summary)
