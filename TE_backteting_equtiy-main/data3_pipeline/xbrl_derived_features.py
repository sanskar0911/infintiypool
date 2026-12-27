"""Task 5: Compute approved Quarterly, TTM, Annual, Multi-Year Lag, Margin, and Growth parameters from NSE XBRL statements."""

from __future__ import annotations

from typing import Dict, List
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

from data3_pipeline.config import (
    PROC_FUND_DIR,
    ensure_directories,
    load_nifty50_symbols,
    log_download,
)


def _pct_growth(curr: pd.Series, prev: pd.Series) -> pd.Series:
    return 100.0 * (curr - prev) / prev.abs().replace(0.0, np.nan)


def _cagr(curr: pd.Series, prev: pd.Series, years: int) -> pd.Series:
    ratio = curr / prev.replace(0.0, np.nan)
    return np.where((curr > 0) & (prev > 0), 100.0 * (np.power(ratio, 1.0 / years) - 1.0), np.nan)


def build_symbol_xbrl_features(symbol: str) -> Dict[str, object]:
    """
    Build normalized, point-in-time feature tables mapped to exact 776 approved parameter names
    from data3/processed/fundamental_features/<SYMBOL>_xbrl_statements.csv.
    Uses consolidated basis when available (never mixes standalone and consolidated in one series).
    """
    ensure_directories()
    sym = symbol.strip().upper()
    src = PROC_FUND_DIR / f"{sym}_xbrl_statements.csv"
    if not src.exists():
        return {"symbol": sym, "status": "MISSING_XBRL", "qtr_cols": 0, "ann_cols": 0}

    df = pd.read_csv(src)
    if df.empty:
        return {"symbol": sym, "status": "EMPTY_XBRL", "qtr_cols": 0, "ann_cols": 0}

    def _pick_basis(sub: pd.DataFrame) -> pd.DataFrame:
        cons = sub[sub["statement_type"] == "consolidated"]
        if len(cons) >= 2:
            return cons.sort_values("period_end").reset_index(drop=True)
        return sub[sub["statement_type"] == "standalone"].sort_values("period_end").reset_index(drop=True)

    q_df = _pick_basis(df[df["period_type"] == "quarterly"])
    a_df = _pick_basis(df[df["period_type"] == "annual"])

    q_cols = 0
    if not q_df.empty:
        def _qc(c: str) -> pd.Series:
            return pd.to_numeric(q_df[c], errors="coerce") if c in q_df.columns else pd.Series(np.nan, index=q_df.index)

        qout = pd.DataFrame({
            "symbol": sym,
            "period_end": q_df["period_end"],
            "filing_date": q_df["filing_date"],
            "publication_date": q_df["publication_date"],
            "statement_type": q_df["statement_type"],
        })
        op_rev = _qc("operating_revenue")
        tot_rev = _qc("total_revenue").fillna(op_rev + _qc("other_income").fillna(0.0))
        oth_inc = _qc("other_income")
        op_exp = _qc("total_expenses")
        intr = _qc("interest_expense").abs()
        dep = _qc("depreciation").abs()
        pbt = _qc("profit_before_tax")
        tax = _qc("tax_expense")
        np_ = _qc("net_profit")
        ebit = _qc("ebit").fillna(pbt + intr)
        ebitda = _qc("ebitda").fillna(ebit + dep)
        beps = _qc("basic_eps")
        deps = _qc("diluted_eps")

        # Lags
        qout["Operating Revenue Qtr"] = op_rev
        qout["Operating Revenue 1Qtr Ago"] = op_rev.shift(1)
        qout["Operating Revenue 2Qtrs ago"] = op_rev.shift(2)
        qout["Operating Revenue 3Qtrs ago"] = op_rev.shift(3)
        qout["Operating Revenue Qtr 1Yr ago"] = op_rev.shift(4)
        qout["Operating Revenue 5Qtrs ago"] = op_rev.shift(5)
        qout["Operating Revenue 6Qtrs ago"] = op_rev.shift(6)
        qout["Operating Revenue 7Qtrs ago"] = op_rev.shift(7)
        qout["Operating Revenue Qtr 2Yr ago"] = op_rev.shift(8)
        qout["Operating Revenue TTM"] = op_rev.rolling(4).sum()
        qout["Operating Revenue TTM 1Yr Ago"] = qout["Operating Revenue TTM"].shift(4)

        qout["Total Revenue Qtr"] = tot_rev
        qout["Total Revenue 1Qtr ago"] = tot_rev.shift(1)
        qout["Total Revenue 2Qtr ago"] = tot_rev.shift(2)
        qout["Total Revenue 3Qtr ago"] = tot_rev.shift(3)
        qout["Total Revenue 1Year ago"] = tot_rev.shift(4)

        qout["Other Income Qtr"] = oth_inc
        qout["Other Income 1Qtr Ago"] = oth_inc.shift(1)
        qout["Other Income 2Qtr Ago"] = oth_inc.shift(2)
        qout["Other Income 3Qtr Ago"] = oth_inc.shift(3)
        qout["Other Income Qtr 1Yr Ago"] = oth_inc.shift(4)
        qout["Other Income TTM"] = oth_inc.rolling(4).sum()

        qout["Operating Expenses Qtr"] = op_exp
        for lag, lbl in [(1, "1Qtr Ago"), (2, "2Qtr Ago"), (3, "3Qtr Ago"), (4, "Qtr 1Yr Ago"), (5, "5Qtr Ago"), (6, "6Qtr Ago"), (7, "7Qtr Ago"), (8, "Qtr 2Yr Ago")]:
            qout[f"Operating Expenses {lbl}"] = op_exp.shift(lag)
            qout[f"Interest {lbl}"] = intr.shift(lag)
            qout[f"Depreciation {lbl}"] = dep.shift(lag)
            qout[f"Net Profit {lbl}"] = np_.shift(lag)

        qout["Interest Qtr"] = intr
        qout["Interest TTM"] = intr.rolling(4).sum()
        qout["Depreciation Qtr"] = dep
        qout["Depreciation TTM"] = dep.rolling(4).sum()

        qout["EBITDA Qtr"] = ebitda
        qout["EBITDA 1Qtr Ago"] = ebitda.shift(1)
        qout["EBITDA 2Qtr Ago"] = ebitda.shift(2)
        qout["EBITDA 3Qtr Ago"] = ebitda.shift(3)
        qout["EBITDA Qtr 1Yr Ago"] = ebitda.shift(4)
        qout["EBITDA TTM"] = ebitda.rolling(4).sum()

        qout["Operating Profit Qtr"] = ebit
        qout["Operating Income Qtr"] = ebit
        qout["Operating Profit 1Qtr Ago"] = ebit.shift(1)
        qout["Operating Profit 2Qtr Ago"] = ebit.shift(2)
        qout["Operating Profit 3Qtr Ago"] = ebit.shift(3)
        qout["Operating Profit Qtr 1Yr Ago"] = ebit.shift(4)
        qout["Operating Profit 5Qtr Ago"] = ebit.shift(5)
        qout["Operating Profit 6Qtr Ago"] = ebit.shift(6)
        qout["Operating Profit 7Qtr Ago"] = ebit.shift(7)
        qout["Operating Profit TTM"] = ebit.rolling(4).sum()
        qout["Operating Profit TTM 1Yr Ago"] = qout["Operating Profit TTM"].shift(4)

        qout["Profit Before Tax Qtr"] = pbt
        qout["Profit Before Tax 1Qtr Ago"] = pbt.shift(1)
        qout["Profit Before Tax Qtr 1Yr Ago"] = pbt.shift(4)

        qout["Tax Qtr"] = tax
        qout["Tax 1Qtr Ago"] = tax.shift(1)
        qout["Tax 2Qtr Ago"] = tax.shift(2)
        qout["Tax 3Qtr Ago"] = tax.shift(3)
        qout["Tax Qtr 1Yr ago"] = tax.shift(4)
        qout["TAX TTM"] = tax.rolling(4).sum()

        qout["Net Profit Qtr"] = np_
        qout["Reported PAT Qtr"] = np_
        qout["Net profit TTM"] = np_.rolling(4).sum()
        for lag in range(1, 6):
            qout[f"Net Profit TTM {lag}Qtr Ago"] = qout["Net profit TTM"].shift(lag)

        qout["Basic EPS Qtr"] = beps
        qout["Basic EPS 1Qtr Ago"] = beps.shift(1)
        qout["Basic EPS 2Qtr Ago"] = beps.shift(2)
        qout["Basic EPS 3Qtr Ago"] = beps.shift(3)
        qout["Basic EPS Qtr 1Yr Ago"] = beps.shift(4)
        qout["Basic EPS TTM"] = beps.rolling(4).sum()
        qout["Basic EPS TTM 1Yr Ago"] = qout["Basic EPS TTM"].shift(4)
        qout["Diluted EPS Qtr"] = deps

        qout["Raw Material Consumed Qtr"] = _qc("cost_of_materials_consumed")
        qout["Raw Material Consumed 1Qtr ago"] = qout["Raw Material Consumed Qtr"].shift(1)
        qout["Employee Expenses Qtr"] = _qc("employee_expenses")
        qout["Employee Expenses 1Qtr ago"] = qout["Employee Expenses Qtr"].shift(1)
        qout["Other Expenses Qtr"] = _qc("other_expenses")
        qout["Other Expenses 1Qtr ago"] = qout["Other Expenses Qtr"].shift(1)
        qout["Purchase Of Traded Goods Qtr"] = _qc("purchase_of_traded_goods")
        qout["Purchase Of Traded Goods 1Qtr ago"] = qout["Purchase Of Traded Goods Qtr"].shift(1)
        qout["Stock Adjustments Qtr"] = _qc("stock_adjustments")
        qout["Stock Adjustments 1Qtr ago"] = qout["Stock Adjustments Qtr"].shift(1)
        qout["Exceptional Items Qtr"] = _qc("exceptional_items")
        qout["Face Value Qtr"] = _qc("face_value")
        qout["Equity Capital Qtr"] = _qc("paid_up_equity_capital")
        qout["Equity Capital 1Qtr Ago"] = qout["Equity Capital Qtr"].shift(1)
        qout["Equity Capital Qtr 1Yr Ago"] = qout["Equity Capital Qtr"].shift(4)
        qout["Minority Interest Qtr"] = _qc("minority_interest_income")
        qout["Share Of P&L From Associates Qtr"] = _qc("share_of_pl_associates")

        # Margins & Growth
        opm_q = 100.0 * ebit / tot_rev.replace(0.0, np.nan)
        npm_q = 100.0 * np_ / tot_rev.replace(0.0, np.nan)
        qout["Operating Profit Margin Qtr %"] = opm_q
        qout["Operating Profit Margin 1Qtr ago %"] = opm_q.shift(1)
        qout["Operating Profit Margin Qtr 1Yr ago %"] = opm_q.shift(4)
        qout["Operating Profit Qtr Margin% YoY Change"] = opm_q - opm_q.shift(4)
        qout["Operating Profit Margin TTM %"] = 100.0 * qout["Operating Profit TTM"] / tot_rev.rolling(4).sum().replace(0.0, np.nan)
        qout["Net Profit Margin Qtr %"] = npm_q
        qout["Net Profit Margin 1Qtr ago %"] = npm_q.shift(1)
        qout["Net Profit Margin Qtr 1Yr ago %"] = npm_q.shift(4)
        qout["Net Profit Margin TTM %"] = 100.0 * qout["Net profit TTM"] / tot_rev.rolling(4).sum().replace(0.0, np.nan)

        qout["Operating Profit Growth Qtr YoY %"] = _pct_growth(ebit, ebit.shift(4))
        qout["Operating Profit TTM YoY Growth %"] = _pct_growth(qout["Operating Profit TTM"], qout["Operating Profit TTM 1Yr Ago"])
        qout["Operating Expense Qtr Growth QoQ %"] = _pct_growth(op_exp, op_exp.shift(1))
        qout["Operating Expense Qtr Growth YoY %"] = _pct_growth(op_exp, op_exp.shift(4))
        qout["Operating Revenue growth TTM %"] = _pct_growth(qout["Operating Revenue TTM"], qout["Operating Revenue TTM 1Yr Ago"])
        qout["Revenue QoQ Growth %"] = _pct_growth(tot_rev, tot_rev.shift(1))
        qout["Revenue Growth Qtr YoY %"] = _pct_growth(tot_rev, tot_rev.shift(4))
        qout["Net Profit QoQ Growth %"] = _pct_growth(np_, np_.shift(1))
        qout["Net Profit Qtr Growth YoY %"] = _pct_growth(np_, np_.shift(4))
        qout["Net Profit TTM Growth %"] = _pct_growth(qout["Net profit TTM"], qout["Net profit TTM"].shift(4))
        qout["EBITDA Qtr YoY Growth %"] = _pct_growth(ebitda, ebitda.shift(4))
        qout["EBITDA Qtr growth YoY %"] = qout["EBITDA Qtr YoY Growth %"]
        qout["EPS TTM Growth %"] = _pct_growth(qout["Basic EPS TTM"], qout["Basic EPS TTM 1Yr Ago"])
        qout["EPS Qtr YoY Growth %"] = _pct_growth(beps, beps.shift(4))
        qout["Basic EPS QoQ Growth %"] = _pct_growth(beps, beps.shift(1))

        qout.to_csv(PROC_FUND_DIR / f"{sym}_xbrl_quarterly_features.csv", index=False)
        q_cols = len(qout.columns)

    a_cols = 0
    if not a_df.empty:
        def _ac(c: str) -> pd.Series:
            return pd.to_numeric(a_df[c], errors="coerce") if c in a_df.columns else pd.Series(np.nan, index=a_df.index)

        aout = pd.DataFrame({
            "symbol": sym,
            "period_end": a_df["period_end"],
            "filing_date": a_df["filing_date"],
            "publication_date": a_df["publication_date"],
            "statement_type": a_df["statement_type"],
        })
        op_rev = _ac("operating_revenue")
        tot_rev = _ac("total_revenue").fillna(op_rev + _ac("other_income").fillna(0.0))
        oth_inc = _ac("other_income")
        op_exp = _ac("total_expenses")
        intr = _ac("interest_expense").abs()
        dep = _ac("depreciation").abs()
        pbt = _ac("profit_before_tax")
        tax = _ac("tax_expense")
        np_ = _ac("net_profit")
        ebit = _ac("ebit").fillna(pbt + intr)
        ebitda = _ac("ebitda").fillna(ebit + dep)
        beps = _ac("basic_eps")
        deps = _ac("diluted_eps")

        aout["Operating Revenue Annual"] = op_rev
        aout["Total Revenue Annual"] = tot_rev
        aout["Total Revenue Annual 1Yr Ago"] = tot_rev.shift(1)
        aout["Revenue Annual 2Yr ago"] = tot_rev.shift(2)
        aout["Revenue Annual 3Yr ago"] = tot_rev.shift(3)
        aout["Revenue Annual 4Yr ago"] = tot_rev.shift(4)
        aout["Revenue Annual 5Yr ago"] = tot_rev.shift(5)
        aout["Total Revenue Annual avg 5Yr"] = tot_rev.rolling(5).mean()
        aout["Other Income Annual"] = oth_inc
        aout["Other Income Annual 1Yr Ago"] = oth_inc.shift(1)

        aout["Operating Expenses Annual"] = op_exp
        aout["Total Expenses Annual"] = op_exp
        aout["Employee Expenses Annual"] = _ac("employee_expenses")
        aout["Other Expenses Annual"] = _ac("other_expenses")
        aout["Interest Annual"] = intr
        aout["Depreciation"] = dep
        aout["EBITDA Annual"] = ebitda
        aout["EBITDA Annual 1Yr Ago"] = ebitda.shift(1)
        aout["Operating Profit Annual"] = ebit
        aout["Profit Before Tax Annual"] = pbt
        aout["Profit Before Tax Annual 1Yr Ago"] = pbt.shift(1)
        aout["Tax Annual"] = tax
        aout["Tax Annual 1Yr Ago"] = tax.shift(1)
        aout["Current Tax Annual"] = _ac("current_tax")
        aout["Deferred Tax Annual"] = _ac("deferred_tax")
        aout["Exceptional Items Annual"] = _ac("exceptional_items")
        aout["Net Profit Annual"] = np_
        aout["Basic EPS Annual"] = beps
        aout["EPS Annual"] = beps
        aout["Diluted EPS Annual"] = deps

        for k in range(1, 6):
            aout[f"Operating Expenses Annual {k}Yr Ago"] = op_exp.shift(k)
            aout[f"Interest Annual {k}Yr Ago"] = intr.shift(k)
            aout[f"Depreciation Annual {k}Yr Ago"] = dep.shift(k)
            aout[f"Operating Profit Annual {k}Yr Ago"] = ebit.shift(k)
            aout[f"Basic EPS Annual {k}Yr Ago"] = beps.shift(k)
            lbl_np = f"Net Profit Annual {k}Yr ago" if k == 2 else f"Net Profit Annual {k}Yr Ago"
            aout[lbl_np] = np_.shift(k)

        # Balance Sheet & Lags
        assets = _ac("total_assets")
        ca = _ac("current_assets")
        cl = _ac("current_liabilities")
        ncl = _ac("non_current_liabilities")
        eq = _ac("total_equity")
        debt = _ac("total_debt")
        std = _ac("short_term_debt")

        aout["Total Assets Annual"] = assets
        aout["Total Current Assets Annual"] = ca
        aout["Total Current Assets Annual 1Yr Ago"] = ca.shift(1)
        aout["Total Non Current Assets Annual"] = _ac("non_current_assets")
        aout["Fixed Assets Annual"] = _ac("fixed_assets")
        aout["Inventories Annual"] = _ac("inventories")
        aout["Trade Receivables Annual"] = _ac("trade_receivables")
        aout["Cash Plus Cash Equivalents Annual"] = _ac("cash_and_equivalents")
        aout["Capital Work In Progress Annual"] = _ac("capital_work_in_progress")
        aout["Intangible Assets Annual"] = _ac("intangible_assets")
        aout["Total Current Liabilities Annual"] = cl
        aout["Total Current Liabilities Annual 1Yr Ago"] = cl.shift(1)
        aout["Total Non Current Liabilities Annual"] = ncl
        aout["Total Non Current Liabilities Annual 1Yr ago"] = ncl.shift(1)
        aout["Trade Payables Annual"] = _ac("trade_payables")
        aout["Total Debt Annual"] = debt
        aout["Long Term Debt Annual"] = _ac("long_term_debt")
        aout["Short Term Debt Annual"] = std
        aout["Short Term Debt Annual 1Yr ago"] = std.shift(1)
        aout["Total ShareHolders Funds Annual"] = eq
        aout["Equity Share Capital Annual"] = _ac("paid_up_equity_capital")
        aout["Reserves Plus Surplus Annual"] = _ac("reserves_and_surplus")
        aout["Deferred Tax Liabilities Annual"] = _ac("deferred_tax_liabilities")
        aout["Working Capital Annual"] = ca - cl
        for k in range(1, 6):
            aout[f"Total Assets Annual {k}Yr Ago"] = assets.shift(k)
            aout[f"Total ShareHolders Funds Annual {k}Yr ago"] = eq.shift(k)

        # Cash Flow & Lags
        cfo = _ac("cfo")
        cfi = _ac("cfi")
        cff = _ac("cff")
        ncf = _ac("net_cash_flow")
        fcf = _ac("free_cash_flow")

        aout["Cash from Operating Activity Annual"] = cfo
        aout["Cash from Investing Activity Annual"] = cfi
        aout["Cash from Financing Annual Activity"] = cff
        aout["Net Cash Flow Annual"] = ncf
        aout["Free Cash Flow Annual Cr"] = fcf
        aout["Cash Plus Cash Equivalent Begin Of Year Annual"] = _ac("cash_begin")
        aout["Cash Plus Cash Equivalent End Of Year Annual"] = _ac("cash_end")
        for k, word in [(1, "one Year"), (2, "two Years"), (3, "three Years"), (4, "four Years"), (5, "five Years")]:
            aout[f"Cash from Operating Activity Annual {k}Yr Ago"] = cfo.shift(k)
            aout[f"Cash from Investing Activity Annual {k}Yr Ago"] = cfi.shift(k)
            lbl_cff = "Cash Flow Financing Activity Annual 3Yr ago" if k == 3 else f"Cash from Financing Activity Annual {k}Yr Ago"
            aout[lbl_cff] = cff.shift(k)
            aout[f"Net Cash Flow Annual {k}Yr Ago"] = ncf.shift(k)
            aout[f"Free Cash Flow Annual {word} Ago Cr"] = fcf.shift(k)

        # Annual Margins & Growth
        opm_a = 100.0 * ebit / tot_rev.replace(0.0, np.nan)
        npm_a = 100.0 * np_ / tot_rev.replace(0.0, np.nan)
        aout["Operating Profit Margin Annual %"] = opm_a
        aout["Operating Profit Margin Annual 1Yr ago %"] = opm_a.shift(1)
        aout["Net Profit Margin Annual 1Yr ago %"] = npm_a.shift(1)
        aout["EBITDA Annual margin %"] = 100.0 * ebitda / tot_rev.replace(0.0, np.nan)
        aout["Revenue Growth Annual YoY %"] = _pct_growth(tot_rev, tot_rev.shift(1))
        aout["Revenue Annual 2Yr Growth %"] = _cagr(tot_rev, tot_rev.shift(2), 2)
        aout["Revenue Annual 3Yr Growth %"] = _cagr(tot_rev, tot_rev.shift(3), 3)
        aout["Revenue Annual 5Yr Growth %"] = _cagr(tot_rev, tot_rev.shift(5), 5)
        aout["Net Profit Annual YoY Growth %"] = _pct_growth(np_, np_.shift(1))
        aout["Net Profit 3Yr Growth %"] = _cagr(np_, np_.shift(3), 3)
        aout["Net Profit 5Yr Growth %"] = _cagr(np_, np_.shift(5), 5)
        aout["Operating Profit Annual YoY Growth %"] = _pct_growth(ebit, ebit.shift(1))
        aout["Operating Cash Flow YoY Growth %"] = _pct_growth(cfo, cfo.shift(1))
        aout["Operating Cash Flow 3Yr Growth %"] = _cagr(cfo, cfo.shift(3), 3)
        aout["Operating Cash Flow 5Yr Growth %"] = _cagr(cfo, cfo.shift(5), 5)
        aout["Net Cash Flow YoY Growth %"] = _pct_growth(ncf, ncf.shift(1))
        aout["Net Cash Flow 3Yr Growth %"] = _cagr(ncf, ncf.shift(3), 3)

        aout.to_csv(PROC_FUND_DIR / f"{sym}_xbrl_annual_features.csv", index=False)
        a_cols = len(aout.columns)

    log_download("xbrl_derived_features", sym, "DERIVED_FROM_NSE_XBRL", "SUCCESS", len(df), str(src))
    return {"symbol": sym, "status": "SUCCESS", "qtr_cols": q_cols, "ann_cols": a_cols}


def run_nifty50_xbrl_features() -> Dict[str, int]:
    syms = load_nifty50_symbols()
    ok = 0
    for s in syms:
        if build_symbol_xbrl_features(s).get("status") == "SUCCESS":
            ok += 1
    return {"symbols_processed": len(syms), "success": ok}
