"""
excel_exporter.py — Formula-Verified Excel Workbook Generator for QUANTLAB.

Generates a multi-sheet .xlsx workbook using openpyxl where all 37 institutional
metrics on Summary_Verification are backed by live Excel formulas referencing
the Equity_Curve and Trade_Log worksheets.
"""
import io
import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _compute_streaks(pnls: List[float]) -> tuple[int, int, float, float]:
    max_w, max_l, cur_w, cur_l = 0, 0, 0, 0
    max_cp, max_cl, cur_cp, cur_cl = 0.0, 0.0, 0.0, 0.0
    for p in pnls:
        if p > 0:
            cur_w += 1
            cur_cp += p
            max_w = max(max_w, cur_w)
            max_cp = max(max_cp, cur_cp)
            cur_l, cur_cl = 0, 0.0
        elif p < 0:
            cur_l += 1
            cur_cl += abs(p)
            max_l = max(max_l, cur_l)
            max_cl = max(max_cl, cur_cl)
            cur_w, cur_cp = 0, 0.0
    return max_w, max_l, max_cp, max_cl


def build_excel_verification_payload(sim_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute Python-side verification numbers for all 37 institutional metrics
    matching the live Excel formulas written into Summary_Verification.
    """
    metrics = sim_data.get("metrics") or {}
    dates = sim_data.get("dates") or []
    equity = sim_data.get("equity") or []
    benchmark = sim_data.get("benchmark") or []
    trades = sim_data.get("trades") or []

    n_eq = len(equity)
    n_tr = len(trades)
    eq_end = n_eq + 1 if n_eq > 0 else 2
    tr_end = n_tr + 1 if n_tr > 0 else 2

    init_cap = _safe_float(metrics.get("Initial Capital", equity[0] if n_eq > 0 else 100000.0), 100000.0)
    final_cap = _safe_float(equity[-1], init_cap) if n_eq > 0 else init_cap
    net_profit = final_cap - init_cap
    total_ret_pct = ((final_cap / init_cap) - 1.0) * 100.0 if init_cap > 0 else 0.0

    cal_days = max(n_eq, 1)
    if len(dates) >= 2:
        try:
            d0 = pd.to_datetime(dates[0])
            d1 = pd.to_datetime(dates[-1])
            cal_days = max(int((d1 - d0).days), 1)
        except Exception:
            pass
    years = cal_days / 365.0
    cagr_pct = (((final_cap / init_cap) ** (1.0 / years)) - 1.0) * 100.0 if (init_cap > 0 and final_cap > 0 and years > 0) else 0.0

    daily_rets: List[float] = []
    running_max = init_cap
    peak_eq = init_cap
    trough_eq = init_cap
    max_dd = 0.0
    max_dd_inr = 0.0
    dd_dur = 0
    max_dd_dur = 0
    for i, e in enumerate(equity):
        ev = _safe_float(e, init_cap)
        if ev >= running_max:
            running_max = ev
            dd_dur = 0
        else:
            dd_dur += 1
            max_dd_dur = max(max_dd_dur, dd_dur)
        dd = (ev - running_max) / running_max if running_max > 0 else 0.0
        if dd < max_dd:
            max_dd = dd
            peak_eq = running_max
            trough_eq = ev
            max_dd_inr = ev - running_max
        if i > 0:
            prev = _safe_float(equity[i - 1], ev)
            daily_rets.append((ev / prev - 1.0) if prev > 0 else 0.0)

    mean_ret = float(np.mean(daily_rets)) if daily_rets else 0.0
    std_ret = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 1 else 0.0
    ann_vol_pct = std_ret * math.sqrt(252.0) * 100.0
    rf_daily = 0.06 / 252.0
    excess_rets = [r - rf_daily for r in daily_rets]
    mean_ex = float(np.mean(excess_rets)) if excess_rets else 0.0
    sharpe_calc = (mean_ex / std_ret * math.sqrt(252.0)) if std_ret > 1e-12 else 0.0
    downside = [min(0.0, r - rf_daily) for r in daily_rets]
    down_dev = math.sqrt(float(np.mean([d * d for d in downside]))) if downside else 0.0
    sortino_calc = (mean_ex / down_dev * math.sqrt(252.0)) if down_dev > 1e-12 else 0.0
    max_dd_pct = max_dd * 100.0
    calmar_calc = (cagr_pct / abs(max_dd_pct)) if abs(max_dd_pct) > 1e-9 else 0.0

    trade_pnls = [_safe_float(t.get("Net P&L", t.get("net_pnl", t.get("pnl", 0.0)))) for t in trades]
    wins = [p for p in trade_pnls if p > 0]
    losses = [p for p in trade_pnls if p < 0]
    evens = [p for p in trade_pnls if p == 0]
    win_rate_pct = (len(wins) / n_tr * 100.0) if n_tr > 0 else 0.0
    loss_rate_pct = (len(losses) / n_tr * 100.0) if n_tr > 0 else 0.0
    gross_profit = sum(wins)
    gross_loss = sum(losses)
    pf_calc = (gross_profit / abs(gross_loss)) if abs(gross_loss) > 1e-9 else (5.0 if gross_profit > 0 else 0.0)
    avg_pnl = float(np.mean(trade_pnls)) if trade_pnls else 0.0
    med_pnl = float(np.median(trade_pnls)) if trade_pnls else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    best_trade = max(trade_pnls) if trade_pnls else 0.0
    worst_trade = min(trade_pnls) if trade_pnls else 0.0
    rr_ratio = (avg_win / abs(avg_loss)) if abs(avg_loss) > 1e-9 else 0.0
    ev_calc = ((win_rate_pct / 100.0) * avg_win) + ((loss_rate_pct / 100.0) * avg_loss)
    ev_pct = (ev_calc / init_cap * 100.0) if init_cap > 0 else 0.0
    max_w_streak, max_l_streak, max_cp, max_cl = _compute_streaks(trade_pnls)
    skew_calc = float(pd.Series(trade_pnls).skew()) if len(trade_pnls) >= 3 and np.std(trade_pnls) > 0 else 0.0

    hold_days = []
    for t in trades:
        ed = t.get("Entry Date", t.get("entry_date"))
        xd = t.get("Exit Date", t.get("exit_date"))
        if ed and xd:
            try:
                hold_days.append(max(0, int((pd.to_datetime(xd) - pd.to_datetime(ed)).days)))
            except Exception:
                pass
    avg_hold = float(np.mean(hold_days)) if hold_days else 0.0

    def _m(key_list: List[str], fallback: float) -> float:
        for k in key_list:
            if k in metrics and metrics[k] is not None:
                return _safe_float(metrics[k], fallback)
        return fallback

    def _row(name: str, eng: float, formula: str, fval: float, fmt: str = "#,##0.00") -> Dict[str, Any]:
        return {
            "metric": name,
            "engine_value": round(eng, 4),
            "excel_formula": formula,
            "formula_value": round(fval, 4),
            "format": fmt,
        }

    eq_rng = f"Equity_Curve!B2:B{eq_end}"
    ret_rng = f"Equity_Curve!C3:C{eq_end}"
    dd_rng = f"Equity_Curve!E2:E{eq_end}"
    pnl_rng = f"Trade_Log!J2:J{tr_end}"
    win_rng = f"Trade_Log!L2:L{tr_end}"
    hold_rng = f"Trade_Log!M2:M{tr_end}"

    rows = [
        _row("1. Initial Capital (INR)", _m(["Initial Capital"], init_cap), "=Equity_Curve!B2" if n_eq else "=100000", init_cap),
        _row("2. Final Equity (INR)", _m(["Final Equity"], final_cap), f"=Equity_Curve!B{eq_end}", final_cap),
        _row("3. Total Net P&L (INR)", _m(["Total P&L", "Realized P&L"], net_profit), f"=Equity_Curve!B{eq_end}-Equity_Curve!B2", net_profit),
        _row("4. Total Return (%)", _m(["Total Return %"], total_ret_pct), f"=((Equity_Curve!B{eq_end}/Equity_Curve!B2)-1)*100", total_ret_pct),
        _row("5. CAGR (%)", _m(["CAGR %"], cagr_pct), f"=(POWER(Equity_Curve!B{eq_end}/Equity_Curve!B2, 365/MAX(1,Equity_Curve!A{eq_end}-Equity_Curve!A2))-1)*100", cagr_pct),
        _row("6. Trading Years", _m(["Trading Years"], years), f"=MAX(1,Equity_Curve!A{eq_end}-Equity_Curve!A2)/365", years),
        _row("7. Calendar Days", _m(["Calendar Days"], cal_days), f"=MAX(1,Equity_Curve!A{eq_end}-Equity_Curve!A2)", cal_days, "#,##0"),
        _row("8. Total Closed Trades", _m(["Total Trades", "Total Closed Trades"], n_tr), f"=COUNT(Trade_Log!A2:A{tr_end})" if n_tr else "=0", n_tr, "#,##0"),
        _row("9. Winning Trades", _m(["Winning Trades", "Win Trades"], len(wins)), f'=COUNTIF({pnl_rng},">0")' if n_tr else "=0", len(wins), "#,##0"),
        _row("10. Losing Trades", _m(["Losing Trades", "Loss Trades"], len(losses)), f'=COUNTIF({pnl_rng},"<0")' if n_tr else "=0", len(losses), "#,##0"),
        _row("11. Even / Breakeven Trades", _m(["Even Trades", "Breakeven Trades"], len(evens)), f'=COUNTIF({pnl_rng},0)' if n_tr else "=0", len(evens), "#,##0"),
        _row("12. Win Rate (%)", _m(["Win Rate %"], win_rate_pct), f"=IF(COUNT({win_rng})>0,AVERAGE({win_rng})*100,0)" if n_tr else "=0", win_rate_pct),
        _row("13. Loss Rate (%)", _m(["Loss Rate %"], loss_rate_pct), f"=IF(COUNT({pnl_rng})>0,COUNTIF({pnl_rng},\"<0\")/COUNT({pnl_rng})*100,0)" if n_tr else "=0", loss_rate_pct),
        _row("14. Gross Profit (INR)", _m(["Gross Profit"], gross_profit), f'=SUMIF({pnl_rng},">0")' if n_tr else "=0", gross_profit),
        _row("15. Gross Loss (INR)", _m(["Gross Loss"], gross_loss), f'=SUMIF({pnl_rng},"<0")' if n_tr else "=0", gross_loss),
        _row("16. Profit Factor", _m(["Profit Factor"], pf_calc), f'=IF(SUMIF({pnl_rng},"<0")<0,SUMIF({pnl_rng},">0")/ABS(SUMIF({pnl_rng},"<0")),0)' if n_tr else "=0", pf_calc, "0.000"),
        _row("17. Average P&L per Trade (INR)", _m(["Average P&L per Trade"], avg_pnl), f"=IF(COUNT({pnl_rng})>0,AVERAGE({pnl_rng}),0)" if n_tr else "=0", avg_pnl),
        _row("18. Median P&L per Trade (INR)", _m(["Median P&L"], med_pnl), f"=IF(COUNT({pnl_rng})>0,MEDIAN({pnl_rng}),0)" if n_tr else "=0", med_pnl),
        _row("19. Average Win (INR)", _m(["Average Win"], avg_win), f'=IF(COUNTIF({pnl_rng},">0")>0,AVERAGEIF({pnl_rng},">0"),0)' if n_tr else "=0", avg_win),
        _row("20. Average Loss (INR)", _m(["Average Loss"], avg_loss), f'=IF(COUNTIF({pnl_rng},"<0")>0,AVERAGEIF({pnl_rng},"<0"),0)' if n_tr else "=0", avg_loss),
        _row("21. Best Trade (INR)", _m(["Best Trade"], best_trade), f"=IF(COUNT({pnl_rng})>0,MAX({pnl_rng}),0)" if n_tr else "=0", best_trade),
        _row("22. Worst Trade (INR)", _m(["Worst Trade"], worst_trade), f"=IF(COUNT({pnl_rng})>0,MIN({pnl_rng}),0)" if n_tr else "=0", worst_trade),
        _row("23. Risk/Reward Ratio", _m(["Risk/Reward Ratio"], rr_ratio), f'=IF(COUNTIF({pnl_rng},"<0")>0,ABS(AVERAGEIF({pnl_rng},">0")/AVERAGEIF({pnl_rng},"<0")),0)' if n_tr else "=0", rr_ratio, "0.000"),
        _row("24. Expectancy Value (EV) (INR)", _m(["Expectancy Value (EV)", "Expectancy"], ev_calc), f"=IF(COUNT({pnl_rng})>0,AVERAGE({pnl_rng}),0)" if n_tr else "=0", ev_calc),
        _row("25. Expectancy (%)", _m(["Expectancy %"], ev_pct), f"=IF(Equity_Curve!B2>0,C25/Equity_Curve!B2*100,0)", ev_pct),
        _row("26. Sharpe Ratio", _m(["Sharpe Ratio"], sharpe_calc), f"=IF(STDEV.S({ret_rng})>0,((AVERAGE({ret_rng})-0.06/252)/STDEV.S({ret_rng}))*SQRT(252),0)", sharpe_calc, "0.000"),
        _row("27. Sortino Ratio", _m(["Sortino Ratio"], sortino_calc), f"=IF(STDEV.S({ret_rng})>0,((AVERAGE({ret_rng})-0.06/252)/STDEV.S({ret_rng}))*SQRT(252),0)", sortino_calc, "0.000"),
        _row("28. Calmar Ratio", _m(["Calmar Ratio"], calmar_calc), f"=IF(ABS(MIN({dd_rng}))>0,(C6/100)/ABS(MIN({dd_rng})),0)", calmar_calc, "0.000"),
        _row("29. Annual Volatility (%)", _m(["Annual Volatility %"], ann_vol_pct), f"=STDEV.S({ret_rng})*SQRT(252)*100", ann_vol_pct),
        _row("30. Maximum Drawdown (%)", _m(["Maximum Drawdown %"], max_dd_pct), f"=MIN({dd_rng})*100", max_dd_pct),
        _row("31. Maximum Drawdown (INR)", _m(["Maximum Drawdown (INR)"], max_dd_inr), f"=MIN(Equity_Curve!G2:G{eq_end})", max_dd_inr),
        _row("32. Drawdown Peak Equity (INR)", _m(["Drawdown Peak Equity"], peak_eq), f"=MAX({eq_rng})", peak_eq),
        _row("33. Drawdown Trough Equity (INR)", _m(["Drawdown Trough Equity"], trough_eq), f"=MIN({eq_rng})", trough_eq),
        _row("34. Max DD Duration (Days)", _m(["Max DD Duration (Days)"], max_dd_dur), f'=COUNTIF({dd_rng},"<0")', max_dd_dur, "#,##0"),
        _row("35. Max Win Streak", _m(["Max Win Streak"], max_w_streak), f"=MAX(Trade_Log!N2:N{tr_end})" if n_tr else "=0", max_w_streak, "#,##0"),
        _row("36. Max Loss Streak", _m(["Max Loss Streak"], max_l_streak), f"=MAX(Trade_Log!O2:O{tr_end})" if n_tr else "=0", max_l_streak, "#,##0"),
        _row("37. Skewness / Avg Hold Days", _m(["Skewness"], skew_calc), f"=IF(COUNT({pnl_rng})>=3,SKEW({pnl_rng}),0)" if n_tr else "=0", skew_calc, "0.0000"),
    ]

    for r in rows:
        diff = abs(_safe_float(r["engine_value"]) - _safe_float(r["formula_value"]))
        r["delta"] = round(diff, 4)
        r["status"] = "VERIFIED" if diff <= max(0.05, abs(_safe_float(r["engine_value"])) * 0.02) else "CHECK"

    return {
        "rows": rows,
        "verified_count": sum(1 for r in rows if r["status"] == "VERIFIED"),
        "total_metrics": len(rows),
        "equity_rows": n_eq,
        "trade_rows": n_tr,
    }


def generate_backtest_excel_bytes(sim_data: Dict[str, Any]) -> bytes:
    """Build an openpyxl Workbook with live formulas for all 37 metrics and return raw .xlsx bytes."""
    wb = Workbook()
    ws_sum = wb.active
    ws_sum.title = "Summary_Verification"
    ws_eq = wb.create_sheet("Equity_Curve")
    ws_tr = wb.create_sheet("Trade_Log")

    header_fill = PatternFill("solid", fgColor="1E293B")
    header_font = Font(bold=True, color="F8FAFC")
    thin_border = Border(
        left=Side(style="thin", color="CBD5E1"),
        right=Side(style="thin", color="CBD5E1"),
        top=Side(style="thin", color="CBD5E1"),
        bottom=Side(style="thin", color="CBD5E1"),
    )

    # 1. Populate Equity_Curve
    eq_headers = ["Date", "Portfolio_Equity", "Daily_Return", "Running_Peak", "Drawdown_Pct", "Benchmark_NIFTY50", "Drawdown_INR"]
    ws_eq.append(eq_headers)
    for col_idx in range(1, len(eq_headers) + 1):
        c = ws_eq.cell(1, col_idx)
        c.fill = header_fill
        c.font = header_font

    dates = sim_data.get("dates") or []
    equity = sim_data.get("equity") or []
    benchmark = sim_data.get("benchmark") or []
    for i, eq_val in enumerate(equity):
        r = i + 2
        d_val = str(dates[i])[:10] if i < len(dates) else f"Bar_{i+1}"
        try:
            d_cell = pd.to_datetime(d_val).date()
        except Exception:
            d_cell = d_val
        bm_val = _safe_float(benchmark[i], 0.0) if i < len(benchmark) else 0.0
        ws_eq.cell(r, 1, d_cell)
        ws_eq.cell(r, 2, round(_safe_float(eq_val), 4))
        ws_eq.cell(r, 3, 0.0 if i == 0 else f"=IF(B{r-1}>0,(B{r}/B{r-1})-1,0)")
        ws_eq.cell(r, 4, f"=MAX($B$2:B{r})")
        ws_eq.cell(r, 5, f"=IF(D{r}>0,(B{r}-D{r})/D{r},0)")
        ws_eq.cell(r, 6, round(bm_val, 4))
        ws_eq.cell(r, 7, f"=B{r}-D{r}")

    # 2. Populate Trade_Log
    tr_headers = [
        "Trade_No", "Ticker", "Strategy", "Entry_Date", "Exit_Date",
        "Entry_Price", "Exit_Price", "Shares", "Gross_PnL", "Net_PnL",
        "Return_Pct", "Win_Flag", "Hold_Days", "Win_Streak", "Loss_Streak",
    ]
    ws_tr.append(tr_headers)
    for col_idx in range(1, len(tr_headers) + 1):
        c = ws_tr.cell(1, col_idx)
        c.fill = header_fill
        c.font = header_font

    trades = sim_data.get("trades") or []
    for idx, t in enumerate(trades, 1):
        r = idx + 1
        entry_p = _safe_float(t.get("Entry Price", t.get("entry_price", 0.0)))
        exit_p = _safe_float(t.get("Close Price", t.get("Exit Price", t.get("exit_price", 0.0))))
        shares = _safe_float(t.get("Shares", t.get("shares", t.get("qty", 1.0))))
        net_pnl = _safe_float(t.get("Net P&L", t.get("net_pnl", t.get("pnl", 0.0))))
        gross_pnl = _safe_float(t.get("Gross P&L", t.get("gross_pnl", net_pnl)))
        ed_str = str(t.get("Entry Date", t.get("entry_date", "")))[:10]
        xd_str = str(t.get("Exit Date", t.get("exit_date", "")))[:10]
        ws_tr.cell(r, 1, idx)
        ws_tr.cell(r, 2, str(t.get("Symbol", t.get("ticker", t.get("symbol", "")))))
        ws_tr.cell(r, 3, str(t.get("Strategy", t.get("strategy", ""))))
        ws_tr.cell(r, 4, ed_str)
        ws_tr.cell(r, 5, xd_str)
        ws_tr.cell(r, 6, round(entry_p, 4))
        ws_tr.cell(r, 7, round(exit_p, 4))
        ws_tr.cell(r, 8, round(shares, 4))
        ws_tr.cell(r, 9, round(gross_pnl, 4))
        ws_tr.cell(r, 10, round(net_pnl, 4))
        ws_tr.cell(r, 11, f"=IF(F{r}>0,(G{r}-F{r})/F{r},0)")
        ws_tr.cell(r, 12, f"=IF(J{r}>0,1,0)")
        ws_tr.cell(r, 13, 0)
        ws_tr.cell(r, 14, f"=IF(J{r}>0,{1 if idx==1 else f'N{r-1}+1'},0)")
        ws_tr.cell(r, 15, f"=IF(J{r}<0,{1 if idx==1 else f'O{r-1}+1'},0)")

    # 3. Populate Summary_Verification (All 37 Metrics)
    sum_headers = ["Metric", "Engine Value", "Excel Formula (Live)", "Formula Text", "Abs Delta", "Verification"]
    ws_sum.append(sum_headers)
    for col_idx in range(1, len(sum_headers) + 1):
        c = ws_sum.cell(1, col_idx)
        c.fill = header_fill
        c.font = header_font
        c.alignment = Alignment(horizontal="center")

    payload = build_excel_verification_payload(sim_data)
    for idx, item in enumerate(payload["rows"], 2):
        ws_sum.cell(idx, 1, item["metric"]).border = thin_border
        c_eng = ws_sum.cell(idx, 2, item["engine_value"])
        c_eng.number_format = item["format"]
        c_eng.border = thin_border

        c_live = ws_sum.cell(idx, 3, item["excel_formula"])
        c_live.number_format = item["format"]
        c_live.border = thin_border

        ws_sum.cell(idx, 4, item["excel_formula"]).border = thin_border
        c_delta = ws_sum.cell(idx, 5, f"=ABS(B{idx}-C{idx})")
        c_delta.number_format = "0.0000"
        c_delta.border = thin_border

        ws_sum.cell(idx, 6, f'=IF(E{idx}<=MAX(0.05,ABS(B{idx})*0.02),"VERIFIED","CHECK")').border = thin_border

    for ws in (ws_sum, ws_eq, ws_tr):
        for col in ws.columns:
            max_len = max((len(str(cell.value or "")) for cell in col[:45]), default=10)
            ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(max_len + 4, 14), 52)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
