"""OHLCV execution model: shared-cash, long-only, whole shares, next-bar-open fills.

RULES (see README):
  * A signal dated T is filled at the OPEN of the first OHLCV bar strictly AFTER T.
      buy fill  = next Open * (1 + slippage);   sell fill = next Open * (1 - slippage)
  * ACTIVE rows (open at the end of the file) are closed at that symbol's LAST available Close on or
    before the latest date in the signal file, with sell slippage and charges.
  * Allocation per new position = allocation_pct * currently available cash; the buy charge is
    reserved first; quantity = floor(budget / (1 + buy_charge) / fill).
  * Per fill date: (1) sells of held positions, (2) buys alphabetically, (3) sells of positions opened
    that same day. One open position per symbol; a repeated BUY is SKIPPED (never pyramided).
  * No ticker mapping / bars / required next bar  -> UNVERIFIED (reason given, never invented prices).
    Duplicate position or unaffordable allocation -> SKIPPED (reason given).
  * Equity = cash + sum(qty * last available Close), valued on every trading date.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .csv_loader import SignalRow
from .ohlcv import BarStore

TRADE_COLUMNS = [
    "TradeNo", "Symbol", "CsvRow", "SignalEntryDate", "SignalExitDate", "EntryDate", "ExitDate",
    "DurationDays", "EntryBarOpen", "ExecutionEntryPrice", "ExitBarPrice", "ExecutionExitPrice",
    "Quantity", "CashAvailableBeforeEntry", "AllocationBudget", "GrossBuyValue", "BuyCharges",
    "BuyCashOutflow", "GrossSellValue", "SellCharges", "NetSellProceeds", "PnL", "ReturnPct",
    "IsProfitable", "ExitType", "IsActiveForceClosed", "fill_engine", "Status",
    "CashAfterExit", "CumulativePnL",
]
STATUS_COLUMNS = ["CsvRow", "Symbol", "SignalEntryDate", "SignalExitDate", "Status", "Reason"]
LEDGER_COLUMNS = ["Date", "Event", "Symbol", "CsvRow", "Price", "Quantity", "Cash", "PnL"]


@dataclass(frozen=True)
class OHLCVConfig:
    initial_capital: float = 10_000_000.0
    allocation_pct: float = 0.05
    slippage: float = 0.0005
    buy_charge: float = 0.000504          # 0.03% brokerage + 0.015% stamp + 18% GST on brokerage
    sell_charge: float = 0.001354         # 0.03% brokerage + 0.10% STT + 18% GST on brokerage
    risk_free_rate: float = 0.06
    trading_days: float = 252.0
    days_in_year: float = 365.0           # only used by shared helper functions

    def __post_init__(self):
        if not self.initial_capital > 0:
            raise ValueError("initial_capital must be > 0")
        if not 0 < self.allocation_pct <= 1:
            raise ValueError("allocation_pct must be in (0, 1]")
        for n in ("slippage", "buy_charge", "sell_charge"):
            if not 0 <= getattr(self, n) < 1:
                raise ValueError(f"{n} must be a fraction in [0, 1)")


def _ts(d):
    return None if d is None else pd.Timestamp(d)


def simulate_ohlcv(rows: list[SignalRow], store: BarStore, cfg: OHLCVConfig):
    """Returns (trades_log, status_table, ledger, equity_curve, meta)."""
    meta = {"end_date": None, "unmapped": []}
    status: list[dict] = []
    empty = (pd.DataFrame(columns=TRADE_COLUMNS), pd.DataFrame(columns=STATUS_COLUMNS),
             pd.DataFrame(columns=LEDGER_COLUMNS), pd.Series(dtype=float, name="equity"), meta)
    if not rows:
        return empty

    # end of the signal period: latest date anywhere in the file
    dates = [r.entry_date for r in rows] + [r.exit_date for r in rows if r.exit_date is not None] \
        + [r.active_as_of for r in rows if r.active_as_of is not None]
    end_date = max(dates)
    meta["end_date"] = end_date

    def st(r, kind, reason=""):
        status.append({"CsvRow": r.row, "Symbol": r.symbol, "SignalEntryDate": r.entry_date,
                       "SignalExitDate": r.exit_date, "Status": kind, "Reason": reason})

    # ---------------------------------------------------------------- pre-pass: fills from bars
    plans = {}
    unmapped = []
    for r in sorted(rows, key=lambda x: x.row):
        b = store.bars(r.symbol)
        if b is None:
            unmapped.append(r.symbol)
            st(r, "UNVERIFIED", "no ticker mapping or usable OHLCV bars for this symbol")
            continue
        after_e = b.index[b.index > r.entry_date]
        if len(after_e) == 0:
            st(r, "UNVERIFIED", f"no OHLCV bar after entry signal date {r.entry_date.date()} "
                                f"(bars end {b.index[-1].date()})")
            continue
        e_day = after_e[0]
        if r.is_active:
            upto = b.index[b.index <= end_date]
            t_day = upto[-1] if len(upto) else None
            if t_day is None or t_day < e_day:
                st(r, "UNVERIFIED", f"no OHLCV bar between the entry fill ({e_day.date()}) and the "
                                    f"end of the signal period ({end_date.date()})")
                continue
            x_day, x_px, x_type = t_day, float(b.loc[t_day, "Close"]), "END_OF_PERIOD"
        else:
            after_x = b.index[b.index > r.exit_date]
            if len(after_x) == 0:
                st(r, "UNVERIFIED", f"no OHLCV bar after exit signal date {r.exit_date.date()} "
                                    f"(bars end {b.index[-1].date()})")
                continue
            x_day, x_px, x_type = after_x[0], float(b.loc[after_x[0], "Open"]), "SIGNAL_EXIT"
        plans[r.row] = {"r": r, "e_day": e_day, "e_open": float(b.loc[e_day, "Open"]),
                        "x_day": x_day, "x_px": x_px, "x_type": x_type}
    meta["unmapped"] = sorted(set(unmapped))
    if not plans:
        meta["unverified_only"] = True
        return (pd.DataFrame(columns=TRADE_COLUMNS), _status_df(status),
                pd.DataFrame(columns=LEDGER_COLUMNS), pd.Series(dtype=float, name="equity"), meta)

    buys: dict = {}
    sells: dict = {}
    for row, p in plans.items():
        buys.setdefault(p["e_day"], []).append(p)
        sells.setdefault(p["x_day"], []).append(p)
    for d in buys:
        buys[d].sort(key=lambda p: (p["r"].symbol, p["r"].row))
    for d in sells:
        sells[d].sort(key=lambda p: (p["r"].symbol, p["r"].row))
    days = sorted(set(buys) | set(sells))

    # ---------------------------------------------------------------- shared-cash simulation
    cash = cfg.initial_capital
    open_pos: dict[str, dict] = {}
    trades: list[dict] = []
    ledger: list[dict] = []
    snaps: list[tuple] = []                      # (day, cash, {symbol: qty})

    def sell(p, day):
        nonlocal cash
        held = open_pos.get(p["r"].symbol)
        if held is None or held["row"] != p["r"].row:
            return
        px = p["x_px"] * (1 - cfg.slippage)
        gross = held["qty"] * px
        chg = gross * cfg.sell_charge
        proceeds = gross - chg
        pnl = proceeds - held["outflow"]
        cash += proceeds
        forced = p["x_type"] == "END_OF_PERIOD"
        trades.append({
            "Symbol": held["symbol"], "CsvRow": held["row"],
            "SignalEntryDate": p["r"].entry_date, "SignalExitDate": p["r"].exit_date,
            "EntryDate": held["entry_day"], "ExitDate": day,
            "DurationDays": int((day - held["entry_day"]).days),
            "EntryBarOpen": held["open"], "ExecutionEntryPrice": held["buy_px"],
            "ExitBarPrice": p["x_px"], "ExecutionExitPrice": px, "Quantity": held["qty"],
            "CashAvailableBeforeEntry": held["cash_before"], "AllocationBudget": held["budget"],
            "GrossBuyValue": held["gross"], "BuyCharges": held["chg"],
            "BuyCashOutflow": held["outflow"], "GrossSellValue": gross, "SellCharges": chg,
            "NetSellProceeds": proceeds, "PnL": pnl, "ReturnPct": pnl / held["outflow"] * 100,
            "IsProfitable": pnl > 0, "ExitType": p["x_type"], "IsActiveForceClosed": forced,
            "fill_engine": "ohlcv_end_of_period_close" if forced else "ohlcv_next_bar_open",
            "Status": "VERIFIED", "CashAfterExit": cash})
        ledger.append({"Date": day, "Event": "END_OF_PERIOD_SELL" if forced else "SELL",
                       "Symbol": held["symbol"], "CsvRow": held["row"], "Price": px,
                       "Quantity": held["qty"], "Cash": cash, "PnL": pnl})
        st(p["r"], "VERIFIED", "closed at end of signal period" if forced else "")
        del open_pos[held["symbol"]]

    for day in days:
        for p in sells.get(day, []):                                   # 1. held positions
            sell(p, day)
        for p in buys.get(day, []):                                    # 2. buys, alphabetical
            r = p["r"]
            if r.symbol in open_pos:
                st(r, "SKIPPED", "duplicate position: symbol already open (not pyramided)")
                continue
            budget = cash * cfg.allocation_pct
            buy_px = p["e_open"] * (1 + cfg.slippage)
            qty = math.floor(budget / (1 + cfg.buy_charge) / buy_px)
            while qty > 0:                                             # float-safety guard
                gross = qty * buy_px
                chg = gross * cfg.buy_charge
                outflow = gross + chg
                if outflow <= budget + 1e-7 and outflow <= cash + 1e-7:
                    break
                qty -= 1
            if qty <= 0:
                st(r, "SKIPPED", f"allocation cannot buy one whole share (budget={budget:,.2f}, "
                                 f"price={buy_px:,.2f})")
                continue
            before = cash
            cash -= outflow
            open_pos[r.symbol] = {"row": r.row, "symbol": r.symbol, "entry_day": day,
                                  "open": p["e_open"], "buy_px": buy_px, "qty": qty,
                                  "cash_before": before, "budget": budget, "gross": gross,
                                  "chg": chg, "outflow": outflow}
            ledger.append({"Date": day, "Event": "BUY", "Symbol": r.symbol, "CsvRow": r.row,
                           "Price": buy_px, "Quantity": qty, "Cash": cash, "PnL": 0.0})
        for p in sells.get(day, []):                                   # 3. same-day round trips
            sell(p, day)
        snaps.append((day, cash, {s: h["qty"] for s, h in open_pos.items()}))

    meta["unclosed"] = list(open_pos)            # always empty: every executable trade has an exit

    # ---------------------------------------------------------------- trades log
    log = pd.DataFrame(trades)
    if log.empty:
        log = pd.DataFrame(columns=TRADE_COLUMNS)
    else:
        log = log.sort_values(["ExitDate", "EntryDate", "Symbol", "CsvRow"], kind="stable").reset_index(drop=True)
        log.insert(0, "TradeNo", np.arange(1, len(log) + 1))
        log["CumulativePnL"] = log["PnL"].cumsum()
        log = log[TRADE_COLUMNS]

    # ---------------------------------------------------------------- daily mark-to-market
    equity = _mtm_equity(snaps, store, cfg, log)
    return log, _status_df(status), pd.DataFrame(ledger, columns=LEDGER_COLUMNS), equity, meta


def _status_df(status):
    df = pd.DataFrame(status, columns=STATUS_COLUMNS)
    return df.sort_values("CsvRow").reset_index(drop=True) if len(df) else df


def _mtm_equity(snaps, store: BarStore, cfg: OHLCVConfig, log: pd.DataFrame) -> pd.Series:
    """Daily equity = cash + sum(qty * last available Close). A baseline point (initial capital) sits one
    business day before the first fill so the first day's costs show up in the daily return."""
    if not snaps or log.empty:
        return pd.Series(dtype=float, name="equity")
    first_day, last_day = snaps[0][0], snaps[-1][0]
    symbols = sorted(set(log["Symbol"]))
    bars = {s: store.bars(s) for s in symbols}
    idx = pd.DatetimeIndex(sorted(set().union(*[set(b.index[(b.index >= first_day) & (b.index <= last_day)])
                                                for b in bars.values()]) | {d for d, _, _ in snaps}))
    cash_s = pd.Series({d: c for d, c, _ in snaps}).reindex(idx).ffill()
    qty = pd.DataFrame(0.0, index=idx, columns=symbols)
    for d, _, pos in snaps:
        for s in symbols:
            qty.loc[d, s] = pos.get(s, 0)
    # a day with no event keeps the previous day's holdings
    event_days = [d for d, _, _ in snaps]
    mask = pd.Series(False, index=idx); mask.loc[event_days] = True
    qty = qty.where(mask, np.nan).ffill().fillna(0.0)
    close = pd.DataFrame({s: bars[s]["Close"].reindex(idx.union(bars[s].index)).ffill().reindex(idx)
                          for s in symbols}).fillna(0.0)
    eq = cash_s + (qty * close).sum(axis=1)
    base = first_day - pd.offsets.BDay(1)
    eq = pd.concat([pd.Series([cfg.initial_capital], index=[base]), eq])
    eq = eq[~eq.index.duplicated(keep="last")].sort_index()
    eq.index.name = "date"; eq.name = "equity"
    return eq
