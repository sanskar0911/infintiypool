"""Primary signal-file portfolio engine (shared cash, long-only, whole shares).

Driven ONLY by the signal file (Stock, Entry Date, Entry Price, Exit Date, Close Price); no OHLCV
series is used to create or filter results.

  * Entry sizing: limit = cash x allocation; buy px = entry x (1+slip);
    shares = floor(limit / (1+buy_charge) / buy px); buy cost = shares x buy px + charges.
  * Exit: sell px = close x (1-slip); proceeds = shares x sell px - sell charges.
  * Event order per date: scheduled exits -> entries (alphabetical by symbol) -> exits of positions
    opened that same day -> terminal force-close of ACTIVE rows (period end).
  * Skipped (never traded, logged with reason): symbol already held; allocation buys zero shares.
  * Period end = latest date in a `Date` column if the file has one, else the latest entry/exit date.
    Active rows are closed on that date at their supplied Close Price.
  * Equity is the realized-event curve (changes only on exits).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import config
from .csv_loader import SignalRow


@dataclass(frozen=True)
class SFConfig:
    initial_capital: float = config.INITIAL_CAPITAL
    allocation_pct: float = config.ALLOCATION_PCT       # of CURRENT available cash
    risk_free_rate: float = config.RISK_FREE_RATE       # annual
    days_in_year: float = config.DAYS_IN_YEAR
    slippage: float = config.SLIPPAGE                   # per side, adverse
    buy_charge: float = config.BUY_CHARGE               # fraction of buy-side trade value
    sell_charge: float = config.SELL_CHARGE             # fraction of sell-side trade value

    def __post_init__(self):
        if not self.initial_capital > 0:
            raise ValueError("initial_capital must be > 0")
        if not 0 < self.allocation_pct <= 1:
            raise ValueError("allocation_pct must be in (0, 1]")
        for n in ("slippage", "buy_charge", "sell_charge"):
            if not 0 <= getattr(self, n) < 1:
                raise ValueError(f"{n} must be a fraction in [0, 1)")


TRADE_COLUMNS = [
    "TradeNo", "Symbol", "CsvRow", "EntryDate", "ExitDate", "DurationDays",
    "SignalEntryPrice", "ExecutionEntryPrice", "SignalExitPrice", "ExecutionExitPrice",
    "CashAvailableBeforeEntry", "AllocationLimit", "Quantity", "GrossBuyValue", "BuyCharges",
    "BuyCashOutflow", "GrossSellValue", "SellCharges", "NetSellProceeds",
    "PnL", "ReturnPct", "IsProfitable", "IsActiveForceClosed",
    "CashAfterExit", "RealizedEquityAfterExit", "CumulativePnL",
    "CumulativeReturnOnInitialCapitalPct",
]
SKIPPED_COLUMNS = ["CsvRow", "Symbol", "EntryDate", "Reason"]
LEDGER_COLUMNS = ["Date", "Event", "Symbol", "CsvRow", "Cash", "RealizedEquity", "PnL"]


def simulate(rows: list[SignalRow], cfg: SFConfig, period_end=None):
    """Returns (trades_log, skipped, ledger, meta). Pure function of rows + cfg (+ optional period_end)."""
    meta = {"end_date": None, "active_rows": 0, "signal_trade_count": len(rows)}
    if not rows:
        return (pd.DataFrame(columns=TRADE_COLUMNS), pd.DataFrame(columns=SKIPPED_COLUMNS),
                pd.DataFrame(columns=LEDGER_COLUMNS), meta)

    rows = sorted(rows, key=lambda x: x.row)
    inferred = max([r.entry_date for r in rows] + [r.exit_date for r in rows if r.exit_date is not None])
    # a supplied period end can never fall before a trade date the file itself contains
    end_date = max(pd.Timestamp(period_end), inferred) if period_end is not None else inferred
    meta["end_date"] = end_date

    entries: dict[pd.Timestamp, list[SignalRow]] = {}
    exits: dict[pd.Timestamp, list[SignalRow]] = {}
    for r in rows:
        entries.setdefault(r.entry_date, []).append(r)
        if not r.is_active:
            exits.setdefault(r.exit_date, []).append(r)
    for d in entries:
        entries[d].sort(key=lambda r: (r.symbol, r.row))
    for d in exits:
        exits[d].sort(key=lambda r: (r.symbol, r.row))
    days = sorted(set(entries) | set(exits) | {end_date})

    cash = cfg.initial_capital
    realized = cfg.initial_capital
    open_pos: dict[str, dict] = {}
    trades, skipped, ledger = [], [], []

    def close(held: dict, day, event: str, forced: bool):
        nonlocal cash, realized
        sell_px = held["close"] * (1 - cfg.slippage)
        gross = held["qty"] * sell_px
        charges = gross * cfg.sell_charge
        proceeds = gross - charges
        pnl = proceeds - held["outflow"]
        cash += proceeds
        realized += pnl
        trades.append({
            "Symbol": held["symbol"], "CsvRow": held["row"], "EntryDate": held["entry_date"],
            "ExitDate": day, "DurationDays": int((day - held["entry_date"]).days),
            "SignalEntryPrice": held["signal_entry"], "ExecutionEntryPrice": held["buy_px"],
            "SignalExitPrice": held["close"], "ExecutionExitPrice": sell_px,
            "CashAvailableBeforeEntry": held["cash_before"], "AllocationLimit": held["limit"],
            "Quantity": held["qty"], "GrossBuyValue": held["gross_buy"], "BuyCharges": held["buy_charges"],
            "BuyCashOutflow": held["outflow"], "GrossSellValue": gross, "SellCharges": charges,
            "NetSellProceeds": proceeds, "PnL": pnl, "ReturnPct": pnl / held["outflow"] * 100,
            "IsProfitable": pnl > 0, "IsActiveForceClosed": forced,
            "CashAfterExit": cash, "RealizedEquityAfterExit": realized,
        })
        ledger.append({"Date": day, "Event": event, "Symbol": held["symbol"], "CsvRow": held["row"],
                       "Cash": cash, "RealizedEquity": realized, "PnL": pnl})
        del open_pos[held["symbol"]]

    def run_scheduled_exits(day):
        for r in exits.get(day, []):
            held = open_pos.get(r.symbol)
            if held is None or held["row"] != r.row:
                continue      # entry was skipped (or not opened yet) -> nothing to close
            close(held, day, "EXIT", False)

    for day in days:
        run_scheduled_exits(day)                                   # 1. scheduled exits first
        for r in entries.get(day, []):                             # 2. entries, alphabetical
            if r.symbol in open_pos:
                skipped.append({"CsvRow": r.row, "Symbol": r.symbol, "EntryDate": day,
                                "Reason": "Duplicate entry: symbol already has an open position"})
                continue
            limit = cash * cfg.allocation_pct
            buy_px = r.entry_price * (1 + cfg.slippage)
            qty = math.floor(limit / (1 + cfg.buy_charge) / buy_px)
            while qty > 0:                                         # float-safety guard
                gross = qty * buy_px
                charges = gross * cfg.buy_charge
                outflow = gross + charges
                if outflow <= limit + 1e-7 and outflow <= cash + 1e-7:
                    break
                qty -= 1
            if qty <= 0:
                skipped.append({"CsvRow": r.row, "Symbol": r.symbol, "EntryDate": day,
                                "Reason": "Insufficient allocation/cash for one whole share"})
                continue
            before = cash
            cash -= outflow                                        # cash debited when the trade opens
            open_pos[r.symbol] = {
                "row": r.row, "symbol": r.symbol, "entry_date": day, "signal_entry": r.entry_price,
                "buy_px": buy_px, "cash_before": before, "limit": limit, "qty": qty,
                "gross_buy": gross, "buy_charges": charges, "outflow": outflow, "close": r.close_price}
            ledger.append({"Date": day, "Event": "BUY", "Symbol": r.symbol, "CsvRow": r.row,
                           "Cash": cash, "RealizedEquity": realized, "PnL": 0.0})
        run_scheduled_exits(day)                                   # 3. same-day round trips
        if day == end_date:                                        # 4. terminal close, after entries
            for sym in list(open_pos):
                close(open_pos[sym], day, "FORCE_CLOSE", True)

    meta["unclosed"] = list(open_pos)          # always empty
    meta["active_rows"] = sum(t["IsActiveForceClosed"] for t in trades)
    skipped_df = pd.DataFrame(skipped, columns=SKIPPED_COLUMNS)
    if len(skipped_df):
        skipped_df = skipped_df.sort_values("CsvRow").reset_index(drop=True)
    log = pd.DataFrame(trades)
    if log.empty:
        log = pd.DataFrame(columns=TRADE_COLUMNS)
    else:
        log = log.sort_values(["ExitDate", "EntryDate", "Symbol", "CsvRow"], kind="stable").reset_index(drop=True)
        log.insert(0, "TradeNo", np.arange(1, len(log) + 1))
        log["CumulativePnL"] = log["PnL"].cumsum()
        log["CumulativeReturnOnInitialCapitalPct"] = log["CumulativePnL"] / cfg.initial_capital * 100
        log = log[TRADE_COLUMNS]
    return log, skipped_df, pd.DataFrame(ledger, columns=LEDGER_COLUMNS), meta
