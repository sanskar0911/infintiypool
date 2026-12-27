"""Loader for the signal/trade file (CSV or Excel .xlsx/.xlsm) - e.g. sf.csv.

Columns required (exact):  Stock, Entry Date, Entry Price, Exit Date, Close Price
Any extra column (e.g. "Returns delivered (%)") is IGNORED: IPM8 derives every
return from prices + the cost/slippage model, never from a supplied return.

Dates look like "Jun 28, 2024" (real Excel date cells are accepted too).
Excel files may have a title banner above the header (auto-located, first sheet).

ACTIVE rows (Exit Date text starts with "Active", e.g. "Active(on Jul 31, 2024)")
are loaded with exit_date=None / is_active=True. The simulator force-closes them
at the last date in the file using their supplied Close Price (see sf_model.py).
Rows that cannot be parsed/validated go to `rejected` - never silently dropped.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import pandas as pd

REQUIRED = ["Stock", "Entry Date", "Entry Price", "Exit Date", "Close Price"]
DATE_FORMAT = "%b %d, %Y"
EXCEL_SUFFIXES = {".xlsx", ".xlsm"}

# Header aliases (compared case-insensitively, ignoring spaces/underscores/dots), so a new
# signal file with slightly different column names still loads.
COLUMN_ALIASES = {
    "Stock": ["stock", "symbol", "ticker", "company", "scrip", "name"],
    "Entry Date": ["entrydate", "buydate", "entry", "datein"],
    "Entry Price": ["entryprice", "buyprice", "entryrate"],
    "Exit Date": ["exitdate", "selldate", "exit", "closedate", "dateout"],
    "Close Price": ["closeprice", "exitprice", "sellprice", "exitrate"],
    "Date": ["date", "signaldate", "tradedate"],
    "Signal": ["signal", "action", "side", "buysell"],
}
TIMELINE_REQUIRED = ["Stock", "Date", "Signal"]
EXTRA_DATE_FORMATS = ["%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y", "%d-%b-%Y", "%d-%b-%y",
                      "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d"]
_ACTIVE_DATE_RE = re.compile(r"\bon\s+(.+?)\s*\)?\s*$", re.IGNORECASE)


def _norm(c) -> str:
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def _canonical_columns(cols, required=REQUIRED) -> dict:
    """Map actual header names -> canonical column names (exact match wins, then aliases)."""
    mapping, used = {}, set()
    for need in required:
        for c in cols:
            if c not in used and _norm(c) == _norm(need):
                mapping[c] = need; used.add(c); break
    for need in required:
        if need in mapping.values():
            continue
        for c in cols:
            if c not in used and _norm(c) in COLUMN_ALIASES[need]:
                mapping[c] = need; used.add(c); break
    return mapping


@dataclass(frozen=True)
class SignalRow:
    row: int                          # file line number (header = line 1, first data row = 2)
    symbol: str
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: Optional[pd.Timestamp]  # None for ACTIVE rows
    close_price: float
    is_active: bool
    active_as_of: Optional[pd.Timestamp] = None   # date parsed from "Active(on <date>)", if any


def _read_table(path) -> pd.DataFrame:
    """CSV -> DataFrame; Excel -> DataFrame with the header row auto-located."""
    if Path(path).suffix.lower() not in EXCEL_SUFFIXES:
        return pd.read_csv(path)
    raw = pd.read_excel(path, sheet_name=0, header=None, dtype=object)
    for h in range(min(len(raw), 20)):
        cells = [str(c).strip() for c in raw.iloc[h]]
        if (set(_canonical_columns(cells).values()) == set(REQUIRED)
                or set(_canonical_columns(cells, TIMELINE_REQUIRED).values()) == set(TIMELINE_REQUIRED)):
            df = raw.iloc[h + 1:].copy()
            df.columns = cells
            return df.dropna(how="all").reset_index(drop=True)
    raise ValueError(f"Excel file has no header row with columns: {REQUIRED}")


def _is_active(v) -> bool:
    return isinstance(v, str) and v.strip().lower().startswith("active")


def _to_date(v):
    if v is None or pd.isna(v) or (isinstance(v, str) and not v.strip()):
        raise ValueError("blank date")             # blank must be rejected, never NaT
    if isinstance(v, (datetime, date, pd.Timestamp)):
        return pd.Timestamp(v)
    txt = str(v).strip()
    for fmt in EXTRA_DATE_FORMATS:
        try:
            return pd.to_datetime(txt, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(txt)                     # last resort: pandas inference (raises if unparseable)


def _active_as_of(v):
    """Date inside 'Active(on Jul 31, 2024)', or None when absent/unparseable."""
    m = _ACTIVE_DATE_RE.search(str(v).strip())
    if not m:
        return None
    try:
        return _to_date(m.group(1))
    except (ValueError, TypeError):
        return None


def _parse_signal(v):
    t = str(v).strip().upper().replace(" ", "")
    if t in ("BUY", "B", "+1", "1", "1.0", "LONG", "ENTRY"):
        return "BUY"
    if t in ("SELL", "S", "-1", "-1.0", "EXIT"):
        return "SELL"
    return None


def _load_timeline(df) -> tuple[list[SignalRow], pd.DataFrame]:
    """Timeline format (Company, Date, Signal): BUY/+1 opens, SELL/-1 closes. Execution prices do
    not exist in this format (prices are NaN), so it needs real OHLCV data.
    A BUY while the symbol is already held is not pyramided (it is dropped, listed as unparseable
    with the reason); a SELL with no open position is likewise reported. An unmatched BUY is an
    open (active) position."""
    rows: list[SignalRow] = []
    rejected: list[dict] = []
    ev = []
    for i, r in df.iterrows():
        file_row = i + 2
        sym = str(r["Stock"]).strip() if pd.notna(r["Stock"]) else ""
        errs = []
        if not sym:
            errs.append("missing Stock")
        try:
            d = _to_date(r["Date"])
        except (ValueError, TypeError):
            d = None; errs.append(f"bad Date {r['Date']!r}")
        sg = _parse_signal(r["Signal"])
        if sg is None:
            errs.append(f"bad Signal {r['Signal']!r}")
        if errs:
            rejected.append({"row": file_row, "Stock": sym, "reasons": "; ".join(errs)}); continue
        ev.append((d, file_row, sym, sg))
    ev.sort(key=lambda e: (e[0], e[1]))
    held: dict = {}
    for d, fr, sym, sg in ev:
        if sg == "BUY":
            if sym in held:
                rejected.append({"row": fr, "Stock": sym, "reasons": "duplicate BUY while position open (not pyramided)"})
            else:
                held[sym] = (d, fr)
        else:
            if sym not in held:
                rejected.append({"row": fr, "Stock": sym, "reasons": "SELL with no open position"})
            else:
                ed, efr = held.pop(sym)
                rows.append(SignalRow(efr, sym, ed, math.nan, d, math.nan, False))
    for sym, (ed, efr) in held.items():
        rows.append(SignalRow(efr, sym, ed, math.nan, None, math.nan, True))
    rows.sort(key=lambda r: r.row)
    return rows, pd.DataFrame(rejected, columns=["row", "Stock", "reasons"])


def load_signal_rows(path) -> tuple[list[SignalRow], pd.DataFrame]:
    """(valid rows incl. active, rejected rows). Accepts the trade-pair format or the timeline format."""
    df = _read_table(path)
    df.columns = [str(c).strip() for c in df.columns]
    pair_map = _canonical_columns(list(df.columns))
    if set(pair_map.values()) != set(REQUIRED):
        tl_map = _canonical_columns(list(df.columns), TIMELINE_REQUIRED)
        if set(tl_map.values()) == set(TIMELINE_REQUIRED):
            return _load_timeline(df.rename(columns=tl_map))
    df = df.rename(columns=pair_map)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"signal file is missing columns: {missing}")

    rows: list[SignalRow] = []
    rejected: list[dict] = []
    for i, r in df.iterrows():
        file_row = i + 2
        errs = []
        sym = str(r["Stock"]).strip() if pd.notna(r["Stock"]) else ""
        if not sym:
            errs.append("missing Stock")
        try:
            ed = _to_date(r["Entry Date"])
        except (ValueError, TypeError):
            ed = None; errs.append(f"bad Entry Date {r['Entry Date']!r}")
        active = _is_active(r["Exit Date"])
        xd = None
        as_of = _active_as_of(r["Exit Date"]) if active else None
        if not active:
            try:
                xd = _to_date(r["Exit Date"])
            except (ValueError, TypeError):
                errs.append(f"bad Exit Date {r['Exit Date']!r}")
        nums = {}
        for col, key in (("Entry Price", "ep"), ("Close Price", "cp")):
            try:
                v = float(r[col])
                if not math.isfinite(v):
                    raise ValueError
                nums[key] = v
            except (ValueError, TypeError):
                errs.append(f"bad {col} {r[col]!r}")
        if nums.get("ep", 1) <= 0:
            errs.append("Entry Price must be > 0")
        if nums.get("cp", 1) <= 0:
            errs.append("Close Price must be > 0")
        if ed is not None and xd is not None and xd < ed:
            errs.append("Exit Date before Entry Date")
        if errs:
            rejected.append({"row": file_row, "Stock": sym, "reasons": "; ".join(errs)})
            continue
        rows.append(SignalRow(file_row, sym, ed, nums["ep"], xd, nums["cp"], active, as_of))
    return rows, pd.DataFrame(rejected, columns=["row", "Stock", "reasons"])


def file_period_end(path):
    """Latest date in a `Date` column of a trade-pair file, or None when the file has no such column
    (the engine then infers the period end from the latest entry/exit date)."""
    df = _read_table(path)
    df.columns = [str(c).strip() for c in df.columns]
    m = _canonical_columns(list(df.columns), ["Date"])
    if not m:
        return None
    col = next(iter(m))
    vals = []
    for v in df[col]:
        try:
            vals.append(_to_date(v))
        except (ValueError, TypeError):
            continue
    return max(vals) if vals else None
