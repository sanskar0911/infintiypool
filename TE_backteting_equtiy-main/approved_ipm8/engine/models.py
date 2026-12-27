"""Layer 1 - Models / data structures (no logic beyond validation).

The engine works ONLY on these objects. The (future) signal-file parser's
job is to turn whatever the real file looks like into `Signal` objects.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Any, Optional

import pandas as pd


class Action(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


# --------------------------------------------------------------------------
# Configuration (extensible: add new fields with defaults, nothing breaks)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float
    brokerage: float = 0.0          # fraction of fill notional, e.g. 0.001 = 0.10%
    slippage: float = 0.0           # fraction of signal price, e.g. 0.0005 = 0.05%
    raise_on_rejection: bool = False  # True -> raise instead of recording rejections

    def __post_init__(self):
        if not _is_real(self.initial_capital) or not self.initial_capital > 0:
            raise ValueError("initial_capital must be a finite number > 0")
        for name in ("brokerage", "slippage"):
            v = getattr(self, name)
            if not _is_real(v) or not (0 <= v < 1):
                raise ValueError(f"{name} must be a finite fraction in [0, 1)")


# --------------------------------------------------------------------------
# Signal
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Signal:
    """Standardized internal signal. Fields are validated by `validate_signal`
    before execution; before validation they may hold raw/bad values."""
    timestamp: Any
    symbol: Any
    action: Any
    price: Any
    quantity: Any


def _is_real(v) -> bool:
    return (isinstance(v, numbers.Real) and not isinstance(v, bool)
            and math.isfinite(float(v)))


def _positive_float(v, name: str, errors: list) -> Optional[float]:
    if v is None:
        errors.append(f"missing {name}")
    elif not _is_real(v):
        errors.append(f"{name} must be a finite number, got {v!r}")
    elif not float(v) > 0:
        errors.append(f"{name} must be > 0, got {v!r}")
    else:
        return float(v)
    return None


def validate_signal(sig: Signal) -> tuple[Optional[Signal], list[str]]:
    """Returns (normalized_signal, []) or (None, [error, ...]).
    Normalization: timestamp -> pd.Timestamp, action -> Action (case/space
    insensitive), symbol stripped, price/quantity -> float."""
    errors: list[str] = []

    ts = None
    raw_ts = sig.timestamp
    if raw_ts is None:
        errors.append("missing timestamp")
    elif not isinstance(raw_ts, (str, datetime, date, pd.Timestamp)):
        errors.append(f"timestamp must be datetime-like, got {raw_ts!r}")
    else:
        try:
            ts = pd.Timestamp(raw_ts)
            if pd.isna(ts):
                errors.append("missing timestamp")
                ts = None
            elif ts.tzinfo is not None:
                errors.append("timezone-aware timestamps are not supported (v1); "
                              "normalize in the parser")
                ts = None
        except (ValueError, TypeError):
            errors.append(f"unparseable timestamp {raw_ts!r}")

    symbol = None
    if not isinstance(sig.symbol, str) or not sig.symbol.strip():
        errors.append(f"invalid or missing symbol {sig.symbol!r}")
    else:
        symbol = sig.symbol.strip()

    action = None
    try:
        a = sig.action.value if isinstance(sig.action, Action) else sig.action
        action = Action(str(a).strip().upper()) if isinstance(a, str) else None
    except ValueError:
        action = None
    if action is None:
        errors.append(f"invalid action {sig.action!r} (must be BUY or SELL)")

    price = _positive_float(sig.price, "price", errors)
    qty = _positive_float(sig.quantity, "quantity", errors)

    if errors:
        return None, errors
    return Signal(ts, symbol, action, price, qty), []


# --------------------------------------------------------------------------
# Execution / ledger records
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Fill:
    """Raw execution record for one signal."""
    timestamp: pd.Timestamp
    symbol: str
    action: Action
    signal_price: float      # price on the signal (pre-slippage)
    fill_price: float        # price after slippage
    quantity: float
    notional: float          # fill_price * quantity
    brokerage: float         # brokerage_rate * notional
    slippage_cost: float     # |fill_price - signal_price| * quantity (already inside fill_price)
    total_cost: float        # brokerage + slippage_cost
    cash_delta: float        # BUY: -(notional + brokerage); SELL: +(notional - brokerage)


@dataclass(frozen=True)
class Trade:
    """One completed (closed) long trade = a SELL fill closing some quantity.
    gross_pnl is before ALL costs (signal prices); net_pnl = gross - total cost."""
    symbol: str
    entry_timestamp: pd.Timestamp
    exit_timestamp: pd.Timestamp
    quantity: float
    entry_price: float        # avg signal price of the closed quantity
    exit_price: float         # signal price of the sell
    entry_fill_price: float   # avg fill price (after slippage)
    exit_fill_price: float
    gross_pnl: float
    brokerage: float          # entry share + exit
    slippage: float           # entry share + exit
    total_transaction_cost: float
    net_pnl: float
    return_pct: float         # net_pnl / (entry fill cost + entry brokerage)


@dataclass(frozen=True)
class RejectedSignal:
    index: int                # position in the input sequence
    signal: Signal            # as received
    stage: str                # "validation" | "portfolio"
    reasons: list = field(default_factory=list)


class SignalRejectedError(Exception):
    pass
