"""Layer 3 - Portfolio management (long-only, no leverage, no shorting).

Position accounting = average cost.
  * entry_brokerage / entry_slippage are carried on the position and allocated
    proportionally to the quantity when a SELL closes part of it.
  * Trade.gross_pnl = (exit signal price - avg entry signal price) * qty
    Trade.net_pnl   = gross_pnl - (entry+exit brokerage) - (entry+exit slippage)
                    = (exit_fill - avg entry_fill) * qty - brokerage
  * Marking: each open position is valued at the signal price of its latest
    executed fill (no market data in this phase).
  * unrealized_pnl = market value - (qty * avg_fill_price + open entry brokerage)
  * Identity (tested): portfolio_value = initial_capital + realized_pnl + unrealized_pnl
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from .models import Action, Fill, Trade

EPS = 1e-9


class PortfolioError(Exception):
    """Raised when a fill would create an impossible portfolio state."""


@dataclass
class Position:
    symbol: str
    quantity: float
    avg_fill_price: float
    avg_signal_price: float
    entry_brokerage: float
    entry_slippage: float
    opened_at: pd.Timestamp
    last_price: float

    @property
    def market_value(self) -> float:
        return self.quantity * self.last_price

    @property
    def cost_basis(self) -> float:
        return self.quantity * self.avg_fill_price + self.entry_brokerage

    @property
    def unrealized_pnl(self) -> float:
        return self.market_value - self.cost_basis


class Portfolio:
    def __init__(self, initial_capital: float):
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.positions: dict[str, Position] = {}
        self.realized_pnl = 0.0

    # ---- state ----------------------------------------------------------
    @property
    def positions_value(self) -> float:
        return sum(p.market_value for p in self.positions.values())

    @property
    def unrealized_pnl(self) -> float:
        return sum(p.unrealized_pnl for p in self.positions.values())

    @property
    def value(self) -> float:
        return self.cash + self.positions_value

    def snapshot(self, timestamp: pd.Timestamp) -> dict:
        return {
            "timestamp": timestamp,
            "cash": self.cash,
            "positions_value": self.positions_value,
            "portfolio_value": self.value,
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": self.unrealized_pnl,
        }

    # ---- fills ----------------------------------------------------------
    def apply_fill(self, fill: Fill) -> Optional[Trade]:
        """Apply a fill. Returns a Trade for SELLs, None for BUYs.
        Raises PortfolioError (state untouched) if the fill is impossible."""
        if fill.action == Action.BUY:
            return self._buy(fill)
        return self._sell(fill)

    def _buy(self, fill: Fill) -> None:
        needed = fill.notional + fill.brokerage
        if needed > self.cash + EPS:
            raise PortfolioError(
                f"insufficient cash: need {needed:.2f}, have {self.cash:.2f}")
        self.cash += fill.cash_delta
        pos = self.positions.get(fill.symbol)
        if pos is None:
            self.positions[fill.symbol] = Position(
                symbol=fill.symbol, quantity=fill.quantity,
                avg_fill_price=fill.fill_price, avg_signal_price=fill.signal_price,
                entry_brokerage=fill.brokerage, entry_slippage=fill.slippage_cost,
                opened_at=fill.timestamp, last_price=fill.signal_price)
        else:
            new_qty = pos.quantity + fill.quantity
            pos.avg_fill_price = (pos.quantity * pos.avg_fill_price
                                  + fill.quantity * fill.fill_price) / new_qty
            pos.avg_signal_price = (pos.quantity * pos.avg_signal_price
                                    + fill.quantity * fill.signal_price) / new_qty
            pos.entry_brokerage += fill.brokerage
            pos.entry_slippage += fill.slippage_cost
            pos.quantity = new_qty
            pos.last_price = fill.signal_price
        return None

    def _sell(self, fill: Fill) -> Trade:
        pos = self.positions.get(fill.symbol)
        held = pos.quantity if pos else 0.0
        if pos is None:
            raise PortfolioError(f"no open position in {fill.symbol} to sell")
        if fill.quantity > held + EPS:
            raise PortfolioError(
                f"insufficient position: sell {fill.quantity} {fill.symbol}, hold {held}")

        qty = min(fill.quantity, held)
        frac = qty / held
        entry_brk = pos.entry_brokerage * frac
        entry_slp = pos.entry_slippage * frac

        gross = (fill.signal_price - pos.avg_signal_price) * qty
        brokerage = entry_brk + fill.brokerage
        slippage = entry_slp + fill.slippage_cost
        total_cost = brokerage + slippage
        net = gross - total_cost
        entry_cost = qty * pos.avg_fill_price + entry_brk

        trade = Trade(
            symbol=fill.symbol, entry_timestamp=pos.opened_at,
            exit_timestamp=fill.timestamp, quantity=qty,
            entry_price=pos.avg_signal_price, exit_price=fill.signal_price,
            entry_fill_price=pos.avg_fill_price, exit_fill_price=fill.fill_price,
            gross_pnl=gross, brokerage=brokerage, slippage=slippage,
            total_transaction_cost=total_cost, net_pnl=net,
            return_pct=net / entry_cost)

        self.cash += fill.cash_delta
        self.realized_pnl += net
        pos.quantity -= qty
        pos.entry_brokerage -= entry_brk
        pos.entry_slippage -= entry_slp
        pos.last_price = fill.signal_price
        if pos.quantity <= EPS:
            del self.positions[fill.symbol]
        return trade
