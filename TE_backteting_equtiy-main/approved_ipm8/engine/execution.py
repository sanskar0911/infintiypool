"""Layer 2 - Execution / cost model.

ALL cost assumptions live here (change them here only):

  * Slippage: adverse, as a fraction of the signal price.
        BUY  fill = price * (1 + slippage)
        SELL fill = price * (1 - slippage)
  * Brokerage: percentage of FILL notional (fill_price * quantity),
    charged on BOTH buys and sells.
  * Cash:  BUY  -> cash -= notional + brokerage
           SELL -> cash += notional - brokerage
  * Slippage cost (reporting only) = |fill - signal price| * quantity.
    It is already inside fill_price, so it is NOT deducted from cash again.
"""
from __future__ import annotations

from .models import Action, BacktestConfig, Fill, Signal


def slipped_price(price: float, action: Action, slippage: float) -> float:
    if action == Action.BUY:
        return price * (1.0 + slippage)
    return price * (1.0 - slippage)


def brokerage_charge(notional: float, brokerage_rate: float) -> float:
    return notional * brokerage_rate


def compute_fill(signal: Signal, brokerage_rate: float, slippage_rate: float) -> Fill:
    """Pure function: validated Signal + rates -> Fill. Independently testable."""
    fill_price = slipped_price(signal.price, signal.action, slippage_rate)
    notional = fill_price * signal.quantity
    brokerage = brokerage_charge(notional, brokerage_rate)
    slippage_cost = abs(fill_price - signal.price) * signal.quantity
    if signal.action == Action.BUY:
        cash_delta = -(notional + brokerage)
    else:
        cash_delta = notional - brokerage
    return Fill(
        timestamp=signal.timestamp, symbol=signal.symbol, action=signal.action,
        signal_price=signal.price, fill_price=fill_price, quantity=signal.quantity,
        notional=notional, brokerage=brokerage, slippage_cost=slippage_cost,
        total_cost=brokerage + slippage_cost, cash_delta=cash_delta,
    )


class ExecutionModel:
    def __init__(self, config: BacktestConfig):
        self.config = config

    def execute(self, signal: Signal) -> Fill:
        return compute_fill(signal, self.config.brokerage, self.config.slippage)
