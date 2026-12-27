"""Layer 4 - Backtesting engine: validate -> sort -> execute -> portfolio -> metrics.

Equity / returns assumptions (change here if the mentor specifies otherwise):
  * An event snapshot of the portfolio is taken after every executed fill.
  * Daily equity curve: last event snapshot of each calendar day, laid on a
    business-day calendar (plus any weekend signal dates) and forward-filled.
    metrics.py assumes daily bars (sqrt(252), day-count drawdown duration).
  * A baseline point (initial capital) is placed one business day BEFORE the
    first valid signal, so day-one costs show up as a return.
  * Open positions are valued at the signal price of their latest fill
    (there is no market data in this phase).
  * returns = equity.pct_change().dropna()  (portfolio-level, not trade-level).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import pandas as pd

from .execution import ExecutionModel
from .metrics_adapter import compute_metrics
from .models import (BacktestConfig, Fill, RejectedSignal, Signal,
                     SignalRejectedError, Trade, validate_signal)
from .portfolio import Portfolio, PortfolioError, Position


@dataclass
class BacktestResult:
    config: BacktestConfig
    fills: list[Fill]
    trades: list[Trade]
    rejected: list[RejectedSignal]
    equity_events: pd.DataFrame      # one row per executed fill (+ baseline/final)
    equity_curve: pd.Series          # daily portfolio value
    returns: pd.Series               # daily portfolio returns
    ending_cash: float
    open_positions: dict[str, Position]
    metrics: dict = field(default_factory=dict)

    @property
    def ending_portfolio_value(self) -> float:
        return self.ending_cash + sum(p.market_value for p in self.open_positions.values())

    def trade_ledger(self) -> pd.DataFrame:
        return pd.DataFrame([t.__dict__ for t in self.trades])

    def fills_ledger(self) -> pd.DataFrame:
        rows = [{**f.__dict__, "action": f.action.value} for f in self.fills]
        return pd.DataFrame(rows)

    def rejected_ledger(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "index": r.index, "stage": r.stage, "reasons": "; ".join(r.reasons),
            "timestamp": r.signal.timestamp, "symbol": r.signal.symbol,
            "action": r.signal.action, "price": r.signal.price,
            "quantity": r.signal.quantity} for r in self.rejected])


def build_daily_equity(events: pd.DataFrame) -> pd.Series:
    if events.empty:
        return pd.Series([], dtype=float, index=pd.DatetimeIndex([], name="date"))
    s = pd.Series(events["portfolio_value"].to_numpy(),
                  index=events.index.normalize())
    s = s[~s.index.duplicated(keep="last")]
    idx = pd.bdate_range(s.index.min(), s.index.max()).union(s.index)
    out = s.reindex(idx).ffill()
    out.index.name = "date"
    out.name = "equity"
    return out


class BacktestEngine:
    def __init__(self, config: BacktestConfig, execution_model: Optional[ExecutionModel] = None):
        self.config = config
        self.execution = execution_model or ExecutionModel(config)

    def run(self, signals: Iterable[Signal]) -> BacktestResult:
        cfg = self.config
        rejected: list[RejectedSignal] = []

        def reject(i, sig, stage, reasons):
            r = RejectedSignal(i, sig, stage, list(reasons))
            if cfg.raise_on_rejection:
                raise SignalRejectedError(f"signal #{i} rejected at {stage}: {'; '.join(reasons)}")
            rejected.append(r)

        # 1. validate (never silently drop)
        valid: list[tuple[int, Signal]] = []
        for i, sig in enumerate(signals):
            norm, errors = validate_signal(sig)
            if norm is None:
                reject(i, sig, "validation", errors)
            else:
                valid.append((i, norm))

        # 2. chronological order (stable: ties keep input order)
        valid.sort(key=lambda t: t[1].timestamp)

        # 3. execute
        pf = Portfolio(cfg.initial_capital)
        fills: list[Fill] = []
        trades: list[Trade] = []
        rows: list[dict] = []
        if valid:
            first_day = valid[0][1].timestamp.normalize()
            baseline = first_day - pd.offsets.BDay(1)
            rows.append(pf.snapshot(baseline))

        for i, sig in valid:
            fill = self.execution.execute(sig)
            try:
                trade = pf.apply_fill(fill)
            except PortfolioError as e:
                reject(i, sig, "portfolio", [str(e)])
                continue
            fills.append(fill)
            if trade is not None:
                trades.append(trade)
            rows.append(pf.snapshot(sig.timestamp))

        if valid:  # final snapshot so the curve spans the whole signal range
            rows.append(pf.snapshot(valid[-1][1].timestamp))

        events = pd.DataFrame(rows).set_index("timestamp") if rows else pd.DataFrame(
            columns=["cash", "positions_value", "portfolio_value",
                     "realized_pnl", "unrealized_pnl"])

        # 4. equity -> returns -> metrics
        equity = build_daily_equity(events)
        returns = equity.pct_change().dropna()
        returns.name = "returns"
        metrics = compute_metrics(
            equity=equity, returns=returns,
            trade_pnls=[t.net_pnl for t in trades],
            transaction_costs=[f.total_cost for f in fills],
            starting_capital=cfg.initial_capital,
            fill_notionals=[f.notional for f in fills])

        return BacktestResult(
            config=cfg, fills=fills, trades=trades, rejected=rejected,
            equity_events=events, equity_curve=equity, returns=returns,
            ending_cash=pf.cash, open_positions=dict(pf.positions), metrics=metrics)
