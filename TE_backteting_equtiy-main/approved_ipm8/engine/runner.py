"""Pipelines. run_stock_csv() is the PRIMARY signal-file engine; run_ohlcv() is an optional,
separate market-data verification tool that never feeds the primary result."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .csv_loader import file_period_end, load_signal_rows
from .sf_model import SFConfig, simulate
from .ohlcv import BarStore
from .ohlcv_model import OHLCVConfig, simulate_ohlcv
from .ohlcv_metrics import compute_ohlcv_report, mtm_monthly_returns, mtm_yearly_returns
from . import report_metrics as rm


class SignalInputError(ValueError):
    """The signal file has rows with missing/invalid dates or prices (never silently repaired)."""


ASSUMPTIONS_TEXT = """SIGNAL-FILE BACKTEST: INPUTS AND ASSUMPTIONS

Input: {name} ({n} signal trade rows parsed; source file left unchanged)
Period end: {end} ({end_src})
Initial capital: INR {cap:,.2f}
Allocation per entry: {alloc:.2f}% of current available cash (long-only, whole shares, no leverage)
Slippage: {slip:.4f}% per side (raises buy price, lowers sell price)
Buy charges: {bchg:.4f}% of buy-side trade value; sell charges: {schg:.4f}% of sell-side trade value
Annual risk-free rate: {rf:.2f}% (trade-level Sharpe / Sortino)
Event order per date: scheduled exits, then entries alphabetically by symbol, then the terminal close of active rows
Skipped trades (see skipped_trades.csv): symbol already held, or allocation cannot buy one whole share
Active rows are force-closed on the period-end date at their supplied Close Price

The input is a trade-pair signal file. No OHLCV series is used to create or filter results.
Equity and drawdown are REALIZED-EVENT curves (they change only on exits), not daily mark-to-market.
Sharpe / Sortino are trade-level estimates: net return on buy cost, rf prorated per holding period,
annualised by sqrt(365 / mean holding days). Annualised volatility is not calculated.
"""


@dataclass
class BacktestRunResult:
    config: SFConfig
    trades_log: pd.DataFrame
    skipped_trades: pd.DataFrame         # duplicate open position / insufficient allocation (symbol, entry date, reason)
    rejected_rows: pd.DataFrame          # invalid file rows (only populated with allow_invalid_rows)
    cash_ledger: pd.DataFrame
    metrics: dict
    equity_curve: pd.Series              # realized-event equity
    drawdown_curve: pd.DataFrame
    monthly_returns: pd.DataFrame
    yearly_returns: pd.DataFrame
    source_name: str = "signal file"
    rows_loaded: int = 0
    period_end: object = None
    period_end_source: str = ""

    @property
    def active_trades(self) -> pd.DataFrame:
        """Trades that were ACTIVE in the file and force-closed at the period end."""
        return self.trades_log[self.trades_log["IsActiveForceClosed"]] if len(self.trades_log) else self.trades_log

    def assumptions_text(self) -> str:
        c = self.config
        return ASSUMPTIONS_TEXT.format(
            name=self.source_name, n=self.rows_loaded, end=str(self.period_end)[:10],
            end_src=self.period_end_source, cap=c.initial_capital, alloc=c.allocation_pct * 100,
            slip=c.slippage * 100, bchg=c.buy_charge * 100, schg=c.sell_charge * 100,
            rf=c.risk_free_rate * 100)

    def save(self, out_dir) -> list[Path]:
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        files = {
            "trades_log.csv": self.trades_log,
            "skipped_trades.csv": self.skipped_trades,
            "cash_ledger.csv": self.cash_ledger,
            "equity_curve.csv": self.equity_curve.reset_index(),
            "drawdown_curve.csv": self.drawdown_curve.reset_index(),
            "monthly_returns.csv": self.monthly_returns,
            "yearly_returns.csv": self.yearly_returns,
            "metrics.csv": pd.DataFrame({"metric": list(self.metrics), "value": list(self.metrics.values())}),
        }
        if len(self.rejected_rows):
            files["unparseable_rows.csv"] = self.rejected_rows
        paths = []
        for name, df in files.items():
            p = out / name; df.to_csv(p, index=False); paths.append(p)
        p = out / "assumptions.txt"; p.write_text(self.assumptions_text()); paths.append(p)
        return paths

    def save_excel(self, path) -> Path:
        path = Path(path)
        with pd.ExcelWriter(path, engine="openpyxl") as xw:
            pd.DataFrame({"Metric": list(self.metrics),
                          "Value": [str(v) if isinstance(v, pd.Timestamp) else v for v in self.metrics.values()]}) \
                .to_excel(xw, sheet_name="Metrics", index=False)
            self.trades_log.to_excel(xw, sheet_name="Trades Log", index=False)
            self.skipped_trades.to_excel(xw, sheet_name="Skipped Trades", index=False)
            self.cash_ledger.to_excel(xw, sheet_name="Cash Ledger", index=False)
            self.drawdown_curve.reset_index().to_excel(xw, sheet_name="Equity & Drawdown", index=False)
            self.monthly_returns.to_excel(xw, sheet_name="Monthly Returns", index=False)
            self.yearly_returns.to_excel(xw, sheet_name="Yearly Returns", index=False)
            for ws in xw.book.worksheets:
                ws.freeze_panes = "A2"; ws.auto_filter.ref = ws.dimensions
                for col in ws.columns:
                    w = max((len(str(c.value)) if c.value is not None else 0) for c in col[:200])
                    ws.column_dimensions[col[0].column_letter].width = min(max(w + 2, 12), 34)
        return path


def run_stock_csv(path, config: SFConfig | None = None, allow_invalid_rows: bool = False) -> BacktestRunResult:
    """Primary engine: signal file -> shared-cash simulation -> trades log, metrics, curves."""
    cfg = config or SFConfig()
    rows, unparseable = load_signal_rows(path)
    if any(r.entry_price != r.entry_price or r.close_price != r.close_price for r in rows):
        raise SignalInputError("this signal file has no execution prices (timeline format); the primary "
                               "engine needs the trade-pair format (Stock, Entry Date, Entry Price, "
                               "Exit Date, Close Price)")
    if len(unparseable) and not allow_invalid_rows:
        raise SignalInputError(
            f"{len(unparseable)} signal row(s) have missing/invalid dates or prices; fix the file "
            f"(or pass --allow-invalid-rows to skip them and list them in unparseable_rows.csv):\n"
            + unparseable.to_string(index=False))
    period_end = file_period_end(path)
    log, skipped, ledger, meta = simulate(rows, cfg, period_end)
    eq = rm.equity_curve(log, cfg)
    metrics = rm.compute_report(log, cfg)
    metrics.update({
        "Signal Trade Count": len(rows),
        "Skipped Trades": len(skipped),
        "Active Trades Force-Closed": int(meta["active_rows"]),
        "Period End": meta["end_date"],
        "Risk-Free Rate (annual %)": cfg.risk_free_rate * 100,
        "Allocation Fraction (%)": cfg.allocation_pct * 100,
        "Slippage per side (%)": cfg.slippage * 100,
        "Buy Charge Rate (%)": cfg.buy_charge * 100,
        "Sell Charge Rate (%)": cfg.sell_charge * 100,
    })
    return BacktestRunResult(
        config=cfg, trades_log=log, skipped_trades=skipped, rejected_rows=unparseable,
        cash_ledger=ledger, metrics=metrics, equity_curve=eq, drawdown_curve=rm.drawdown_curve(eq),
        monthly_returns=rm.monthly_returns(log, cfg), yearly_returns=rm.yearly_returns(log, cfg),
        source_name=Path(path).name, rows_loaded=len(rows), period_end=meta["end_date"],
        period_end_source="latest date in the file's Date column" if period_end is not None
        else "latest entry/exit date in the trade rows")


# ====================================================================== OHLCV engine
OHLCV_ASSUMPTIONS_TEXT = """BACKTEST INPUT AND ASSUMPTIONS (IPM8 - OHLCV engine)

Signal file: {name} ({n} rows loaded)    OHLCV folder: {folder}
Initial capital: INR {cap:,.2f}
Allocation per new position: {alloc:.2f}% of currently available cash; whole shares (floor); long-only, no leverage
Execution: signal dated T fills at the OPEN of the first OHLCV bar strictly after T
  buy fill = next Open x (1 + {slip:.4f}%);  sell fill = next Open x (1 - {slip:.4f}%)
Charges: buy {bchg:.4f}% of buy turnover (reserved before sizing); sell {schg:.4f}% of sell turnover
Ordering: sells of held positions, then buys alphabetically, then same-day sells; one open position per symbol
End of signal period: {end}. ALL active positions are sold at each symbol's last available Close on or before
  that date, with sell slippage and charges (the test does not extend to today's data)
Statuses: VERIFIED (executed on real bars), UNVERIFIED (no mapping / bars / required next bar),
  SKIPPED (duplicate position or unaffordable allocation). Counts: verified {nv}, unverified {nu}, skipped {ns}
Risk-free rate {rf:.2f}% annual; {td:.0f} trading days; Sharpe/Sortino/volatility/drawdown use the daily
  mark-to-market equity curve (cash + qty x last available Close)

NOTES
No prices are invented. fill_engine records how each fill was produced; fills are produced directly from the
OHLCV next-bar rule (no Backtrader replay and no Yahoo Finance lookup in this project).
Never present the verified subset as the full signal-file universe: report the unverified and skipped counts with the metrics.
"""


@dataclass
class OHLCVRunResult:
    config: OHLCVConfig
    trades_log: pd.DataFrame
    status: pd.DataFrame                 # one row per signal row: VERIFIED / UNVERIFIED / SKIPPED + reason
    unparseable: pd.DataFrame
    cash_ledger: pd.DataFrame
    equity_curve: pd.Series              # daily mark-to-market
    drawdown_curve: pd.DataFrame
    monthly_returns: pd.DataFrame
    yearly_returns: pd.DataFrame
    metrics: dict
    symbol_map_template: pd.DataFrame
    source_name: str = "signal file"
    folder: str = ""
    rows_loaded: int = 0
    end_date: object = None

    @property
    def active_trades(self) -> pd.DataFrame:
        return self.trades_log[self.trades_log["IsActiveForceClosed"]] if len(self.trades_log) else self.trades_log

    @property
    def unverified(self) -> pd.DataFrame:
        return self.status[self.status["Status"] == "UNVERIFIED"]

    @property
    def skipped(self) -> pd.DataFrame:
        return self.status[self.status["Status"] == "SKIPPED"]

    def assumptions_text(self) -> str:
        c = self.config
        vc = self.status["Status"].value_counts() if len(self.status) else {}
        return OHLCV_ASSUMPTIONS_TEXT.format(
            name=self.source_name, n=self.rows_loaded, folder=self.folder, cap=c.initial_capital,
            alloc=c.allocation_pct * 100, slip=c.slippage * 100, bchg=c.buy_charge * 100,
            schg=c.sell_charge * 100, end=str(self.end_date)[:10], rf=c.risk_free_rate * 100,
            td=c.trading_days, nv=int(vc.get("VERIFIED", 0)), nu=int(vc.get("UNVERIFIED", 0)),
            ns=int(vc.get("SKIPPED", 0)))

    def save(self, out_dir) -> list[Path]:
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        eq = self.equity_curve.reset_index() if len(self.equity_curve) else pd.DataFrame(columns=["date", "equity"])
        files = {
            "trades_log.csv": self.trades_log,
            "trade_status.csv": self.status,
            "unverified_trades.csv": self.unverified,
            "skipped_trades.csv": self.skipped,
            "cash_ledger.csv": self.cash_ledger,
            "equity_curve_daily_mtm.csv": eq,
            "drawdown_curve.csv": self.drawdown_curve.reset_index(),
            "monthly_returns.csv": self.monthly_returns.reset_index(),
            "yearly_returns.csv": self.yearly_returns,
            "metrics.csv": pd.DataFrame({"metric": list(self.metrics), "value": list(self.metrics.values())}),
        }
        if len(self.unparseable):
            files["unparseable_rows.csv"] = self.unparseable
        if len(self.symbol_map_template):
            files["symbol_map_template.csv"] = self.symbol_map_template
        paths = []
        for name, df in files.items():
            p = out / name; df.to_csv(p, index=False); paths.append(p)
        p = out / "assumptions.txt"; p.write_text(self.assumptions_text()); paths.append(p)
        return paths

    def save_excel(self, path) -> Path:
        path = Path(path)
        with pd.ExcelWriter(path, engine="openpyxl") as xw:
            pd.DataFrame({"Metric": list(self.metrics), "Value": [str(v) if isinstance(v, (pd.Timestamp,)) else v
                                                                 for v in self.metrics.values()]}) \
                .to_excel(xw, sheet_name="Metrics", index=False)
            self.trades_log.to_excel(xw, sheet_name="Trades Log", index=False)
            self.status.to_excel(xw, sheet_name="Trade Status", index=False)
            self.unverified.to_excel(xw, sheet_name="Unverified", index=False)
            self.skipped.to_excel(xw, sheet_name="Skipped", index=False)
            self.cash_ledger.to_excel(xw, sheet_name="Cash Ledger", index=False)
            self.drawdown_curve.reset_index().to_excel(xw, sheet_name="Equity & Drawdown", index=False)
            self.monthly_returns.reset_index().to_excel(xw, sheet_name="Monthly Returns", index=False)
            self.yearly_returns.to_excel(xw, sheet_name="Yearly Returns", index=False)
            if len(self.symbol_map_template):
                self.symbol_map_template.to_excel(xw, sheet_name="Symbol Map Template", index=False)
            for ws in xw.book.worksheets:
                ws.freeze_panes = "A2"; ws.auto_filter.ref = ws.dimensions
                for col in ws.columns:
                    w = max((len(str(c.value)) if c.value is not None else 0) for c in col[:200])
                    ws.column_dimensions[col[0].column_letter].width = min(max(w + 2, 12), 34)
        return path


def run_ohlcv(path, ohlcv_dir, config: OHLCVConfig | None = None, symbol_map=None) -> OHLCVRunResult:
    """Signal file + folder of TICKER.NS.csv bars -> shared-cash OHLCV backtest."""
    cfg = config or OHLCVConfig()
    rows, unparseable = load_signal_rows(path)
    store = BarStore(ohlcv_dir, symbol_map)
    log, status, ledger, equity, meta = simulate_ohlcv(rows, store, cfg)
    vc = status["Status"].value_counts() if len(status) else {}
    dup = int(status["Reason"].str.startswith("duplicate").sum()) if len(status) else 0
    counts = {"rows_loaded": len(rows), "verified": int(vc.get("VERIFIED", 0)),
              "unverified": int(vc.get("UNVERIFIED", 0)), "skipped": int(vc.get("SKIPPED", 0)),
              "duplicates": dup, "active_closed": int(log["IsActiveForceClosed"].sum()) if len(log) else 0,
              "end_date": meta["end_date"]}
    metrics = compute_ohlcv_report(log, equity, cfg, counts)
    dd = rm.drawdown_curve(equity)
    monthly = mtm_monthly_returns(equity, cfg.initial_capital) if len(equity) else pd.DataFrame()
    yearly = mtm_yearly_returns(equity, cfg.initial_capital) if len(equity) else pd.DataFrame()
    return OHLCVRunResult(
        config=cfg, trades_log=log, status=status, unparseable=unparseable, cash_ledger=ledger,
        equity_curve=equity, drawdown_curve=dd, monthly_returns=monthly, yearly_returns=yearly,
        metrics=metrics, symbol_map_template=store.suggestions([r.symbol for r in rows]),
        source_name=Path(path).name, folder=str(ohlcv_dir), rows_loaded=len(rows), end_date=meta["end_date"])
