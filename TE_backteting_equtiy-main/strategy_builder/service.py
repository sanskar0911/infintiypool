
"""
Unified Strategy Builder Service.

Connects ready-made and custom strategies to
the existing QUANTLAB backtesting engine.
"""

import sys
import math
import json
import re
import tempfile
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from strategy_builder.registry import StrategyRegistry
from strategy_builder.composer import StrategyComposer
from strategy_builder.schema import StrategyConfig
from strategy_builder.indicators import IndicatorEngine
from strategy_builder.extended_indicators import NEW_INDICATORS
from strategy_builder.conditions import ConditionEngine
from strategy_builder.executor import (
    StrategyExecutor,
    TRADE_COLUMNS
)

from signal_generation.data.loader import (
    load_symbol, get_symbol_list, get_nifty50_symbols, get_nse500_status, filter_by_sector
)

from engine.config import (
    BacktestConfig,
    InsufficientCashPolicy
)

from approved_ipm8.adapter import run_signal_file_backtest
from strategy_builder.realized_benchmark import compare_realized_benchmark


SIGNAL_COLUMNS = [
    "Stock",
    "Entry Date",
    "Entry Price",
    "Exit Date",
    "Close Price"
]

OUTPUT_ROOT = PROJECT_ROOT / "reports" / "strategy_builder"


class StrategyBuilderService:

    @staticmethod
    def list_templates():

        return StrategyRegistry.list_templates()

    @staticmethod
    def get_template(template_id):

        return StrategyRegistry.get_template(
            template_id
        ).to_dict()

    @staticmethod
    def create_strategy(payload):

        return StrategyComposer.create(payload)

    @staticmethod
    def customize_template(template_id, updates=None):

        return StrategyComposer.customize_template(
            template_id,
            updates
        )

    @staticmethod
    def normalize_symbols(symbols):

        if isinstance(symbols, str):
            symbols = [symbols]

        if not isinstance(symbols, (list, tuple)):
            raise ValueError(
                "Symbols must be a string or list"
            )

        normalized = []

        for symbol in symbols:

            if not isinstance(symbol, str):
                raise ValueError("Invalid stock symbol")

            symbol = symbol.strip().upper()

            if symbol.endswith(".NS"):
                symbol = symbol[:-3]

            if not re.fullmatch(r"[A-Z0-9][A-Z0-9&._-]{0,63}", symbol):
                raise ValueError(f"Invalid stock symbol: {symbol!r}")

            if symbol not in normalized:
                normalized.append(symbol)

        if not normalized:
            raise ValueError(
                "At least one stock is required"
            )

        return normalized

    @classmethod
    def resolve_symbols(cls, payload):
        """Resolve explicit stocks or one named local universe, never both."""
        universe = str(payload.get("universe", "selected")).lower()
        if universe == "selected":
            symbols = cls.normalize_symbols(payload.get("symbols"))
        else:
            if "symbols" in payload:
                raise ValueError("Choose either symbols or a named universe")
            if universe in {"all", "universe"}:
                symbols = get_symbol_list()
            elif universe == "nifty50":
                symbols = get_nifty50_symbols()
            elif universe == "nse500":
                status = get_nse500_status()
                if not status["available"]:
                    raise ValueError(status["reason"])
                symbols = status["symbols"]
            else:
                raise ValueError("Unknown universe; choose selected, nifty50, nse500 or all")
        return cls.normalize_symbols(filter_by_sector(symbols, payload.get("sector")))

    @staticmethod
    def parse_dates(start_date=None, end_date=None):
        def parse(value):
            if value is None or value == "":
                return None
            if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                raise ValueError("Dates must be YYYY-MM-DD")
            date = pd.Timestamp(value)
            if pd.isna(date):
                raise ValueError("Invalid date")
            return date
        start, end = parse(start_date), parse(end_date)
        if start is not None and end is not None and start > end:
            raise ValueError("Start date cannot exceed end date")
        return start, end

    @classmethod
    def chart_data(cls, symbol, config, start_date=None, end_date=None):
        """Aligned OHLC, technical outputs and raw condition events with full warm-up."""
        symbol = cls.normalize_symbols(symbol)[0]
        df = load_symbol(symbol)
        if df is None or df.empty:
            raise FileNotFoundError(f"No historical data for {symbol}")
        start, end = cls.parse_dates(start_date, end_date)
        indicators = IndicatorEngine.calculate_all(df, config.indicators)
        events = ConditionEngine.evaluate_strategy(df, indicators, config)
        selected = df.loc[start:end]
        if selected.empty:
            raise ValueError("No historical data in selected date range")
        dates = selected.index.strftime("%Y-%m-%d").tolist()
        idx = selected.index
        bars = [[date, *map(float, row)] for date, row in
                zip(dates, selected[["Open", "Close", "Low", "High"]].itertuples(index=False, name=None))]
        indicator_data = []
        price_outputs = {"SMA", "EMA", "VWAP", "BBANDS", "SUPERTREND", "DONCHIAN", "PRICE_RANGE"}
        for indicator in config.indicators:
            for name in StrategyComposer.get_indicator_outputs(indicator):
                indicator_data.append({
                    "name": name, "type": indicator.type,
                    "axis": ("price" if (indicator.type in NEW_INDICATORS and name.rsplit(".",1)[-1] in NEW_INDICATORS[indicator.type][3]) or (indicator.source in {"Open", "High", "Low", "Close", "Adj Close"}
                             and indicator.type in price_outputs
                             and not name.endswith((".direction", ".width"))) else "indicator"),
                    "values": indicators[name].reindex(idx).tolist()
                })
        selected_events = events.loc[idx]
        return {
            "symbol": symbol, "bars": bars, "indicators": indicator_data,
            "signal_events": {"entry": selected_events.index[selected_events["Entry"]].strftime("%Y-%m-%d").tolist(),
                              "exit": selected_events.index[selected_events["Exit"]].strftime("%Y-%m-%d").tolist()},
            "date_range": {"start": dates[0], "end": dates[-1]},
            "data_policy": "Local historical daily OHLCV; indicators use pre-range warm-up",
        }

    @classmethod
    def preview(cls, symbol, config, start_date=None, end_date=None, include_performance=False,
                initial_capital=10000000, risk_free_rate=0.06, slippage_bps=5, brokerage_bps=3):
        symbol = cls.normalize_symbols(symbol)[0]
        chart = cls.chart_data(symbol, config, start_date, end_date)
        df = load_symbol(symbol)
        result = StrategyExecutor.execute(symbol, df, config, start_date, end_date)
        trades = result["completed_trades"]
        chart.update(trades=trades.to_dict("records"), active_trades=result["active_trades"],
                     pending_orders=[result["pending_order"]] if result["pending_order"] else [])
        summary = result["summary"]
        preview = {
            "strategy_name": config.name, "strategy_type": config.strategy_type,
            **summary, "indicator_outputs": [item["name"] for item in chart["indicators"]],
            "recent_entry_dates": chart["signal_events"]["entry"][-10:],
            "recent_exit_dates": chart["signal_events"]["exit"][-10:],
            "config": config.to_dict(), "chart": chart,
            "historical_performance": None,
        }
        if include_performance:
            cfg = cls.create_backtest_config(config, initial_capital, risk_free_rate, slippage_bps, brokerage_bps)
            if trades.empty:
                preview["historical_performance"] = {"status": "NO_COMPLETED_TRADES", "metrics": None}
            else:
                # Avoid persistent report files for a quick preview.
                with tempfile.TemporaryDirectory() as tmp:
                    csv_path = Path(tmp) / "signals.csv"
                    trades[SIGNAL_COLUMNS].to_csv(csv_path, index=False)
                    backtest = run_signal_file_backtest(csv_path, cfg)
                preview["historical_performance"] = {
                    "status": "SUCCESS", "engine": "IPM8",
                    "analysis_scope": "COMPLETED_TRADES_ONLY", "metrics": backtest["metrics"],
                    "executed_trades": len(backtest["trades_df"]),
                    "benchmark": compare_realized_benchmark(backtest["metrics"], backtest["portfolio_df"], cfg.initial_capital)
                }
        return preview

    @classmethod
    def generate_signals(
        cls,
        symbols,
        config,
        start_date=None,
        end_date=None
    ):

        StrategyComposer.validate(config)

        symbols = cls.normalize_symbols(symbols)

        cls.parse_dates(start_date, end_date)

        completed_frames = []
        active_trades = []
        pending_orders = []
        stock_summaries = []
        errors = []

        for symbol in symbols:

            try:

                df = load_symbol(symbol)
                if df is None or df.empty:
                    raise ValueError(f"No historical data for {symbol}")

                result = StrategyExecutor.execute(
                    symbol=symbol,
                    df=df,
                    config=config,
                    start_date=start_date,
                    end_date=end_date
                )

                if not result["completed_trades"].empty:
                    completed_frames.append(result["completed_trades"])

                active_trades.extend(
                    result["active_trades"]
                )

                if result["pending_order"] is not None:

                    pending_orders.append({
                        "Stock": symbol,
                        **result["pending_order"]
                    })

                stock_summaries.append({
                    "Stock": symbol,
                    **result["summary"]
                })

            except Exception as error:

                errors.append({
                    "Stock": symbol,
                    "Error": str(error)
                })

        if completed_frames:

            completed_trades = pd.concat(
                completed_frames,
                ignore_index=True
            )

            completed_trades = completed_trades.sort_values(
                ["Entry Date", "Stock"]
            ).reset_index(drop=True)

        else:

            completed_trades = pd.DataFrame(
                columns=TRADE_COLUMNS
            )

        if not stock_summaries:
            status = "FAILED"
        elif errors:
            status = "PARTIAL_SUCCESS"
        else:
            status = "SUCCESS"

        return {
            "status": status,

            "strategy": config.to_dict(),

            "symbols": symbols,

            "start_date": (
                str(start_date) if start_date else None
            ),

            "end_date": (
                str(end_date) if end_date else None
            ),

            "completed_trades": completed_trades,

            "active_trades": active_trades,

            "pending_orders": pending_orders,

            "stock_summaries": stock_summaries,

            "errors": errors,

            "summary": {
                "requested_stocks": len(symbols),

                "successful_stocks": len(stock_summaries),

                "failed_stocks": len(errors),

                "completed_trades": len(completed_trades),

                "active_trades": len(active_trades),

                "pending_orders": len(pending_orders)
            }
        }

    @staticmethod
    def export_signals(result):

        run_id = uuid4().hex

        run_dir = OUTPUT_ROOT / run_id

        run_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        trades = result["completed_trades"]

        signal_path = run_dir / "signals.csv"

        detailed_path = run_dir / "detailed_trades.csv"

        active_path = run_dir / "active_trades.csv"

        pending_path = run_dir / "pending_orders.json"

        audit_path = run_dir / "audit.json"

        trades[SIGNAL_COLUMNS].to_csv(
            signal_path,
            index=False
        )

        trades.to_csv(
            detailed_path,
            index=False
        )

        active_columns = [
            "Stock",
            "Entry Date",
            "Entry Price",
            "Last Date",
            "Last Price",
            "Unrealized Return (%)",
            "Holding Bars",
            "Status"
        ]

        pd.DataFrame(
            result["active_trades"],
            columns=active_columns
        ).to_csv(
            active_path,
            index=False
        )

        with open(pending_path, "w") as file:

            json.dump(
                result["pending_orders"],
                file,
                indent=4,
                default=str
            )

        audit = {
            "run_id": run_id,

            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "status": result["status"],

            "strategy": result["strategy"],

            "symbols": result["symbols"],

            "start_date": result["start_date"],

            "end_date": result["end_date"],

            "summary": result["summary"],

            "stock_summaries": result["stock_summaries"],

            "errors": result["errors"],

            "active_trade_policy": "EXCLUDE_FROM_BACKTEST",

            "return_type": "GROSS_PRICE_RETURN"
        }

        with open(audit_path, "w") as file:

            json.dump(
                audit,
                file,
                indent=4,
                default=str
            )

        return {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "signal_file": str(signal_path),
            "detailed_trades_file": str(detailed_path),
            "active_trades_file": str(active_path),
            "pending_orders_file": str(pending_path),
            "audit_file": str(audit_path),
            "chart_url": f"/api/strategy-builder/runs/{run_id}/chart",
            "signal_download_url": f"/api/strategy-builder/runs/{run_id}/download?file=signals.csv",
            "audit_download_url": f"/api/strategy-builder/runs/{run_id}/download?file=audit.json",
            "backtest_url": f"/api/strategy-builder/runs/{run_id}/backtest",
        }

    @staticmethod
    def create_backtest_config(
        strategy,
        initial_capital=10000000.0,
        risk_free_rate=0.06,
        slippage_bps=5.0,
        brokerage_bps=3.0
    ):

        StrategyComposer.validate(strategy)

        initial_capital = float(initial_capital)
        risk_free_rate = float(risk_free_rate)
        slippage_bps = float(slippage_bps)
        brokerage_bps = float(brokerage_bps)

        if not math.isfinite(initial_capital) or initial_capital <= 0:
            raise ValueError("Invalid initial capital")

        if not math.isfinite(risk_free_rate) or risk_free_rate <= -1:
            raise ValueError("Invalid risk-free rate")

        if not math.isfinite(slippage_bps) or not 0 <= slippage_bps < 10000:
            raise ValueError("Invalid slippage")

        if not math.isfinite(brokerage_bps) or not 0 <= brokerage_bps < (10000 - 10) / 1.18:
            raise ValueError("Invalid brokerage")

        rules = strategy.trade_rules

        return BacktestConfig(

            initial_capital=initial_capital,

            position_size=rules.sizing_value / 100,

            sizing_basis="cash",

            sizing_mode=rules.sizing_mode,

            sizing_value=rules.sizing_value,

            respect_cash=True,

            slippage_bps=slippage_bps,

            brokerage_bps=brokerage_bps,

            stt_rate_sell=0.0010,

            stamp_duty_rate_buy=0.00015,

            gst_rate=0.18,

            risk_free_rate=risk_free_rate,

            allow_short_selling=False,

            terminal_force_close=False,

            insufficient_cash_policy=(
                InsufficientCashPolicy.REDUCE_QUANTITY
            )
        )

    @staticmethod
    def run_directory(run_id):
        if not isinstance(run_id, str) or not re.fullmatch(r"[a-f0-9]{32}", run_id):
            raise ValueError("Invalid strategy run ID")
        directory = OUTPUT_ROOT / run_id
        if not (directory / "audit.json").is_file():
            raise FileNotFoundError("Strategy run not found")
        return directory

    @classmethod
    def run_file(cls, run_id, filename):
        allowed = {"signals.csv", "detailed_trades.csv", "active_trades.csv",
                   "pending_orders.json", "audit.json"}
        if filename not in allowed:
            raise ValueError("Unsupported run artifact")
        file = cls.run_directory(run_id) / filename
        if not file.is_file():
            raise FileNotFoundError("Run artifact not found")
        return file

    @classmethod
    def load_run(cls, run_id):
        with cls.run_file(run_id, "audit.json").open() as handle:
            audit = json.load(handle)
        if audit.get("run_id") != run_id:
            raise ValueError("Invalid run audit")
        with cls.run_file(run_id, "pending_orders.json").open() as handle:
            pending = json.load(handle)
        return {
            **audit,
            "completed_trades": pd.read_csv(cls.run_file(run_id, "detailed_trades.csv")),
            "active_trades": pd.read_csv(cls.run_file(run_id, "active_trades.csv")).to_dict("records"),
            "pending_orders": pending,
        }

    @classmethod
    def run_chart(cls, run_id, symbol):
        generated = cls.load_run(run_id)
        symbol = cls.normalize_symbols(symbol)[0]
        successful = {row["Stock"]: row for row in generated["stock_summaries"]}
        if symbol not in successful:
            raise ValueError("No successfully generated data for this symbol")
        config = StrategyComposer.validate(StrategyConfig.from_dict(generated["strategy"]))
        chart = cls.chart_data(symbol, config,
                               successful[symbol].get("first_date", generated.get("start_date")),
                               successful[symbol].get("last_date", generated.get("end_date")))
        trades = generated["completed_trades"]
        chart.update(
            run_id=run_id, trades=trades.loc[trades["Stock"] == symbol].to_dict("records"),
            active_trades=[t for t in generated["active_trades"] if t["Stock"] == symbol],
            pending_orders=[t for t in generated["pending_orders"] if t["Stock"] == symbol],
            price_data_note="Candles and overlays use the currently installed historical dataset; trade markers are from the persisted run."
        )
        return chart

    @classmethod
    def backtest_run(cls, run_id, initial_capital=10000000.0, risk_free_rate=0.06,
                     slippage_bps=5.0, brokerage_bps=3.0):
        generated = cls.load_run(run_id)
        config = StrategyComposer.validate(StrategyConfig.from_dict(generated["strategy"]))
        cfg = cls.create_backtest_config(config, initial_capital, risk_free_rate, slippage_bps, brokerage_bps)
        if generated["status"] == "FAILED" or generated["completed_trades"].empty:
            return {"status": "FAILED" if generated["status"] == "FAILED" else "NO_COMPLETED_TRADES",
                    "message": "Signal generation failed" if generated["status"] == "FAILED" else "No completed trades available",
                    "run_id": run_id, "generation": generated, "backtest": None}
        backtest_id = uuid4().hex
        directory = cls.run_directory(run_id) / "backtests" / backtest_id
        directory.mkdir(parents=True, exist_ok=False)
        backtest = run_signal_file_backtest(cls.run_file(run_id, "signals.csv"), cfg, str(directory))
        executed = len(backtest["trades_df"])
        benchmark = compare_realized_benchmark(backtest["metrics"], backtest["portfolio_df"], cfg.initial_capital)
        summary = {**generated["summary"], "executed_trades": executed,
                   "unexecuted_completed_signals": len(generated["completed_trades"]) - executed,
                   "initial_capital": cfg.initial_capital, "sizing_mode": "pct_cash",
                   "sizing_value": config.trade_rules.sizing_value}
        for name, value in (("backtest_config.json", cfg.to_dict()), ("summary.json", summary), ("benchmark.json", benchmark)):
            (directory / name).write_text(json.dumps(value, indent=4, default=str))
        return {"status": generated["status"], "run_id": run_id, "backtest_id": backtest_id,
                "generation": generated, "backtest": backtest, "backtest_config": cfg.to_dict(),
                "summary": summary, "benchmark": benchmark, "analysis_scope": "COMPLETED_TRADES_ONLY",
                "backtest_dir": str(directory)}

    @classmethod
    def run_backtest(cls, symbols, config, start_date=None, end_date=None,
                     initial_capital=10000000.0, risk_free_rate=0.06,
                     slippage_bps=5.0, brokerage_bps=3.0):
        # Validate before creating the signal artifact, then backtest that exact artifact.
        cls.create_backtest_config(config, initial_capital, risk_free_rate, slippage_bps, brokerage_bps)
        generated = cls.generate_signals(symbols, config, start_date, end_date)
        files = cls.export_signals(generated)
        result = cls.backtest_run(files["run_id"], initial_capital, risk_free_rate,
                                  slippage_bps, brokerage_bps)
        return {**result, "files": files}
