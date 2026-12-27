
"""
Unified Strategy Builder Service.

Connects ready-made and custom strategies to
the existing QUANTLAB backtesting engine.
"""

import sys
import math
import json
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
from strategy_builder.executor import (
    StrategyExecutor,
    TRADE_COLUMNS
)

from signal_generation.data.loader import load_symbol

from engine.config import (
    BacktestConfig,
    InsufficientCashPolicy
)

from engine.signal_ingestion import (
    run_signal_file_backtest
)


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

            if not symbol:
                raise ValueError("Empty stock symbol")

            if symbol not in normalized:
                normalized.append(symbol)

        if not normalized:
            raise ValueError(
                "At least one stock is required"
            )

        return normalized

    @classmethod
    def preview(cls, symbol, config):

        symbol = cls.normalize_symbols(symbol)[0]

        df = load_symbol(symbol)

        return StrategyComposer.preview(df, config)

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

        if start_date and end_date:
            if pd.Timestamp(start_date) > pd.Timestamp(end_date):
                raise ValueError(
                    "Start date cannot exceed end date"
                )

        completed_frames = []
        active_trades = []
        pending_orders = []
        stock_summaries = []
        errors = []

        for symbol in symbols:

            try:

                df = load_symbol(symbol)

                result = StrategyExecutor.execute(
                    symbol=symbol,
                    df=df,
                    config=config,
                    start_date=start_date,
                    end_date=end_date
                )

                completed_frames.append(
                    result["completed_trades"]
                )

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
            "audit_file": str(audit_path)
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

        if not math.isfinite(risk_free_rate):
            raise ValueError("Invalid risk-free rate")

        if not math.isfinite(slippage_bps) or not 0 <= slippage_bps < 10000:
            raise ValueError("Invalid slippage")

        if not math.isfinite(brokerage_bps) or brokerage_bps < 0:
            raise ValueError("Invalid brokerage")

        rules = strategy.trade_rules

        return BacktestConfig(

            initial_capital=initial_capital,

            position_size=0.05,

            sizing_basis="equity",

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

    @classmethod
    def run_backtest(
        cls,
        symbols,
        config,
        start_date=None,
        end_date=None,
        initial_capital=10000000.0,
        risk_free_rate=0.06,
        slippage_bps=5.0,
        brokerage_bps=3.0
    ):

        backtest_config = cls.create_backtest_config(
            strategy=config,
            initial_capital=initial_capital,
            risk_free_rate=risk_free_rate,
            slippage_bps=slippage_bps,
            brokerage_bps=brokerage_bps
        )

        generated = cls.generate_signals(
            symbols=symbols,
            config=config,
            start_date=start_date,
            end_date=end_date
        )

        files = cls.export_signals(generated)

        if generated["status"] == "FAILED":

            return {
                "status": "FAILED",
                "message": "Signal generation failed",
                "generation": generated,
                "files": files,
                "backtest": None
            }

        if generated["completed_trades"].empty:

            return {
                "status": "NO_COMPLETED_TRADES",
                "message": "No completed trades available",
                "generation": generated,
                "files": files,
                "backtest": None
            }

        output_dir = (
            Path(files["run_dir"]) / "backtest"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        backtest = run_signal_file_backtest(
            file_input=files["signal_file"],
            config=backtest_config,
            output_dir=str(output_dir)
        )

        executed = len(backtest["trades_df"])

        generated_count = len(
            generated["completed_trades"]
        )

        summary = {
            **generated["summary"],

            "executed_trades": executed,

            "unexecuted_completed_signals": (
                generated_count - executed
            ),

            "initial_capital": initial_capital,

            "sizing_mode": config.trade_rules.sizing_mode,

            "sizing_value": config.trade_rules.sizing_value
        }

        with open(
            output_dir / "backtest_config.json", "w"
        ) as file:

            json.dump(
                backtest_config.to_dict(),
                file,
                indent=4,
                default=str
            )

        with open(
            output_dir / "summary.json", "w"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
                default=str
            )

        return {
            "status": generated["status"],

            "run_id": files["run_id"],

            "generation": generated,

            "files": files,

            "backtest": backtest,

            "backtest_config": backtest_config.to_dict(),

            "summary": summary,

            "analysis_scope": "COMPLETED_TRADES_ONLY"
        }
