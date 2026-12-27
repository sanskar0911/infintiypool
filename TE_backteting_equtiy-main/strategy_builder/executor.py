
"""
Strategy Execution Engine.

Converts strategy events into completed and active trades.
Supports long-only equity strategies and risk management.
"""

import math

import pandas as pd

from strategy_builder.composer import StrategyComposer
from strategy_builder.indicators import IndicatorEngine
from strategy_builder.conditions import ConditionEngine


TRADE_COLUMNS = [
    "Stock",
    "Entry Date",
    "Entry Price",
    "Exit Date",
    "Close Price",
    "Returns delivered (%)",
    "Exit Reason",
    "Holding Bars"
]


class StrategyExecutor:

    @staticmethod
    def valid_price(value):

        try:
            value = float(value)

            if math.isfinite(value) and value > 0:
                return value

        except (TypeError, ValueError):
            pass

        return None

    @staticmethod
    def format_date(date):

        return pd.Timestamp(date).strftime("%Y-%m-%d")

    @classmethod
    def execute(
        cls,
        symbol,
        df,
        config,
        start_date=None,
        end_date=None
    ):

        StrategyComposer.validate(config)

        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("Historical data requires a DatetimeIndex")

        required_columns = {
            "Open", "High", "Low", "Close"
        }

        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing OHLC columns: {sorted(missing)}"
            )

        symbol = symbol.strip().upper()

        if symbol.endswith(".NS"):
            symbol = symbol[:-3]

        start = (
            pd.Timestamp(start_date)
            if start_date else None
        )

        end = (
            pd.Timestamp(end_date)
            if end_date else None
        )

        if start is not None and end is not None:
            if start > end:
                raise ValueError(
                    "Start date cannot exceed end date"
                )

        # Calculate indicators before filtering dates.
        # This preserves historical warm-up data.

        indicators = IndicatorEngine.calculate_all(
            df, config.indicators
        )

        signals = ConditionEngine.evaluate_strategy(
            df, indicators, config
        )

        data = df.copy()

        data["Entry"] = signals["Entry"]
        data["Exit"] = signals["Exit"]

        if start is not None:
            data = data[data.index >= start]

        if end is not None:
            data = data[data.index <= end]

        if data.empty:
            raise ValueError(
                "No historical data in selected date range"
            )

        rules = config.trade_rules

        completed_trades = []
        position = None
        pending_order = None

        ignored_entries = 0
        ignored_exits = 0
        simultaneous_events = 0

        def open_position(date, price, bar_index):

            return {
                "entry_date": date,
                "entry_price": price,
                "entry_index": bar_index
            }

        def close_position(
            current_position,
            date,
            price,
            reason,
            bar_index
        ):

            entry_price = current_position["entry_price"]

            returns = (
                (price - entry_price)
                / entry_price
            ) * 100

            completed_trades.append({
                "Stock": symbol,

                "Entry Date": cls.format_date(
                    current_position["entry_date"]
                ),

                "Entry Price": entry_price,

                "Exit Date": cls.format_date(date),

                "Close Price": price,

                "Returns delivered (%)": returns,

                "Exit Reason": reason,

                "Holding Bars": (
                    bar_index
                    - current_position["entry_index"]
                )
            })

        for i, (date, raw_open, raw_high, raw_low, raw_close, raw_entry, raw_exit) in enumerate(
            data[["Open", "High", "Low", "Close", "Entry", "Exit"]].itertuples(index=True, name=None)
        ):

            opening = cls.valid_price(raw_open)
            high = cls.valid_price(raw_high)
            low = cls.valid_price(raw_low)
            close = cls.valid_price(raw_close)

            if None in (opening, high, low, close):
                raise ValueError(
                    f"Invalid OHLC data on {date}"
                )

            if (
                low > min(opening, close)
                or high < max(opening, close)
                or low > high
            ):
                raise ValueError(
                    f"Inconsistent OHLC data on {date}"
                )

            exited_today = False

            # -----------------------------------------
            # 1. Execute orders scheduled on prior bar
            # -----------------------------------------

            if pending_order is not None:

                if pending_order["side"] == "BUY":

                    if position is None:

                        position = open_position(
                            date, opening, i
                        )

                elif pending_order["side"] == "SELL":

                    if position is not None:

                        close_position(
                            position,
                            date,
                            opening,
                            pending_order["reason"],
                            i
                        )

                        position = None
                        exited_today = True

                pending_order = None

            # -----------------------------------------
            # 2. Intraday risk management
            # -----------------------------------------

            if position is not None:

                entry_price = position["entry_price"]

                stop_price = None
                target_price = None

                if rules.stop_loss_pct is not None:

                    stop_price = entry_price * (
                        1 - rules.stop_loss_pct / 100
                    )

                if rules.target_pct is not None:

                    target_price = entry_price * (
                        1 + rules.target_pct / 100
                    )

                exit_price = None
                exit_reason = None

                # Opening price gaps

                if (
                    stop_price is not None
                    and opening <= stop_price
                ):

                    exit_price = opening
                    exit_reason = "STOP_LOSS_GAP"

                elif (
                    target_price is not None
                    and opening >= target_price
                ):

                    exit_price = opening
                    exit_reason = "TARGET_GAP"

                # Intraday stop-loss / target
                # Stop-loss wins when both are touched.

                elif (
                    stop_price is not None
                    and low <= stop_price
                ):

                    exit_price = stop_price
                    exit_reason = "STOP_LOSS"

                elif (
                    target_price is not None
                    and high >= target_price
                ):

                    exit_price = target_price
                    exit_reason = "TARGET"

                if exit_price is not None:

                    close_position(
                        position,
                        date,
                        exit_price,
                        exit_reason,
                        i
                    )

                    position = None
                    exited_today = True

            # -----------------------------------------
            # 3. Evaluate end-of-bar strategy events
            # -----------------------------------------

            entry_event = bool(raw_entry)
            exit_event = bool(raw_exit)

            if entry_event and exit_event:
                simultaneous_events += 1

            if position is not None:

                if entry_event:
                    ignored_entries += 1

                held_bars = (
                    i - position["entry_index"]
                )

                exit_reason = None

                if (
                    rules.max_hold_days is not None
                    and held_bars >= rules.max_hold_days
                ):

                    exit_reason = "MAX_HOLD"

                elif exit_event:

                    exit_reason = "STRATEGY_EXIT"

                if exit_reason is not None:

                    if rules.exit_price == "close":

                        close_position(
                            position,
                            date,
                            close,
                            exit_reason,
                            i
                        )

                        position = None
                        exited_today = True

                    else:

                        pending_order = {
                            "side": "SELL",
                            "reason": exit_reason,
                            "signal_date": cls.format_date(date)
                        }

            else:

                if exit_event and not exited_today:
                    ignored_exits += 1

                # No re-entry on the same day after exit.
                # Exit takes priority if both events occur.

                if (
                    entry_event
                    and not exit_event
                    and not exited_today
                ):

                    if rules.entry_price == "close":

                        position = open_position(
                            date, close, i
                        )

                    else:

                        pending_order = {
                            "side": "BUY",
                            "signal_date": cls.format_date(date)
                        }

        # ---------------------------------------------
        # 4. Keep unfinished trades separate
        # ---------------------------------------------

        active_trades = []

        if position is not None:

            last_date = data.index[-1]

            last_price = cls.valid_price(
                data["Close"].iloc[-1]
            )

            unrealized_return = (
                (
                    last_price
                    - position["entry_price"]
                )
                / position["entry_price"]
            ) * 100

            active_trades.append({
                "Stock": symbol,

                "Entry Date": cls.format_date(
                    position["entry_date"]
                ),

                "Entry Price": position["entry_price"],

                "Last Date": cls.format_date(last_date),

                "Last Price": last_price,

                "Unrealized Return (%)": unrealized_return,

                "Holding Bars": (
                    len(data) - 1
                    - position["entry_index"]
                ),

                "Status": "ACTIVE"
            })

        trades_df = pd.DataFrame(
            completed_trades,
            columns=TRADE_COLUMNS
        )

        return {
            "symbol": symbol,
            "strategy": config.name,

            "completed_trades": trades_df,
            "active_trades": active_trades,

            "pending_order": pending_order,

            "summary": {
                "historical_rows": len(data),
                "first_date": cls.format_date(data.index[0]),
                "last_date": cls.format_date(data.index[-1]),

                "entry_events": int(
                    data["Entry"].sum()
                ),

                "exit_events": int(
                    data["Exit"].sum()
                ),

                "completed_trades": len(trades_df),

                "active_trades": len(active_trades),

                "ignored_entries": ignored_entries,

                "ignored_exits": ignored_exits,

                "simultaneous_events": simultaneous_events
            },

            "trade_rules": config.to_dict()["trade_rules"]
        }
