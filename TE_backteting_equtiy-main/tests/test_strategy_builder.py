
"""
Controlled validation tests for the Strategy Builder.
"""

import unittest

import pandas as pd

from strategy_builder.composer import StrategyComposer
from strategy_builder.executor import StrategyExecutor


def create_data(rows):

    return pd.DataFrame(
        rows,
        columns=["Open", "High", "Low", "Close", "Volume"],
        index=pd.date_range(
            "2026-01-01",
            periods=len(rows),
            freq="B"
        )
    )


def create_strategy(**rules):

    return StrategyComposer.create({
        "name": "Controlled Test Strategy",

        "indicators": [],

        "entry": {
            "logic": "AND",
            "conditions": [
                {
                    "left": {
                        "type": "price",
                        "value": "Close"
                    },
                    "operator": ">",
                    "right": {
                        "type": "constant",
                        "value": 100
                    }
                }
            ]
        },

        "exit": {
            "logic": "AND",
            "conditions": [
                {
                    "left": {
                        "type": "price",
                        "value": "Close"
                    },
                    "operator": "<",
                    "right": {
                        "type": "constant",
                        "value": 95
                    }
                }
            ]
        },

        "trade_rules": {
            "entry_price": "next_open",
            "exit_price": "next_open",
            **rules
        }
    })


class TestStrategyExecutor(unittest.TestCase):

    def test_next_open_execution(self):

        df = create_data([
            [100, 103, 99, 102, 1000],
            [105, 108, 103, 106, 1000],
            [106, 107, 90, 94, 1000],
            [92, 95, 90, 93, 1000]
        ])

        result = StrategyExecutor.execute(
            "TEST", df, create_strategy()
        )

        trades = result["completed_trades"]

        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[0]["Entry Price"], 105)
        self.assertEqual(trades.iloc[0]["Close Price"], 92)
        self.assertEqual(
            trades.iloc[0]["Exit Reason"],
            "STRATEGY_EXIT"
        )

    def test_stop_loss(self):

        df = create_data([
            [100, 103, 99, 102, 1000],
            [100, 104, 96, 99, 1000]
        ])

        result = StrategyExecutor.execute(
            "TEST",
            df,
            create_strategy(stop_loss_pct=3)
        )

        trade = result["completed_trades"].iloc[0]

        self.assertAlmostEqual(trade["Close Price"], 97)
        self.assertAlmostEqual(
            trade["Returns delivered (%)"], -3
        )
        self.assertEqual(
            trade["Exit Reason"], "STOP_LOSS"
        )

    def test_profit_target(self):

        df = create_data([
            [100, 103, 99, 102, 1000],
            [100, 110, 99, 107, 1000]
        ])

        result = StrategyExecutor.execute(
            "TEST",
            df,
            create_strategy(target_pct=8)
        )

        trade = result["completed_trades"].iloc[0]

        self.assertAlmostEqual(trade["Close Price"], 108)
        self.assertAlmostEqual(
            trade["Returns delivered (%)"], 8
        )
        self.assertEqual(trade["Exit Reason"], "TARGET")

    def test_stop_loss_gap(self):

        df = create_data([
            [100, 103, 99, 102, 1000],
            [100, 104, 99, 102, 1000],
            [90, 94, 88, 92, 1000]
        ])

        result = StrategyExecutor.execute(
            "TEST",
            df,
            create_strategy(stop_loss_pct=3)
        )

        trade = result["completed_trades"].iloc[0]

        self.assertEqual(trade["Close Price"], 90)
        self.assertAlmostEqual(
            trade["Returns delivered (%)"], -10
        )
        self.assertEqual(
            trade["Exit Reason"], "STOP_LOSS_GAP"
        )

    def test_stop_target_collision(self):

        df = create_data([
            [100, 103, 99, 102, 1000],
            [100, 110, 95, 104, 1000]
        ])

        result = StrategyExecutor.execute(
            "TEST",
            df,
            create_strategy(
                stop_loss_pct=3,
                target_pct=8
            )
        )

        trade = result["completed_trades"].iloc[0]

        self.assertAlmostEqual(trade["Close Price"], 97)
        self.assertEqual(
            trade["Exit Reason"], "STOP_LOSS"
        )

    def test_active_trade_preserved(self):

        df = create_data([
            [100, 103, 99, 102, 1000],
            [103, 106, 102, 105, 1000],
            [105, 109, 104, 108, 1000]
        ])

        result = StrategyExecutor.execute(
            "TEST", df, create_strategy()
        )

        self.assertEqual(
            len(result["completed_trades"]), 0
        )
        self.assertEqual(
            len(result["active_trades"]), 1
        )
        self.assertEqual(
            result["active_trades"][0]["Status"],
            "ACTIVE"
        )

    def test_duplicate_entries_prevented(self):

        df = create_data([
            [100, 103, 99, 102, 1000],
            [103, 106, 102, 105, 1000],
            [105, 109, 104, 108, 1000],
            [108, 112, 107, 110, 1000]
        ])

        result = StrategyExecutor.execute(
            "TEST", df, create_strategy()
        )

        self.assertEqual(
            len(result["active_trades"]), 1
        )
        self.assertEqual(
            result["summary"]["ignored_entries"], 3
        )

    def test_pending_order(self):

        df = create_data([
            [90, 95, 89, 94, 1000],
            [100, 104, 99, 103, 1000]
        ])

        result = StrategyExecutor.execute(
            "TEST", df, create_strategy()
        )

        self.assertEqual(
            len(result["completed_trades"]), 0
        )
        self.assertEqual(
            len(result["active_trades"]), 0
        )
        self.assertEqual(
            result["pending_order"]["side"], "BUY"
        )

    def test_maximum_holding(self):

        df = create_data([
            [100, 103, 99, 102, 1000],
            [103, 106, 102, 105, 1000],
            [105, 109, 104, 108, 1000],
            [108, 112, 107, 110, 1000],
            [110, 114, 109, 112, 1000]
        ])

        result = StrategyExecutor.execute(
            "TEST",
            df,
            create_strategy(max_hold_days=2)
        )

        trade = result["completed_trades"].iloc[0]

        self.assertEqual(
            trade["Exit Reason"], "MAX_HOLD"
        )
        self.assertEqual(trade["Holding Bars"], 3)
        self.assertEqual(trade["Close Price"], 110)

    def test_exit_without_position(self):

        df = create_data([
            [90, 94, 88, 92, 1000],
            [92, 95, 90, 93, 1000]
        ])

        result = StrategyExecutor.execute(
            "TEST", df, create_strategy()
        )

        self.assertEqual(
            len(result["completed_trades"]), 0
        )
        self.assertEqual(
            len(result["active_trades"]), 0
        )
        self.assertEqual(
            result["summary"]["ignored_exits"], 2
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
