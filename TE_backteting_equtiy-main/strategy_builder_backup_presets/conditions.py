
"""
Dynamic condition evaluation engine.

Supports indicator comparisons, price comparisons,
constant thresholds, crossovers and logical groups.
"""

import numpy as np
import pandas as pd

from strategy_builder.schema import (
    Operand,
    Condition,
    ConditionGroup
)


class ConditionEngine:

    @staticmethod
    def resolve_operand(df, indicators, operand: Operand):

        if operand.type == "indicator":

            if operand.value not in indicators:
                raise ValueError(
                    f"Unknown indicator output: {operand.value}"
                )

            series = indicators[operand.value]

            if not series.index.equals(df.index):
                raise ValueError("Indicator index mismatch")

        elif operand.type == "price":

            if operand.value not in df.columns:
                raise ValueError(
                    f"Missing price field: {operand.value}"
                )

            series = df[operand.value]

        elif operand.type == "constant":

            series = pd.Series(
                float(operand.value),
                index=df.index,
                dtype=float
            )

        else:

            raise ValueError(
                f"Unsupported operand: {operand.type}"
            )

        return pd.to_numeric(
            series, errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    @classmethod
    def evaluate_condition(
        cls, df, indicators, condition: Condition
    ):

        left = cls.resolve_operand(
            df, indicators, condition.left
        )

        right = cls.resolve_operand(
            df, indicators, condition.right
        )

        operator = condition.operator

        valid = left.notna() & right.notna()

        if operator == ">":

            result = left > right

        elif operator == "<":

            result = left < right

        elif operator == ">=":

            result = left >= right

        elif operator == "<=":

            result = left <= right

        elif operator == "==":

            result = left == right

        elif operator == "!=":

            result = left != right

        elif operator == "crosses_above":

            previous_left = left.shift(1)
            previous_right = right.shift(1)

            valid = (
                valid
                & previous_left.notna()
                & previous_right.notna()
            )

            result = (
                (previous_left <= previous_right)
                & (left > right)
            )

        elif operator == "crosses_below":

            previous_left = left.shift(1)
            previous_right = right.shift(1)

            valid = (
                valid
                & previous_left.notna()
                & previous_right.notna()
            )

            result = (
                (previous_left >= previous_right)
                & (left < right)
            )

        else:

            raise ValueError(
                f"Unsupported operator: {operator}"
            )

        return (result & valid).fillna(False).astype(bool)

    @classmethod
    def evaluate_group(
        cls, df, indicators, group: ConditionGroup
    ):

        if not group.conditions:
            raise ValueError("Condition group cannot be empty")

        results = [
            cls.evaluate_condition(
                df, indicators, condition
            )
            for condition in group.conditions
        ]

        combined = pd.concat(results, axis=1)

        logic = group.logic.upper()

        if logic == "AND":

            return combined.all(axis=1)

        elif logic == "OR":

            return combined.any(axis=1)

        else:

            raise ValueError(
                f"Unsupported logical operator: {logic}"
            )

    @classmethod
    def evaluate_strategy(cls, df, indicators, config):

        config.validate()

        entry = cls.evaluate_group(
            df, indicators, config.entry
        )

        exit_signal = cls.evaluate_group(
            df, indicators, config.exit
        )

        return pd.DataFrame(
            {
                "Entry": entry,
                "Exit": exit_signal
            },
            index=df.index
        )
