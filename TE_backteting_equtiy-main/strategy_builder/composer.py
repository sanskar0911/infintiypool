
"""
Custom Strategy Composer.

Creates, modifies and validates user-defined
strategies using the unified strategy schema.
"""

from copy import deepcopy

from strategy_builder.schema import StrategyConfig
from strategy_builder.registry import StrategyRegistry
from strategy_builder.indicators import IndicatorEngine
from strategy_builder.conditions import ConditionEngine
from strategy_builder.extended_indicators import NEW_INDICATORS


class StrategyComposer:

   @staticmethod
   def get_indicator_outputs(indicator):

        indicator_type = indicator.type.upper()
        indicator_id = indicator.id

        output_map = {
            "MACD": [
                "line", "signal", "histogram"
            ],
            "BBANDS": [
                "upper", "middle", "lower"
            ],
            "SUPERTREND": [
                "line", "direction"
            ],
            "STOCH": [
                "k", "d"
            ],
            "DONCHIAN": [
                "upper", "middle", "lower"
            ],
            "PRICE_RANGE": [
                "upper", "middle", "lower", "width"
            ]
        }

        if indicator_type in NEW_INDICATORS:
            outputs = NEW_INDICATORS[indicator_type][1]
            return [f"{indicator_id}.{name}" for name in outputs] if outputs else [indicator_id]

        if indicator_type in output_map:
            return [
                f"{indicator_id}.{output}"
                for output in output_map[indicator_type]
            ]

        return [indicator_id]

   @classmethod
   def validate(cls, config):

        config.validate()

        available_outputs = set()

        for indicator in config.indicators:

            defaults = IndicatorEngine.DEFAULT_PARAMS[
                indicator.type
            ]

            unknown_params = (
                set(indicator.params) - set(defaults)
            )

            if unknown_params:
                raise ValueError(
                    f"Unsupported parameters for "
                    f"{indicator.id}: {sorted(unknown_params)}"
                )

            if indicator.type in {
                "ATR",
                "VWAP",
                "SUPERTREND",
                "STOCH",
                "DONCHIAN",
                "RVOL"
            }:
                if indicator.source != "Close":
                    raise ValueError(
                        f"{indicator.type} uses fixed OHLCV fields"
                    )

            available_outputs.update(
                cls.get_indicator_outputs(indicator)
            )

        for group in [config.entry, config.exit]:

            for condition in group.conditions:

                for operand in [
                    condition.left,
                    condition.right
                ]:

                    if operand.type == "indicator":

                        if operand.value not in available_outputs:

                            raise ValueError(
                                f"Invalid indicator output: "
                                f"{operand.value}"
                            )

        return config

   @classmethod
   def create(cls, payload):

        if not isinstance(payload, dict):
            raise ValueError(
                "Strategy configuration must be a dictionary"
            )

        data = deepcopy(payload)

        data["strategy_type"] = "custom"

        try:
            config = StrategyConfig.from_dict(data)

        except (KeyError, TypeError, AttributeError) as error:

            raise ValueError(
                f"Invalid strategy configuration: {error}"
            ) from error

        return cls.validate(config)

   @staticmethod
   def merge_config(base, updates):

        result = deepcopy(base)

        for key, value in updates.items():

            if (
                isinstance(value, dict)
                and isinstance(result.get(key), dict)
            ):

                result[key] = StrategyComposer.merge_config(
                    result[key], value
                )

            else:

                result[key] = deepcopy(value)

        return result

   @classmethod
   def customize_template(
        cls, template_id, updates=None
    ):

        template = StrategyRegistry.get_template(
            template_id
        )

        data = template.to_dict()

        if updates is not None:

            if not isinstance(updates, dict):
                raise ValueError(
                    "Updates must be a dictionary"
                )

            data = cls.merge_config(data, updates)

        data["strategy_type"] = "custom"

        return cls.create(data)

   @classmethod
   def preview(cls, df, config):

        cls.validate(config)

        indicators = IndicatorEngine.calculate_all(
            df, config.indicators
        )

        signals = ConditionEngine.evaluate_strategy(
            df, indicators, config
        )

        entry_dates = signals.index[
            signals["Entry"]
        ]

        exit_dates = signals.index[
            signals["Exit"]
        ]

        return {
            "strategy_name": config.name,
            "strategy_type": config.strategy_type,
            "historical_rows": len(df),
            "indicator_outputs": list(indicators.keys()),
            "entry_events": int(signals["Entry"].sum()),
            "exit_events": int(signals["Exit"].sum()),
            "simultaneous_events": int(
                (signals["Entry"] & signals["Exit"]).sum()
            ),
            "recent_entry_dates": [
                str(date) for date in entry_dates[-10:]
            ],
            "recent_exit_dates": [
                str(date) for date in exit_dates[-10:]
            ],
            "config": config.to_dict()
        }

   @classmethod
   def validate_payload(cls, payload):

        try:

            config = cls.create(payload)

            return {
                "valid": True,
                "errors": [],
                "config": config.to_dict()
            }

        except ValueError as error:

            return {
                "valid": False,
                "errors": [str(error)],
                "config": None
            }
