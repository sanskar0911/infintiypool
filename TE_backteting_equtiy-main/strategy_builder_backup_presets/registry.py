
"""
Ready-made equity strategy registry.

All templates use the unified strategy schema
and can be customized by the user.
"""

from copy import deepcopy

from strategy_builder.schema import (
    StrategyConfig,
    IndicatorConfig,
    Operand,
    Condition,
    ConditionGroup,
    TradeRules
)


def indicator(name):
    return Operand("indicator", name)


def constant(value):
    return Operand("constant", value)


def price(field="Close"):
    return Operand("price", field)


def condition(left, operator, right):
    return Condition(left, operator, right)


def group(*conditions, logic="AND"):
    return ConditionGroup(
        logic=logic,
        conditions=list(conditions)
    )


class StrategyRegistry:

    @staticmethod
    def sma_crossover():

        return StrategyConfig(
            name="SMA Crossover",
            description="Trend following using two simple moving averages.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "fast", "SMA", {"period": 20}
                ),
                IndicatorConfig(
                    "slow", "SMA", {"period": 50}
                )
            ],

            entry=group(
                condition(
                    indicator("fast"),
                    "crosses_above",
                    indicator("slow")
                )
            ),

            exit=group(
                condition(
                    indicator("fast"),
                    "crosses_below",
                    indicator("slow")
                )
            )
        )

    @staticmethod
    def ema_crossover():

        return StrategyConfig(
            name="EMA Crossover",
            description="Trend following using exponential moving averages.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "fast", "EMA", {"period": 12}
                ),
                IndicatorConfig(
                    "slow", "EMA", {"period": 26}
                )
            ],

            entry=group(
                condition(
                    indicator("fast"),
                    "crosses_above",
                    indicator("slow")
                )
            ),

            exit=group(
                condition(
                    indicator("fast"),
                    "crosses_below",
                    indicator("slow")
                )
            )
        )

    @staticmethod
    def rsi_mean_reversion():

        return StrategyConfig(
            name="RSI Mean Reversion",
            description="Trades recovery from oversold conditions.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "rsi", "RSI", {"period": 14}
                )
            ],

            entry=group(
                condition(
                    indicator("rsi"),
                    "crosses_above",
                    constant(30)
                )
            ),

            exit=group(
                condition(
                    indicator("rsi"),
                    "crosses_below",
                    constant(70)
                )
            )
        )

    @staticmethod
    def macd_crossover():

        return StrategyConfig(
            name="MACD Crossover",
            description="Momentum strategy using MACD and its signal line.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "macd",
                    "MACD",
                    {
                        "fast": 12,
                        "slow": 26,
                        "signal": 9
                    }
                )
            ],

            entry=group(
                condition(
                    indicator("macd.line"),
                    "crosses_above",
                    indicator("macd.signal")
                )
            ),

            exit=group(
                condition(
                    indicator("macd.line"),
                    "crosses_below",
                    indicator("macd.signal")
                )
            )
        )

    @staticmethod
    def bollinger_bands():

        return StrategyConfig(
            name="Bollinger Bands Mean Reversion",
            description="Trades recovery from the lower Bollinger Band.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "bb",
                    "BBANDS",
                    {
                        "period": 20,
                        "std_dev": 2.0
                    }
                )
            ],

            entry=group(
                condition(
                    price(),
                    "crosses_above",
                    indicator("bb.lower")
                )
            ),

            exit=group(
                condition(
                    price(),
                    ">=",
                    indicator("bb.middle")
                )
            )
        )

    @staticmethod
    def ema_rsi():

        return StrategyConfig(
            name="EMA RSI Momentum",
            description="Combines EMA trend signals with RSI confirmation.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "fast", "EMA", {"period": 20}
                ),
                IndicatorConfig(
                    "slow", "EMA", {"period": 50}
                ),
                IndicatorConfig(
                    "rsi", "RSI", {"period": 14}
                )
            ],

            entry=group(
                condition(
                    indicator("fast"),
                    "crosses_above",
                    indicator("slow")
                ),
                condition(
                    indicator("rsi"),
                    ">",
                    constant(55)
                ),
                logic="AND"
            ),

            exit=group(
                condition(
                    indicator("fast"),
                    "crosses_below",
                    indicator("slow")
                ),
                condition(
                    indicator("rsi"),
                    "crosses_below",
                    constant(40)
                ),
                logic="OR"
            )
        )

    @staticmethod
    def vwap_crossover():

        return StrategyConfig(
            name="Rolling VWAP Crossover",
            description="Trades price crossovers of rolling volume-weighted average price.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "vwap", "VWAP", {"period": 20}
                )
            ],

            entry=group(
                condition(
                    price(),
                    "crosses_above",
                    indicator("vwap")
                )
            ),

            exit=group(
                condition(
                    price(),
                    "crosses_below",
                    indicator("vwap")
                )
            )
        )

    @classmethod
    def get_registry(cls):

        return {
            "SMA_CROSSOVER": {
                "category": "Trend Following",
                "builder": cls.sma_crossover
            },
            "EMA_CROSSOVER": {
                "category": "Trend Following",
                "builder": cls.ema_crossover
            },
            "RSI_MEAN_REVERSION": {
                "category": "Mean Reversion",
                "builder": cls.rsi_mean_reversion
            },
            "MACD_CROSSOVER": {
                "category": "Momentum",
                "builder": cls.macd_crossover
            },
            "BOLLINGER_BANDS": {
                "category": "Mean Reversion",
                "builder": cls.bollinger_bands
            },
            "EMA_RSI": {
                "category": "Hybrid",
                "builder": cls.ema_rsi
            },
            "VWAP_CROSSOVER": {
                "category": "Trend Following",
                "builder": cls.vwap_crossover
            }
        }

    @classmethod
    def get_template(cls, template_id):

        template_id = template_id.strip().upper()

        registry = cls.get_registry()

        if template_id not in registry:
            raise ValueError(
                f"Unknown strategy template: {template_id}"
            )

        config = registry[template_id]["builder"]()

        return config.validate()

    @classmethod
    def list_templates(cls):

        templates = []

        for template_id, metadata in cls.get_registry().items():

            config = cls.get_template(template_id)

            templates.append({
                "id": template_id,
                "name": config.name,
                "category": metadata["category"],
                "description": config.description,
                "config": config.to_dict()
            })

        return templates

    @classmethod
    def clone_template(cls, template_id, custom_name):

        config = deepcopy(
            cls.get_template(template_id)
        )

        config.name = custom_name
        config.strategy_type = "custom"

        return config.validate()
