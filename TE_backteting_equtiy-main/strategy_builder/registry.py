
"""
Ready-made equity strategy registry.

All templates use the unified strategy schema
and can be customized by the user.
"""

from copy import deepcopy
from strategy_builder.catalogue import template_metadata
from strategy_builder.extended_presets import EXTENDED_REGISTRY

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

    @staticmethod
    def supertrend():

        return StrategyConfig(
            name="Supertrend",
            description="Trend following using ATR-based dynamic bands.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "st", "SUPERTREND",
                    {"period": 10, "multiplier": 3.0}
                )
            ],

            entry=group(
                condition(
                    indicator("st.direction"),
                    "crosses_above",
                    constant(0)
                )
            ),

            exit=group(
                condition(
                    indicator("st.direction"),
                    "crosses_below",
                    constant(0)
                )
            )
        )

    @staticmethod
    def stochastic_crossover():

        return StrategyConfig(
            name="Stochastic Crossover",
            description="Momentum strategy using stochastic K and D crossovers.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "stoch", "STOCH",
                    {"k_period": 14, "d_period": 3}
                )
            ],

            entry=group(
                condition(
                    indicator("stoch.k"),
                    "crosses_above",
                    indicator("stoch.d")
                )
            ),

            exit=group(
                condition(
                    indicator("stoch.k"),
                    "crosses_below",
                    indicator("stoch.d")
                )
            )
        )

    @staticmethod
    def roc_momentum():

        return StrategyConfig(
            name="ROC Momentum",
            description="Trades transitions between positive and negative price momentum.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "roc", "ROC", {"period": 12}
                )
            ],

            entry=group(
                condition(
                    indicator("roc"),
                    "crosses_above",
                    constant(0)
                )
            ),

            exit=group(
                condition(
                    indicator("roc"),
                    "crosses_below",
                    constant(0)
                )
            )
        )

    @staticmethod
    def zscore_reversion():

        return StrategyConfig(
            name="Z-Score Reversion",
            description="Trades recovery from statistically depressed price levels.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "zscore", "ZSCORE", {"period": 20}
                )
            ],

            entry=group(
                condition(
                    indicator("zscore"),
                    "crosses_above",
                    constant(-2)
                )
            ),

            exit=group(
                condition(
                    indicator("zscore"),
                    ">=",
                    constant(0)
                )
            )
        )

    @staticmethod
    def donchian_breakout():

        return StrategyConfig(
            name="Donchian Breakout",
            description="Trades breakouts above previous rolling highs.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "dc", "DONCHIAN", {"period": 20}
                )
            ],

            entry=group(
                condition(
                    price(),
                    "crosses_above",
                    indicator("dc.upper")
                )
            ),

            exit=group(
                condition(
                    price(),
                    "<=",
                    indicator("dc.lower")
                )
            )
        )

    @staticmethod
    def volume_breakout():

        return StrategyConfig(
            name="Volume Breakout",
            description="Trades unusual volume expansion with bullish trend confirmation.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "rvol", "RVOL", {"period": 20}
                ),
                IndicatorConfig(
                    "sma", "SMA", {"period": 20}
                )
            ],

            entry=group(
                condition(
                    indicator("rvol"),
                    "crosses_above",
                    constant(2)
                ),
                condition(
                    price(),
                    ">",
                    indicator("sma")
                ),
                logic="AND"
            ),

            exit=group(
                condition(
                    price(),
                    "crosses_below",
                    indicator("sma")
                )
            )
        )

    @staticmethod
    def price_range_breakout():

        return StrategyConfig(
            name="Price Range Breakout",
            description="Trades breakouts above previous rolling closing-price ranges.",
            strategy_type="template",

            indicators=[
                IndicatorConfig(
                    "range", "PRICE_RANGE",
                    {"period": 20}
                )
            ],

            entry=group(
                condition(
                    price(),
                    "crosses_above",
                    indicator("range.upper")
                )
            ),

            exit=group(
                condition(
                    price(),
                    "<=",
                    indicator("range.middle")
                )
            )
        )



    @classmethod
    def get_registry(cls):

        return {

            # TREND FOLLOWING

            "SMA_CROSSOVER": {
                "category": "Trend Following",
                "builder": cls.sma_crossover
            },

            "EMA_CROSSOVER": {
                "category": "Trend Following",
                "builder": cls.ema_crossover
            },

            "VWAP_CROSSOVER": {
                "category": "Trend Following",
                "builder": cls.vwap_crossover
            },

            "SUPERTREND": {
                "category": "Trend Following",
                "builder": cls.supertrend
            },

            # MOMENTUM

            "MACD_CROSSOVER": {
                "category": "Momentum",
                "builder": cls.macd_crossover
            },

            "EMA_RSI": {
                "category": "Momentum",
                "builder": cls.ema_rsi
            },

            "STOCHASTIC_CROSSOVER": {
                "category": "Momentum",
                "builder": cls.stochastic_crossover
            },

            "ROC_MOMENTUM": {
                "category": "Momentum",
                "builder": cls.roc_momentum
            },

            # MEAN REVERSION

            "RSI_MEAN_REVERSION": {
                "category": "Mean Reversion",
                "builder": cls.rsi_mean_reversion
            },

            "BOLLINGER_BANDS": {
                "category": "Mean Reversion",
                "builder": cls.bollinger_bands
            },

            "ZSCORE_REVERSION": {
                "category": "Mean Reversion",
                "builder": cls.zscore_reversion
            },

            # BREAKOUT

            "DONCHIAN_BREAKOUT": {
                "category": "Breakout",
                "builder": cls.donchian_breakout
            },

            "VOLUME_BREAKOUT": {
                "category": "Breakout",
                "builder": cls.volume_breakout
            },

            "PRICE_RANGE_BREAKOUT": {
                "category": "Breakout",
                "builder": cls.price_range_breakout
            },
            **EXTENDED_REGISTRY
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
        config.source_template_id = template_id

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
                "config": config.to_dict(),
                **template_metadata(template_id, config)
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
