"""Presentation metadata for the existing, long-only equity presets.

Descriptions explain design intent rather than recommending investments or predicting profits.
No entry/exit rules or defaults are changed here.
"""
from strategy_builder.indicators import IndicatorEngine
from strategy_builder.extended_presets import EXTENDED_CONTEXT

CONTEXT = {
    "SMA_CROSSOVER": ("Trending", "Uses price smoothing to identify medium-term trend changes.", "Whipsaws in sideways markets."),
    "EMA_CROSSOVER": ("Trending", "Uses faster-reacting averages to identify trend changes.", "Sensitive to short-lived price reversals."),
    "VWAP_CROSSOVER": ("Trending", "Uses a rolling volume-weighted price as a trend reference.", "Volume spikes can shift the reference."),
    "SUPERTREND": ("Trending", "Uses ATR-based bands to identify changes in trend direction.", "Can reverse repeatedly in quiet, choppy markets."),
    "MACD_CROSSOVER": ("Momentum", "Compares MACD with its signal line to detect changing momentum.", "Lag and false crossovers are possible."),
    "EMA_RSI": ("Momentum", "Requires trend crossover and RSI confirmation.", "Confirmation can miss early moves."),
    "STOCHASTIC_CROSSOVER": ("Momentum", "Uses the relative position of price within a recent range.", "Repeated crossovers can create high turnover."),
    "ROC_MOMENTUM": ("Momentum", "Detects transitions between positive and negative price momentum.", "Sensitive to the chosen lookback."),
    "RSI_MEAN_REVERSION": ("Range-bound / recovery", "Looks for recovery from an oversold RSI reading.", "Oversold conditions may persist in downtrends."),
    "BOLLINGER_BANDS": ("Range-bound / recovery", "Looks for price recovery from the lower volatility band.", "A strong downtrend may continue below the band."),
    "ZSCORE_REVERSION": ("Range-bound / recovery", "Looks for prices recovering toward their rolling mean.", "Historical mean and dispersion can change."),
    "DONCHIAN_BREAKOUT": ("Breakout", "Looks for a new price move above the prior rolling highs.", "Breakouts may reverse quickly."),
    "VOLUME_BREAKOUT": ("Breakout", "Uses unusual relative volume with a bullish price filter.", "Volume spikes may not lead to sustained moves."),
    "PRICE_RANGE_BREAKOUT": ("Breakout", "Looks for a close above the prior rolling closing-price range.", "False breakouts may occur."),
}
CONTEXT.update(EXTENDED_CONTEXT)
INTEGER_PARAMS = {"period", "fast", "slow", "signal", "k_period", "d_period", "atr_period"}


def template_metadata(template_id, config):
    regime, intent, limitation = CONTEXT[template_id]
    fields = []
    for i, indicator in enumerate(config.indicators):
        defaults = {**IndicatorEngine.DEFAULT_PARAMS[indicator.type], **indicator.params}
        for key, value in defaults.items():
            fields.append({
                "path": ["indicators", i, "params", key],
                "label": f"{indicator.id.upper()} · {key.replace('_', ' ').title()}",
                "type": "integer" if key in INTEGER_PARAMS else "number",
                "default": value, "exclusive_min": 0,
            })
    for group_name in ("entry", "exit"):
        for i, condition in enumerate(getattr(config, group_name).conditions):
            for side in ("left", "right"):
                operand = getattr(condition, side)
                if operand.type == "constant":
                    fields.append({
                        "path": [group_name, "conditions", i, side, "value"],
                        "label": f"{group_name.title()} condition {i+1} threshold ({side})",
                        "type": "number", "default": operand.value,
                    })
    return {
        "market_regime": regime, "design_intent": intent,
        "limitation": limitation, "direction": config.direction,
        "asset_class": "NSE cash equity", "timeframe": "daily",
        "parameter_fields": fields,
        "sizing_policy": "Percentage of available cash, inclusive of buy charges",
        "performance_policy": "Historical realized-only results; not forecasts.",
    }
