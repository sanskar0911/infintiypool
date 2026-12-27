"""New daily, long-only equity presets (18 designs across six categories).

Defaults are transparent research hypotheses, not optimized parameters or
recommendations. All entries/exits use the existing next-open executor.
"""
from strategy_builder.schema import (StrategyConfig, IndicatorConfig, Operand,
                                     Condition, ConditionGroup, TradeRules)


def ind(id, kind, **params):
    return IndicatorConfig(id, kind, params)


def op(value):
    if isinstance(value, (int, float)):
        return Operand("constant", value)
    if value in {"Open","High","Low","Close","Adj Close","Volume"}:
        return Operand("price", value)
    return Operand("indicator", value)


def c(a, operator, b):
    return Condition(op(a),operator,op(b))


def group(*rules, logic="AND"):
    return ConditionGroup(logic,list(rules))


def config(name, description, indicators, entry, exit, **rules):
    return StrategyConfig(name=name,description=description,strategy_type="template",
                          indicators=indicators,entry=entry,exit=exit,
                          trade_rules=TradeRules(**rules))


def keltner():
    return config("Keltner Channel Breakout","Break above an EMA plus a Wilder ATR envelope.",
        [ind("kc","KELTNER",period=20,atr_period=10,multiplier=2.0)],
        group(c("Close","crosses_above","kc.upper")),
        group(c("Close","<","kc.middle")))


def squeeze():
    return config("Bollinger Squeeze Breakout","Prior narrow Bollinger width followed by an upper-band break.",
        [ind("bw","BB_WIDTH",period=20,std_dev=2.0),
         ind("bb","BBANDS",period=20,std_dev=2.0)],
        group(c("bw.prior_width","<=",6.0),c("Close","crosses_above","bb.upper")),
        group(c("Close","<","bb.middle")))


def atr_expansion():
    return config("Normalized ATR Expansion","Detect increasing percentage ATR in an upward price regime.",
        [ind("natr","NATR",period=14),ind("ema","EMA",period=50)],
        group(c("natr","crosses_above",2.0),c("Close",">","ema")),
        group(c("natr","<",1.5),c("Close","<","ema"),logic="OR"))


def obv_cross():
    return config("OBV EMA Crossover","Compare cumulative signed volume with its exponential average.",
        [ind("obv","OBV",period=20)],
        group(c("obv.line","crosses_above","obv.average")),
        group(c("obv.line","crosses_below","obv.average")))


def cmf_flow():
    return config("Chaikin Money Flow","Positive rolling money-flow imbalance followed by deterioration.",
        [ind("cmf","CMF",period=20)],
        group(c("cmf","crosses_above",0.05)),
        group(c("cmf","<",0.0)))


def mfi_recovery():
    return config("Money Flow Index Recovery","Volume-weighted typical-price flow recovers from a low reading.",
        [ind("mfi","MFI",period=14)],
        group(c("mfi","crosses_above",20)),
        group(c("mfi",">=",80),c("mfi","<",20),logic="OR"))


def support_reclaim():
    return config("Rolling Support Reclaim","Low tests prior rolling support and the close recovers above it.",
        [ind("levels","DONCHIAN",period=20)],
        group(c("Low","<=","levels.lower"),c("Close",">","levels.lower"),c("Close","<","levels.upper")),
        group(c("Close",">=","levels.upper"),c("Close","<","levels.lower"),logic="OR"))


def pivot_reclaim():
    return config("Daily Pivot Reclaim","Close crosses yesterday's classic pivot before first resistance.",
        [ind("p","PIVOT")],
        group(c("Close","crosses_above","p.pivot"),c("Close","<","p.r1")),
        group(c("Close",">=","p.r1"),c("Close","<","p.s1"),logic="OR"))


def midpoint_recovery():
    return config("Range Midpoint Recovery","Reclaim the prior rolling high-low midpoint with a resistance exit.",
        [ind("levels","DONCHIAN",period=30)],
        group(c("Close","crosses_above","levels.middle"),c("Close","<","levels.upper")),
        group(c("Close",">=","levels.upper"),c("Close","<","levels.lower"),logic="OR"))


def engulf():
    return config("Bullish Engulfing Confirmation","Bullish real-body engulfing above an EMA; exit on reversal or trend loss.",
        [ind("pattern","CANDLE_PATTERN"),ind("ema","EMA",period=20)],
        group(c("pattern.bull_engulf","==",1),c("Close",">","ema")),
        group(c("pattern.bear_engulf","==",1),c("Close","<","ema"),logic="OR"))


def hammer():
    return config("Hammer Pullback Recovery","Bullish hammer after negative five-bar momentum.",
        [ind("pattern","CANDLE_PATTERN"),ind("roc","ROC",period=5)],
        group(c("pattern.hammer","==",1),c("roc","<",0)),
        group(c("roc",">=",0),c("pattern.bear_engulf","==",1),logic="OR"),
        max_hold_days=10)


def inside():
    return config("Inside Bar Breakout","Close exceeds the mother-bar high after a strict inside day.",
        [ind("pattern","CANDLE_PATTERN"),ind("ema","EMA",period=10)],
        group(c("pattern.inside_break","==",1)),
        group(c("Close","<","ema"),c("pattern.bear_engulf","==",1),logic="OR"))


def adx_regime():
    return config("ADX Trend Regime","Trade a positive directional-movement regime with trend-strength confirmation.",
        [ind("adx","ADX",period=14),ind("ma","SMA",period=50)],
        group(c("adx.adx",">=",25),c("adx.plus_di",">","adx.minus_di"),c("Close",">","ma")),
        group(c("adx.adx","<",20),c("adx.plus_di","<","adx.minus_di"),c("Close","<","ma"),logic="OR"))


def chop_regime():
    return config("Choppiness Trend Transition","Choppiness falls through a trend threshold while price is above its EMA.",
        [ind("chop","CHOP",period=14),ind("ema","EMA",period=30)],
        group(c("chop","crosses_below",45),c("Close",">","ema")),
        group(c("chop",">",61.8),c("Close","<","ema"),logic="OR"))


def efficiency_regime():
    return config("Efficiency Ratio Regime","Directional path efficiency rises with positive momentum.",
        [ind("er","EFFICIENCY",period=20),ind("roc","ROC",period=20)],
        group(c("er","crosses_above",0.35),c("roc",">",0)),
        group(c("er","<",0.20),c("roc","<",0),logic="OR"))


def triple_confirm():
    return config("EMA MACD RSI Confirmation","RSI crosses 50, with price above EMA and positive MACD histogram.",
        [ind("ema","EMA",period=50),ind("macd","MACD",fast=12,slow=26,signal=9),ind("rsi","RSI",period=14)],
        group(c("rsi","crosses_above",50),c("Close",">","ema"),c("macd.histogram",">",0)),
        group(c("rsi","<",45),c("Close","<","ema"),logic="OR"))


def flow_pullback():
    return config("Trend and Money Flow Pullback","RSI recovers in an upward EMA structure with positive CMF.",
        [ind("fast","EMA",period=20),ind("slow","EMA",period=50),ind("rsi","RSI",period=14),ind("cmf","CMF",period=20)],
        group(c("fast",">","slow"),c("rsi","crosses_above",40),c("cmf",">",0)),
        group(c("Close","<","slow"),c("rsi",">=",70),logic="OR"))


def confirmed_breakout():
    return config("Volume ADX Confirmed Breakout","Prior high breakout accompanied by relative volume and directional strength.",
        [ind("dc","DONCHIAN",period=20),ind("rvol","RVOL",period=20),ind("adx","ADX",period=14)],
        group(c("Close","crosses_above","dc.upper"),c("rvol",">=",1.5),c("adx.adx",">=",20),c("adx.plus_di",">","adx.minus_di")),
        group(c("Close","<","dc.middle"),c("adx.plus_di","<","adx.minus_di"),logic="OR"))


# ID, category, builder, research context, limitation
SPECS = [
    ("KELTNER_BREAKOUT","Volatility-Based",keltner,"Volatility expansion","A widening channel can cause late entries."),
    ("BOLLINGER_SQUEEZE","Volatility-Based",squeeze,"Compression to expansion","Fixed normalized-width thresholds are not universal across stocks."),
    ("NATR_EXPANSION","Volatility-Based",atr_expansion,"Rising volatility with trend","High volatility can be downward or transient."),
    ("OBV_EMA_CROSSOVER","Volume-Based",obv_cross,"Directional volume","Cumulative OBV depends on available history and volume quality."),
    ("CMF_FLOW","Volume-Based",cmf_flow,"Money-flow imbalance","Daily OHLC cannot reveal order-book money flow."),
    ("MFI_RECOVERY","Volume-Based",mfi_recovery,"Volume-weighted recovery","Low MFI may persist; zero flow is undefined."),
    ("SUPPORT_RECLAIM","Support & Resistance",support_reclaim,"Support test","Rolling levels move and may fail in sustained declines."),
    ("PIVOT_RECLAIM","Support & Resistance",pivot_reclaim,"Prior-session price levels","Daily pivots are dynamic and short-lived."),
    ("RANGE_MIDPOINT_RECOVERY","Support & Resistance",midpoint_recovery,"Range recovery","A midpoint cross need not establish a lasting trend."),
    ("BULLISH_ENGULFING","Price Action",engulf,"Bullish candle reversal","Daily candles conceal intraday order; pattern alone has no guaranteed edge."),
    ("HAMMER_PULLBACK","Price Action",hammer,"Pullback recovery","The lower wick can be a transient recovery; holding limit is in trading bars."),
    ("INSIDE_BAR_BREAKOUT","Price Action",inside,"Consolidation break","Price can break the mother bar then reverse."),
    ("ADX_TREND_REGIME","Market Regime",adx_regime,"Strong directional trend","ADX measures strength, not direction, and lags."),
    ("CHOP_TREND_REGIME","Market Regime",chop_regime,"Transition away from choppiness","Threshold crossings can be unstable."),
    ("EFFICIENCY_REGIME","Market Regime",efficiency_regime,"Efficient directional movement","Directional efficiency is lookback-sensitive."),
    ("EMA_MACD_RSI_CONFIRM","Multi-Indicator",triple_confirm,"Trend plus momentum","Correlated indicators are not independent evidence."),
    ("TREND_CMF_PULLBACK","Multi-Indicator",flow_pullback,"Trend, pullback and flow","Multiple filters can reduce signal frequency."),
    ("VOLUME_ADX_BREAKOUT","Multi-Indicator",confirmed_breakout,"Breakout with volume and trend","Confirmation can miss moves; illiquid bars can distort relative volume."),
]

EXTENDED_REGISTRY = {id:{"category":category,"builder":builder} for id,category,builder,_,_ in SPECS}
EXTENDED_CONTEXT = {id:(regime,builder().description,limitation) for id,_,builder,regime,limitation in SPECS}
