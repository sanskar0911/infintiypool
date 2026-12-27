"""Causal daily OHLCV indicators for the additional equity presets.

All outputs align to their input index. Unknown values are NaN, not zero-filled
signals. Wilder smoothing starts with an arithmetic mean of n successive valid
observations, then applies the recursive formula.
"""
import numpy as np
import pandas as pd


def col(df, name):
    if name not in df:
        raise ValueError(f"Missing data column: {name}")
    return pd.to_numeric(df[name], errors="coerce").replace([np.inf, -np.inf], np.nan)


def ohlc(df):
    return tuple(col(df, name) for name in ("Open", "High", "Low", "Close"))


def positive_volume(df):
    return col(df, "Volume").where(lambda v: v >= 0)


def true_range(df, require_previous=False):
    _, h, l, c = ohlc(df)
    prev = c.shift()
    tr = pd.concat([(h-l), (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    valid = h.notna() & l.notna() & c.notna() & (h >= l)
    if require_previous:
        valid &= prev.notna()
    return tr.where(valid)


def wilder(series, period):
    """Seed with n-value SMA and reset after missing observations."""
    x = series.to_numpy(dtype=float)
    out = np.full(len(x), np.nan)
    count = 0
    total = 0.0
    last = np.nan
    for i, value in enumerate(x):
        if not np.isfinite(value):
            count, total, last = 0, 0.0, np.nan
        elif count < period:
            count += 1
            total += value
            if count == period:
                last = total / period
                out[i] = last
        else:
            last = (last*(period-1)+value)/period
            out[i] = last
    return pd.Series(out, index=series.index)


def keltner(df, period, atr_period, multiplier):
    c = col(df, "Close")
    mid = c.ewm(span=period, adjust=False, min_periods=period).mean()
    atr = wilder(true_range(df), atr_period)
    valid = mid.notna() & atr.notna() & c.notna()
    return {"upper": (mid+multiplier*atr).where(valid),
            "middle": mid.where(valid), "lower": (mid-multiplier*atr).where(valid)}


def natr(df, period):
    c = col(df, "Close").where(lambda p: p > 0)
    return 100*wilder(true_range(df), period)/c


def bb_width(df, period, std_dev):
    c = col(df, "Close")
    mid = c.rolling(period, min_periods=period).mean()
    sd = c.rolling(period, min_periods=period).std(ddof=0)
    width = 100*(2*std_dev*sd)/mid.where(mid > 0)
    return {"width": width, "prior_width": width.shift()}


def obv(df, period):
    c = col(df, "Close")
    v = positive_volume(df)
    step = np.sign(c.diff())*v
    # First valid observation is the arbitrary zero base; missing data resets
    # each contiguous segment rather than manufacturing directional volume.
    valid = c.notna() & v.notna()
    starts = valid & ~valid.shift(fill_value=False)
    step = step.mask(starts, 0).where(valid)
    seg = (~valid).cumsum()
    line = step.groupby(seg).cumsum()
    average = line.groupby(seg).transform(lambda s: s.ewm(span=period, adjust=False, min_periods=period).mean()).where(valid)
    return {"line": line, "average": average}


def cmf(df, period):
    _, h, l, c = ohlc(df)
    v = positive_volume(df)
    span = h-l
    # A zero-range candle carries zero money-flow multiplier by convention.
    mult = ((2*c-h-l)/span.replace(0, np.nan)).mask(span==0, 0)
    mult = mult.where(h.notna() & l.notna() & c.notna() & (span >= 0))
    money = (mult*v).rolling(period, min_periods=period).sum()
    volume = v.rolling(period, min_periods=period).sum()
    return money/volume.where(volume>0)


def mfi(df, period):
    _, h, l, c = ohlc(df)
    tp = (h+l+c)/3
    volume = positive_volume(df)
    flow = tp*volume
    delta = tp.diff()
    valid = delta.notna() & flow.notna()
    up = flow.where(delta>0, 0).where(valid).rolling(period, min_periods=period).sum()
    down = flow.where(delta<0, 0).where(valid).rolling(period, min_periods=period).sum()
    # No positive or negative flow is undefined; all-positive/all-negative
    # windows are respectively 100/0.
    return 100*up/(up+down).where(up+down>0)


def pivot(df):
    _, h, l, c = ohlc(df)
    h,l,c = h.shift(),l.shift(),c.shift()
    p = (h+l+c)/3
    return {"pivot": p, "r1": 2*p-l, "s1": 2*p-h,
            "r2": p+h-l, "s2": p-h+l}


def candle(df):
    o,h,l,c = ohlc(df)
    po,ph,pl,pc = o.shift(),h.shift(),l.shift(),c.shift()
    body = (c-o).abs()
    top = h-pd.concat([c,o],axis=1).max(axis=1)
    bottom = pd.concat([c,o],axis=1).min(axis=1)-l
    valid = o.notna() & h.notna() & l.notna() & c.notna() & (h>=pd.concat([o,c],axis=1).max(axis=1)) & (l<=pd.concat([o,c],axis=1).min(axis=1))
    prev = valid.shift(fill_value=False)
    bull = (c>o)&(pc<po)&(o<=pc)&(c>=po)&((o<pc)|(c>po))
    bear = (c<o)&(pc>po)&(o>=pc)&(c<=po)&((o>pc)|(c<po))
    hammer = (c>o)&(body>0)&(bottom>=2*body)&(top<=body)
    previous_inside = (ph<h.shift(2)) & (pl>l.shift(2))
    inside_break = previous_inside & (c>h.shift(2))
    return {"bull_engulf": bull.astype(float).where(valid&prev),
            "bear_engulf": bear.astype(float).where(valid&prev),
            "hammer": hammer.astype(float).where(valid),
            "inside_break": inside_break.astype(float).where(valid&prev&valid.shift(2,fill_value=False))}


def adx(df, period):
    _, h,l,_ = ohlc(df)
    up, down = h.diff(), -l.diff()
    valid = up.notna() & down.notna()
    plus = up.where((up>down)&(up>0),0).where(valid)
    minus = down.where((down>up)&(down>0),0).where(valid)
    tr = wilder(true_range(df, require_previous=True), period)
    pdi = 100*wilder(plus,period)/tr.where(tr>0)
    mdi = 100*wilder(minus,period)/tr.where(tr>0)
    denom = pdi+mdi
    dx = (100*(pdi-mdi).abs()/denom.where(denom>0)).mask(denom==0,0)
    return {"adx": wilder(dx,period), "plus_di": pdi, "minus_di": mdi}


def chop(df, period):
    _,h,l,_ = ohlc(df)
    span = h.rolling(period,min_periods=period).max()-l.rolling(period,min_periods=period).min()
    tr = true_range(df).rolling(period,min_periods=period).sum()
    ratio = tr/span.where(span>0)
    return 100*np.log10(ratio.where(ratio>0))/np.log10(period)


def efficiency(df, period):
    c = col(df,"Close")
    path = c.diff().abs().rolling(period,min_periods=period).sum()
    return (c-c.shift(period)).abs()/path.where(path>0)


# Central capability contract consumed by validation, calculation, metadata,
# and chart classification. Output names are explicit for multi-output types.
NEW_INDICATORS = {
    "KELTNER": ({"period":20,"atr_period":10,"multiplier":2.0}, ("upper","middle","lower"), keltner, ("upper","middle","lower")),
    "NATR": ({"period":14}, (), natr, ()),
    "BB_WIDTH": ({"period":20,"std_dev":2.0}, ("width","prior_width"), bb_width, ()),
    "OBV": ({"period":20}, ("line","average"), obv, ()),
    "CMF": ({"period":20}, (), cmf, ()),
    "MFI": ({"period":14}, (), mfi, ()),
    "PIVOT": ({}, ("pivot","r1","s1","r2","s2"), pivot, ("pivot","r1","s1","r2","s2")),
    "CANDLE_PATTERN": ({}, ("bull_engulf","bear_engulf","hammer","inside_break"), candle, ()),
    "ADX": ({"period":14}, ("adx","plus_di","minus_di"), adx, ()),
    "CHOP": ({"period":14}, (), chop, ()),
    "EFFICIENCY": ({"period":20}, (), efficiency, ()),
}
