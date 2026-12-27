"""Stage G: Modular calculation of approved technical indicators, price/volume features, financial ratios, and scores."""

from __future__ import annotations

import math
from typing import Dict, List
import numpy as np
import pandas as pd

from data3_pipeline.config import (
    PROC_FUND_DIR,
    PROC_PRICES_DIR,
    PROC_RATIOS_DIR,
    PROC_TECH_DIR,
    ensure_directories,
    log_download,
)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def _adx_adxr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr = _atr(high, low, close, period).replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=close.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=close.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    adxr = (adx + adx.shift(period)) / 2.0
    return adx, adxr


def _cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    tp = (high + low + close) / 3.0
    sma_tp = tp.rolling(period).mean()
    mad = (tp - sma_tp).abs().rolling(period).mean().replace(0.0, np.nan)
    return (tp - sma_tp) / (0.015 * mad)


def _mfi(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14) -> pd.Series:
    tp = (high + low + close) / 3.0
    rmf = tp * volume
    pos = np.where(tp > tp.shift(1), rmf, 0.0)
    neg = np.where(tp < tp.shift(1), rmf, 0.0)
    pos_sum = pd.Series(pos, index=close.index).rolling(period).sum()
    neg_sum = pd.Series(neg, index=close.index).rolling(period).sum().replace(0.0, np.nan)
    mfr = pos_sum / neg_sum
    return 100.0 - (100.0 / (1.0 + mfr))


def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    return -100.0 * (hh - close) / (hh - ll).replace(0.0, np.nan)


def _candlesticks(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series) -> pd.DataFrame:
    body = (c - o).abs()
    rng = (h - l).replace(0.0, np.nan)
    upper_sh = h - np.maximum(o, c)
    lower_sh = np.minimum(o, c) - l
    bull = c > o
    bear = c < o

    o1, h1, l1, c1 = o.shift(1), h.shift(1), l.shift(1), c.shift(1)
    o2, h2, l2, c2 = o.shift(2), h.shift(2), l.shift(2), c.shift(2)
    body1 = (c1 - o1).abs()
    body2 = (c2 - o2).abs()
    bull1, bear1 = c1 > o1, c1 < o1
    bull2, bear2 = c2 > o2, c2 < o2

    doji = (body <= 0.1 * rng).astype(int)
    dragonfly = ((body <= 0.1 * rng) & (lower_sh >= 2.0 * body) & (upper_sh <= 0.1 * rng)).astype(int)
    hammer = ((lower_sh >= 2.0 * body) & (upper_sh <= 0.3 * body) & (body > 0)).astype(int)
    inv_hammer = ((upper_sh >= 2.0 * body) & (lower_sh <= 0.3 * body) & (body > 0)).astype(int)
    hanging_man = (hammer & (c.shift(1) > c.shift(5))).astype(int)
    shooting_star = (inv_hammer & (c.shift(1) > c.shift(5))).astype(int)
    white_maru = (bull & (upper_sh <= 0.05 * rng) & (lower_sh <= 0.05 * rng)).astype(int)
    black_maru = (bear & (upper_sh <= 0.05 * rng) & (lower_sh <= 0.05 * rng)).astype(int)

    bull_engulf = (bear1 & bull & (c >= o1) & (o <= c1)).astype(int)
    bear_engulf = (bull1 & bear & (o >= c1) & (c <= o1)).astype(int)
    bull_harami = (bear1 & bull & (c <= o1) & (o >= c1) & (body < body1)).astype(int)
    bear_harami = (bull1 & bear & (o <= c1) & (c >= o1) & (body < body1)).astype(int)
    bull_harami_x = (bear1 & (doji == 1) & (np.maximum(o, c) <= o1) & (np.minimum(o, c) >= c1)).astype(int)
    bear_harami_x = (bull1 & (doji == 1) & (np.maximum(o, c) <= c1) & (np.minimum(o, c) >= o1)).astype(int)
    piercing = (bear1 & bull & (o < l1) & (c > (o1 + c1) / 2.0) & (c < o1)).astype(int)
    dark_cloud = (bull1 & bear & (o > h1) & (c < (o1 + c1) / 2.0) & (c > o1)).astype(int)
    morning_star = (bear2 & (body1 < 0.3 * body2) & bull & (c > (o2 + c2) / 2.0)).astype(int)
    abandoned_bot = (bear2 & (doji.shift(1) == 1) & (h1 < l2) & bull & (l > h1)).astype(int)
    abandoned_top = (bull2 & (doji.shift(1) == 1) & (l1 > h2) & bear & (h < l1)).astype(int)
    bull_kick = (bear1 & bull & (o > h1)).astype(int)
    three_soldiers = (bull2 & bull1 & bull & (c1 > c2) & (c > c1)).astype(int)
    ident_three_crows = (bear2 & bear1 & bear & (c1 < c2) & (c < c1)).astype(int)
    upside_tasuki = (bull2 & bull1 & (l1 > h2) & bear & (o < c1) & (o > o1) & (c < o1) & (c > c2)).astype(int)
    downside_tasuki = (bear2 & bear1 & (h1 < l2) & bull & (o > c1) & (o < o1) & (c > o1) & (c < c2)).astype(int)

    bull_sum = (
        dragonfly + hammer + inv_hammer + white_maru + bull_engulf + bull_harami
        + bull_harami_x + piercing + morning_star + abandoned_bot + bull_kick
        + three_soldiers + upside_tasuki
    )
    bear_sum = (
        hanging_man + shooting_star + black_maru + bear_engulf + bear_harami
        + bear_harami_x + dark_cloud + abandoned_top + ident_three_crows + downside_tasuki
    )

    return pd.DataFrame({
        "Day Abandoned Baby Bottom": abandoned_bot,
        "Day Abandoned Baby Top": abandoned_top,
        "Day Bullish Kicking": bull_kick,
        "Day Darkcloud cover": dark_cloud,
        "Day Doji": doji,
        "Day Downside Tasuki Gap": downside_tasuki,
        "Day Dragonfly Doji": dragonfly,
        "Day Bearish Engulfing": bear_engulf,
        "Day Bullish Engulfing": bull_engulf,
        "Day Hammer": hammer,
        "Day Hanging Man": hanging_man,
        "Day Bearish Harami": bear_harami,
        "Day Bullish Harami": bull_harami,
        "Day Bullish Harami Cross": bull_harami_x,
        "Day Bearish Harami Cross": bear_harami_x,
        "Day Identical Three Crows": ident_three_crows,
        "Day Inverted Hammer": inv_hammer,
        "Day Black Marubozu": black_maru,
        "Day White Marubozu": white_maru,
        "Day Morning Star": morning_star,
        "Day Candlestick Strength [Bullish minus Bearish]": bull_sum - bear_sum,
        "Day Piercing Line": piercing,
        "Day Shooting Star": shooting_star,
        "Day Three White Soldiers": three_soldiers,
        "Day Upside Tasuki Gap": upside_tasuki,
    }, index=o.index)


def compute_symbol_technicals(symbol: str) -> Dict[str, object]:
    """Calculate all approved Technicals - Daily OHLC and Price & Volume derived parameters."""
    ensure_directories()
    sym = symbol.strip().upper()
    src_csv = PROC_PRICES_DIR / f"{sym}.csv"
    out_csv = PROC_TECH_DIR / f"{sym}_technicals.csv"

    if not src_csv.exists():
        return {"symbol": sym, "status": "MISSING_PRICES"}

    df = pd.read_csv(src_csv)
    if df.empty:
        return {"symbol": sym, "status": "EMPTY_PRICES"}

    # Use adjusted close ratio for split/dividend continuity where available
    c = pd.to_numeric(df["close"], errors="coerce")
    adj_c = pd.to_numeric(df["adj_close"], errors="coerce").fillna(c)
    factor = (adj_c / c.replace(0.0, np.nan)).fillna(1.0)
    o = pd.to_numeric(df["open"], errors="coerce") * factor
    h = pd.to_numeric(df["high"], errors="coerce") * factor
    l = pd.to_numeric(df["low"], errors="coerce") * factor
    v = pd.to_numeric(df["volume"], errors="coerce")

    out = pd.DataFrame({"symbol": sym, "date": df["date"]})
    out["Current Price"] = c
    out["Day Open"] = pd.to_numeric(df["open"], errors="coerce")
    out["Day High"] = pd.to_numeric(df["high"], errors="coerce")
    out["Day Low"] = pd.to_numeric(df["low"], errors="coerce")
    out["Prev Day Close"] = c.shift(1)
    out["Two day previous close price"] = c.shift(2)
    out["Day Volume"] = v

    # Rolling Price & Volume windows (trading-day approximations: 5D=1W, 21D=1M, 63D=3M/Qtr, 126D=6M/HalfYr, 252D=1Yr)
    for label, win in [("Week", 5), ("Month", 21), ("Qtr", 63), ("Half Yr", 126), ("1Yr", 252)]:
        out[f"{label} Low"] = l.rolling(win).min()
        out[f"{label} High"] = h.rolling(win).max()
        out[f"{label} Close"] = adj_c.shift(win)

    out["Spread 52Week High Low %"] = 100.0 * (out["1Yr High"] - out["1Yr Low"]) / out["1Yr Low"].replace(0.0, np.nan)
    out["Discount to 52Week High %"] = 100.0 * (out["1Yr High"] - adj_c) / out["1Yr High"].replace(0.0, np.nan)
    out["Premium to 52Week Low %"] = 100.0 * (adj_c - out["1Yr Low"]) / out["1Yr Low"].replace(0.0, np.nan)
    out["% Distance from 52week high"] = 100.0 * (adj_c - out["1Yr High"]) / out["1Yr High"].replace(0.0, np.nan)
    out["% Distance from 52week low"] = out["Premium to 52Week Low %"]
    out["% Distance from week high"] = 100.0 * (adj_c - out["Week High"]) / out["Week High"].replace(0.0, np.nan)
    out["% Distance from week low"] = 100.0 * (adj_c - out["Week Low"]) / out["Week Low"].replace(0.0, np.nan)

    out["Day Change"] = adj_c - adj_c.shift(1)
    out["Day change %"] = 100.0 * out["Day Change"] / adj_c.shift(1).replace(0.0, np.nan)
    out["Week change"] = adj_c - adj_c.shift(5)
    out["Week change %"] = 100.0 * out["Week change"] / adj_c.shift(5).replace(0.0, np.nan)
    out["Month change"] = adj_c - adj_c.shift(21)
    out["Month Change %"] = 100.0 * out["Month change"] / adj_c.shift(21).replace(0.0, np.nan)
    out["Qtr Change %"] = 100.0 * (adj_c - adj_c.shift(63)) / adj_c.shift(63).replace(0.0, np.nan)
    out["Half Yr Change %"] = 100.0 * (adj_c - adj_c.shift(126)) / adj_c.shift(126).replace(0.0, np.nan)
    out["Year change"] = adj_c - adj_c.shift(252)
    out["1Yr change %"] = 100.0 * out["Year change"] / adj_c.shift(252).replace(0.0, np.nan)

    out["Week Volume Avg"] = v.rolling(5).mean()
    out["Month Volume Avg"] = v.rolling(21).mean()
    out["3Month Volume Avg"] = v.rolling(63).mean()
    out["6Month Volume Avg"] = v.rolling(126).mean()
    out["Year Volume Avg"] = v.rolling(252).mean()
    out["Day volume multiple of week"] = v / out["Week Volume Avg"].replace(0.0, np.nan)
    out["Day Week Volume Ratio"] = out["Day volume multiple of week"]

    # SMAs & EMAs
    for p in (5, 10, 20, 30, 50, 100, 150, 200):
        out[f"Day SMA{p}"] = adj_c.rolling(p).mean()
    for p in (5, 10, 12, 20, 26, 50, 100, 200):
        out[f"Day EMA{p}"] = adj_c.ewm(span=p, adjust=False).mean()

    out["% LTP Above 30D SMA"] = 100.0 * (adj_c - out["Day SMA30"]) / out["Day SMA30"].replace(0.0, np.nan)
    out["% LTP Above 50D SMA"] = 100.0 * (adj_c - out["Day SMA50"]) / out["Day SMA50"].replace(0.0, np.nan)
    out["% LTP Above 200D SMA"] = 100.0 * (adj_c - out["Day SMA200"]) / out["Day SMA200"].replace(0.0, np.nan)
    out["% Distance 30D SMA over 200D SMA"] = 100.0 * (out["Day SMA30"] - out["Day SMA200"]) / out["Day SMA200"].replace(0.0, np.nan)
    out["% Distance 50D SMA over 200D SMA"] = 100.0 * (out["Day SMA50"] - out["Day SMA200"]) / out["Day SMA200"].replace(0.0, np.nan)

    # Oscillators & Momentum
    out["Day RSI"] = _rsi(adj_c, 14)
    out["Prev Day RSI"] = out["Day RSI"].shift(1)
    out["Day ATR"] = _atr(h, l, adj_c, 14)
    adx, adxr = _adx_adxr(h, l, adj_c, 14)
    out["Day ADX"] = adx
    out["Day ADXR"] = adxr
    out["Day Commodity Channel Index"] = _cci(h, l, adj_c, 20)
    out["Prev Day Commodity Channel Index"] = out["Day Commodity Channel Index"].shift(1)
    out["Day MFI"] = _mfi(h, l, adj_c, v, 14)
    out["Prev Day MFI"] = out["Day MFI"].shift(1)
    out["Day Williams %R"] = _williams_r(h, l, adj_c, 14)
    out["Prev Day Williams %R"] = out["Day Williams %R"].shift(1)
    out["Day MACD"] = out["Day EMA12"] - out["Day EMA26"]
    out["Day MACD Signal Line"] = out["Day MACD"].ewm(span=9, adjust=False).mean()
    out["Day ROC21"] = 100.0 * (adj_c - adj_c.shift(21)) / adj_c.shift(21).replace(0.0, np.nan)
    out["Day ROC125"] = 100.0 * (adj_c - adj_c.shift(125)) / adj_c.shift(125).replace(0.0, np.nan)

    candles = _candlesticks(o, h, l, adj_c)
    out = pd.concat([out, candles], axis=1)
    out.to_csv(out_csv, index=False)
    log_download("technical_indicators", sym, "DERIVED_PYTHON", "SUCCESS", len(out), str(out_csv))
    return {"symbol": sym, "status": "SUCCESS", "rows": len(out), "columns": len(out.columns)}


def compute_symbol_financial_ratios(symbol: str) -> Dict[str, object]:
    """Calculate approved annual financial ratios & scores from normalized statements."""
    ensure_directories()
    sym = symbol.strip().upper()
    stmt_csv = PROC_FUND_DIR / f"{sym}_statements.csv"
    out_csv = PROC_RATIOS_DIR / f"{sym}_ratios.csv"

    if not stmt_csv.exists():
        return {"symbol": sym, "status": "MISSING_STATEMENTS"}

    df = pd.read_csv(stmt_csv)
    ann = df[df["period_type"] == "annual"].sort_values("period_end").reset_index(drop=True)
    if ann.empty:
        return {"symbol": sym, "status": "NO_ANNUAL_ROWS"}

    def _col(name: str) -> pd.Series:
        return pd.to_numeric(ann[name], errors="coerce") if name in ann.columns else pd.Series(np.nan, index=ann.index)

    rev = _col("total_revenue")
    ebitda = _col("ebitda")
    ebit = _col("ebit")
    pbt = _col("profit_before_tax")
    np_ = _col("net_profit")
    interest = _col("interest_expense").abs()
    assets = _col("total_assets")
    curr_a = _col("current_assets")
    inv = _col("inventories").fillna(0.0)
    curr_l = _col("current_liabilities")
    debt = _col("total_debt")
    lt_debt = _col("long_term_debt")
    eq = _col("shareholders_equity")
    cash = _col("cash_and_equivalents")
    cfo = _col("cfo")
    capex = _col("capex").abs()
    fcf = _col("free_cash_flow").fillna(cfo - capex)
    eps = _col("basic_eps")
    shares = _col("ordinary_shares_number").fillna(_col("shares_basic"))
    shares_cr = shares / 1e7

    out = pd.DataFrame({
        "symbol": sym,
        "period_end": ann["period_end"],
        "publication_date": ann["publication_date"],
        "statement_type": ann["statement_type"],
    })
    out["Free Cash Flow Annual Cr"] = fcf
    out["ROE Annual %"] = 100.0 * np_ / eq.replace(0.0, np.nan)
    out["RoA Annual %"] = 100.0 * np_ / assets.replace(0.0, np.nan)
    cap_emp = (assets - curr_l).replace(0.0, np.nan)
    out["ROCE Annual %"] = 100.0 * ebit / cap_emp
    out["Long Term Debt To Equity Annual"] = lt_debt / eq.replace(0.0, np.nan)
    out["Total Debt to Total Equity Annual"] = debt / eq.replace(0.0, np.nan)
    out["Current Ratio Annual"] = curr_a / curr_l.replace(0.0, np.nan)
    out["Quick Ratio Annual"] = (curr_a - inv) / curr_l.replace(0.0, np.nan)
    out["Interest Coverage Ratio Annual"] = ebit / interest.replace(0.0, np.nan)
    out["Asset Turnover Annual %"] = 100.0 * rev / assets.replace(0.0, np.nan)
    out["Operting Profit Margin Annual %"] = 100.0 * ebit / rev.replace(0.0, np.nan)
    out["EBITDA Annual Margin %"] = 100.0 * ebitda / rev.replace(0.0, np.nan)
    out["Net Profit Margin Annual %"] = 100.0 * np_ / rev.replace(0.0, np.nan)
    out["PBT Annual Margin %"] = 100.0 * pbt / rev.replace(0.0, np.nan)
    out["EBIT Annual Margin %"] = out["Operting Profit Margin Annual %"]
    out["Book Value Per Share Annual"] = eq / shares_cr.replace(0.0, np.nan)
    out["Cash EPS Annual"] = cfo / shares_cr.replace(0.0, np.nan)
    out["Cash Flow Return on Assets Annual"] = 100.0 * cfo / assets.replace(0.0, np.nan)
    out["Sloan Ratio"] = 100.0 * (np_ - cfo) / assets.replace(0.0, np.nan)

    # Graham Number = sqrt(22.5 * EPS * BVPS) when both > 0
    bvps = out["Book Value Per Share Annual"]
    out["Graham Number"] = np.where((eps > 0) & (bvps > 0), np.sqrt(22.5 * eps * bvps), np.nan)

    # Piotroski F-Score (0-9)
    roa = out["RoA Annual %"]
    lev = debt / assets.replace(0.0, np.nan)
    cr = out["Current Ratio Annual"]
    gm_or_opm = out["Operting Profit Margin Annual %"]
    at = out["Asset Turnover Annual %"]
    f_score = (
        (roa > 0).astype(int)
        + (cfo > 0).astype(int)
        + (roa > roa.shift(1)).astype(int)
        + (cfo > np_).astype(int)
        + (lev < lev.shift(1)).astype(int)
        + (cr > cr.shift(1)).astype(int)
        + (shares <= shares.shift(1)).astype(int)
        + (gm_or_opm > gm_or_opm.shift(1)).astype(int)
        + (at > at.shift(1)).astype(int)
    )
    out["Piotroski Score"] = f_score

    out.to_csv(out_csv, index=False)
    log_download("financial_ratios", sym, "DERIVED_PYTHON", "SUCCESS", len(out), str(out_csv))
    return {"symbol": sym, "status": "SUCCESS", "rows": len(out), "columns": len(out.columns)}
