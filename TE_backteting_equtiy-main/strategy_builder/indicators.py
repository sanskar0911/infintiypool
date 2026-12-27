
"""
Dynamic technical indicator engine.
Supports predefined and user-defined equity strategies.
"""

import numpy as np
import pandas as pd

from strategy_builder.schema import IndicatorConfig
from strategy_builder.extended_indicators import NEW_INDICATORS


class IndicatorEngine:

    DEFAULT_PARAMS = {
    "SMA": {"period": 20},
    "EMA": {"period": 20},
    "RSI": {"period": 14},
    "MACD": {"fast": 12, "slow": 26, "signal": 9},
    "BBANDS": {"period": 20, "std_dev": 2.0},
    "ATR": {"period": 14},
    "VWAP": {"period": 20},

    "SUPERTREND": {"period": 10, "multiplier": 3.0},
    "STOCH": {"k_period": 14, "d_period": 3},
    "ROC": {"period": 12},
    "ZSCORE": {"period": 20},
    "DONCHIAN": {"period": 20},
    "RVOL": {"period": 20},
    "PRICE_RANGE": {"period": 20}

    }
    DEFAULT_PARAMS.update({name: spec[0] for name, spec in NEW_INDICATORS.items()})

    @staticmethod
    def get_series(df, column):

        if column not in df.columns:
            raise ValueError(f"Missing data column: {column}")

        return pd.to_numeric(
            df[column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    @staticmethod
    def sma(price, period):

        return price.rolling(
            window=period,
            min_periods=period
        ).mean()

    @staticmethod
    def ema(price, period):

        return price.ewm(
            span=period,
            adjust=False,
            min_periods=period
        ).mean()

    @staticmethod
    def rsi(price, period):

        delta = price.diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.ewm(
            alpha=1 / period,
            adjust=False,
            min_periods=period
        ).mean()

        avg_loss = loss.ewm(
            alpha=1 / period,
            adjust=False,
            min_periods=period
        ).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)

        rsi = 100 - (100 / (1 + rs))

        rsi = rsi.mask(
            (avg_loss == 0) & (avg_gain > 0), 100
        )

        rsi = rsi.mask(
            (avg_loss == 0) & (avg_gain == 0), 50
        )

        return rsi

    @classmethod
    def macd(cls, price, fast, slow, signal):

        if fast >= slow:
            raise ValueError(
                "MACD fast period must be below slow period"
            )

        fast_ema = cls.ema(price, fast)
        slow_ema = cls.ema(price, slow)

        macd_line = fast_ema - slow_ema
        signal_line = cls.ema(macd_line, signal)

        return {
            "line": macd_line,
            "signal": signal_line,
            "histogram": macd_line - signal_line
        }

    @classmethod
    def bollinger_bands(cls, price, period, std_dev):

        middle = cls.sma(price, period)

        deviation = price.rolling(
            window=period,
            min_periods=period
        ).std(ddof=0)

        return {
            "upper": middle + std_dev * deviation,
            "middle": middle,
            "lower": middle - std_dev * deviation
        }

    @classmethod
    def atr(cls, df, period):

        high = cls.get_series(df, "High")
        low = cls.get_series(df, "Low")
        close = cls.get_series(df, "Close")

        previous_close = close.shift(1)

        true_range = pd.concat(
            [
                high - low,
                (high - previous_close).abs(),
                (low - previous_close).abs()
            ],
            axis=1
        ).max(axis=1)

        return true_range.ewm(
            alpha=1 / period,
            adjust=False,
            min_periods=period
        ).mean()

    @classmethod
    def vwap(cls, df, period):

        high = cls.get_series(df, "High")
        low = cls.get_series(df, "Low")
        close = cls.get_series(df, "Close")
        volume = cls.get_series(df, "Volume")

        typical_price = (high + low + close) / 3

        price_volume = typical_price * volume

        cumulative_pv = price_volume.rolling(
            period,
            min_periods=period
        ).sum()

        cumulative_volume = volume.rolling(
            period,
            min_periods=period
        ).sum()

        return cumulative_pv / cumulative_volume.replace(
            0, np.nan
        )

    @classmethod
    def supertrend(cls, df, period, multiplier):

        high = cls.get_series(df, "High")
        low = cls.get_series(df, "Low")
        close = cls.get_series(df, "Close")

        atr = cls.atr(df, period)
        midpoint = (high + low) / 2

        upper = midpoint + multiplier * atr
        lower = midpoint - multiplier * atr

        # Array iteration preserves the original sequential band and direction
        # rules while avoiding repeated pandas scalar indexing on large universes.
        u = upper.to_numpy(dtype=float)
        l = lower.to_numpy(dtype=float)
        c = close.to_numpy(dtype=float)
        a = atr.to_numpy(dtype=float)
        final_upper, final_lower = u.copy(), l.copy()
        trend = np.full(len(df), np.nan)
        direction = np.full(len(df), np.nan)

        for i in range(len(df)):
            if np.isnan(a[i]) or np.isnan(c[i]):
                continue
            if i == 0 or np.isnan(direction[i-1]):
                direction[i] = -1
                trend[i] = final_upper[i]
                continue
            if u[i] >= final_upper[i-1] and c[i-1] <= final_upper[i-1]:
                final_upper[i] = final_upper[i-1]
            if l[i] <= final_lower[i-1] and c[i-1] >= final_lower[i-1]:
                final_lower[i] = final_lower[i-1]
            if direction[i-1] == -1:
                direction[i] = 1 if c[i] > final_upper[i] else -1
            else:
                direction[i] = -1 if c[i] < final_lower[i] else 1
            trend[i] = final_lower[i] if direction[i] == 1 else final_upper[i]

        return {
            "line": pd.Series(trend, index=df.index),
            "direction": pd.Series(direction, index=df.index)
        }

    @classmethod
    def stochastic(cls, df, k_period, d_period):

        high = cls.get_series(df, "High")
        low = cls.get_series(df, "Low")
        close = cls.get_series(df, "Close")

        highest = high.rolling(
            k_period,
            min_periods=k_period
        ).max()

        lowest = low.rolling(
            k_period,
            min_periods=k_period
        ).min()

        price_range = (highest - lowest).replace(0, np.nan)

        k = 100 * (close - lowest) / price_range

        d = k.rolling(
            d_period,
            min_periods=d_period
        ).mean()

        return {
            "k": k,
            "d": d
        }

    @staticmethod
    def roc(price, period):

        previous = price.shift(period).replace(0, np.nan)

        return ((price / previous) - 1) * 100

    @staticmethod
    def zscore(price, period):

        mean = price.rolling(
            period,
            min_periods=period
        ).mean()

        std = price.rolling(
            period,
            min_periods=period
        ).std(ddof=0)

        return (price - mean) / std.replace(0, np.nan)

    @classmethod
    def donchian(cls, df, period):

        high = cls.get_series(df, "High")
        low = cls.get_series(df, "Low")

        upper = high.rolling(
            period,
            min_periods=period
        ).max().shift(1)

        lower = low.rolling(
            period,
            min_periods=period
        ).min().shift(1)

        return {
            "upper": upper,
            "middle": (upper + lower) / 2,
            "lower": lower
        }

    @classmethod
    def relative_volume(cls, df, period):

        volume = cls.get_series(df, "Volume")

        average = volume.rolling(
            period,
            min_periods=period
        ).mean().shift(1)

        return volume / average.replace(0, np.nan)

    @staticmethod
    def price_range(price, period):

        upper = price.rolling(
            period,
            min_periods=period
        ).max().shift(1)

        lower = price.rolling(
            period,
            min_periods=period
        ).min().shift(1)

        return {
            "upper": upper,
            "middle": (upper + lower) / 2,
            "lower": lower,
            "width": upper - lower
        }

    @classmethod
    def calculate(cls, df, config: IndicatorConfig):

        config.validate()

        indicator_type = config.type

        defaults = cls.DEFAULT_PARAMS[indicator_type]

        unknown_params = set(config.params) - set(defaults)

        if unknown_params:
            raise ValueError(
                f"Unsupported parameters for {indicator_type}: "
                f"{sorted(unknown_params)}"
            )

        params = {
            **defaults,
            **config.params
        }

        for key in (
            "period",
            "fast",
            "slow",
            "signal",
            "k_period",
            "d_period",
            "atr_period"
        ):
            if key in params:
                params[key] = int(params[key])

        indicator_id = config.id

        if indicator_type in NEW_INDICATORS:
            result = NEW_INDICATORS[indicator_type][2](df, **params)
            if isinstance(result, dict):
                return {f"{indicator_id}.{key}": series for key, series in result.items()}
            return {indicator_id: result}

        if indicator_type in {
            "ATR",
            "VWAP",
            "SUPERTREND",
            "STOCH",
            "DONCHIAN",
            "RVOL"
        }:
            if config.source != "Close":
                raise ValueError(
                    f"{indicator_type} uses fixed OHLCV fields"
                )
        else:
            price = cls.get_series(df, config.source)

        if indicator_type == "SMA":

            result = cls.sma(price, params["period"])

        elif indicator_type == "EMA":

            result = cls.ema(price, params["period"])

        elif indicator_type == "RSI":

            result = cls.rsi(price, params["period"])

        elif indicator_type == "MACD":

            result = cls.macd(
                price,
                params["fast"],
                params["slow"],
                params["signal"]
            )

        elif indicator_type == "BBANDS":

            result = cls.bollinger_bands(
                price,
                params["period"],
                params["std_dev"]
            )

        elif indicator_type == "ATR":

            result = cls.atr(df, params["period"])

        elif indicator_type == "VWAP":

            result = cls.vwap(df, params["period"])

        elif indicator_type == "SUPERTREND":

            result = cls.supertrend(
                df,
                params["period"],
                params["multiplier"]
            )

        elif indicator_type == "STOCH":

            result = cls.stochastic(
                df,
                params["k_period"],
                params["d_period"]
            )

        elif indicator_type == "ROC":

            result = cls.roc(
                price,
                params["period"]
            )

        elif indicator_type == "ZSCORE":

            result = cls.zscore(
                price,
                params["period"]
            )

        elif indicator_type == "DONCHIAN":

            result = cls.donchian(
                df,
                params["period"]
            )

        elif indicator_type == "RVOL":

            result = cls.relative_volume(
                df,
                params["period"]
            )

        elif indicator_type == "PRICE_RANGE":

            result = cls.price_range(
                price,
                params["period"]
            )    

        else:

            raise ValueError(
                f"Unsupported indicator: {indicator_type}"
            )

        if isinstance(result, dict):

            return {
                f"{indicator_id}.{key}": value
                for key, value in result.items()
            }

        return {indicator_id: result}

    @classmethod
    def calculate_all(cls, df, indicators):

        if not isinstance(df, pd.DataFrame):
            raise ValueError("Expected a pandas DataFrame")

        if df.empty:
            raise ValueError("Historical data is empty")

        if not df.index.is_monotonic_increasing:
            raise ValueError("Historical data must be chronological")

        if not df.index.is_unique:
            raise ValueError("Duplicate historical data dates")

        result = {}

        for config in indicators:

            calculated = cls.calculate(df, config)

            for key, value in calculated.items():

                if key in result:
                    raise ValueError(
                        f"Duplicate indicator output: {key}"
                    )

                result[key] = value

        return result
