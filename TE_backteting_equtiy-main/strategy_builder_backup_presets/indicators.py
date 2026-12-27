
"""
Dynamic technical indicator engine.
Supports predefined and user-defined equity strategies.
"""

import numpy as np
import pandas as pd

from strategy_builder.schema import IndicatorConfig


class IndicatorEngine:

    DEFAULT_PARAMS = {
        "SMA": {"period": 20},
        "EMA": {"period": 20},
        "RSI": {"period": 14},
        "MACD": {"fast": 12, "slow": 26, "signal": 9},
        "BBANDS": {"period": 20, "std_dev": 2.0},
        "ATR": {"period": 14},
        "VWAP": {"period": 20}
    }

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

        for key in ("period", "fast", "slow", "signal"):
            if key in params:
                params[key] = int(params[key])

        indicator_id = config.id

        if indicator_type in {"ATR", "VWAP"}:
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
