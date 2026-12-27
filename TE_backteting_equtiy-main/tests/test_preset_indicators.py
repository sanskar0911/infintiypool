import unittest
import numpy as np
import pandas as pd

from strategy_builder.indicators import IndicatorEngine
from strategy_builder.schema import IndicatorConfig


class TestPresetIndicators(unittest.TestCase):

    def setUp(self):

        close = np.arange(100.0, 160.0)

        self.df = pd.DataFrame({
            "Open": close - 0.5,
            "High": close + 2,
            "Low": close - 2,
            "Close": close,
            "Volume": np.arange(1000.0, 1060.0)
        }, index=pd.date_range("2024-01-01", periods=60))

    def test_roc(self):

        result = IndicatorEngine.roc(
            self.df["Close"], 5
        )

        expected = ((110 / 105) - 1) * 100

        self.assertAlmostEqual(result.iloc[10], expected)
        self.assertTrue(result.iloc[:5].isna().all())

    def test_zscore(self):

        result = IndicatorEngine.zscore(
            self.df["Close"], 5
        )

        values = np.array([100, 101, 102, 103, 104])

        expected = (
            (104 - values.mean()) / values.std()
        )

        self.assertAlmostEqual(result.iloc[4], expected)

    def test_donchian(self):

        result = IndicatorEngine.donchian(self.df, 5)

        self.assertAlmostEqual(result["upper"].iloc[5], 106)
        self.assertAlmostEqual(result["lower"].iloc[5], 98)
        self.assertAlmostEqual(result["middle"].iloc[5], 102)

    def test_relative_volume(self):

        result = IndicatorEngine.relative_volume(
            self.df, 5
        )

        expected = 1005 / np.mean([
            1000, 1001, 1002, 1003, 1004
        ])

        self.assertAlmostEqual(result.iloc[5], expected)

    def test_price_range(self):

        result = IndicatorEngine.price_range(
            self.df["Close"], 5
        )

        self.assertAlmostEqual(result["upper"].iloc[5], 104)
        self.assertAlmostEqual(result["lower"].iloc[5], 100)
        self.assertAlmostEqual(result["middle"].iloc[5], 102)
        self.assertAlmostEqual(result["width"].iloc[5], 4)

    def test_stochastic(self):

        result = IndicatorEngine.stochastic(
            self.df, 5, 3
        )

        expected = 100 * (104 - 98) / (106 - 98)

        self.assertAlmostEqual(result["k"].iloc[4], expected)
        self.assertAlmostEqual(result["d"].iloc[6], expected)

        for output in result.values():

            valid = output.dropna()

            self.assertTrue(
                valid.between(0, 100).all()
            )

    def test_supertrend(self):

        result = IndicatorEngine.supertrend(
            self.df, 10, 3
        )

        direction = result["direction"].dropna()

        self.assertFalse(direction.empty)

        self.assertTrue(
            direction.isin([-1, 1]).all()
        )

        self.assertEqual(direction.iloc[-1], 1)

        self.assertLess(
            result["line"].iloc[-1],
            self.df["Close"].iloc[-1]
        )

    def test_zero_denominators(self):

        flat = pd.Series([100.0] * 30)

        zscore = IndicatorEngine.zscore(flat, 5)

        self.assertTrue(zscore.isna().all())

        zero_volume = self.df.copy()
        zero_volume["Volume"] = 0

        rvol = IndicatorEngine.relative_volume(
            zero_volume, 5
        )

        self.assertTrue(rvol.isna().all())

    def test_no_lookahead(self):

        cutoff = 40

        for name in IndicatorEngine.DEFAULT_PARAMS:

            with self.subTest(indicator=name):

                config = IndicatorConfig(
                    id=name.lower(),
                    type=name
                )

                full = IndicatorEngine.calculate(
                    self.df, config
                )

                partial = IndicatorEngine.calculate(
                    self.df.iloc[:cutoff].copy(),
                    config
                )

                for key in full:

                    pd.testing.assert_series_equal(
                        full[key].iloc[:cutoff],
                        partial[key]
                    )


if __name__ == "__main__":
    unittest.main()