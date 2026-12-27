"""Independent numerical and temporal checks for IPM11.5 extensions."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from strategy_builder import extended_indicators as f
from strategy_builder.indicators import IndicatorEngine
from strategy_builder.conditions import ConditionEngine
from strategy_builder.registry import StrategyRegistry
from strategy_builder.realized_benchmark import compare_realized_benchmark


class ExtendedPresetTests(unittest.TestCase):
    def setUp(self):
        c = np.arange(10., 90.)
        self.df = pd.DataFrame({"Open":c-.5,"High":c+1,"Low":c-1,"Close":c,
            "Volume":np.arange(100.,180.)}, index=pd.date_range("2024-01-01", periods=80))

    def test_volatility(self):
        d=self.df
        self.assertAlmostEqual(f.natr(d,3).iloc[2], 200/12)
        k=f.keltner(d,3,3,2)
        self.assertAlmostEqual(k["middle"].iloc[2],11.25)
        self.assertAlmostEqual(k["upper"].iloc[2],15.25)
        self.assertAlmostEqual(k["lower"].iloc[2],7.25)
        b=f.bb_width(d,3,2)
        self.assertAlmostEqual(b["width"].iloc[2],400*np.sqrt(2/3)/11)
        self.assertEqual(b["prior_width"].iloc[3],b["width"].iloc[2])
        self.assertTrue(k["upper"].iloc[:2].isna().all())
        s=pd.Series([1.,2.,3.,9.,np.nan,2.,2.,2.])
        np.testing.assert_allclose(f.wilder(s,3), [np.nan,np.nan,2,13/3,np.nan,np.nan,np.nan,2], equal_nan=True)

    def test_volume(self):
        d=self.df
        self.assertEqual(f.obv(d,3)["line"].iloc[3],306)
        self.assertEqual(f.obv(d,3)["average"].iloc[2],126.75)
        self.assertEqual(f.cmf(d,3).iloc[2],0)
        d=d.copy(); d["Close"]=d["High"]
        self.assertEqual(f.cmf(d,3).iloc[2],1)
        self.assertEqual(f.mfi(d,3).iloc[3],100)
        d["Volume"]=0
        self.assertTrue(f.cmf(d,3).isna().all())
        self.assertTrue(f.mfi(d,3).isna().all())

    def test_mfi_mixed(self):
        d=pd.DataFrame({"Open":[10,12,11,13],"High":[11,13,12,14],
                        "Low":[9,11,10,12],"Close":[10,12,11,13],"Volume":[10,20,30,40]})
        self.assertAlmostEqual(f.mfi(d,3).iloc[3],100*(240+520)/(240+330+520))

    def test_prior_pivots(self):
        p=f.pivot(self.df)
        self.assertTrue(np.isnan(p["pivot"].iloc[0]))
        self.assertEqual([p[k].iloc[1] for k in ("pivot","r1","s1","r2","s2")],[10,11,9,12,8])

    def test_patterns(self):
        d=pd.DataFrame({"Open":[12,9,14,12,11,15,15,13],"High":[13,14,15,13,13,16,16,17],
                        "Low":[9,8,11,9,10,14,14.5,12],"Close":[10,13,10+1,12.5,12,14.5,15.5,16.5]}).astype(float)
        # Independently crafted bullish engulf, bearish engulf, hammer and inside-break.
        d.loc[2,["Open","High","Low","Close"]]=[14,15,8,8.5]
        d.loc[3,["Open","High","Low","Close"]]=[12,13,9,12.5]
        d.loc[5,["Open","High","Low","Close"]]=[12,16,10,15]
        d.loc[6,["Open","High","Low","Close"]]=[14,15.5,12,14.5]
        d.loc[7,["Open","High","Low","Close"]]=[15,17,14,16.5]
        x=f.candle(d)
        self.assertEqual(x["bull_engulf"].iloc[1],1)
        self.assertEqual(x["bear_engulf"].iloc[2],1)
        self.assertEqual(x["hammer"].iloc[3],1)
        self.assertEqual(x["inside_break"].iloc[7],1)
        self.assertTrue(np.isnan(x["inside_break"].iloc[1]))

    def test_regime(self):
        d=self.df
        a=f.adx(d,3)
        self.assertEqual(a["plus_di"].iloc[3],50)
        self.assertEqual(a["minus_di"].iloc[3],0)
        self.assertEqual(a["adx"].iloc[5],100)
        self.assertTrue(a["adx"].iloc[:5].isna().all())
        self.assertAlmostEqual(f.chop(d,3).iloc[2],100*np.log10(6/4)/np.log10(3))
        self.assertEqual(f.efficiency(d,3).iloc[3],1)
        d=d.copy(); d["Close"]=10; d["High"]=10; d["Low"]=10
        self.assertTrue(f.efficiency(d,3).isna().all())
        self.assertTrue(f.chop(d,3).isna().all())

    def test_all_preset_events_causal(self):
        d=self.df.copy()
        c=100+np.sin(np.arange(len(d))/2)*5+np.arange(len(d))*.2
        d["Open"]=c-.4;d["Close"]=c;d["High"]=c+1;d["Low"]=c-1
        d["Adj Close"]=d["Close"]
        for t in StrategyRegistry.list_templates():
            with self.subTest(template=t["id"]):
                cfg=StrategyRegistry.get_template(t["id"])
                def events(x):
                    return ConditionEngine.evaluate_strategy(x,IndicatorEngine.calculate_all(x,cfg.indicators),cfg)
                pd.testing.assert_frame_equal(events(d).iloc[:61], events(d.iloc[:61]))

    def test_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"index.csv"
            days=pd.date_range("2024-01-01",periods=4)
            pd.DataFrame({"Date":days,"Close":[100,80,110,90]}).to_csv(p,index=False)
            portfolio=pd.DataFrame({"Portfolio Value":[1000,1030,1050]},index=days[[0,2,3]])
            m={"Total Trades":2,"Start Date":days[0],"End Date":days[3],"Total Return (%)":5,"CAGR (%)":123}
            b=compare_realized_benchmark(m,portfolio,1000,p)
            self.assertEqual(b["status"],"SUCCESS")
            np.testing.assert_allclose(b["equity"],[1000,1100,900])
            self.assertAlmostEqual(b["metrics"]["benchmark_total_return"],-10)
            self.assertAlmostEqual(b["metrics"]["return_difference_pp"],15)
            self.assertAlmostEqual(b["metrics"]["benchmark_max_dd"],100*(90/110-1))
            self.assertAlmostEqual(b["metrics"]["benchmark_daily_max_dd"],-20)
            self.assertIsNone(b["metrics"]["benchmark_sharpe"])
            m["End Date"]=pd.Timestamp("2024-01-05")
            self.assertEqual(compare_realized_benchmark(m,portfolio,1000,p)["status"],"UNAVAILABLE")
            m["Total Trades"]=0
            self.assertEqual(compare_realized_benchmark(m,portfolio,1000,p)["status"],"UNAVAILABLE")


if __name__=="__main__":
    unittest.main()
