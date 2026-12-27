"""Regression coverage for the ready-made equity strategy workflow (no network)."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from unittest.mock import patch

import pandas as pd

from strategy_builder.api import dispatch, json_safe
from strategy_builder.registry import StrategyRegistry
from strategy_builder.schema import TradeRules
from strategy_builder.service import StrategyBuilderService
import strategy_builder.service as sb_service
import strategy_builder.storage as sb_storage
from signal_generation.data import loader


class StrategyIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.patch_report = patch.object(sb_service, "OUTPUT_ROOT", root / "reports")
        self.patch_store = patch.object(sb_storage, "STORAGE_DIR", root / "strategies")
        self.patch_report.start(); self.addCleanup(self.patch_report.stop)
        self.patch_store.start(); self.addCleanup(self.patch_store.stop)

    def test_sizing_contract(self):
        self.assertEqual(TradeRules().sizing_mode, "pct_cash")
        for legacy in ("pct_init", "pct_eq", "legacy"):
            rules = TradeRules(sizing_mode=legacy); rules.validate()
            self.assertEqual(rules.sizing_mode, "pct_cash")
        for invalid in ("fixed_amt", "fixed_qty", "unknown"):
            with self.assertRaisesRegex(ValueError, "available cash"):
                TradeRules(sizing_mode=invalid).validate()
        with self.assertRaises(ValueError):
            TradeRules(sizing_value=101).validate()
        cfg = StrategyBuilderService.create_backtest_config(StrategyRegistry.get_template("SMA_CROSSOVER"))
        self.assertEqual(cfg.sizing_mode, "pct_cash")
        self.assertEqual(cfg.sizing_basis, "cash")
        self.assertEqual(cfg.position_size, 0.05)
        self.assertEqual(dispatch("GET", "/indicators", {})[1]["sizing_modes"], ["pct_cash"])

    def test_catalogue_exposes_all_presets(self):
        status, result = dispatch("GET", "/templates", {})
        self.assertEqual(status, 200)
        self.assertEqual(len(result["templates"]), 32)
        self.assertEqual(len({item["category"] for item in result["templates"]}), 10)
        for item in result["templates"]:
            for field in item["parameter_fields"]:
                value = item["config"]
                for key in field["path"]:
                    value = value[key]
                self.assertEqual(value, field["default"])
            self.assertEqual(item["config"]["source_template_id"], item["id"])
            self.assertTrue(item["market_regime"])
            self.assertTrue(item["limitation"])

    def test_extended_customization(self):
        cfg = StrategyRegistry.get_template("KELTNER_BREAKOUT").to_dict()
        cfg["indicators"][0]["params"]["atr_period"] = 7
        _, customized = dispatch("POST", "/customize", {"template_id":"KELTNER_BREAKOUT",
            "updates":{"indicators":cfg["indicators"]}})
        self.assertEqual(customized["config"]["indicators"][0]["params"]["atr_period"],7)
        _, preview = dispatch("POST","/preview",{"config":customized["config"],"symbol":"RELIANCE",
            "start_date":"2025-01-01","end_date":"2025-12-31"})
        self.assertEqual(preview["status"],"SUCCESS")
        cfg=StrategyRegistry.get_template("CHOP_TREND_REGIME").to_dict()
        for item in cfg["indicators"]:
            if item["type"]=="CHOP":
                item["params"]["period"]=1
        status, result = dispatch("POST","/validate",{"config":cfg})
        self.assertEqual(status,400)
        self.assertFalse(result["valid"])
        self.assertIn("CHOP period must be at least 2",result["message"])

    def test_nse500_missing_is_not_five_sample_symbols(self):
        root = Path(self.temp.name)
        with patch.multiple(loader, NSE500_CSV=str(root/"NSE500.csv"),
                            NIFTY500_CSV=str(root/"NIFTY500.csv"), NSE500_DIR=str(root/"legacy")):
            self.assertFalse(loader.get_nse500_status()["available"])
            self.assertEqual(loader.get_nse500_symbols(), [])
            with self.assertRaisesRegex(ValueError, "verified"):
                StrategyBuilderService.resolve_symbols({"universe":"nse500"})

    def test_nse500_verified_snapshot_intersects_local_data(self):
        root = Path(self.temp.name); csv = root/"NSE500.csv"
        members = ["RELIANCE", "TCS"] + [f"MOCK{i}" for i in range(498)]
        pd.DataFrame({"Symbol": members}).to_csv(csv,index=False)
        with patch.multiple(loader, NSE500_CSV=str(csv), NIFTY500_CSV=str(root/"NIFTY500.csv")), \
             patch.object(loader, "get_symbol_list", return_value=["RELIANCE","TCS","INFY"]):
            status = loader.get_nse500_status()
            self.assertTrue(status["available"])
            self.assertEqual(status["symbols"], ["RELIANCE","TCS"])
            self.assertEqual(status["missing_count"],498)
        self.assertRaises(ValueError, StrategyBuilderService.resolve_symbols, {"universe":"nifty50","symbols":["RELIANCE"]})

    def test_preview_and_saved_run_match(self):
        base={"template_id":"SMA_CROSSOVER","start_date":"2020-01-01","end_date":"2026-12-04"}
        _, res = dispatch("POST","/preview",{**base,"symbol":"RELIANCE","include_performance":True})
        pre=res["preview"]
        _, gen=dispatch("POST","/generate",{**base,"symbols":["RELIANCE"]})
        rid=gen["run_id"]
        self.assertEqual(pre["completed_trades"],gen["summary"]["completed_trades"])
        self.assertEqual(pre["chart"]["trades"],gen["completed_trades"].to_dict("records"))
        _, chart=dispatch("GET",f"/runs/{rid}/chart",{"symbol":"RELIANCE"})
        self.assertEqual(len(chart["bars"]),len(chart["indicators"][0]["values"]))
        self.assertEqual(chart["bars"],pre["chart"]["bars"])
        self.assertEqual(len(chart["trades"]),pre["completed_trades"])
        _, result = dispatch("POST",f"/runs/{rid}/backtest",{})
        self.assertEqual(result["summary"]["executed_trades"],pre["historical_performance"]["executed_trades"])
        self.assertAlmostEqual(result["backtest"]["metrics"]["Total Return %"],pre["historical_performance"]["metrics"]["Total Return %"])
        self.assertEqual(result["analysis_scope"],"COMPLETED_TRADES_ONLY")
        self.assertEqual(result["generation"]["summary"]["active_trades"],gen["summary"]["active_trades"])
        json.dumps(json_safe(result),default=str,allow_nan=False)
        with self.assertRaises(ValueError): StrategyBuilderService.run_file(rid,"../../signals.csv")
        with self.assertRaises(ValueError): StrategyBuilderService.run_directory("../fake")
        with self.assertRaises(FileNotFoundError): StrategyBuilderService.run_directory("0"*32)
        with self.assertRaises(ValueError): dispatch("POST",f"/runs/{rid}/backtest",{"config":base})
        with self.assertRaises(ValueError): StrategyBuilderService.run_chart(rid,"TCS")

    def test_empty_and_partial_runs(self):
        _, empty = dispatch("POST","/generate",{"template_id":"SMA_CROSSOVER","symbols":["RELIANCE"],"start_date":"2026-12-04","end_date":"2026-12-04"})
        _, res = dispatch("POST",f"/runs/{empty['run_id']}/backtest",{})
        self.assertEqual(res["status"],"NO_COMPLETED_TRADES")
        _, partial=dispatch("POST","/generate",{"template_id":"SMA_CROSSOVER","symbols":["RELIANCE","DOESNOTEXIST999"],"start_date":"2020-01-01"})
        self.assertEqual(partial["status"],"PARTIAL_SUCCESS")
        self.assertEqual(partial["summary"]["failed_stocks"],1)
        with self.assertRaises(ValueError):
            dispatch("POST","/generate",{"template_id":"SMA_CROSSOVER","symbols":["../abc"]})

    def test_saved_config_crud(self):
        _,custom=dispatch("POST","/customize",{"template_id":"EMA_RSI","updates":{"name":"Integration test","trade_rules":{"sizing_value":7}}})
        _,saved=dispatch("POST","/strategies",{"config":custom["config"]})
        sid=saved["strategy"]["id"]
        self.assertEqual(dispatch("GET",f"/strategies/{sid}",{})[1]["strategy"]["config"]["trade_rules"]["sizing_value"],7)
        self.assertEqual(custom["config"]["source_template_id"], "EMA_RSI")
        self.assertEqual(dispatch("PUT",f"/strategies/{sid}",{"updates":{"name":"Updated"}})[1]["strategy"]["name"],"Updated")
        self.assertEqual(dispatch("DELETE",f"/strategies/{sid}",{})[0],200)

    def test_http_handoff(self):
        from server import QuantumServerHandler
        server=ThreadingHTTPServer(("127.0.0.1",0),QuantumServerHandler)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        base=f"http://127.0.0.1:{server.server_port}"
        def call(path, data=None):
            req=Request(base+path,data=json.dumps(data).encode() if data is not None else None,
                        headers={"Content-Type":"application/json"})
            try:
                with urlopen(req,timeout=30) as r:return r.status,r.read()
            except HTTPError as e:return e.code,e.read()
        self.assertEqual(call("/strategy-builder")[0],200)
        self.assertEqual(call("/static/strategy_builder.js")[0],200)
        status,body=call("/api/signal/generate",{"mode":"strategy","template_id":"MACD_CROSSOVER","symbols":["RELIANCE"],"start_date":"2020-01-01"})
        self.assertEqual(status,200)
        run=json.loads(body); id=run["run_id"]
        self.assertEqual(call(run["files"]["signal_download_url"])[0],200)
        self.assertEqual(call(run["files"]["chart_url"]+"?symbol=RELIANCE")[0],200)
        self.assertEqual(call(f"/api/signal/chart?run_id={id}&symbol=RELIANCE")[0],200)
        self.assertEqual(call(f"/api/signal/download?run_id={id}")[0],200)
        self.assertEqual(call("/api/signal/generate",{"mode":"strategy","template_id":"MACD_CROSSOVER","symbols":["RELIANCE"],"assignments":{}})[0],400)
        self.assertEqual(call("/api/validate_signal",{"run_id":id,"allocation":0.25})[0],400)
        status,body=call("/api/validate_signal",{"run_id":id,"capital":10000000,"risk_free":0.06})
        self.assertEqual(status,200)
        result=json.loads(body);self.assertEqual(result["status"],"SUCCESS")
        self.assertEqual(result["sizing_mode"],"pct_cash")
        self.assertEqual(result["trade_count"],run["summary"]["completed_trades"])
        benchmark=result["benchmark_comparison"]
        self.assertIn(benchmark["status"], {"SUCCESS","UNAVAILABLE"})
        self.assertEqual(result["series"]["benchmark_equity"],benchmark["equity"])
        self.assertEqual(result["benchmark_metrics"], benchmark["metrics"])
        # Legacy criteria route still returns its original CSV path.
        status,body=call("/api/signal/generate",{"mode":"criteria","assignments":{"RELIANCE":{"strategy":"SMA","params":{"short_window":20,"long_window":50}}},"start_date":"2025-01-01","end_date":"2025-12-31","trade_rules":{"sizing_mode":"pct_cash","sizing_value":5}})
        self.assertEqual(status,200)
        old=json.loads(body); self.assertTrue(old["csv_path"])
        for key in ("csv_path","audit_path"):
            p=Path(old[key]); p.unlink(missing_ok=True)
