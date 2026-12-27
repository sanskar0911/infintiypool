"""Run from the project root: PYTHONPATH=.:src python tests/manual/preset_regression.py."""
import json
from pathlib import Path
import tempfile
from strategy_builder.api import dispatch, json_safe
from strategy_builder.registry import StrategyRegistry
import strategy_builder.service as service

EXPECTED = {
    "SMA_CROSSOVER": (78,4,0), "EMA_CROSSOVER": (105,4,0),
    "VWAP_CROSSOVER": (321,3,0), "SUPERTREND": (94,4,0),
    "MACD_CROSSOVER": (244,3,0), "EMA_RSI": (56,4,0),
    "STOCHASTIC_CROSSOVER": (1038,0,4), "ROC_MOMENTUM": (315,2,0),
    "RSI_MEAN_REVERSION": (27,1,0), "BOLLINGER_BANDS": (115,0,0),
    "ZSCORE_REVERSION": (115,0,0), "DONCHIAN_BREAKOUT": (78,4,0),
    "VOLUME_BREAKOUT": (101,2,0), "PRICE_RANGE_BREAKOUT": (158,2,0)
}

original = service.OUTPUT_ROOT
try:
    with tempfile.TemporaryDirectory() as tmp:
        service.OUTPUT_ROOT = Path(tmp)
        for key in EXPECTED:
            scope = {"template_id":key, "start_date":"2020-01-01", "end_date":"2026-12-04"}
            status, result = dispatch("POST","/backtest",{
                **scope,"symbols":["RELIANCE","HDFCBANK","INFY","TCS"]
            })
            summary = result["generation"]["summary"]
            actual = tuple(summary[k] for k in ("completed_trades","active_trades","pending_orders"))
            assert actual == EXPECTED[key], (key,actual)
            assert status == 200 and result["status"] == "SUCCESS"
            assert result["summary"]["executed_trades"] == actual[0]
            json.dumps(json_safe(result),allow_nan=False,default=str)
            preview = dispatch("POST","/preview",{**scope,"symbol":"RELIANCE"})[1]["preview"]
            assert all(len(preview["chart"]["bars"]) == len(indicator["values"])
                       for indicator in preview["chart"]["indicators"])
            json.dumps(json_safe(preview),allow_nan=False,default=str)
            print(f"{key}: {actual[0]} completed / {actual[1]} active / {actual[2]} pending — PASS")
finally:
    service.OUTPUT_ROOT = original
print("All 14 presets preserved their original regression counts.")
