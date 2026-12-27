"""Exercise every template through API preview, generation and IPM8.
Run at project root with PYTHONPATH=.:src python -u tests/manual/extended_universe_regression.py.
All locally available symbols are not a historical constituent universe.
"""
import json
import tempfile
import time
from pathlib import Path
from strategy_builder.api import dispatch, json_safe
from strategy_builder.registry import StrategyRegistry
from strategy_builder.service import StrategyBuilderService as S
import strategy_builder.service as service
from signal_generation.data.loader import get_nifty50_symbols, get_symbol_list, _CACHE, _CACHE_LIMIT

def check(key, symbols, start, end, preview=False):
    t=time.monotonic()
    args={"template_id":key,"start_date":start,"end_date":end,"symbols":symbols}
    status, result=dispatch("POST","/backtest",args)
    assert status==200, (status,result)
    gen=result["generation"]; summ=gen["summary"]
    assert len(gen["stock_summaries"])+len(gen["errors"])==len(symbols)
    if gen["status"]=="SUCCESS":
        assert not gen["errors"]
    else:
        assert gen["status"]=="PARTIAL_SUCCESS" and gen["errors"]
    if result["backtest"] is not None:
        bt=result["backtest"]
        assert len(bt["trades_df"])<=summ["completed_trades"]
        assert bt["cash_ledger"]["Cash"].ge(-1e-6).all()
        assert abs(bt["metrics"]["Final Equity"]-bt["metrics"]["Initial Capital"]-bt["trades_df"]["pnl"].sum())<1e-5
        bench=result["benchmark"]
        assert bench["status"] in {"SUCCESS","UNAVAILABLE"}
        if bench["status"]=="SUCCESS":
            assert len(bench["equity"])==len(bt["portfolio_df"])
            assert len(bench["dates"])==len(bt["portfolio_df"])
    else:
        assert not summ["completed_trades"]
        bench={"status":"NO_TRADES"}
    if preview:
        status,p=dispatch("POST","/preview",{"template_id":key,"start_date":start,"end_date":end,"symbol":"RELIANCE","include_performance":True})
        assert status==200 and p["status"]=="SUCCESS"
        p=p["preview"]
        assert all(len(item["values"])==len(p["chart"]["bars"]) for item in p["chart"]["indicators"])
        json.dumps(json_safe(p),allow_nan=False)
    json.dumps(json_safe(result),allow_nan=False)
    row={"strategy":key,"symbols":len(symbols),"status":gen["status"],"completed":summ["completed_trades"],
         "active":summ["active_trades"],"pending":summ["pending_orders"],"errors":len(gen["errors"]),
         "error_details":gen["errors"],"executed":len(result["backtest"]["trades_df"]) if result["backtest"] else 0,
         "benchmark":bench["status"],"benchmark_reason":bench.get("reason"),"seconds":round(time.monotonic()-t,3)}
    assert len(_CACHE)<=_CACHE_LIMIT
    print(json.dumps(row,default=str),flush=True)

if __name__=="__main__":
    original=service.OUTPUT_ROOT
    try:
        with tempfile.TemporaryDirectory() as tmp:
            service.OUTPUT_ROOT=Path(tmp)
            for template in StrategyRegistry.list_templates():
                check(template["id"],["RELIANCE","HDFCBANK","INFY","TCS"],"2020-01-01","2026-12-04",True)
            for template in StrategyRegistry.list_templates():
                check(template["id"],get_nifty50_symbols(),"2024-01-01","2025-12-31")
            check("SMA_CROSSOVER",get_symbol_list(),"2024-01-01","2025-12-31")
    finally:
        service.OUTPUT_ROOT=original
