"""Stage I / NIFTY 50 Orchestrator: Resumable checkpointed pipeline & full coverage reports."""

from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List, Optional
import pandas as pd
import requests

from data3_pipeline.audits import run_ohlc_anomaly_audit, run_publication_date_audit
from data3_pipeline.config import (
    CHECKPOINT_JSON,
    DEFAULT_HEADERS,
    END_DATE,
    MAXIMUM_SYMBOLS,
    METADATA_DIR,
    START_DATE,
    UNIVERSE_NAME,
    ensure_directories,
    load_nifty50_symbols,
    load_universe,
    utc_now_iso,
)
from data3_pipeline.coverage_reports import (
    generate_full_776_coverage_report,
    generate_symbol_and_era_reports,
)
from data3_pipeline.derived_calculator import compute_symbol_financial_ratios, compute_symbol_technicals
from data3_pipeline.financials_extractor import extract_symbol_financials
from data3_pipeline.prices_downloader import (
    download_nse_corporate_actions,
    download_nse_historical_era_benchmark,
    download_symbol_ohlcv_yfinance,
)
from data3_pipeline.shareholding_insider import extract_symbol_insider_and_sast, extract_symbol_shareholding
from data3_pipeline.stage_b_mapper import generate_stage_b_metadata
from data3_pipeline.validator import validate_symbol_financials, validate_symbol_prices


def _new_nse_session(timeout: int = 12) -> requests.Session:
    sess = requests.Session()
    sess.headers.update(DEFAULT_HEADERS)
    try:
        sess.get("https://www.nseindia.com", timeout=timeout)
        time.sleep(0.8)
    except Exception:
        pass
    return sess


def _load_checkpoint() -> Dict[str, object]:
    if CHECKPOINT_JSON.exists():
        try:
            return json.loads(CHECKPOINT_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "universe": UNIVERSE_NAME,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "completed_symbols": [],
        "failed_symbols": [],
        "last_updated": utc_now_iso(),
    }


def _save_checkpoint(ckpt: Dict[str, object]) -> None:
    ckpt["last_updated"] = utc_now_iso()
    CHECKPOINT_JSON.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")


def run_nifty50_pipeline(
    symbols: Optional[List[str]] = None,
    force_financials: bool = False,
    reset_checkpoint: bool = False,
) -> Dict[str, object]:
    """Execute resumable NIFTY 50 historical data acquisition, validation, audits, and reports."""
    ensure_directories()
    if not (METADATA_DIR / "parameter_master.csv").exists():
        generate_stage_b_metadata()

    if symbols is None:
        symbols = load_nifty50_symbols()[:MAXIMUM_SYMBOLS]

    univ = load_universe()
    isin_map = dict(zip(univ["SYMBOL"], univ["ISIN NUMBER"])) if "ISIN NUMBER" in univ.columns else {}
    series_map = dict(zip(univ["SYMBOL"], univ["SERIES"])) if "SERIES" in univ.columns else {}

    ckpt = _load_checkpoint()
    if reset_checkpoint:
        ckpt["completed_symbols"] = []
        ckpt["failed_symbols"] = []
    completed = set(ckpt.get("completed_symbols", []))

    sess = _new_nse_session()

    # Multi-era official NSE Bhavcopy benchmark (2000, 2005, 2010, 2015, 2020, 2024, 2026)
    era_bhav = download_nse_historical_era_benchmark(sess=sess)

    counts = {
        "prices_ok": 0,
        "corp_actions_ok": 0,
        "financials_ok": 0,
        "shareholding_ok": 0,
        "insider_ok": 0,
        "technicals_ok": 0,
        "ratios_ok": 0,
        "failed": 0,
    }

    for i, sym in enumerate(symbols, start=1):
        if i % 20 == 0:
            sess = _new_nse_session()

        if sym in completed and not force_financials:
            counts["prices_ok"] += 1
            counts["corp_actions_ok"] += 1
            counts["financials_ok"] += 1
            counts["shareholding_ok"] += 1
            counts["insider_ok"] += 1
            counts["technicals_ok"] += 1
            counts["ratios_ok"] += 1
            continue

        try:
            p_res = download_symbol_ohlcv_yfinance(
                symbol=sym,
                isin=isin_map.get(sym, ""),
                series=series_map.get(sym, "EQ"),
                delay_sec=0.25,
            )
            if p_res.get("status") in ("SUCCESS", "SKIPPED_EXISTING"):
                counts["prices_ok"] += 1

            ca_res = download_nse_corporate_actions(sym, sess=sess)
            if ca_res.get("status") in ("SUCCESS", "SKIPPED_EXISTING"):
                counts["corp_actions_ok"] += 1

            f_res = extract_symbol_financials(sym, sess=sess, force=force_financials)
            if f_res.get("status") in ("SUCCESS", "SKIPPED_EXISTING"):
                counts["financials_ok"] += 1

            sh_res = extract_symbol_shareholding(sym, sess=sess)
            if sh_res.get("status") in ("SUCCESS", "SKIPPED_EXISTING"):
                counts["shareholding_ok"] += 1

            ins_res = extract_symbol_insider_and_sast(sym, sess=sess)
            if ins_res.get("status") in ("SUCCESS", "SKIPPED_EXISTING"):
                counts["insider_ok"] += 1

            t_res = compute_symbol_technicals(sym)
            if t_res.get("status") == "SUCCESS":
                counts["technicals_ok"] += 1

            r_res = compute_symbol_financial_ratios(sym)
            if r_res.get("status") == "SUCCESS":
                counts["ratios_ok"] += 1

            validate_symbol_prices(sym)
            validate_symbol_financials(sym)

            completed.add(sym)
            ckpt["completed_symbols"] = sorted(completed)
            _save_checkpoint(ckpt)
            print(f"[{i}/{len(symbols)}] Completed {sym}", flush=True)
        except Exception as e:
            counts["failed"] += 1
            failed = set(ckpt.get("failed_symbols", []))
            failed.add(sym)
            ckpt["failed_symbols"] = sorted(failed)
            _save_checkpoint(ckpt)
            print(f"[{i}/{len(symbols)}] FAILED {sym}: {e}", flush=True)

    # Phase B & C Audits
    ohlc_audit = run_ohlc_anomaly_audit(symbols)
    pub_audit = run_publication_date_audit(symbols)

    # Phase L & M Reports
    era_summary = generate_symbol_and_era_reports(symbols)
    cov_776 = generate_full_776_coverage_report(symbols)

    # Update download_status.csv
    now_iso = utc_now_iso()
    pd.DataFrame([
        {"category": "nifty50_prices_daily", "symbols_completed": counts["prices_ok"], "last_updated": now_iso},
        {"category": "nifty50_corporate_actions", "symbols_completed": counts["corp_actions_ok"], "last_updated": now_iso},
        {"category": "nifty50_financial_statements", "symbols_completed": counts["financials_ok"], "last_updated": now_iso},
        {"category": "nifty50_shareholding", "symbols_completed": counts["shareholding_ok"], "last_updated": now_iso},
        {"category": "nifty50_insider_sast", "symbols_completed": counts["insider_ok"], "last_updated": now_iso},
        {"category": "nifty50_technicals", "symbols_completed": counts["technicals_ok"], "last_updated": now_iso},
        {"category": "nifty50_ratios", "symbols_completed": counts["ratios_ok"], "last_updated": now_iso},
    ]).to_csv(METADATA_DIR / "download_status.csv", index=False)

    return {
        "universe": UNIVERSE_NAME,
        "symbols_expected": len(symbols),
        "era_bhavcopy": era_bhav,
        "counts": counts,
        "ohlc_audit": ohlc_audit,
        "publication_date_audit": pub_audit,
        "era_summary": era_summary,
        "coverage_776_status": cov_776,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="InfinityPool NIFTY 50 data3 pipeline")
    parser.add_argument("--nifty50", action="store_true", help="Run all 50 NIFTY 50 symbols")
    parser.add_argument("--sample", action="store_true", help="Run 5-stock NIFTY 50 sample")
    parser.add_argument("--force-financials", action="store_true", help="Re-fetch NSE financial filings metadata")
    parser.add_argument("--reset-checkpoint", action="store_true", help="Reset execution checkpoint")
    args = parser.parse_args()

    if args.sample:
        syms = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"]
    else:
        syms = load_nifty50_symbols()[:MAXIMUM_SYMBOLS]

    result = run_nifty50_pipeline(
        symbols=syms,
        force_financials=args.force_financials,
        reset_checkpoint=args.reset_checkpoint,
    )
    print("\n=== PIPELINE SUMMARY ===")
    print(json.dumps(result, indent=2))
