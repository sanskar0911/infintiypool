"""Phase 2: Resumable 2,429 NSE EQ Universe Runner (380 READY Parameters) & Full Coverage Reports."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import pandas as pd
import requests

from data3_pipeline.config import (
    DEFAULT_HEADERS,
    END_DATE,
    LOGS_DIR,
    METADATA_DIR,
    PROC_FUND_DIR,
    PROC_PRICES_DIR,
    PROC_RATIOS_DIR,
    PROC_TECH_DIR,
    RAW_CORP_ACTIONS_DIR,
    RAW_SHAREHOLDING_DIR,
    SECTOR_MAP_CSV,
    START_DATE,
    ensure_directories,
    load_universe,
    utc_now_iso,
)
from data3_pipeline.derived_calculator import compute_symbol_financial_ratios, compute_symbol_technicals
from data3_pipeline.financials_extractor import extract_symbol_financials
from data3_pipeline.phase2_register import (
    build_ready_380_register,
    is_non_financial_only_param,
    select_stratified_pilot_100,
)
from data3_pipeline.prices_downloader import download_nse_corporate_actions, download_symbol_ohlcv_yfinance
from data3_pipeline.shareholding_insider import extract_symbol_shareholding
from data3_pipeline.shareholding_xbrl import extract_symbol_shareholding_xbrl
from data3_pipeline.validator import validate_symbol_financials, validate_symbol_prices
from data3_pipeline.xbrl_derived_features import build_symbol_xbrl_features
from data3_pipeline.xbrl_extractor import extract_symbol_xbrl_financials

PHASE2_CHECKPOINT_JSON = LOGS_DIR / "phase2_checkpoint.json"


def _new_nse_session(timeout: int = 12) -> requests.Session:
    sess = requests.Session()
    sess.headers.update(DEFAULT_HEADERS)
    try:
        sess.get("https://www.nseindia.com", timeout=timeout)
        time.sleep(0.7)
    except Exception:
        pass
    return sess


def _load_ckpt() -> Dict[str, Any]:
    if PHASE2_CHECKPOINT_JSON.exists():
        try:
            return json.loads(PHASE2_CHECKPOINT_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "phase": "PHASE_2_380_EQ_UNIVERSE",
        "start_date": START_DATE,
        "end_date": END_DATE,
        "completed_symbols": [],
        "failed_symbols": [],
        "batches_run": [],
        "last_updated": utc_now_iso(),
    }


def _save_ckpt(ckpt: Dict[str, Any]) -> None:
    ckpt["last_updated"] = utc_now_iso()
    PHASE2_CHECKPOINT_JSON.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")


def run_eq_batch(
    symbols: List[str],
    batch_name: str = "pilot_100",
    max_annual_xbrl: Optional[int] = 6,
    max_qtr_xbrl: Optional[int] = 8,
    max_sh_xbrl: Optional[int] = 8,
) -> Dict[str, Any]:
    """
    Execute resumable download + 380-parameter calculation + validation for a controlled batch of EQ symbols.
    Skips symbols already recorded in phase2_checkpoint.json and never overwrites raw files.
    """
    ensure_directories()
    if not (METADATA_DIR / "ready_380_parameter_register.csv").exists():
        build_ready_380_register()

    univ = load_universe(series_filter=["EQ"])
    isin_map = dict(zip(univ["SYMBOL"], univ["ISIN NUMBER"])) if "ISIN NUMBER" in univ.columns else {}

    ckpt = _load_ckpt()
    completed: Set[str] = set(ckpt.get("completed_symbols", []))
    failed: Set[str] = set(ckpt.get("failed_symbols", []))

    sess = _new_nse_session()
    stats = {"batch_name": batch_name, "requested": len(symbols), "processed": 0, "skipped_ckpt": 0, "failed": 0}

    for i, sym in enumerate(symbols, start=1):
        if sym in completed:
            stats["skipped_ckpt"] += 1
            continue

        if i % 25 == 0:
            sess = _new_nse_session()

        try:
            # 1. Daily OHLCV + yfinance corporate actions (2000-01-01..2026-12-04 + warm-up)
            download_symbol_ohlcv_yfinance(symbol=sym, isin=isin_map.get(sym, ""), series="EQ", delay_sec=0.15)
            # 2. NSE corporate actions
            download_nse_corporate_actions(sym, sess=sess)
            # 3. NSE financial filings metadata + yfinance statement baseline
            extract_symbol_financials(sym, sess=sess)
            # 4. NSE Financial XBRL XMLs (standalone + consolidated, annual + quarterly)
            extract_symbol_xbrl_financials(sym, sess=sess, max_annual=max_annual_xbrl, max_quarterly=max_qtr_xbrl, delay_sec=0.1)
            # 5. NSE Shareholding master + granular XBRL XMLs
            extract_symbol_shareholding(sym, sess=sess)
            extract_symbol_shareholding_xbrl(sym, sess=sess, max_quarters=max_sh_xbrl, delay_sec=0.1)
            # 6. Derived 380 features (technicals, ratios, XBRL quarterly/annual lags/margins/growth)
            compute_symbol_technicals(sym)
            compute_symbol_financial_ratios(sym)
            build_symbol_xbrl_features(sym)
            # 7. Validation
            validate_symbol_prices(sym)
            validate_symbol_financials(sym)

            completed.add(sym)
            failed.discard(sym)
            ckpt["completed_symbols"] = sorted(completed)
            ckpt["failed_symbols"] = sorted(failed)
            _save_ckpt(ckpt)
            stats["processed"] += 1
            if i % 10 == 0 or i == len(symbols):
                print(f"[{batch_name} {i}/{len(symbols)}] Completed {sym} (total_ckpt={len(completed)})", flush=True)
        except Exception as e:
            failed.add(sym)
            ckpt["failed_symbols"] = sorted(failed)
            _save_ckpt(ckpt)
            stats["failed"] += 1
            print(f"[{batch_name} {i}/{len(symbols)}] FAILED {sym}: {e}", flush=True)

    batches_run = list(ckpt.get("batches_run", []))
    batches_run.append({"batch_name": batch_name, "timestamp": utc_now_iso(), **stats})
    ckpt["batches_run"] = batches_run
    _save_ckpt(ckpt)
    return stats


def generate_phase2_universe_reports() -> Dict[str, Any]:
    """
    Generate all Phase G reports across the full 2,429 EQ universe and exact 380 READY parameters:
      - ready_380_stock_parameter_coverage.csv (2,429 x 380 = 923,020 rows)
      - ready_380_implementation_status.csv (380 rows)
      - full_universe_download_status.csv
      - full_universe_symbol_coverage.csv (2,429 rows)
      - full_universe_data_quality_report.csv (2,429 rows)
      - full_universe_source_provenance.csv (2,429 rows)
    """
    ensure_directories()
    if not (METADATA_DIR / "ready_380_parameter_register.csv").exists():
        build_ready_380_register()

    reg = pd.read_csv(METADATA_DIR / "ready_380_parameter_register.csv")
    params_380 = reg["Parameter_Name"].tolist()
    param_meta = {r["Parameter_Name"]: r for _, r in reg.iterrows()}
    non_fin_flags = {p: is_non_financial_only_param(p) for p in params_380}

    df_eq = load_universe(series_filter=["EQ"])
    sec_df = pd.read_csv(SECTOR_MAP_CSV) if SECTOR_MAP_CSV.exists() else pd.DataFrame()
    sec_map = {}
    if not sec_df.empty:
        col = next((c for c in ("FINAL_SECTOR", "SECTOR_GUESS", "SECTOR") if c in sec_df.columns), None)
        if col:
            sec_map = dict(zip(sec_df["SYMBOL"].astype(str).str.strip().str.upper(), sec_df[col].astype(str).str.strip()))

    isin_re = re.compile(r"^INE[A-Z0-9]{9}$")

    sym_cov_rows: List[Dict[str, Any]] = []
    dq_rows: List[Dict[str, Any]] = []
    prov_rows: List[Dict[str, Any]] = []

    # Per-parameter aggregate status counts across 2,429 stocks
    param_status_counts: Dict[str, Dict[str, int]] = {
        p: {"READY": 0, "PARTIAL": 0, "UNAVAILABLE": 0, "NOT_APPLICABLE": 0, "NEEDS_VALIDATION": 0}
        for p in params_380
    }
    global_combo_counts = {"READY": 0, "PARTIAL": 0, "UNAVAILABLE": 0, "NOT_APPLICABLE": 0, "NEEDS_VALIDATION": 0}

    # Stream 923,020 stock-parameter combinations directly to CSV for low memory footprint
    combo_csv = METADATA_DIR / "ready_380_stock_parameter_coverage.csv"
    n_prices_done = 0
    n_xbrl_done = 0
    n_sh_done = 0
    n_tech_done = 0
    n_ratio_done = 0

    with open(combo_csv, "w", encoding="utf-8", newline="") as f_out:
        f_out.write(
            "Symbol,Parameter,Category,Earliest_Date,Latest_Date,Observations,Data_Source,Frequency,Point_In_Time,Status\n"
        )

        for _, urow in df_eq.iterrows():
            sym = str(urow["SYMBOL"])
            isin = str(urow.get("ISIN NUMBER", ""))
            sec = sec_map.get(sym, "Other / Unclassified")
            is_fin_sec = sec in ("Banks", "Financial Services")
            isin_valid = bool(isin_re.match(isin))

            p_file = PROC_PRICES_DIR / f"{sym}.csv"
            t_file = PROC_TECH_DIR / f"{sym}_technicals.csv"
            r_file = PROC_RATIOS_DIR / f"{sym}_ratios.csv"
            xq_file = PROC_FUND_DIR / f"{sym}_xbrl_quarterly_features.csv"
            xa_file = PROC_FUND_DIR / f"{sym}_xbrl_annual_features.csv"
            sh_file = PROC_FUND_DIR / f"{sym}_shareholding_granular.csv"
            st_file = PROC_FUND_DIR / f"{sym}_statements.csv"

            has_price = p_file.exists()
            has_tech = t_file.exists()
            has_ratio = r_file.exists()
            has_xq = xq_file.exists()
            has_xa = xa_file.exists()
            has_sh = sh_file.exists()
            has_st = st_file.exists()

            if has_price:
                n_prices_done += 1
            if has_xq or has_xa:
                n_xbrl_done += 1
            if has_sh:
                n_sh_done += 1
            if has_tech:
                n_tech_done += 1
            if has_ratio:
                n_ratio_done += 1

            # Inspect available non-null columns & date spans ONLY for processed symbols (fast!)
            col_info: Dict[str, tuple] = {}
            p_earliest, p_latest, p_obs, bad_ohlc_2000, bad_ohlc_pre2000 = "", "", 0, 0, 0
            pub_resolved, pub_missing = 0, 0

            if has_price:
                pdf = pd.read_csv(p_file)
                if not pdf.empty:
                    dts = pdf["date"].astype(str)
                    p_earliest, p_latest, p_obs = dts.min(), dts.max(), len(pdf)
                    o, h, l, c = [pd.to_numeric(pdf[k], errors="coerce") for k in ("open", "high", "low", "close")]
                    bad = ((h < l) | (h < o) | (h < c) | (l > o) | (l > c)).fillna(False)
                    bad_ohlc_2000 = int((bad & (dts >= "2000-01-01")).sum())
                    bad_ohlc_pre2000 = int((bad & (dts < "2000-01-01")).sum())

            def _scan_cols(fp: Path, dt_col: str, src_lbl: str, pit_lbl: str) -> None:
                if not fp.exists():
                    return
                try:
                    d = pd.read_csv(fp)
                    if d.empty:
                        return
                    d_min = str(d[dt_col].dropna().astype(str).min()) if dt_col in d.columns else ""
                    d_max = str(d[dt_col].dropna().astype(str).max()) if dt_col in d.columns else ""
                    for col in d.columns:
                        nn = int(d[col].notna().sum())
                        if nn > 0 and col not in col_info:
                            col_info[col] = (d_min, d_max, nn, src_lbl, pit_lbl)
                except Exception:
                    pass

            _scan_cols(t_file, "date", "yfinance (supplementary; NOT official NSE)", "Yes")
            _scan_cols(sh_file, "as_on_date", "NSE_SHP_XBRL", "Yes (filing_date)")
            _scan_cols(xq_file, "period_end", "NSE_CORP_FILINGS_XBRL", "Yes (publication_date)")
            _scan_cols(xa_file, "period_end", "NSE_CORP_FILINGS_XBRL", "Yes (publication_date)")
            _scan_cols(r_file, "period_end", "YFINANCE_NS+NSE_FILING_META", "Partial/NSE_META")

            if has_st:
                try:
                    sdf = pd.read_csv(st_file)
                    pub = sdf["publication_date"].fillna("").astype(str).str.strip()
                    pub_resolved = int((pub != "").sum())
                    pub_missing = int((pub == "").sum())
                    if not sdf.empty:
                        col_info["Latest Balance Sheet Date"] = (
                            str(sdf["period_end"].min()),
                            str(sdf["period_end"].max()),
                            len(sdf),
                            "NSE_CORP_FILINGS_XBRL",
                            "Yes",
                        )
                except Exception:
                    pass

            sym_ready = sym_part = sym_unav = sym_na = sym_val = 0
            lines_buf: List[str] = []

            for p in params_380:
                pm = param_meta[p]
                cat = str(pm["Category"])
                freq = str(pm["Frequency"])

                if is_fin_sec and non_fin_flags[p]:
                    st = "NOT_APPLICABLE"
                    sym_na += 1
                    e_dt, l_dt, obs, src_lbl, pit_lbl = "", "", 0, "N/A", "N/A"
                elif p in col_info:
                    e_dt, l_dt, obs, src_lbl, pit_lbl = col_info[p]
                    if cat in ("Price & Volume", "Technicals - Daily OHLC") and bad_ohlc_2000 > 0:
                        st = "NEEDS_VALIDATION"
                        sym_val += 1
                    elif obs >= 2 or cat == "Others":
                        st = "READY"
                        sym_ready += 1
                    else:
                        st = "PARTIAL"
                        sym_part += 1
                else:
                    st = "UNAVAILABLE"
                    sym_unav += 1
                    e_dt, l_dt, obs, src_lbl, pit_lbl = "", "", 0, "NOT_DOWNLOADED_OR_MISSING", "No"

                param_status_counts[p][st] += 1
                global_combo_counts[st] += 1
                p_safe = f'"{p}"' if "," in p else p
                lines_buf.append(f"{sym},{p_safe},{cat},{e_dt},{l_dt},{obs},{src_lbl},{freq},{pit_lbl},{st}\n")

            f_out.writelines(lines_buf)

            sym_cov_rows.append({
                "symbol": sym,
                "isin": isin,
                "sector": sec,
                "is_financial_sector": is_fin_sec,
                "price_earliest": p_earliest,
                "price_latest": p_latest,
                "price_obs": p_obs,
                "params_ready": sym_ready,
                "params_partial": sym_part,
                "params_unavailable": sym_unav,
                "params_not_applicable": sym_na,
                "params_needs_validation": sym_val,
                "has_xbrl_financials": has_xq or has_xa,
                "has_shareholding_xbrl": has_sh,
            })

            dq_rows.append({
                "symbol": sym,
                "isin_valid": isin_valid,
                "ohlc_anomalies_2000_2026": bad_ohlc_2000,
                "ohlc_anomalies_pre2000": bad_ohlc_pre2000,
                "stmt_pub_dates_resolved": pub_resolved,
                "stmt_pub_dates_missing": pub_missing,
                "dq_status": "NOT_PROCESSED" if not has_price else ("FLAGGED_OHLC_2000+" if bad_ohlc_2000 > 0 else "PASS"),
            })

            prov_rows.append({
                "symbol": sym,
                "price_source": "yfinance (supplementary; NOT official NSE)" if has_price else "NOT_DOWNLOADED",
                "financials_source": "NSE_CORP_FILINGS_XBRL + YFINANCE_NS" if (has_xq or has_xa) else ("YFINANCE_NS" if has_st else "NOT_DOWNLOADED"),
                "shareholding_source": "NSE_SHP_XBRL" if has_sh else "NOT_DOWNLOADED",
                "corporate_actions_source": "NSE_CORP_ACTIONS + YFINANCE_NS" if (RAW_CORP_ACTIONS_DIR / f"{sym}_nse_actions.csv").exists() else ("YFINANCE_NS" if has_price else "NOT_DOWNLOADED"),
            })

    # Write remaining Phase G reports
    impl_rows = []
    for p in params_380:
        c = param_status_counts[p]
        pm = param_meta[p]
        impl_rows.append({
            "Parameter_Name": p,
            "Category": pm["Category"],
            "Subcategory": pm["Subcategory"],
            "Applicable_Stock_Types": pm["Applicable_Stock_Types"],
            "READY_Stocks": c["READY"],
            "PARTIAL_Stocks": c["PARTIAL"],
            "UNAVAILABLE_Stocks": c["UNAVAILABLE"],
            "NOT_APPLICABLE_Stocks": c["NOT_APPLICABLE"],
            "NEEDS_VALIDATION_Stocks": c["NEEDS_VALIDATION"],
        })
    pd.DataFrame(impl_rows).to_csv(METADATA_DIR / "ready_380_implementation_status.csv", index=False)
    pd.DataFrame(sym_cov_rows).to_csv(METADATA_DIR / "full_universe_symbol_coverage.csv", index=False)
    pd.DataFrame(dq_rows).to_csv(METADATA_DIR / "full_universe_data_quality_report.csv", index=False)
    pd.DataFrame(prov_rows).to_csv(METADATA_DIR / "full_universe_source_provenance.csv", index=False)

    now_iso = utc_now_iso()
    pd.DataFrame([
        {"data_family": "daily_prices_supplementary", "eq_universe_total": len(df_eq), "symbols_completed": n_prices_done, "last_updated": now_iso},
        {"data_family": "nse_xbrl_financials", "eq_universe_total": len(df_eq), "symbols_completed": n_xbrl_done, "last_updated": now_iso},
        {"data_family": "nse_shareholding_xbrl", "eq_universe_total": len(df_eq), "symbols_completed": n_sh_done, "last_updated": now_iso},
        {"data_family": "technical_indicators", "eq_universe_total": len(df_eq), "symbols_completed": n_tech_done, "last_updated": now_iso},
        {"data_family": "financial_ratios", "eq_universe_total": len(df_eq), "symbols_completed": n_ratio_done, "last_updated": now_iso},
    ]).to_csv(METADATA_DIR / "full_universe_download_status.csv", index=False)

    return {
        "eq_universe_total": len(df_eq),
        "symbols_with_prices": n_prices_done,
        "symbols_with_xbrl": n_xbrl_done,
        "symbols_with_sh_xbrl": n_sh_done,
        "total_combinations": sum(global_combo_counts.values()),
        "combination_status_counts": global_combo_counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="InfinityPool Phase 2: 380 READY parameters across 2,429 EQ stocks")
    parser.add_argument("--pilot", action="store_true", help="Run stratified 100-stock pilot batch")
    parser.add_argument("--all-batches", action="store_true", help="Run all remaining EQ batches sequentially")
    parser.add_argument("--batch-size", type=int, default=150, help="Batch size for controlled universe rollout")
    parser.add_argument("--batch-index", type=int, default=None, help="0-based batch index to execute")
    parser.add_argument("--reports-only", action="store_true", help="Generate all Phase G coverage reports")
    args = parser.parse_args()

    if args.pilot:
        p100 = select_stratified_pilot_100()
        print("Pilot Batch Result:", run_eq_batch(p100, batch_name="pilot_100"))
        print("Phase G Reports:", generate_phase2_universe_reports())
    elif args.all_batches:
        all_eq = load_universe(series_filter=["EQ"])["SYMBOL"].tolist()
        total_batches = (len(all_eq) + args.batch_size - 1) // args.batch_size
        print(f"Starting sequential rollout: {len(all_eq)} EQ stocks across {total_batches} batches (size={args.batch_size})", flush=True)
        for b_idx in range(total_batches):
            start = b_idx * args.batch_size
            chunk = all_eq[start : start + args.batch_size]
            res = run_eq_batch(chunk, batch_name=f"batch_{b_idx}")
            print(f"=== Completed batch_{b_idx}/{total_batches - 1}: {res} ===", flush=True)
            # Lightweight status update after each batch
            now_iso = utc_now_iso()
            pd.DataFrame([
                {"data_family": "daily_prices_supplementary", "eq_universe_total": len(all_eq), "symbols_completed": len(list(PROC_PRICES_DIR.glob("*.csv"))) - len(list(PROC_PRICES_DIR.glob("*_delivery.csv"))), "last_updated": now_iso},
                {"data_family": "nse_xbrl_financials", "eq_universe_total": len(all_eq), "symbols_completed": len(list(PROC_FUND_DIR.glob("*_xbrl_statements.csv"))), "last_updated": now_iso},
                {"data_family": "nse_shareholding_xbrl", "eq_universe_total": len(all_eq), "symbols_completed": len(list(PROC_FUND_DIR.glob("*_shareholding_granular.csv"))), "last_updated": now_iso},
                {"data_family": "technical_indicators", "eq_universe_total": len(all_eq), "symbols_completed": len(list(PROC_TECH_DIR.glob("*_technicals.csv"))), "last_updated": now_iso},
                {"data_family": "financial_ratios", "eq_universe_total": len(all_eq), "symbols_completed": len(list(PROC_RATIOS_DIR.glob("*_ratios.csv"))), "last_updated": now_iso},
            ]).to_csv(METADATA_DIR / "full_universe_download_status.csv", index=False)
            # Systemic failure circuit breaker: stop safely if >50% of newly attempted symbols in a batch fail
            attempted = res["processed"] + res["failed"]
            if attempted >= 20 and (res["failed"] / attempted) > 0.50:
                print(f"SYSTEMIC FAILURE DETECTED in batch_{b_idx}: {res['failed']}/{attempted} failed. Stopping safely.", flush=True)
                break
        print("=== Rebuilding full Phase G 2,429 x 380 reports ===", flush=True)
        print("Phase G Reports:", generate_phase2_universe_reports(), flush=True)
    elif args.batch_index is not None:
        all_eq = load_universe(series_filter=["EQ"])["SYMBOL"].tolist()
        start = args.batch_index * args.batch_size
        chunk = all_eq[start : start + args.batch_size]
        print(f"Batch {args.batch_index} Result:", run_eq_batch(chunk, batch_name=f"batch_{args.batch_index}"))
        print("Phase G Reports:", generate_phase2_universe_reports())
    elif args.reports_only:
        print("Phase G Reports:", generate_phase2_universe_reports())
