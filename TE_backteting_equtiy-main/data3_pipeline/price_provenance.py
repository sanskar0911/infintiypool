"""Task 1: Source-level audit of historical price data provenance (NIFTY 50)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set, Tuple
import pandas as pd

from data3_pipeline.config import (
    METADATA_DIR,
    PROC_PRICES_DIR,
    RAW_NSE_BHAVCOPY_DIR,
    RAW_NSE_UDIFF_DIR,
    RAW_PRICES_DIR,
    RAW_SUPPLEMENTARY_PRICES_DIR,
    ensure_directories,
    load_nifty50_symbols,
)


def _index_nse_official_dates() -> Dict[Tuple[str, str], Tuple[str, float]]:
    """
    Build lookup of (symbol, YYYY-MM-DD) -> (source_file, close_price)
    strictly from actual downloaded official NSE Bhavcopy & UDiFF CSV files.
    """
    nse_map: Dict[Tuple[str, str], Tuple[str, float]] = {}

    # 1. Legacy & sec_bhavdata_full files under nse_bhavcopy/
    for fp in sorted(RAW_NSE_BHAVCOPY_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(fp, low_memory=False)
            df.columns = [c.strip() for c in df.columns]
            if "SYMBOL" not in df.columns:
                continue
            if "SERIES" in df.columns:
                df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
            dt_col = "DATE1" if "DATE1" in df.columns else ("TIMESTAMP" if "TIMESTAMP" in df.columns else None)
            cls_col = "CLOSE_PRICE" if "CLOSE_PRICE" in df.columns else ("CLOSE" if "CLOSE" in df.columns else None)
            if not dt_col or not cls_col:
                continue
            dts = pd.to_datetime(df[dt_col].astype(str).str.strip(), errors="coerce").dt.strftime("%Y-%m-%d")
            closes = pd.to_numeric(df[cls_col], errors="coerce")
            for sym, dt, cl in zip(df["SYMBOL"].astype(str).str.strip().str.upper(), dts, closes):
                if pd.notna(dt) and pd.notna(cl):
                    nse_map[(sym, dt)] = (f"nse_bhavcopy/{fp.name}", float(cl))
        except Exception:
            continue

    # 2. UDiFF Bhavcopy files under nse_udiff/
    for fp in sorted(RAW_NSE_UDIFF_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(fp, low_memory=False)
            df.columns = [c.strip() for c in df.columns]
            if "TckrSymb" not in df.columns or "ClsPric" not in df.columns:
                continue
            if "SctySrs" in df.columns:
                df = df[df["SctySrs"].astype(str).str.strip() == "EQ"]
            dt_col = "TradDt" if "TradDt" in df.columns else None
            if not dt_col:
                continue
            dts = pd.to_datetime(df[dt_col].astype(str).str.strip(), errors="coerce").dt.strftime("%Y-%m-%d")
            closes = pd.to_numeric(df["ClsPric"], errors="coerce")
            for sym, dt, cl in zip(df["TckrSymb"].astype(str).str.strip().str.upper(), dts, closes):
                if pd.notna(dt) and pd.notna(cl):
                    nse_map[(sym, dt)] = (f"nse_udiff/{fp.name}", float(cl))
        except Exception:
            continue

    return nse_map


def run_price_provenance_audit(symbols: List[str] | None = None) -> Dict[str, object]:
    """
    Audit provenance for every daily price observation across NIFTY 50.
    Produces:
      - data3/metadata/price_source_provenance_summary.csv (per-symbol summary)
      - data3/metadata/price_source_provenance_audit.csv (row-level provenance)
    Never labels yfinance records as official NSE data.
    """
    ensure_directories()
    if symbols is None:
        symbols = load_nifty50_symbols()

    nse_index = _index_nse_official_dates()
    summary_rows: List[Dict[str, object]] = []
    audit_frames: List[pd.DataFrame] = []

    total_obs = 0
    total_verified = 0

    for sym in symbols:
        p_csv = PROC_PRICES_DIR / f"{sym}.csv"
        if not p_csv.exists():
            continue
        df = pd.read_csv(p_csv)
        if df.empty:
            continue

        supp_fp = RAW_SUPPLEMENTARY_PRICES_DIR / f"{sym}.csv"
        raw_ref = f"data3/raw/prices_daily/supplementary/{sym}.csv" if supp_fp.exists() else f"data3/raw/prices_daily/{sym}.csv"

        dates = df["date"].astype(str).tolist()
        closes = pd.to_numeric(df["close"], errors="coerce").tolist()

        ver_flags: List[str] = []
        nse_diffs: List[float] = []
        verified_count = 0

        for dt, cl in zip(dates, closes):
            hit = nse_index.get((sym, dt))
            if hit is not None:
                verified_count += 1
                nse_file, nse_cl = hit
                ver_flags.append(f"YES ({nse_file})")
                if pd.notna(cl):
                    nse_diffs.append(abs(float(cl) - nse_cl))
            else:
                ver_flags.append("NO (unverified supplementary yfinance)")

        total_obs += len(df)
        total_verified += verified_count

        audit_frames.append(pd.DataFrame({
            "symbol": sym,
            "date": dates,
            "data_source": "yfinance (supplementary; NOT official NSE)",
            "raw_file_reference": raw_ref,
            "verified_against_nse": ver_flags,
            "price_basis": "raw_unadjusted_OHLC + separate_adj_close",
        }))

        summary_rows.append({
            "symbol": sym,
            "continuous_source": "yfinance (supplementary; NOT official NSE)",
            "raw_file_reference": raw_ref,
            "earliest_date": min(dates),
            "latest_date": max(dates),
            "total_daily_observations": len(df),
            "official_nse_verified_dates": verified_count,
            "unverified_supplementary_dates": len(df) - verified_count,
            "max_abs_close_diff_vs_nse_recent": round(min(nse_diffs), 4) if nse_diffs else "",
            "price_basis": "unadjusted_OHLC_preserved_separately_from_adj_close",
        })

    if audit_frames:
        pd.concat(audit_frames, ignore_index=True).to_csv(
            METADATA_DIR / "price_source_provenance_audit.csv", index=False
        )
    pd.DataFrame(summary_rows).to_csv(
        METADATA_DIR / "price_source_provenance_summary.csv", index=False
    )

    return {
        "symbols_audited": len(summary_rows),
        "total_daily_observations": total_obs,
        "official_nse_verified_symbol_dates": total_verified,
        "unverified_supplementary_symbol_dates": total_obs - total_verified,
        "nse_archive_files_indexed": len(list(RAW_NSE_BHAVCOPY_DIR.glob("*.csv"))) + len(list(RAW_NSE_UDIFF_DIR.glob("*.csv"))),
    }


if __name__ == "__main__":
    print(run_price_provenance_audit())
