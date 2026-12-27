"""
merge_github_batch.py

Merges newly pushed incremental OHLCV batches (e.g., last 10 days from Render/n8n)
into the full historical dataset in data/raw/yahoo_india/ and data/processed/yahoo_india/
without duplicate dates (keep='last', sorted chronologically).

Can run:
  1. Standalone CLI: python src/merge_github_batch.py --symbols 20MICRONS.NS,RELIANCE.NS
  2. Via API:        POST /api/pipeline/merge-github
  3. Via n8n:        automation/n8n/github_merge_pipeline.json
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw" / "yahoo_india"
PROC_DIR = BASE_DIR / "data" / "processed" / "yahoo_india"
if str(BASE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "src"))

from clean_data import clean_single_file  # noqa: E402
from yahoo_india_scraper import atomic_write_csv, normalize_ohlcv_df  # noqa: E402


def _ensure_date_index(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if "Date" in out.columns:
        try:
            out["Date"] = pd.to_datetime(out["Date"], format="mixed", dayfirst=True, errors="coerce")
        except TypeError:
            out["Date"] = pd.to_datetime(out["Date"], dayfirst=True, errors="coerce")
        out = out.dropna(subset=["Date"]).set_index("Date")
    elif not isinstance(out.index, pd.DatetimeIndex):
        try:
            out.index = pd.to_datetime(out.index, format="mixed", dayfirst=True, errors="coerce")
        except TypeError:
            out.index = pd.to_datetime(out.index, dayfirst=True, errors="coerce")
    return out


def merge_ohlcv_dataframes(old_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    """Concatenate old full history and new incremental bars, deduplicating by Date (keep='last')."""
    old_n = normalize_ohlcv_df(_ensure_date_index(old_df)) if old_df is not None and not old_df.empty else pd.DataFrame()
    new_n = normalize_ohlcv_df(_ensure_date_index(new_df)) if new_df is not None and not new_df.empty else pd.DataFrame()
    if old_n.empty:
        return new_n
    if new_n.empty:
        return old_n
    combined = pd.concat([old_n, new_n])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    return combined


def fetch_csv_from_github(repo_rel_path: str, token: str = "", repo_slug: str = "sanskar0911/infintiypool", branch: str = "main") -> Optional[pd.DataFrame]:
    """Fetch an existing CSV from GitHub Contents API (or raw.githubusercontent.com) as a DataFrame."""
    rel_norm = repo_rel_path.replace("\\", "/")
    headers = {"User-Agent": "QUANTLAB-Merge"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
        headers["Accept"] = "application/vnd.github+json"
        url = f"https://api.github.com/repos/{repo_slug}/contents/{rel_norm}?ref={branch}"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as r:
                meta = json.loads(r.read().decode("utf-8"))
            if meta.get("content"):
                raw_bytes = base64.b64decode(meta["content"])
                return pd.read_csv(io.BytesIO(raw_bytes), index_col="Date")
            if meta.get("download_url"):
                with urllib.request.urlopen(urllib.request.Request(meta["download_url"], headers={"User-Agent": "QUANTLAB-Merge"}), timeout=20) as dr:
                    return pd.read_csv(io.BytesIO(dr.read()), index_col="Date")
        except Exception:
            return None
    else:
        raw_url = f"https://raw.githubusercontent.com/{repo_slug}/{branch}/{rel_norm}"
        try:
            with urllib.request.urlopen(urllib.request.Request(raw_url, headers=headers), timeout=15) as r:
                return pd.read_csv(io.BytesIO(r.read()), index_col="Date")
        except Exception:
            return None
    return None


def merge_batch_into_full_history(
    symbols: Optional[List[str]] = None,
    pull_from_github: bool = True,
) -> Dict[str, Any]:
    """
    Merge incremental batch CSVs (from GitHub or local raw dir) into the full historical
    raw & processed CSVs without repeating dates.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("GITHUB_TOKEN", "").strip()
    repo_slug = os.environ.get("GITHUB_REPO", "sanskar0911/infintiypool").strip()
    branch = os.environ.get("GITHUB_BRANCH", "main").strip()

    if not symbols:
        # Default to the 25 most recently modified raw CSVs
        files = sorted(
            [p for p in RAW_DIR.glob("*.csv") if not p.name.startswith("_")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        symbols = [p.stem for p in files[:25]]

    merged_count = 0
    details: List[Dict[str, Any]] = []

    for sym in symbols:
        clean_sym = str(sym).strip().upper()
        if not clean_sym:
            continue
        raw_path = RAW_DIR / f"{clean_sym}.csv"
        proc_path = PROC_DIR / f"{clean_sym}.csv"
        rel_p = f"TE_backteting_equtiy-main/data/raw/yahoo_india/{clean_sym}.csv"

        local_df = pd.read_csv(raw_path, index_col="Date") if raw_path.is_file() else pd.DataFrame()
        gh_df = fetch_csv_from_github(rel_p, token=token, repo_slug=repo_slug, branch=branch) if pull_from_github else None

        if gh_df is not None and not gh_df.empty and not local_df.empty:
            # Keep whichever has longer history as base, and apply newer rows on top
            if len(gh_df) >= len(local_df):
                merged = merge_ohlcv_dataframes(gh_df, local_df)
            else:
                merged = merge_ohlcv_dataframes(local_df, gh_df)
        elif gh_df is not None and not gh_df.empty:
            merged = normalize_ohlcv_df(gh_df)
        elif not local_df.empty:
            merged = normalize_ohlcv_df(local_df)
        else:
            continue

        atomic_write_csv(merged, raw_path)
        try:
            proc_df = clean_single_file(str(raw_path), verbose=False)
            if not proc_df.empty:
                proc_df.to_csv(proc_path, index=True)
        except Exception:
            pass

        merged_count += 1
        details.append({
            "symbol": clean_sym,
            "total_rows": len(merged),
            "start_date": str(merged.index[0])[:10] if len(merged) else "",
            "end_date": str(merged.index[-1])[:10] if len(merged) else "",
        })

    return {
        "status": "SUCCESS",
        "merged_count": merged_count,
        "details": details[:25],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge GitHub/incremental OHLCV batches into full history without duplicate dates")
    parser.add_argument("--symbols", type=str, default="", help="Comma-separated Yahoo tickers (e.g. 20MICRONS.NS,RELIANCE.NS)")
    parser.add_argument("--no-github", action="store_true", help="Merge local files only without fetching from GitHub")
    args = parser.parse_args()
    syms = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    res = merge_batch_into_full_history(symbols=syms, pull_from_github=not args.no_github)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
