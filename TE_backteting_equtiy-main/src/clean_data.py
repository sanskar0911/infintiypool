"""
clean_data.py

Reads raw OHLCV CSVs from data/raw/ and data/raw/yahoo_india/, cleans them,
and writes the cleaned versions to data/processed/ and data/processed/yahoo_india/.

Cleaning steps:
1. Parse the Date column properly as a datetime index.
2. Report and handle missing values.
3. Drop duplicate rows.
4. Ensure correct datatypes for all OHLCV columns.
5. Sort by date ascending (critical — an unsorted date index is a common,
   silent source of look-ahead bias in rolling calculations like
   .rolling() or .pct_change()).
6. Add standard derived columns useful for downstream analysis:
   daily returns (Returns) and a 50-day moving average (MA50).

Run:
    python src/clean_data.py
    python src/clean_data.py --source yahoo_india --json-summary
    python src/clean_data.py --force
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Tuple

import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
RAW_YAHOO_DIR = os.path.join(RAW_DIR, "yahoo_india")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
PROCESSED_YAHOO_DIR = os.path.join(PROCESSED_DIR, "yahoo_india")

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def clean_single_file(path: str, verbose: bool = True) -> pd.DataFrame:
    ticker = os.path.splitext(os.path.basename(path))[0]
    if verbose:
        print(f"\nCleaning {ticker} ...")

    # --- Load & parse dates ---
    df = pd.read_csv(path, index_col="Date")
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()]
    df.index.name = "Date"

    # --- Check missing values (report before fixing) ---
    missing_before = df.isnull().sum()
    total_missing = int(missing_before.sum())
    if verbose:
        if total_missing > 0:
            print(f"  Missing values found:\n{missing_before[missing_before > 0]}")
        else:
            print("  No missing values found.")

    # --- Check duplicate rows/dates ---
    n_dupes = int(df.index.duplicated().sum())
    if n_dupes > 0:
        if verbose:
            print(f"  Found {n_dupes} duplicate date rows — dropping, keeping first.")
        df = df[~df.index.duplicated(keep="first")]
    elif verbose:
        print("  No duplicate dates found.")

    # --- Ensure correct datatypes ---
    for col in REQUIRED_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- Handle any missing values introduced by type coercion ---
    # Forward-fill price gaps (assume market was simply closed / data feed
    # hiccup), but never fill Volume with a fabricated non-zero value.
    price_cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close"] if c in df.columns]
    df[price_cols] = df[price_cols].ffill()
    if "Volume" in df.columns:
        df["Volume"] = df["Volume"].fillna(0)

    # Drop any remaining rows that are still fully empty (e.g. leading NaNs
    # before the first valid trading day).
    df = df.dropna(how="all", subset=price_cols)

    # --- Sort chronologically — critical for correct rolling calculations ---
    df = df.sort_index()

    # --- Derived columns useful for EDA / backtesting ---
    if "Adj Close" in df.columns:
        df["Returns"] = df["Adj Close"].pct_change()
        df["MA50"] = df["Adj Close"].rolling(window=50).mean()

    if verbose and len(df) > 0:
        print(
            f"  Final shape: {df.shape[0]} rows x {df.shape[1]} columns "
            f"({df.index.min().date()} -> {df.index.max().date()})"
        )

    return df


def _atomic_write_csv(df: pd.DataFrame, out_path: str) -> None:
    tmp_path = f"{out_path}.tmp"
    df.to_csv(tmp_path, date_format="%Y-%m-%d")
    os.replace(tmp_path, out_path)


def _gather_file_pairs(source: str = "all") -> List[Tuple[str, str]]:
    """Return list of (raw_path, processed_path) tuples to preprocess."""
    pairs: List[Tuple[str, str]] = []

    if source in ("all", "raw") and os.path.isdir(RAW_DIR):
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        for path in sorted(glob.glob(os.path.join(RAW_DIR, "*.csv"))):
            fname = os.path.basename(path)
            if fname.startswith("_"):
                continue
            pairs.append((path, os.path.join(PROCESSED_DIR, fname)))

    if source in ("all", "yahoo_india") and os.path.isdir(RAW_YAHOO_DIR):
        os.makedirs(PROCESSED_YAHOO_DIR, exist_ok=True)
        for path in sorted(glob.glob(os.path.join(RAW_YAHOO_DIR, "*.csv"))):
            fname = os.path.basename(path)
            if fname.startswith("_"):
                continue
            pairs.append((path, os.path.join(PROCESSED_YAHOO_DIR, fname)))

    return pairs


def clean_all(
    source: str = "all",
    force: bool = False,
    quiet: bool = False,
) -> Dict[str, int]:
    pairs = _gather_file_pairs(source=source)
    if not pairs:
        if not quiet:
            print(f"No raw CSV files found in {RAW_DIR}. Run src/yahoo_india_scraper.py first.")
        return {"total": 0, "processed": 0, "skipped_up_to_date": 0, "failed": 0}

    stats = {"total": len(pairs), "processed": 0, "skipped_up_to_date": 0, "failed": 0}
    verbose_each = (not quiet) and (len(pairs) <= 25)

    for idx, (raw_path, out_path) in enumerate(pairs, start=1):
        if (
            not force
            and os.path.isfile(out_path)
            and os.path.getmtime(out_path) >= os.path.getmtime(raw_path)
            and os.path.getsize(out_path) > 100
        ):
            stats["skipped_up_to_date"] += 1
            continue

        try:
            cleaned = clean_single_file(raw_path, verbose=verbose_each)
            if cleaned.empty:
                stats["failed"] += 1
                continue
            _atomic_write_csv(cleaned, out_path)
            stats["processed"] += 1
            if verbose_each:
                print(f"  Saved -> {out_path}")
            elif not quiet and idx % 250 == 0:
                print(f"Preprocessed {idx}/{len(pairs)} files (updated={stats['processed']})...")
        except Exception as exc:
            stats["failed"] += 1
            if not quiet:
                print(f"  FAILED cleaning {raw_path}: {exc}")

    if not quiet:
        print(
            f"\nPreprocessing complete: {stats['total']} total | "
            f"{stats['processed']} cleaned | {stats['skipped_up_to_date']} up-to-date | "
            f"{stats['failed']} failed"
        )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess raw NSE/BSE OHLCV CSVs into data/processed/")
    parser.add_argument(
        "--source",
        choices=["all", "raw", "yahoo_india"],
        default="all",
        help="Which raw directory to preprocess (default: all)",
    )
    parser.add_argument("--force", action="store_true", help="Re-clean all files even if processed file is up-to-date")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress logs")
    parser.add_argument("--json-summary", action="store_true", help="Print final summary as JSON")
    args = parser.parse_args()

    stats = clean_all(source=args.source, force=args.force, quiet=args.quiet or args.json_summary)
    if args.json_summary:
        print(json.dumps(stats))


if __name__ == "__main__":
    main()
