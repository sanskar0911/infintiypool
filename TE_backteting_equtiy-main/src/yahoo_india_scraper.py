"""
yahoo_india_scraper.py

Universal Indian Stocks Historical OHLCV Downloader (NSE + BSE) via Yahoo Finance.
Designed for multi-hour / multi-day resilient scraping with:
  - Official NSE (EQUITY_L.csv, SME_EQUITY_L.csv) & BSE (ListofScripData) discovery
  - ISIN-based deduplication (NSE .NS primary, BSE-exclusive .BO secondary)
  - Batched yf.download(..., period="max") for 10-20x throughput
  - Automatic individual fallback with exponential backoff + 429 rate-limit cooldown
  - Atomic CSV writes (.tmp -> os.replace) so interruptions never corrupt files
  - Resumable state & incremental update mode (--incremental)
  - Standardized schema: Date,Open,High,Low,Close,Adj Close,Volume

Storage:
  data/raw/yahoo_india/<TICKER>.csv
  data/raw/yahoo_india/_universe_catalog.csv
  data/raw/yahoo_india/_failed_tickers.json

Usage:
  python src/yahoo_india_scraper.py                        # Full resumable max-history download
  python src/yahoo_india_scraper.py --exchange nse         # NSE stocks only (.NS)
  python src/yahoo_india_scraper.py --incremental          # Update existing CSVs with latest bars
  python src/yahoo_india_scraper.py --limit 50             # Test run on first 50 pending stocks
  python src/yahoo_india_scraper.py --retry-failed         # Retry previously failed tickers
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import logging
import os
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import requests
import yfinance as yf
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
NSE500_DIR = RAW_DIR / "Data NSE500 26Feb24 without outstanding shares"
YAHOO_INDIA_DIR = RAW_DIR / "yahoo_india"
CATALOG_PATH = YAHOO_INDIA_DIR / "_universe_catalog.csv"
FAILED_PATH = YAHOO_INDIA_DIR / "_failed_tickers.json"

NSE_EQUITY_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_SME_URL = "https://nsearchives.nseindia.com/content/equities/SME_EQUITY_L.csv"
BSE_EQUITY_URL = (
    "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w"
    "?Group=&Scripcode=&industry=&segment=Equity&status=Active"
)

OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("yahoo_india_scraper")


# ---------------------------------------------------------------------------
# Universe Discovery (NSE + BSE + Local Fallback)
# ---------------------------------------------------------------------------
def _col_series(df: pd.DataFrame, col: str, upper: bool = False) -> pd.Series:
    """Safely extract a DataFrame column as a stripped string Series."""
    if col in df.columns:
        s = df[col].astype("string").fillna("").str.strip()
    else:
        s = pd.Series("", index=df.index, dtype="string")
    return s.str.upper() if upper else s


def _fetch_nse_equities(timeout: int = 20) -> pd.DataFrame:
    """Fetch official NSE equity & SME lists and return standardized metadata."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    frames = []

    for url, ex_tag in [(NSE_EQUITY_URL, "NSE"), (NSE_SME_URL, "NSE_SME")]:
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            df.columns = [c.strip() for c in df.columns]
            if "SYMBOL" not in df.columns:
                continue
            sub = pd.DataFrame({
                "symbol": _col_series(df, "SYMBOL", upper=True),
                "yahoo_ticker": _col_series(df, "SYMBOL", upper=True) + ".NS",
                "exchange": ex_tag,
                "company_name": _col_series(df, "NAME OF COMPANY"),
                "isin": _col_series(df, "ISIN NUMBER", upper=True),
                "listing_date": _col_series(df, "DATE OF LISTING"),
                "series_or_group": _col_series(df, "SERIES"),
            })
            sub = sub[sub["symbol"].ne("") & sub["symbol"].ne("NAN")]
            frames.append(sub)
            logger.info(f"Fetched {len(sub)} symbols from {ex_tag}")
        except Exception as exc:
            logger.warning(f"Could not fetch {ex_tag} list from {url}: {exc}")

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["yahoo_ticker"])


def _fetch_bse_equities(timeout: int = 25) -> pd.DataFrame:
    """Fetch official BSE active equity list and return standardized metadata."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Referer": "https://www.bseindia.com/",
    }
    try:
        resp = requests.get(BSE_EQUITY_URL, headers=headers, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list) or not data:
            return pd.DataFrame()
        df = pd.DataFrame(data)
        if "scrip_id" not in df.columns:
            return pd.DataFrame()

        sub = pd.DataFrame({
            "symbol": _col_series(df, "scrip_id", upper=True),
            "yahoo_ticker": _col_series(df, "scrip_id", upper=True) + ".BO",
            "exchange": "BSE",
            "company_name": _col_series(df, "Scrip_Name"),
            "isin": _col_series(df, "ISIN_NUMBER", upper=True),
            "listing_date": "",
            "series_or_group": _col_series(df, "GROUP"),
        })
        sub = sub[sub["symbol"].ne("") & sub["symbol"].ne("NAN") & sub["symbol"].ne("NONE")]
        sub = sub.drop_duplicates(subset="yahoo_ticker")
        logger.info(f"Fetched {len(sub)} active symbols from BSE")
        return sub
    except Exception as exc:
        logger.warning(f"Could not fetch BSE list: {exc}")
        return pd.DataFrame()


def _get_local_nse500_fallback() -> pd.DataFrame:
    """Include any symbols from local NSE500 folder so historical coverage is preserved."""
    rows = []
    if NSE500_DIR.is_dir():
        for fp in glob.glob(str(NSE500_DIR / "*.NS.csv")):
            fname = os.path.basename(fp)
            sym = fname.replace(".NS.csv", "").strip().upper()
            if sym:
                rows.append({
                    "symbol": sym,
                    "yahoo_ticker": f"{sym}.NS",
                    "exchange": "NSE_LOCAL",
                    "company_name": "",
                    "isin": "",
                    "listing_date": "",
                    "series_or_group": "EQ",
                })
    return pd.DataFrame(rows)


def build_indian_universe(
    exchange: str = "all",
    include_bse_duplicates: bool = False,
    refresh_catalog: bool = True,
) -> pd.DataFrame:
    """
    Build the universal Indian equity ticker catalog.
    exchange: 'nse', 'bse', or 'all' (NSE primary + BSE-exclusive via ISIN deduplication).
    """
    YAHOO_INDIA_DIR.mkdir(parents=True, exist_ok=True)

    if not refresh_catalog and CATALOG_PATH.is_file():
        cached = pd.read_csv(CATALOG_PATH)
        if not cached.empty:
            logger.info(f"Loaded cached universe catalog: {len(cached)} tickers")
            return cached

    frames = []
    nse_df = pd.DataFrame()
    if exchange in ("nse", "all"):
        nse_df = _fetch_nse_equities()
        if not nse_df.empty:
            frames.append(nse_df)
        local_df = _get_local_nse500_fallback()
        if not local_df.empty:
            frames.append(local_df)

    if exchange in ("bse", "all"):
        bse_df = _fetch_bse_equities()
        if not bse_df.empty:
            if exchange == "all" and not include_bse_duplicates and not nse_df.empty:
                nse_isins = set(nse_df["isin"].dropna().astype(str)) - {"", "NAN", "NONE"}
                nse_syms = set(nse_df["symbol"].dropna().astype(str))
                # Keep BSE stocks whose ISIN and symbol are not already on NSE
                mask = ~bse_df["isin"].isin(nse_isins) & ~bse_df["symbol"].isin(nse_syms)
                bse_exclusive = bse_df[mask].copy()
                logger.info(
                    f"ISIN deduplication: kept {len(bse_exclusive)} BSE-exclusive stocks "
                    f"(filtered {len(bse_df) - len(bse_exclusive)} NSE dual-listed)"
                )
                frames.append(bse_exclusive)
            else:
                frames.append(bse_df)

    if not frames:
        if CATALOG_PATH.is_file():
            logger.warning("Online discovery failed; falling back to cached _universe_catalog.csv")
            return pd.read_csv(CATALOG_PATH)
        raise RuntimeError("Could not discover any Indian stock tickers from NSE, BSE, or local fallback.")

    catalog = pd.concat(frames, ignore_index=True)
    catalog = catalog.drop_duplicates(subset=["yahoo_ticker"], keep="first").reset_index(drop=True)
    catalog.to_csv(CATALOG_PATH, index=False)
    logger.info(f"Saved universe catalog ({len(catalog)} tickers) -> {CATALOG_PATH}")
    return catalog


# ---------------------------------------------------------------------------
# Data Normalization & Atomic CSV Storage
# ---------------------------------------------------------------------------
def normalize_ohlcv_df(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Standardize OHLCV DataFrame to QUANTLAB schema: Date index + 6 numeric columns."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)

    # Keep only standard OHLCV columns
    available = [c for c in OHLCV_COLUMNS if c in out.columns]
    if not {"Open", "High", "Low", "Close"}.issubset(set(available)):
        return pd.DataFrame()

    out = out[available].copy()
    if "Adj Close" not in out.columns:
        out["Adj Close"] = out["Close"]
    if "Volume" not in out.columns:
        out["Volume"] = 0

    out = out[OHLCV_COLUMNS]
    out.index = pd.to_datetime(out.index, errors="coerce").tz_localize(None)
    out = out[out.index.notna()]
    out.index.name = "Date"

    for col in OHLCV_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out["Volume"] = pd.to_numeric(out["Volume"], errors="coerce").fillna(0).round().astype("int64")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def atomic_write_csv(df: pd.DataFrame, target_path: Path) -> None:
    """Write DataFrame atomically to avoid partial/corrupted files on interruption."""
    tmp_path = target_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, date_format="%Y-%m-%d")
    os.replace(tmp_path, target_path)


def _load_failed_state() -> Dict[str, dict]:
    if FAILED_PATH.is_file():
        try:
            with open(FAILED_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_failed_state(state: Dict[str, dict]) -> None:
    tmp = FAILED_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, FAILED_PATH)


# ---------------------------------------------------------------------------
# Batched & Adaptive Rate-Limited Downloader
# ---------------------------------------------------------------------------
def _extract_ticker_df(raw_batch: Optional[pd.DataFrame], ticker: str, batch_size: int) -> pd.DataFrame:
    """Extract a single ticker's DataFrame from a batched yf.download() response."""
    if raw_batch is None or raw_batch.empty:
        return pd.DataFrame()

    if batch_size == 1 and not isinstance(raw_batch.columns, pd.MultiIndex):
        return normalize_ohlcv_df(raw_batch)

    if isinstance(raw_batch.columns, pd.MultiIndex):
        level0 = raw_batch.columns.get_level_values(0)
        if ticker in level0:
            sub = raw_batch[ticker]
            return normalize_ohlcv_df(sub) if isinstance(sub, pd.DataFrame) else pd.DataFrame()
        level1 = raw_batch.columns.get_level_values(1)
        if ticker in level1:
            sub = raw_batch.xs(ticker, axis=1, level=1)
            return normalize_ohlcv_df(sub) if isinstance(sub, pd.DataFrame) else pd.DataFrame()
    return pd.DataFrame()


def _download_single_with_backoff(
    ticker: str,
    start: Optional[str] = None,
    max_retries: int = 3,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """Download a single ticker with exponential backoff, period='max' fallback, and rate-limit detection."""
    for attempt in range(max_retries):
        try:
            if start:
                raw = yf.download(tickers=ticker, start=start, auto_adjust=False, progress=False, threads=False)
            else:
                raw = yf.download(tickers=ticker, period="max", auto_adjust=False, progress=False, threads=False)

            df = normalize_ohlcv_df(raw)
            if not df.empty:
                return df, None

            # Fallback for newly listed ETFs/stocks where Yahoo rejects period='max'
            if not start:
                for use_start in (True, False):
                    try:
                        if use_start:
                            fb_raw = yf.download(tickers=ticker, start="1995-01-01", auto_adjust=False, progress=False, threads=False)
                        else:
                            fb_raw = yf.download(tickers=ticker, period="5d", auto_adjust=False, progress=False, threads=False)
                        fb_df = normalize_ohlcv_df(fb_raw)
                        if not fb_df.empty:
                            return fb_df, None
                    except Exception:
                        pass

            return pd.DataFrame(), "No historical data returned (possibly delisted/suspended)"
        except Exception as exc:
            msg = str(exc)
            is_rate_limit = "429" in msg or "Too Many Requests" in msg or "Rate" in msg
            sleep_s = (30.0 if is_rate_limit else (2.0 ** attempt)) + random.uniform(0.5, 1.5)
            if attempt < max_retries - 1:
                logger.warning(f"[{ticker}] Attempt {attempt + 1} failed ({msg}); retrying in {sleep_s:.1f}s")
                time.sleep(sleep_s)
            else:
                return pd.DataFrame(), msg
    return pd.DataFrame(), "Max retries exceeded"


def _merge_incremental(existing_path: Path, new_df: pd.DataFrame) -> pd.DataFrame:
    """Merge newly fetched bars onto an existing historical CSV."""
    if not existing_path.is_file():
        return new_df
    try:
        old_df = pd.read_csv(existing_path, index_col="Date")
        old_df = normalize_ohlcv_df(old_df)
        combined = pd.concat([old_df, new_df])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        return combined
    except Exception:
        return new_df


def download_universe(
    exchange: str = "all",
    batch_size: int = 25,
    delay: float = 1.2,
    incremental: bool = False,
    retry_failed: bool = False,
    limit: Optional[int] = None,
    refresh_catalog: bool = True,
    batch_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, int]:
    """
    Download max-duration OHLCV history for all Indian stocks into data/raw/yahoo_india/.
    Fully resumable: skips tickers that already exist locally unless --incremental is set.
    """
    catalog = build_indian_universe(exchange=exchange, refresh_catalog=refresh_catalog)
    all_tickers: List[str] = [str(x) for x in catalog["yahoo_ticker"].dropna().tolist()]
    failed_state = _load_failed_state()

    pending: List[str] = []
    skipped_existing = 0
    skipped_failed = 0

    for t in all_tickers:
        out_path = YAHOO_INDIA_DIR / f"{t}.csv"
        if not incremental and out_path.is_file() and out_path.stat().st_size > 120:
            skipped_existing += 1
            continue
        if not retry_failed and t in failed_state and not out_path.is_file():
            skipped_failed += 1
            continue
        pending.append(t)

    if limit is not None and limit > 0:
        pending = pending[:limit]

    logger.info(
        f"Universe: {len(all_tickers)} total | {skipped_existing} already downloaded | "
        f"{skipped_failed} known failed | {len(pending)} queued for download"
    )

    if not pending:
        logger.info("Nothing to download — all queued tickers are up to date!")
        return {"total": len(all_tickers), "downloaded": 0, "skipped": skipped_existing, "failed": skipped_failed}

    stats = {"total": len(all_tickers), "downloaded": 0, "skipped": skipped_existing, "failed": 0}
    start_date_inc = (datetime.now() - timedelta(days=10)).strftime("%Y-%m-%d") if incremental else None

    batches = [pending[i : i + batch_size] for i in range(0, len(pending), batch_size)]
    pbar = tqdm(total=len(pending), desc="Scraping Yahoo Finance (India)", unit="stock")

    for b_idx, batch in enumerate(batches):
        if stop_check and stop_check():
            logger.info("Stop requested — halting Yahoo Finance scrape loop cleanly.")
            break
        retry_individually: List[str] = []
        try:
            dl_kwargs = {
                "tickers": batch,
                "interval": "1d",
                "auto_adjust": False,
                "group_by": "ticker",
                "threads": True,
                "progress": False,
            }
            if start_date_inc:
                dl_kwargs["start"] = start_date_inc
            else:
                dl_kwargs["period"] = "max"

            raw_batch = yf.download(**dl_kwargs)

            for ticker in batch:
                df = _extract_ticker_df(raw_batch, ticker, len(batch))
                if df.empty:
                    retry_individually.append(ticker)
                    continue

                out_path = YAHOO_INDIA_DIR / f"{ticker}.csv"
                if incremental:
                    df = _merge_incremental(out_path, df)
                atomic_write_csv(df, out_path)
                failed_state.pop(ticker, None)
                stats["downloaded"] += 1
                pbar.update(1)

        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "Too Many Requests" in msg:
                logger.warning("Yahoo Finance 429 Rate Limit hit on batch! Cooling down 45s...")
                time.sleep(45.0)
            else:
                logger.warning(f"Batch {b_idx + 1} error ({msg}); falling back to individual retries.")
            retry_individually = list(batch)

        # Fallback: retry any missing tickers from the batch individually
        for ticker in retry_individually:
            out_path = YAHOO_INDIA_DIR / f"{ticker}.csv"
            eff_start = start_date_inc if (incremental and out_path.is_file()) else None
            df, err = _download_single_with_backoff(ticker, start=eff_start, max_retries=2)
            if not df.empty:
                if incremental:
                    df = _merge_incremental(out_path, df)
                atomic_write_csv(df, out_path)
                failed_state.pop(ticker, None)
                stats["downloaded"] += 1
            else:
                failed_state[ticker] = {
                    "error": err or "Empty data",
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                }
                stats["failed"] += 1
            pbar.update(1)
            time.sleep(0.25)

        # Persist failed state periodically every 5 batches
        if (b_idx + 1) % 5 == 0 or b_idx == len(batches) - 1:
            _save_failed_state(failed_state)

        if batch_callback:
            done_n = min((b_idx + 1) * batch_size, len(pending))
            pct_n = round((done_n / len(pending)) * 100.0, 1) if pending else 100.0
            msg = f"[BATCH {b_idx + 1}/{len(batches)}] Yahoo OHLCV: {done_n}/{len(pending)} ({pct_n}% done | ok={stats['downloaded']}, fail={stats['failed']})"
            batch_callback({
                "stage": "scrape_ohlcv",
                "batch_no": b_idx + 1,
                "total_batches": len(batches),
                "processed": done_n,
                "total": len(pending),
                "pct": pct_n,
                "count": len(batch),
                "sample_symbols": list(batch),
                "log_line": msg,
            })

        if b_idx < len(batches) - 1 and delay > 0:
            time.sleep(delay + random.uniform(0.0, 0.5))

    pbar.close()
    _save_failed_state(failed_state)

    logger.info(
        f"Run complete! Downloaded/Updated: {stats['downloaded']} | "
        f"Failed/Delisted: {stats['failed']} | Total local CSVs: "
        f"{len(list(YAHOO_INDIA_DIR.glob('*.csv'))) - (1 if CATALOG_PATH.is_file() else 0)}"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Universal Indian Stocks (NSE + BSE) Yahoo Finance Max-Duration Scraper"
    )
    parser.add_argument(
        "--exchange",
        choices=["all", "nse", "bse"],
        default="all",
        help="Target exchange universe: 'all' (NSE + BSE-exclusive), 'nse', or 'bse'",
    )
    parser.add_argument("--batch-size", type=int, default=25, help="Tickers per batch request (default: 25)")
    parser.add_argument("--delay", type=float, default=1.2, help="Base delay in seconds between batches")
    parser.add_argument("--incremental", action="store_true", help="Only fetch recent bars and append to existing CSVs")
    parser.add_argument("--retry-failed", action="store_true", help="Retry tickers previously recorded in _failed_tickers.json")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of queued tickers (useful for testing)")
    parser.add_argument("--no-refresh-catalog", action="store_true", help="Reuse cached _universe_catalog.csv without hitting NSE/BSE")
    args = parser.parse_args()

    download_universe(
        exchange=args.exchange,
        batch_size=args.batch_size,
        delay=args.delay,
        incremental=args.incremental,
        retry_failed=args.retry_failed,
        limit=args.limit,
        refresh_catalog=not args.no_refresh_catalog,
    )


if __name__ == "__main__":
    main()
