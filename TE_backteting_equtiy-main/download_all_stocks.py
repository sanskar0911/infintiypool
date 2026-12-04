
import os
import time
import logging
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

UNIVERSE_FILE = BASE_DIR / "data2" / "universe" / "EQUITY_L.csv"

OUTPUT_DIR = BASE_DIR / "data2" / "raw" / "yfinance"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_FILE = OUTPUT_DIR / "download_manifest.csv"
FAILED_FILE = OUTPUT_DIR / "failed_downloads.csv"

# EQ = normal NSE equity series.
# Add BE or BZ if you deliberately want those series too.
ALLOWED_SERIES = {"EQ"}

MAX_RETRIES = 5
SLEEP_BETWEEN_STOCKS = 1.5

# Maximum available daily history
PERIOD = "max"
INTERVAL = "1d"


# ==========================================
# 2. LOGGING
# ==========================================

logging.basicConfig(
    filename=OUTPUT_DIR / "download.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


# ==========================================
# 3. LOAD NSE STOCK UNIVERSE
# ==========================================

def load_nse_universe():

    if not UNIVERSE_FILE.exists():
        raise FileNotFoundError(
            f"NSE symbol file not found: {UNIVERSE_FILE}"
        )

    df = pd.read_csv(UNIVERSE_FILE)

    # Normalize column names
    df.columns = [
        str(col).strip().upper()
        for col in df.columns
    ]

    required = {"SYMBOL", "SERIES"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Expected columns {required}. "
            f"Found: {list(df.columns)}"
        )

    df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()
    df["SERIES"] = df["SERIES"].astype(str).str.strip().str.upper()

    df = df[
        df["SERIES"].isin(ALLOWED_SERIES)
    ]

    df = df[
        df["SYMBOL"].notna()
        & (df["SYMBOL"] != "")
    ]

    df = df.drop_duplicates(subset=["SYMBOL"])

    # Convert NSE symbols to Yahoo Finance symbols
    df["YAHOO_TICKER"] = df["SYMBOL"] + ".NS"

    return df[["SYMBOL", "SERIES", "YAHOO_TICKER"]]


# ==========================================
# 4. DOWNLOAD ONE STOCK
# ==========================================

def download_stock(symbol, yahoo_ticker):

    safe_name = "".join(
        c if c.isalnum() or c in "-_&" else "_"
        for c in symbol
    )

    output_file = OUTPUT_DIR / f"{safe_name}.csv"

    # Resume support: skip completed downloads
    if output_file.exists() and output_file.stat().st_size > 100:
        try:
            existing = pd.read_csv(output_file)

            if not existing.empty and "Close" in existing.columns:
                return {
                    "symbol": symbol,
                    "ticker": yahoo_ticker,
                    "status": "SKIPPED_EXISTING",
                    "rows": len(existing),
                    "file": str(output_file)
                }
        except Exception:
            pass

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            stock = yf.Ticker(yahoo_ticker)

            history = stock.history(
                 period=PERIOD,
                 interval=INTERVAL,
                 auto_adjust=False,
                 actions=True,
                 repair=True,
                timeout=30
            )

            if history is None or history.empty:
                raise ValueError("No historical data returned")

            history.index.name = "Date"

            history = history.reset_index()

            # Remove timezone information for CSV consistency
            if "Date" in history.columns:
                history["Date"] = pd.to_datetime(
                    history["Date"], utc=True
                ).dt.tz_convert(None)

            history["Symbol"] = symbol
            history["Yahoo_Ticker"] = yahoo_ticker

            history = history.sort_values("Date")
            history = history.drop_duplicates(subset=["Date"])

            history.to_csv(output_file, index=False)

            logging.info(
                f"SUCCESS {yahoo_ticker}: {len(history)} rows"
            )

            return {
                "symbol": symbol,
                "ticker": yahoo_ticker,
                "status": "SUCCESS",
                "rows": len(history),
                "file": str(output_file)
            }

        except Exception as error:

            logging.warning(
                f"Attempt {attempt}/{MAX_RETRIES} "
                f"failed for {yahoo_ticker}: {error}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)

            else:
                return {
                    "symbol": symbol,
                    "ticker": yahoo_ticker,
                    "status": "FAILED",
                    "rows": 0,
                    "file": "",
                    "error": str(error)
                }


# ==========================================
# 5. MAIN DOWNLOADER
# ==========================================

def main():

    universe = load_nse_universe()

    print("\n====================================")
    print("NSE HISTORICAL DATA DOWNLOADER")
    print("====================================")

    print("Total NSE symbols:", len(universe))
    print("Period:", PERIOD)
    print("Interval:", INTERVAL)
    print("Output:", OUTPUT_DIR)

    results = []

    for row in tqdm(
        universe.itertuples(index=False),
        total=len(universe),
        desc="Downloading stocks"
    ):

        result = download_stock(
            row.SYMBOL,
            row.YAHOO_TICKER
        )

        results.append(result)

        # Save progress after every stock
        progress_df = pd.DataFrame(results)

        progress_df.to_csv(
            MANIFEST_FILE,
            index=False
        )

        failed = progress_df[
            progress_df["status"] == "FAILED"
        ]

        failed.to_csv(
            FAILED_FILE,
            index=False
        )

        time.sleep(SLEEP_BETWEEN_STOCKS)

    # ======================================
    # 6. FINAL SUMMARY
    # ======================================

    final_df = pd.DataFrame(results)

    print("\n========== DOWNLOAD SUMMARY ==========")

    print("Total stocks:", len(final_df))

    print(
        "Successful:",
        final_df["status"].isin(
            ["SUCCESS", "SKIPPED_EXISTING"]
        ).sum()
    )

    print(
        "Failed:",
        (final_df["status"] == "FAILED").sum()
    )

    print(
        "Total downloaded rows:",
        final_df["rows"].sum()
    )

    print("\nManifest:", MANIFEST_FILE)
    print("Failures:", FAILED_FILE)
    print("Logs:", OUTPUT_DIR / "download.log")


if __name__ == "__main__":
    main()
