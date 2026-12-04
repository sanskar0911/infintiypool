"""
Unit tests for src/yahoo_india_scraper.py (offline / deterministic checks).
"""
import os
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.yahoo_india_scraper import (
    normalize_ohlcv_df,
    _extract_ticker_df,
    atomic_write_csv,
    OHLCV_COLUMNS,
)


def test_normalize_ohlcv_df_standardizes_and_sorts():
    dates = pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02", "2024-01-02"])
    df = pd.DataFrame(
        {
            "Open": [103.0, 100.0, 101.0, 102.0],
            "High": [105.0, 102.0, 103.0, 104.0],
            "Low": [99.0, 98.0, 100.0, 100.5],
            "Close": [104.0, 101.0, 102.0, 102.5],
            "Volume": [1000, 2000, 1500, 1600],
        },
        index=dates,
    )
    out = normalize_ohlcv_df(df)
    assert list(out.columns) == OHLCV_COLUMNS
    assert out.index.is_monotonic_increasing
    assert len(out) == 3  # duplicate 2024-01-02 deduplicated
    assert out.loc["2024-01-02", "Close"] == 102.5
    assert "Adj Close" in out.columns


def test_extract_ticker_df_handles_multiindex():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02"])
    cols = pd.MultiIndex.from_product([["TCS.NS", "INFY.NS"], OHLCV_COLUMNS])
    data = [[10.0] * 12, [11.0] * 12]
    raw = pd.DataFrame(data, index=dates, columns=cols)

    tcs_df = _extract_ticker_df(raw, "TCS.NS", batch_size=2)
    assert len(tcs_df) == 2
    assert list(tcs_df.columns) == OHLCV_COLUMNS


def test_atomic_write_csv(tmp_path):
    dates = pd.to_datetime(["2024-01-01", "2024-01-02"])
    df = pd.DataFrame(
        {
            "Open": [10.0, 11.0],
            "High": [12.0, 13.0],
            "Low": [9.0, 10.0],
            "Close": [11.0, 12.0],
            "Adj Close": [11.0, 12.0],
            "Volume": [100, 200],
        },
        index=dates,
    )
    df.index.name = "Date"
    out_file = tmp_path / "TEST.NS.csv"
    atomic_write_csv(df, out_file)
    assert out_file.is_file()
    assert not out_file.with_suffix(".csv.tmp").exists()
    loaded = pd.read_csv(out_file, index_col="Date")
    assert len(loaded) == 2
