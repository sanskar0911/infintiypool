"""Stage H: Automated data quality and point-in-time validation checks."""

from __future__ import annotations

from typing import Dict
import pandas as pd

from data3_pipeline.config import (
    PROC_FUND_DIR,
    PROC_PRICES_DIR,
    log_validation,
)


def validate_symbol_prices(symbol: str) -> Dict[str, int]:
    """Run OHLCV quality checks on normalized daily prices. Flags issues without deleting rows."""
    sym = symbol.strip().upper()
    csv_path = PROC_PRICES_DIR / f"{sym}.csv"
    if not csv_path.exists():
        return {"symbol": sym, "issues": 1, "missing_file": 1}

    df = pd.read_csv(csv_path)
    issues = 0

    dup_dates = int(df["date"].duplicated().sum())
    if dup_dates > 0:
        log_validation("prices_daily", sym, "duplicate_dates", "ERROR", dup_dates, "Duplicate trading dates found")
        issues += dup_dates

    o = pd.to_numeric(df["open"], errors="coerce")
    h = pd.to_numeric(df["high"], errors="coerce")
    l = pd.to_numeric(df["low"], errors="coerce")
    c = pd.to_numeric(df["close"], errors="coerce")
    v = pd.to_numeric(df["volume"], errors="coerce")

    null_ohlc = int((o.isna() | h.isna() | l.isna() | c.isna()).sum())
    if null_ohlc > 0:
        log_validation("prices_daily", sym, "null_ohlc", "WARNING", null_ohlc, "Rows with null OHLC values")
        issues += null_ohlc

    bad_ohlc = int(((h < l) | (h < o) | (h < c) | (l > o) | (l > c)).fillna(False).sum())
    if bad_ohlc > 0:
        log_validation("prices_daily", sym, "invalid_ohlc_relationship", "ERROR", bad_ohlc, "High < Low or Close/Open outside [Low, High]")
        issues += bad_ohlc

    neg_vol = int((v < 0).fillna(False).sum())
    if neg_vol > 0:
        log_validation("prices_daily", sym, "negative_volume", "ERROR", neg_vol, "Negative volume rows")
        issues += neg_vol

    if issues == 0:
        log_validation("prices_daily", sym, "all_price_checks", "PASS", 0, f"Validated {len(df)} rows cleanly")

    return {"symbol": sym, "rows": len(df), "issues": issues}


def validate_symbol_financials(symbol: str) -> Dict[str, int]:
    """Run point-in-time and integrity checks on normalized financial statements."""
    sym = symbol.strip().upper()
    csv_path = PROC_FUND_DIR / f"{sym}_statements.csv"
    if not csv_path.exists():
        return {"symbol": sym, "issues": 1, "missing_file": 1}

    df = pd.read_csv(csv_path)
    issues = 0

    dups = int(df.duplicated(subset=["symbol", "period_end", "period_type", "statement_type"]).sum())
    if dups > 0:
        log_validation("fundamental_features", sym, "duplicate_periods", "ERROR", dups, "Duplicate period rows")
        issues += dups

    pub_missing = int(df["publication_date"].isna().sum() + (df["publication_date"].astype(str).str.strip() == "").sum())
    if pub_missing > 0:
        log_validation(
            "fundamental_features",
            sym,
            "missing_publication_date",
            "WARNING",
            pub_missing,
            "Publication date missing for some historical periods; do not assume period_end == publication_date",
        )

    both = df[df["publication_date"].notna() & (df["publication_date"].astype(str).str.strip() != "")].copy()
    if not both.empty:
        p_end = pd.to_datetime(both["period_end"], errors="coerce")
        p_pub = pd.to_datetime(both["publication_date"], errors="coerce")
        lookahead = int((p_pub < p_end).fillna(False).sum())
        if lookahead > 0:
            log_validation("fundamental_features", sym, "publication_before_period_end", "ERROR", lookahead, "publication_date < period_end")
            issues += lookahead

    if issues == 0:
        log_validation("fundamental_features", sym, "all_financial_checks", "PASS", 0, f"Validated {len(df)} statement rows")

    return {"symbol": sym, "rows": len(df), "issues": issues, "missing_pub_date": pub_missing}
