"""Real daily OHLCV bars from a folder of TICKER.NS.csv files. NOTHING is synthesised.

CSV columns (case-insensitive): Date, Open, High, Low, Close (Volume / Adj Close optional).

Signal symbols are matched to files by an exact match on the alphanumeric part of the name
(e.g. "SUNTV" -> SUNTV.NS.csv). Anything else needs an explicit mapping CSV with columns
`signal_symbol` and `ticker_file` (e.g. ABC.NS.csv) or `ticker_symbol` (e.g. ABC.NS).
Unmapped symbols get *suggestions* only (symbol_map_template.csv); a suggestion is never used
automatically - confirm that it is the same security and listing first.
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Optional

import pandas as pd

BAR_COLUMNS = ["Open", "High", "Low", "Close"]


def norm(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _stem(filename: str) -> str:
    base = re.sub(r"\.csv$", "", filename, flags=re.IGNORECASE)
    return norm(re.sub(r"\.(ns|bo)$", "", base, flags=re.IGNORECASE))


class BarStore:
    def __init__(self, folder, symbol_map=None):
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise FileNotFoundError(f"OHLCV folder not found: {self.folder}")
        self.files = {}                                  # normalised stem -> path
        for f in sorted(self.folder.glob("*.csv")):
            if f.name.lower() == "symbol_map.csv":
                continue
            self.files.setdefault(_stem(f.name), f)
        self.map = self._read_map(symbol_map)
        self._cache: dict[str, Optional[pd.DataFrame]] = {}

    def _read_map(self, path) -> dict:
        out: dict[str, Path] = {}
        cands = [Path(path)] if path else []
        cands.append(self.folder / "symbol_map.csv")
        for c in cands:
            if not c.is_file():
                continue
            m = pd.read_csv(c)
            m.columns = [norm(x) for x in m.columns]
            for _, r in m.iterrows():
                sym = norm(r.get("signalsymbol", ""))
                tgt = r.get("tickerfile") if "tickerfile" in m.columns else None
                if not isinstance(tgt, str) or not tgt.strip():
                    tgt = r.get("tickersymbol") if "tickersymbol" in m.columns else None
                if not sym or not isinstance(tgt, str) or not tgt.strip():
                    continue
                hit = self.files.get(_stem(tgt.strip()))
                if hit is not None:
                    out.setdefault(sym, hit)
        return out

    def resolve(self, symbol) -> Optional[Path]:
        k = norm(symbol)
        return self.map.get(k) or self.files.get(k)

    def bars(self, symbol) -> Optional[pd.DataFrame]:
        """Date-indexed Open/High/Low/Close frame, or None when unmapped / unusable."""
        k = norm(symbol)
        if k in self._cache:
            return self._cache[k]
        p = self.resolve(symbol)
        df = None
        if p is not None:
            try:
                raw = pd.read_csv(p)
                raw.columns = [str(c).strip().title() for c in raw.columns]
                if "Date" in raw.columns and all(c in raw.columns for c in BAR_COLUMNS):
                    raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
                    raw = raw.dropna(subset=["Date"] + BAR_COLUMNS)
                    raw = raw[(raw[["Open", "Close"]] > 0).all(axis=1)]
                    raw = raw.drop_duplicates("Date", keep="last").sort_values("Date")
                    df = raw.set_index("Date")[BAR_COLUMNS].astype(float)
                    df.index = df.index.normalize()
                    if df.empty:
                        df = None
            except (OSError, ValueError, pd.errors.ParserError):
                df = None
        self._cache[k] = df
        return df

    def suggestions(self, symbols) -> pd.DataFrame:
        """Template of unmapped symbols with unconfirmed suggestions (never auto-applied)."""
        rows = []
        stems = list(self.files)
        for s in sorted(set(symbols)):
            if self.resolve(s) is not None:
                continue
            close = difflib.get_close_matches(norm(s), stems, n=3, cutoff=0.6)
            rows.append({"signal_symbol": s, "ticker_file": "",
                         "suggestions_UNCONFIRMED": "; ".join(self.files[c].name for c in close)})
        return pd.DataFrame(rows, columns=["signal_symbol", "ticker_file", "suggestions_UNCONFIRMED"])
