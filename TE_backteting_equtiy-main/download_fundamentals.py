"""
download_fundamentals.py

Downloads real annual historical fundamental data (in INR Crores) for all NSE equities
present in data2/raw/yfinance/ (2,425+ stocks).

Approved parameters extracted:
  1. Balance Sheet / Liabilities : Total Debt Annual (Borrowings / Borrowing, INR Cr)
  2. Cash Flow / Free Cash Flow  : Free Cash Flow Annual Cr (latest FY)
  3. Cash Flow / Free Cash Flow  : Free Cash Flow Annual one Year Ago Cr
  4. Cash Flow / Free Cash Flow  : Free Cash Flow Annual two Years Ago Cr
  5. Cash Flow / Free Cash Flow  : Free Cash Flow Annual three Years Ago Cr
  6. Cash Flow / Free Cash Flow  : Free Cash Flow Annual four Years Ago Cr
  7. Cash Flow / Free Cash Flow  : Free Cash Flow Annual five Years Ago Cr

Primary source: screener.in (consolidated, fallback standalone) — 12 annual periods in INR Cr.
Fallback source: yfinance (balance_sheet + cashflow converted to INR Cr).

Resumable: saves progress incrementally to data2/fundamentals/nse_fundamentals.csv
and skips already-downloaded symbols on re-run.
"""

import argparse
import concurrent.futures
import glob
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA2_RAW_DIR = BASE_DIR / "data2" / "raw" / "yfinance"
NSE500_DIR = BASE_DIR / "data" / "raw" / "Data NSE500 26Feb24 without outstanding shares"
NIFTY50_CSV = BASE_DIR / "data2" / "universe" / "NIFTY50.csv"
OUT_DIR = BASE_DIR / "data2" / "fundamentals"
OUT_CSV = OUT_DIR / "nse_fundamentals.csv"
MANIFEST_JSON = OUT_DIR / "fundamentals_manifest.json"

OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

CSV_COLUMNS = [
    "symbol",
    "latest_fy",
    "reporting_date",
    "publication_date",
    "source",
    "statement_type",
    "total_debt_annual",
    "fcf_annual_cr",
    "fcf_1y_ago_cr",
    "fcf_2y_ago_cr",
    "fcf_3y_ago_cr",
    "fcf_4y_ago_cr",
    "fcf_5y_ago_cr",
    "fcf_years_available",
    "fetched_at",
]


def _parse_num(raw: str) -> Optional[float]:
    if raw is None:
        return None
    s = raw.replace(",", "").replace("%", "").strip()
    if not s or s in ("-", "--", "N/A", "nan", "None"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _month_year_to_iso(label: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Convert 'Mar 2026' -> (reporting_date='2026-03-31', publication_date='2026-05-30').
    SEBI LODR Regulation 33 mandates annual audited financial results within 60 days
    of fiscal year end; publication_date uses +60 days as conservative availability date.
    """
    m = re.match(r"([A-Za-z]{3})\s+(\d{4})", label.strip())
    if not m:
        return None, None
    mon_str, yr_str = m.group(1), m.group(2)
    try:
        dt = datetime.strptime(f"01 {mon_str} {yr_str}", "%d %b %Y")
        # End of month
        if dt.month == 12:
            eom = datetime(dt.year, 12, 31)
        else:
            eom = datetime(dt.year, dt.month + 1, 1) - pd.Timedelta(days=1)
        pub = eom + pd.Timedelta(days=60)
        return eom.strftime("%Y-%m-%d"), pub.strftime("%Y-%m-%d")
    except Exception:
        return None, None


def _extract_section_table(html: str, section_id: str) -> Tuple[List[str], Dict[str, List[str]]]:
    idx = html.find(f'id="{section_id}"')
    if idx == -1:
        return [], {}
    chunk = html[idx:idx + 120000]
    end_idx = chunk.find("</table>")
    if end_idx == -1:
        return [], {}
    table_html = chunk[:end_idx]

    headers = [
        re.sub(r"<[^>]+>", "", h).replace("&nbsp;", " ").strip()
        for h in re.findall(r"<th[^>]*>(.*?)</th>", table_html, re.S)
    ]
    # Drop first blank header column
    col_labels = headers[1:] if headers and headers[0] == "" else headers

    rows_map: Dict[str, List[str]] = {}
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", table_html, re.S):
        cells = [
            re.sub(r"<[^>]+>", "", c).replace("&nbsp;", " ").replace("\xa0", " ").strip()
            for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        ]
        if not cells:
            continue
        row_name = re.sub(r"\s+", " ", cells[0].replace("+", "")).strip()
        # Keep only first line if tooltip text was inside td
        row_name = row_name.split("\n")[0].strip()
        rows_map[row_name.lower()] = cells[1:]
    return col_labels, rows_map


def _fetch_screener_html(symbol: str, consolidated: bool = True) -> Tuple[Optional[str], int]:
    slug = urllib.request.quote(symbol.strip().upper(), safe="")
    url = (
        f"https://www.screener.in/company/{slug}/consolidated/"
        if consolidated
        else f"https://www.screener.in/company/{slug}/"
    )
    req = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                if resp.status == 200:
                    return resp.read().decode("utf-8", errors="ignore"), 200
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, 404
            if e.code == 429:
                time.sleep(3.0)
                if attempt == 1:
                    return None, 429
                continue
            return None, e.code
        except Exception:
            time.sleep(0.5)
    return None, 0


def _parse_screener(html: str, symbol: str, stmt_type: str) -> Optional[Dict[str, Any]]:
    bs_cols, bs_rows = _extract_section_table(html, "balance-sheet")
    cf_cols, cf_rows = _extract_section_table(html, "cash-flow")

    if not bs_cols and not cf_cols:
        return None

    # Find Borrowings / Borrowing row in Balance Sheet (Total Debt Annual)
    debt_vals = None
    for key in ("borrowings", "borrowing"):
        if key in bs_rows:
            debt_vals = bs_rows[key]
            break

    # Find Free Cash Flow row (or fallback: Cash from Operating Activity + Cash from Investing Activity? No — never fabricate; only use exact Free Cash Flow row)
    fcf_vals = None
    for key in ("free cash flow",):
        if key in cf_rows:
            fcf_vals = cf_rows[key]
            break

    if debt_vals is None and fcf_vals is None:
        return None

    # Map annual columns (prefer Mar YYYY; exclude interim Sep/Jun/Dec if latest is interim when Mar exists, or keep annual FY cols)
    # In Screener, cash-flow columns are strictly annual (e.g. Mar 2015 .. Mar 2026).
    # Balance-sheet may have an extra trailing half-year column (e.g. Sep 2026).
    cf_pairs: List[Tuple[str, Optional[float]]] = []
    if fcf_vals is not None:
        for col, val in zip(cf_cols, fcf_vals):
            if re.match(r"^[A-Za-z]{3}\s+\d{4}$", col):
                cf_pairs.append((col, _parse_num(val)))

    # Filter out trailing None values from cf_pairs to get the latest reported annual FCF
    while cf_pairs and cf_pairs[-1][1] is None:
        cf_pairs.pop()

    bs_pairs: List[Tuple[str, Optional[float]]] = []
    if debt_vals is not None:
        for col, val in zip(bs_cols, debt_vals):
            if re.match(r"^[A-Za-z]{3}\s+\d{4}$", col):
                bs_pairs.append((col, _parse_num(val)))

    # Match annual FY for debt: prefer latest column that appears in cf_pairs, else latest non-null Mar/Dec/Jun annual col
    latest_fy = None
    total_debt = None
    if cf_pairs:
        latest_fy = cf_pairs[-1][0]
        bs_dict = dict(bs_pairs)
        if latest_fy in bs_dict and bs_dict[latest_fy] is not None:
            total_debt = bs_dict[latest_fy]
    if total_debt is None:
        for col, val in reversed(bs_pairs):
            if val is not None:
                total_debt = val
                if latest_fy is None:
                    latest_fy = col
                break

    if total_debt is None and not cf_pairs:
        return None

    # Extract FCF Annual Cr (latest) and 1..5 years ago
    fcf_slots: List[Optional[float]] = [None] * 6
    n_cf = len(cf_pairs)
    for lag in range(6):
        idx = n_cf - 1 - lag
        if idx >= 0:
            fcf_slots[lag] = cf_pairs[idx][1]

    rep_date, pub_date = _month_year_to_iso(latest_fy) if latest_fy else (None, None)

    return {
        "symbol": symbol,
        "latest_fy": latest_fy or "",
        "reporting_date": rep_date or "",
        "publication_date": pub_date or "",
        "source": "screener.in",
        "statement_type": stmt_type,
        "total_debt_annual": total_debt,
        "fcf_annual_cr": fcf_slots[0],
        "fcf_1y_ago_cr": fcf_slots[1],
        "fcf_2y_ago_cr": fcf_slots[2],
        "fcf_3y_ago_cr": fcf_slots[3],
        "fcf_4y_ago_cr": fcf_slots[4],
        "fcf_5y_ago_cr": fcf_slots[5],
        "fcf_years_available": sum(1 for v in fcf_slots if v is not None),
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


_YF_DATA = None
_YF_LOCK = threading.Lock()


def _get_yf_data():
    global _YF_DATA
    with _YF_LOCK:
        if _YF_DATA is None:
            from yfinance.data import YfData
            _YF_DATA = YfData()
        return _YF_DATA


def _fetch_yfinance_fallback(symbol: str) -> Optional[Dict[str, Any]]:
    """Fast direct Yahoo Finance fundamentals-timeseries fallback (INR Crores)."""
    try:
        d = _get_yf_data()
        ytk = f"{symbol}.NS"
        url = (
            f"https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/{urllib.request.quote(ytk)}"
            f"?symbol={urllib.request.quote(ytk)}&type=annualFreeCashFlow,annualTotalDebt"
            f"&period1=946684800&period2={int(time.time())}"
        )
        j = d.get_raw_json(url)
        results = (j or {}).get("timeseries", {}).get("result", [])
        if not results:
            return None

        debt_pts: List[Tuple[str, float, str]] = []
        fcf_pts: List[Tuple[str, float, str]] = []
        for item in results:
            meta_types = item.get("meta", {}).get("type", [])
            if not meta_types:
                continue
            k = meta_types[0]
            for v in item.get(k, []) or []:
                if not v or "reportedValue" not in v or "raw" not in v["reportedValue"]:
                    continue
                as_of = v.get("asOfDate", "")
                raw_val = float(v["reportedValue"]["raw"])
                curr = v.get("currencyCode", "INR")
                if k == "annualTotalDebt":
                    debt_pts.append((as_of, raw_val, curr))
                elif k == "annualFreeCashFlow":
                    fcf_pts.append((as_of, raw_val, curr))

        if not debt_pts and not fcf_pts:
            return None

        debt_pts.sort(key=lambda x: x[0])
        fcf_pts.sort(key=lambda x: x[0])

        def _to_cr(raw_val: float, curr: str) -> float:
            if curr == "USD":
                return round((raw_val * 85.0) / 1e7, 2)
            return round(raw_val / 1e7, 2)

        total_debt = _to_cr(debt_pts[-1][1], debt_pts[-1][2]) if debt_pts else None
        fcf_slots: List[Optional[float]] = [None] * 6
        for lag in range(min(6, len(fcf_pts))):
            p = fcf_pts[len(fcf_pts) - 1 - lag]
            fcf_slots[lag] = _to_cr(p[1], p[2])

        latest_date = fcf_pts[-1][0] if fcf_pts else debt_pts[-1][0]
        dt = pd.to_datetime(latest_date, errors="coerce")
        latest_fy = dt.strftime("%b %Y") if pd.notna(dt) else ""
        pub_date = (dt + pd.Timedelta(days=60)).strftime("%Y-%m-%d") if pd.notna(dt) else ""

        return {
            "symbol": symbol,
            "latest_fy": latest_fy,
            "reporting_date": latest_date,
            "publication_date": pub_date,
            "source": "yfinance",
            "statement_type": "consolidated",
            "total_debt_annual": total_debt,
            "fcf_annual_cr": fcf_slots[0],
            "fcf_1y_ago_cr": fcf_slots[1],
            "fcf_2y_ago_cr": fcf_slots[2],
            "fcf_3y_ago_cr": fcf_slots[3],
            "fcf_4y_ago_cr": fcf_slots[4],
            "fcf_5y_ago_cr": fcf_slots[5],
            "fcf_years_available": sum(1 for v in fcf_slots if v is not None),
            "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    except Exception:
        return None


def fetch_symbol_fundamentals(symbol: str) -> Optional[Dict[str, Any]]:
    # 1. Try Screener Consolidated (12 years in INR Cr)
    html, code = _fetch_screener_html(symbol, consolidated=True)
    if html:
        parsed = _parse_screener(html, symbol, "consolidated")
        if parsed and (parsed["total_debt_annual"] is not None or parsed["fcf_annual_cr"] is not None):
            return parsed

    # 2. Try Screener Standalone only if not rate-limited
    if code != 429:
        html_s, _ = _fetch_screener_html(symbol, consolidated=False)
        if html_s:
            parsed_s = _parse_screener(html_s, symbol, "standalone")
            if parsed_s and (parsed_s["total_debt_annual"] is not None or parsed_s["fcf_annual_cr"] is not None):
                return parsed_s

    # 3. Fast Yahoo Finance timeseries fallback
    return _fetch_yfinance_fallback(symbol)


def get_prioritized_symbols() -> List[str]:
    """Return all NSE symbols from data2/raw/yfinance/, prioritized: NIFTY50 -> NSE500 -> rest."""
    all_syms = set()
    if DATA2_RAW_DIR.is_dir():
        for fp in glob.glob(str(DATA2_RAW_DIR / "*.csv")):
            name = os.path.basename(fp)
            if name in ("download_manifest.csv", "failed_downloads.csv"):
                continue
            all_syms.add(name[:-4].strip().upper())

    nifty50: List[str] = []
    if NIFTY50_CSV.is_file():
        try:
            df50 = pd.read_csv(NIFTY50_CSV)
            col = "Symbol" if "Symbol" in df50.columns else df50.columns[2]
            nifty50 = [str(x).strip().upper() for x in df50[col].dropna().tolist()]
        except Exception:
            pass

    nse500: List[str] = []
    if NSE500_DIR.is_dir():
        for fp in glob.glob(str(NSE500_DIR / "*.NS.csv")):
            nse500.append(os.path.basename(fp).replace(".NS.csv", "").strip().upper())

    ordered: List[str] = []
    seen = set()
    for bucket in (nifty50, sorted(nse500), sorted(all_syms)):
        for s in bucket:
            if s in all_syms and s not in seen:
                ordered.append(s)
                seen.add(s)
    return ordered


def save_progress(records: Dict[str, Dict[str, Any]], total_universe: int, failed: List[str], in_progress: bool) -> None:
    rows = [records[k] for k in sorted(records.keys())]
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    tmp_csv = OUT_DIR / "nse_fundamentals.tmp.csv"
    df.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, OUT_CSV)

    manifest = {
        "total_universe_symbols": total_universe,
        "downloaded_symbols": len(records),
        "failed_symbols_count": len(failed),
        "in_progress": in_progress,
        "source": "screener.in (INR Crores, annual Balance Sheet & Cash Flow)",
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp_json = OUT_DIR / "fundamentals_manifest.tmp.json"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp_json, MANIFEST_JSON)


def main():
    parser = argparse.ArgumentParser(description="Download NSE annual Debt & Free Cash Flow fundamentals.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent HTTP workers (default: 4)")
    parser.add_argument("--delay", type=float, default=0.35, help="Per-worker polite delay in seconds (default: 0.35)")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on symbols to fetch (0 = all)")
    args = parser.parse_args()

    symbols = get_prioritized_symbols()
    total_universe = len(symbols)

    existing: Dict[str, Dict[str, Any]] = {}
    if OUT_CSV.is_file():
        try:
            old_df = pd.read_csv(OUT_CSV)
            for rec in old_df.to_dict(orient="records"):
                sym = str(rec.get("symbol", "")).strip().upper()
                if sym:
                    existing[sym] = rec
        except Exception as e:
            print(f"[WARN] Could not read existing CSV: {e}")

    todo = [s for s in symbols if s not in existing]
    if args.limit > 0:
        todo = todo[:args.limit]

    print(f"Total NSE universe: {total_universe} | Already cached: {len(existing)} | Remaining: {len(todo)}")
    if not todo:
        save_progress(existing, total_universe, [], in_progress=False)
        print("All symbols already downloaded.")
        return

    lock = threading.Lock()
    failed: List[str] = []
    done_count = 0

    def worker(sym: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        res = fetch_symbol_fundamentals(sym)
        if args.delay > 0:
            time.sleep(args.delay)
        return sym, res

    save_progress(existing, total_universe, failed, in_progress=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(worker, sym) for sym in todo]
        for fut in concurrent.futures.as_completed(futures):
            sym, res = fut.result()
            with lock:
                done_count += 1
                if res:
                    existing[sym] = res
                else:
                    failed.append(sym)
                if done_count % 10 == 0 or done_count == len(todo):
                    save_progress(existing, total_universe, failed, in_progress=(done_count < len(todo)))
                    print(
                        f"[{done_count}/{len(todo)}] Downloaded: {len(existing)}/{total_universe} | Failed/Unavailable: {len(failed)}",
                        flush=True,
                    )

    save_progress(existing, total_universe, failed, in_progress=False)
    print(f"DONE. Total fundamentals saved: {len(existing)}/{total_universe} -> {OUT_CSV}")


if __name__ == "__main__":
    main()
