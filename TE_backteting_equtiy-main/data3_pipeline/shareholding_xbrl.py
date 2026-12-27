"""Task 3: Granular NSE Shareholding XBRL Extraction (Promoter, Pledge, Public, FII, DII, MF, Institutional)."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional
import pandas as pd
import requests

from data3_pipeline.config import (
    DEFAULT_HEADERS,
    METADATA_DIR,
    PROC_FUND_DIR,
    RAW_SHAREHOLDING_DIR,
    ensure_directories,
    load_nifty50_symbols,
    log_download,
    log_error,
    utc_now_iso,
)

SH_XBRL_RAW_DIR = RAW_SHAREHOLDING_DIR / "xbrl"


def parse_shareholding_xbrl_xml(xml_bytes: bytes) -> Dict[str, Optional[float]]:
    """Parse NSE Shareholding Pattern XBRL XML into granular holding percentages (0-100 scale)."""
    root = ET.fromstring(xml_bytes)

    pct_by_ctx: Dict[str, float] = {}
    pledge_pct: Optional[float] = None
    pledge_shares: Optional[float] = None
    promoter_shares: Optional[float] = None

    for el in root:
        if el.text is None or not el.text.strip():
            continue
        local = el.tag.split("}")[-1]
        ctx = el.attrib.get("contextRef", "")
        txt = el.text.strip()

        if local == "ShareholdingAsAPercentageOfTotalNumberOfShares":
            try:
                v = float(txt)
                # NSE SHP XBRL stores percentage as decimal fraction (e.g. 0.5044 -> 50.44%)
                pct_by_ctx[ctx] = round(v * 100.0 if v <= 1.0001 else v, 4)
            except ValueError:
                pass
        elif local in (
            "SharesPledgedOrOtherwiseEncumberedAsAPercentageOfTotalNumberOfShares",
            "NumberOfSharesPledgedOrOtherwiseEncumberedAsAPercentageOfTotalShares",
        ) and "PromoterAndPromoterGroup" in ctx:
            try:
                v = float(txt)
                pledge_pct = round(v * 100.0 if v <= 1.0001 else v, 4)
            except ValueError:
                pass
        elif local == "NumberOfSharesPledgedOrOtherwiseEncumbered" and "PromoterAndPromoterGroup" in ctx:
            try:
                pledge_shares = float(txt)
            except ValueError:
                pass
        elif local == "NumberOfShares" and ctx == "ShareholdingOfPromoterAndPromoterGroup_ContextI":
            try:
                promoter_shares = float(txt)
            except ValueError:
                pass

    def _get_any(keys: List[str]) -> Optional[float]:
        for k in keys:
            if k in pct_by_ctx:
                return pct_by_ctx[k]
        return None

    promoter = _get_any(["ShareholdingOfPromoterAndPromoterGroup_ContextI"])
    public = _get_any(["PublicShareholding_ContextI", "ShareholdingOfPublic_ContextI"])
    mf = _get_any(["MutualFundsOrUTI_ContextI", "MutualFunds_ContextI"])
    dii = _get_any(["InstitutionsDomestic_ContextI", "DomesticInstitutionalInvestors_ContextI"])
    fii = _get_any(["InstitutionsForeign_ContextI", "ForeignPortfolioInvestors_ContextI"])
    if fii is None:
        fpi1 = _get_any(["InstitutionsForeignPortfolioInvestorCategoryOne_ContextI", "ForeignPortfolioInvestorsCategoryOne_ContextI"])
        fpi2 = _get_any(["InstitutionsForeignPortfolioInvestorCategoryTwo_ContextI", "ForeignPortfolioInvestorsCategoryTwo_ContextI"])
        if fpi1 is not None or fpi2 is not None:
            fii = round((fpi1 or 0.0) + (fpi2 or 0.0), 4)

    inst = _get_any(["Institutions_ContextI"])
    if inst is None and (dii is not None or fii is not None):
        inst = round((dii or 0.0) + (fii or 0.0), 4)

    if pledge_pct is None:
        if pledge_shares is not None and promoter_shares and promoter_shares > 0:
            pledge_pct = round(100.0 * pledge_shares / promoter_shares, 4)
        elif promoter is not None:
            pledge_pct = 0.0

    return {
        "promoter_pct": promoter,
        "promoter_pledge_pct": pledge_pct,
        "public_pct": public,
        "fii_pct": fii,
        "dii_pct": dii,
        "mf_pct": mf,
        "institutional_pct": inst,
    }


def extract_symbol_shareholding_xbrl(
    symbol: str,
    sess: Optional[requests.Session] = None,
    max_quarters: Optional[int] = 12,
    delay_sec: float = 0.15,
) -> Dict[str, Any]:
    """Download and parse granular Shareholding XBRLs for a symbol."""
    ensure_directories()
    sym = symbol.strip().upper()
    sh_csv = RAW_SHAREHOLDING_DIR / f"{sym}_shareholding.csv"
    if not sh_csv.exists():
        return {"symbol": sym, "status": "MISSING_SH_MASTER", "quarters_parsed": 0}

    df_m = pd.read_csv(sh_csv)
    df_m = df_m[df_m["xbrl_url"].notna() & df_m["xbrl_url"].astype(str).str.endswith(".xml")].copy()
    df_m = df_m.sort_values("as_on_date", ascending=False)
    if max_quarters is not None:
        df_m = df_m.head(max_quarters)

    sym_dir = SH_XBRL_RAW_DIR / sym
    sym_dir.mkdir(parents=True, exist_ok=True)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(DEFAULT_HEADERS)
    hdr = {**DEFAULT_HEADERS, "Referer": "https://www.nseindia.com/"}

    rows: List[Dict[str, Any]] = []
    failed = 0
    now_iso = utc_now_iso()

    for _, r in df_m.iterrows():
        url = str(r["xbrl_url"]).strip()
        fname = url.split("/")[-1]
        raw_fp = sym_dir / fname
        xml_bytes: Optional[bytes] = None
        if raw_fp.exists() and raw_fp.stat().st_size > 200:
            xml_bytes = raw_fp.read_bytes()
        else:
            try:
                resp = sess.get(url, timeout=15, headers=hdr)
                if resp.status_code == 200 and b"<" in resp.content[:200]:
                    raw_fp.write_bytes(resp.content)
                    xml_bytes = resp.content
                else:
                    failed += 1
                    log_error("shareholding_xbrl", sym, "NSE_SHP_XBRL", f"HTTP_{resp.status_code}", url)
            except Exception as e:
                failed += 1
                log_error("shareholding_xbrl", sym, "NSE_SHP_XBRL", "EXCEPTION", f"{url}: {e}")
            time.sleep(delay_sec)

        if xml_bytes:
            try:
                parsed = parse_shareholding_xbrl_xml(xml_bytes)
                rows.append({
                    "symbol": sym,
                    "as_on_date": r["as_on_date"],
                    "filing_date": r["filing_date"],
                    "Promoter holding latest %": parsed["promoter_pct"] if parsed["promoter_pct"] is not None else r.get("promoter_pct"),
                    "Public holding current Qtr %": parsed["public_pct"] if parsed["public_pct"] is not None else r.get("public_pct"),
                    "Promoter holding pledge percentage % Qtr": parsed["promoter_pledge_pct"],
                    "FII holding current Qtr %": parsed["fii_pct"],
                    "DII holding current Qtr %": parsed["dii_pct"],
                    "MF holding current Qtr %": parsed["mf_pct"],
                    "Institutional holding current Qtr %": parsed["institutional_pct"],
                    "source_url": url,
                    "raw_xbrl_file": f"data3/raw/shareholding/xbrl/{sym}/{fname}",
                    "extraction_timestamp": now_iso,
                })
            except Exception as e:
                failed += 1
                log_error("shareholding_xbrl_parse", sym, "NSE_SHP_XBRL", "PARSE_ERROR", f"{fname}: {e}")

    out_csv = PROC_FUND_DIR / f"{sym}_shareholding_granular.csv"
    if rows:
        df_out = pd.DataFrame(rows).sort_values("as_on_date").reset_index(drop=True)
        for base_col, prefix in [
            ("Promoter holding latest %", "Promoter holding"),
            ("Public holding current Qtr %", "Public holding"),
            ("FII holding current Qtr %", "FII holding"),
            ("MF holding current Qtr %", "MF holding"),
            ("Institutional holding current Qtr %", "Institutional holding"),
        ]:
            s = pd.to_numeric(df_out[base_col], errors="coerce")
            df_out[f"{prefix} change QoQ %"] = s.diff(1).round(4)
            df_out[f"{prefix} change 4Qtr %"] = s.diff(4).round(4)
            df_out[f"{prefix} change 8Qtr %"] = s.diff(8).round(4)

        df_out["Promoter pledge change QoQ %"] = pd.to_numeric(
            df_out["Promoter holding pledge percentage % Qtr"], errors="coerce"
        ).diff(1).round(4)
        df_out.to_csv(out_csv, index=False)
        log_download("shareholding_xbrl", sym, "NSE_SHP_XBRL", "SUCCESS", len(df_out), str(out_csv))

    return {
        "symbol": sym,
        "quarters_parsed": len(rows),
        "failed": failed,
        "earliest_as_on": min((x["as_on_date"] for x in rows), default=""),
        "latest_as_on": max((x["as_on_date"] for x in rows), default=""),
        "fii_non_null": sum(1 for x in rows if x["FII holding current Qtr %"] is not None),
        "mf_non_null": sum(1 for x in rows if x["MF holding current Qtr %"] is not None),
        "inst_non_null": sum(1 for x in rows if x["Institutional holding current Qtr %"] is not None),
    }


def run_nifty50_shareholding_xbrl(max_quarters: Optional[int] = 12) -> Dict[str, Any]:
    """Run granular shareholding XBRL extraction across all 50 NIFTY 50 symbols."""
    syms = load_nifty50_symbols()
    sess = requests.Session()
    sess.headers.update(DEFAULT_HEADERS)
    rep_rows: List[Dict[str, Any]] = []
    for i, sym in enumerate(syms, start=1):
        res = extract_symbol_shareholding_xbrl(sym, sess=sess, max_quarters=max_quarters)
        rep_rows.append(res)
        if i % 10 == 0 or i == len(syms):
            print(f"[Shareholding XBRL {i}/{len(syms)}] {sym}: qtrs={res['quarters_parsed']} (fii={res['fii_non_null']}, mf={res['mf_non_null']})", flush=True)

    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(METADATA_DIR / "shareholding_coverage_report.csv", index=False)
    return {
        "symbols_processed": len(rep_df),
        "total_quarters_parsed": int(rep_df["quarters_parsed"].sum()),
        "symbols_with_fii": int((rep_df["fii_non_null"] > 0).sum()),
        "symbols_with_mf": int((rep_df["mf_non_null"] > 0).sum()),
        "total_failed": int(rep_df["failed"].sum()),
    }


if __name__ == "__main__":
    print(run_nifty50_shareholding_xbrl())
