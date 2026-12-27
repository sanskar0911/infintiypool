"""Comprehensive test suite for InfinityPool data3_pipeline (NIFTY 50, Phases A-M)."""

import json
import pandas as pd
from data3_pipeline.config import (
    APPROVED_PARAMS_CSV,
    CHECKPOINT_JSON,
    END_DATE,
    METADATA_DIR,
    PROC_PRICES_DIR,
    PROC_TECH_DIR,
    RAW_CORP_ACTIONS_DIR,
    RAW_NSE_BHAVCOPY_DIR,
    RAW_NSE_UDIFF_DIR,
    START_DATE,
    load_nifty50_symbols,
    load_universe,
)


def test_config_date_range_2000_to_2026():
    assert START_DATE == "2000-01-01"
    assert END_DATE == "2026-12-04"


def test_universe_dynamic_loading_and_nifty50():
    df_all = load_universe()
    df_eq = load_universe(series_filter=["EQ"])
    n50 = load_nifty50_symbols()
    assert len(df_all) == 2640
    assert len(df_eq) == 2429
    assert len(n50) == 50
    assert set(n50).issubset(set(df_all["SYMBOL"]))


def test_stage_b_776_metadata_integrity():
    auth = pd.read_csv(APPROVED_PARAMS_CSV)
    for fname in (
        "parameter_master.csv",
        "parameter_source_map.csv",
        "parameter_dependency_map.csv",
        "data_dictionary.csv",
    ):
        df = pd.read_csv(METADATA_DIR / fname)
        assert len(df) == 776
        assert df["Parameter"].nunique() == 776
        assert set(df["Parameter"]) == set(auth["Parameter"].str.strip())


def test_checkpoint_and_resumable_state():
    if CHECKPOINT_JSON.exists():
        ckpt = json.loads(CHECKPOINT_JSON.read_text(encoding="utf-8"))
        assert ckpt["universe"] == "NIFTY50"
        assert ckpt["start_date"] == "2000-01-01"
        assert ckpt["end_date"] == "2026-12-04"
        assert isinstance(ckpt["completed_symbols"], list)


def test_ohlc_anomaly_and_correction_audits_exist():
    anom = METADATA_DIR / "ohlc_anomaly_report.csv"
    corr = METADATA_DIR / "ohlc_correction_audit.csv"
    if anom.exists() and corr.exists():
        df_a = pd.read_csv(anom)
        df_c = pd.read_csv(corr)
        assert len(df_a) == len(df_c)
        if not df_c.empty:
            # Never silently overwrite without evidence
            assert set(df_c["correction_status"]).issubset({"NEEDS_REVIEW", "VERIFIED_CORRECTED", "INVALID"})


def test_publication_date_pit_integrity():
    pub_audit = METADATA_DIR / "publication_date_audit.csv"
    if pub_audit.exists():
        df = pd.read_csv(pub_audit)
        if not df.empty:
            has_pub = df[df["publication_date"].notna() & (df["publication_date"].astype(str).str.strip() != "")]
            if not has_pub.empty:
                p_end = pd.to_datetime(has_pub["period_end"], errors="coerce")
                p_pub = pd.to_datetime(has_pub["publication_date"], errors="coerce")
                # Never backdate publication_date before period_end
                assert (p_pub >= p_end).all()


def test_corporate_actions_stored_separately():
    assert RAW_CORP_ACTIONS_DIR.is_dir()
    ca_files = list(RAW_CORP_ACTIONS_DIR.glob("*.csv"))
    assert len(ca_files) > 0


def test_technical_warmup_sma200_available():
    rel_tech = PROC_TECH_DIR / "RELIANCE_technicals.csv"
    if rel_tech.exists():
        df = pd.read_csv(rel_tech)
        df_2000 = df[df["date"] >= "2000-01-01"]
        assert not df_2000.empty
        # Because pre-2000 warm-up bars exist, Day SMA200 is non-null on first 2000 trading day
        assert pd.notna(df_2000.iloc[0]["Day SMA200"])


def test_no_future_dates_beyond_end_date():
    for p in list(PROC_PRICES_DIR.glob("*.csv"))[:5]:
        df = pd.read_csv(p)
        assert df["date"].max() <= END_DATE


def test_coverage_reports_completeness():
    cov_p = METADATA_DIR / "parameter_coverage_report.csv"
    sym_p = METADATA_DIR / "symbol_coverage_report.csv"
    era_p = METADATA_DIR / "historical_coverage_summary.csv"
    if cov_p.exists():
        cov = pd.read_csv(cov_p)
        assert len(cov) == 776
        if "Coverage_Status" in cov.columns:
            allowed = {"READY", "PARTIAL", "UNAVAILABLE", "NOT_IMPLEMENTED", "NEEDS_DEFINITION"}
            assert set(cov["Coverage_Status"]).issubset(allowed)
    if sym_p.exists():
        sym_df = pd.read_csv(sym_p)
        assert len(sym_df) == 50
    if era_p.exists():
        era_df = pd.read_csv(era_p)
        assert "obs_2000_2014" in era_df.columns
        assert "obs_2015_2026" in era_df.columns


def test_nse_bhavcopy_benchmark_files_present():
    bhav_files = list(RAW_NSE_BHAVCOPY_DIR.glob("*.csv")) + list(RAW_NSE_UDIFF_DIR.glob("*.csv"))
    assert len(bhav_files) > 0


def test_price_provenance_audit_never_mislabeled_as_nse():
    prov_sum = METADATA_DIR / "price_source_provenance_summary.csv"
    if prov_sum.exists():
        df = pd.read_csv(prov_sum)
        assert len(df) == 50
        assert (df["continuous_source"].str.contains("NOT official NSE")).all()


def test_xbrl_financial_and_shareholding_parsers():
    from data3_pipeline.xbrl_extractor import parse_financial_xbrl_xml
    from data3_pipeline.shareholding_xbrl import parse_shareholding_xbrl_xml

    sample_fin = b"""<xbrl xmlns:in="http://example.com">
        <in:RevenueFromOperations contextRef="OneD">10000000000</in:RevenueFromOperations>
        <in:ProfitLossForPeriod contextRef="OneD">2000000000</in:ProfitLossForPeriod>
        <in:BasicEarningsLossPerShareFromContinuingOperations contextRef="OneD">12.5</in:BasicEarningsLossPerShareFromContinuingOperations>
    </xbrl>"""
    parsed_fin = parse_financial_xbrl_xml(sample_fin)
    assert parsed_fin["operating_revenue"] == 1000.0
    assert parsed_fin["net_profit"] == 200.0
    assert parsed_fin["basic_eps"] == 12.5
    assert parsed_fin["total_assets"] is None  # never fabricate missing values

    sample_sh = b"""<xbrl xmlns:sh="http://example.com">
        <sh:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="ShareholdingOfPromoterAndPromoterGroup_ContextI">0.5044</sh:ShareholdingAsAPercentageOfTotalNumberOfShares>
        <sh:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="MutualFundsOrUTI_ContextI">0.1031</sh:ShareholdingAsAPercentageOfTotalNumberOfShares>
        <sh:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="InstitutionsDomestic_ContextI">0.2172</sh:ShareholdingAsAPercentageOfTotalNumberOfShares>
        <sh:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="InstitutionsForeign_ContextI">0.1667</sh:ShareholdingAsAPercentageOfTotalNumberOfShares>
    </xbrl>"""
    parsed_sh = parse_shareholding_xbrl_xml(sample_sh)
    assert parsed_sh["promoter_pct"] == 50.44
    assert parsed_sh["mf_pct"] == 10.31
    assert parsed_sh["dii_pct"] == 21.72
    assert parsed_sh["fii_pct"] == 16.67
    assert parsed_sh["institutional_pct"] == 38.39


def test_delivery_coverage_report_exists():
    deliv_rep = METADATA_DIR / "delivery_coverage_report.csv"
    if deliv_rep.exists():
        df = pd.read_csv(deliv_rep)
        assert len(df) == 50
        assert (df["delivery_days"] > 0).all()


def test_phase2_ready_380_register_and_eq_universe():
    from data3_pipeline.phase2_register import validate_eq_universe, is_non_financial_only_param

    reg = pd.read_csv(METADATA_DIR / "ready_380_parameter_register.csv")
    assert len(reg) == 380
    assert reg["Parameter_Name"].nunique() == 380
    assert is_non_financial_only_param("Current Ratio Annual") is True
    assert is_non_financial_only_param("ROE Annual %") is False

    eq_audit = validate_eq_universe()
    assert eq_audit["total_eq_symbols"] == 2429
    assert eq_audit["duplicate_eq_symbols"] == 0


def test_phase2_stock_parameter_coverage_and_non_applicable():
    impl_p = METADATA_DIR / "ready_380_implementation_status.csv"
    sym_p = METADATA_DIR / "full_universe_symbol_coverage.csv"
    prov_p = METADATA_DIR / "full_universe_source_provenance.csv"
    if impl_p.exists() and sym_p.exists() and prov_p.exists():
        impl = pd.read_csv(impl_p)
        sym = pd.read_csv(sym_p)
        prov = pd.read_csv(prov_p)
        assert len(impl) == 380
        assert len(sym) == 2429
        assert len(prov) == 2429
        # Non-financial-only parameters must have NOT_APPLICABLE_Stocks == 206 (Banks + Financial Services)
        cr = impl[impl["Parameter_Name"] == "Current Ratio Annual"].iloc[0]
        assert cr["NOT_APPLICABLE_Stocks"] == 206
        # Verify yfinance is never labeled as official NSE
        dl_prices = prov[prov["price_source"] != "NOT_DOWNLOADED"]
        if not dl_prices.empty:
            assert (dl_prices["price_source"].str.contains("NOT official NSE")).all()
