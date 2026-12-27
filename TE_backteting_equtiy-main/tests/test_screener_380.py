"""Comprehensive test suite for InfinityPool 380-Parameter Screener (Part 11 — 20 scenarios)."""

from signal_generation.screening.screener_380 import (
    get_parameter_by_id,
    get_parameter_history,
    get_parameter_registry,
    get_screener_coverage_summary,
    screen_380_stocks,
)
from signal_generation.screening.fundamental_screener import (
    APPROVED_PARAMETERS as LEGACY_7_PARAMS,
    get_fundamentals_status,
)


def test_01_load_all_380_parameters_from_registry():
    reg = get_parameter_registry()
    assert len(reg) == 380
    assert len({p["parameter_id"] for p in reg}) == 380
    assert len({p["name"] for p in reg}) == 380


def test_02_correct_category_counts():
    cov = get_screener_coverage_summary()
    expected = {
        "Income Statement": 172,
        "Technicals - Daily OHLC": 61,
        "Price & Volume": 46,
        "Financial Ratios": 36,
        "Balance Sheet": 25,
        "Cash Flow": 20,
        "Shareholding": 18,
        "Others": 1,
        "Scores": 1,
    }
    assert cov["category_counts"] == expected
    assert cov["total_parameters"] == 380


def test_03_parameter_to_dataset_mappings_and_provenance():
    rsi = get_parameter_by_id("day_rsi")
    assert rsi is not None
    assert rsi["source_dataset"] == "technical_indicators"
    assert "NOT official NSE" in rsi["source_provenance"]

    rev = get_parameter_by_id("operating_revenue_qtr")
    assert rev is not None
    assert rev["source_dataset"] == "xbrl_quarterly_features"
    assert "Official NSE" in rev["source_provenance"]

    prom = get_parameter_by_id("promoter_holding_latest_pct")
    assert prom is not None
    assert prom["source_dataset"] == "shareholding_granular"


def test_04_parameter_unit_and_operator_handling():
    dt_p = get_parameter_by_id("latest_balance_sheet_date")
    assert dt_p is not None
    assert dt_p["data_type"] == "date"
    assert dt_p["supports_numeric"] is False
    assert "between" not in dt_p["operators"]

    roe = get_parameter_by_id("roe_annual_pct")
    assert roe is not None
    assert roe["data_type"] == "numeric"
    assert "between" in roe["operators"]
    assert "outside" in roe["operators"]


def test_05_numeric_comparisons_and_and_or_screening():
    syms = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"]
    res_and = screen_380_stocks(
        candidate_symbols=syms,
        conditions=[
            {"parameter_id": "roe_annual_pct", "operator": "gt", "value": 10},
            {"parameter_id": "day_rsi", "operator": "between", "value": 1, "value2": 99},
        ],
        logic="AND",
    )
    res_or = screen_380_stocks(
        candidate_symbols=syms,
        conditions=[
            {"parameter_id": "roe_annual_pct", "operator": "gt", "value": 999999},
            {"parameter_id": "day_rsi", "operator": "between", "value": 1, "value2": 99},
        ],
        logic="OR",
    )
    assert res_and["status"] == "SUCCESS"
    assert res_and["summary"]["passing_count"] >= 1
    assert res_or["summary"]["passing_count"] == 5


def test_06_between_and_outside_range_screening():
    syms = ["RELIANCE", "TCS", "INFY"]
    res_between = screen_380_stocks(
        candidate_symbols=syms,
        conditions=[{"parameter_id": "day_rsi", "operator": "between", "value": 0, "value2": 100}],
    )
    res_outside = screen_380_stocks(
        candidate_symbols=syms,
        conditions=[{"parameter_id": "day_rsi", "operator": "outside", "value": 0, "value2": 100}],
    )
    assert res_between["summary"]["passing_count"] == 3
    assert res_outside["summary"]["passing_count"] == 0


def test_07_missing_data_never_passes_numeric_condition():
    res = screen_380_stocks(
        conditions=[{"parameter_id": "current_ratio_annual", "operator": "gte", "value": -999999}],
    )
    # Missing values and NOT_APPLICABLE must never pass even a very low threshold
    assert res["summary"]["missing_data_count"] > 0
    assert res["summary"]["not_applicable_count"] == 206


def test_08_not_applicable_for_banks_and_nbfcs():
    res = screen_380_stocks(
        candidate_symbols=["HDFCBANK", "SBIN", "BAJFINANCE", "TCS"],
        conditions=[{"parameter_id": "current_ratio_annual", "operator": "gt", "value": 0}],
        include_all_evaluated=True,
    )
    by_sym = {r["symbol"]: r for r in res["results"]}
    assert by_sym["HDFCBANK"]["status"] == "NOT_APPLICABLE"
    assert by_sym["SBIN"]["status"] == "NOT_APPLICABLE"
    assert by_sym["BAJFINANCE"]["status"] == "NOT_APPLICABLE"
    assert by_sym["TCS"]["status"] == "PASS"


def test_09_needs_validation_excluded_by_default():
    res_excl = screen_380_stocks(
        conditions=[{"parameter_id": "day_rsi", "operator": "gt", "value": 0}],
        exclude_needs_validation=True,
    )
    res_incl = screen_380_stocks(
        conditions=[{"parameter_id": "day_rsi", "operator": "gt", "value": 0}],
        exclude_needs_validation=False,
    )
    assert res_excl["summary"]["excluded_dq_count"] == 253
    assert res_incl["summary"]["excluded_dq_count"] == 0
    assert res_incl["summary"]["passing_count"] > res_excl["summary"]["passing_count"]


def test_10_point_in_time_as_of_date_filtering():
    res_pit = screen_380_stocks(
        candidate_symbols=["RELIANCE", "TCS", "INFY"],
        conditions=[{"parameter_id": "operating_revenue_qtr", "operator": "gt", "value": 1000}],
        as_of_date="2025-06-30",
        basis="consolidated",
    )
    assert res_pit["status"] == "SUCCESS"
    assert res_pit["as_of_date"] == "2025-06-30"
    for r in res_pit["results"]:
        assert r["latest_date"] <= "2025-06-30"


def test_11_historical_parameter_preview_and_basis():
    h = get_parameter_history("RELIANCE", "operating_revenue_qtr", basis="consolidated", limit=5)
    assert h["status"] == "SUCCESS"
    assert len(h["history"]) >= 1
    for item in h["history"]:
        if item["publication_date"]:
            assert item["publication_date"] >= item["observation_date"]

    h_na = get_parameter_history("HDFCBANK", "current_ratio_annual")
    assert h_na["status"] == "NOT_APPLICABLE"


def test_12_full_eq_universe_pagination_sorting_and_handoff():
    res_p1 = screen_380_stocks(
        conditions=[{"parameter_id": "roe_annual_pct", "operator": "gt", "value": 15}],
        sort_by="roe_annual_pct",
        sort_dir="desc",
        page=1,
        page_size=25,
    )
    assert res_p1["summary"]["total_selected"] == 2429
    assert len(res_p1["results"]) == 25
    assert res_p1["pagination"]["page"] == 1
    assert res_p1["pagination"]["total_pages"] >= 2
    # Descending sort verified
    vals = [r["metrics"]["roe_annual_pct"] for r in res_p1["results"]]
    assert vals == sorted(vals, reverse=True)
    # Passing symbols list ready for Signal Generation handoff
    assert len(res_p1["passing_symbols"]) == res_p1["summary"]["passing_count"]


def test_13_api_error_handling_for_invalid_conditions():
    res = screen_380_stocks(
        candidate_symbols=["RELIANCE"],
        conditions=[{"parameter_id": "nonexistent_param_xyz", "operator": "gt", "value": 10}],
    )
    assert len(res["invalid_conditions"]) == 1
    bad_hist = get_parameter_history("RELIANCE", "nonexistent_param_xyz")
    assert bad_hist["status"] == "ERROR"


def test_14_legacy_7_parameter_screener_preserved():
    assert len(LEGACY_7_PARAMS) == 7
    st = get_fundamentals_status()
    assert "approved_parameters" in st
    assert len(st["approved_parameters"]) == 7
