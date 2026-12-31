"""Unit tests for the statement-derived free cash flow helpers.

Pure stdlib — runnable without the app's dependencies:

    python tests/test_fcf.py
    pytest tests/test_fcf.py

The load-bearing test is `test_ttm_reads_both_sides_from_the_same_statements`:
the whole point of this module is that FCF and its denominator come from the
same periods of the same statements, which is what keeps the ratio FX-immune
when Yahoo's `info` disagrees with the statements about currency.
"""

import sys
from datetime import date

import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.utils.fcf import operating_cashflow, trailing_fcf
from backend.utils.dcf import _extract_trailing_fcf

QUARTERS = ("2026-06-30", "2026-03-31", "2025-12-31", "2025-09-30")


def quarterly_cashflow(*values, label="Free Cash Flow"):
    return {quarter: {label: value} for quarter, value in zip(QUARTERS, values)}


def quarterly_income(*values):
    return {quarter: {"Total Revenue": value} for quarter, value in zip(QUARTERS, values)}


def test_ttm_sums_four_quarters():
    result = trailing_fcf(quarterly_cashflow(10, 20, 30, 40), quarterly_income(50, 50, 50, 50), {}, {})
    assert result.fcf == 100
    assert result.revenue == 200


def test_ttm_reads_both_sides_from_the_same_statements():
    # VALE and PBR report `info` revenue in BRL against USD statements, so a
    # denominator from outside the statements would divide USD by BRL.
    result = trailing_fcf(quarterly_cashflow(10, 20, 30, 40), quarterly_income(25, 25, 25, 25), {}, {})
    assert (result.fcf, result.revenue) == (100, 100)


def test_four_common_keys_are_not_ttm_when_a_quarter_is_missing():
    # Matching numerators/denominators do not make a 15-month window TTM.
    gapped = ("2026-06-30", "2026-03-31", "2025-09-30", "2025-06-30")
    cashflow = {quarter: {"Free Cash Flow": 25.0} for quarter in gapped}
    income = {quarter: {"Total Revenue": 100.0} for quarter in gapped}
    result = trailing_fcf(cashflow, income, {}, {})
    assert result is None


def test_ttm_derives_fcf_from_operating_cashflow_and_capex():
    cashflow = {
        quarter: {"Operating Cash Flow": 100.0, "Capital Expenditure": -30.0} for quarter in QUARTERS
    }
    result = trailing_fcf(cashflow, quarterly_income(*[250] * 4), {}, {})
    assert result.fcf == 280.0


def test_ttm_needs_all_four_quarters():
    three = {quarter: {"Free Cash Flow": 10} for quarter in QUARTERS[:3]}
    annual = {"2026-06-30": {"Free Cash Flow": 99.0}}
    result = trailing_fcf(three, quarterly_income(*[250] * 4), annual,
                          {"2026-06-30": {"Total Revenue": 500.0}})
    assert result.fcf == 99.0  # fell through to the annual basis


def test_ttm_rejects_a_gap_in_the_series():
    # A missing line item in one quarter would otherwise sum three quarters of
    # cash flow against four quarters of revenue.
    holed = quarterly_cashflow(10, 20, 30, 40)
    del holed[QUARTERS[1]]["Free Cash Flow"]
    assert trailing_fcf(holed, quarterly_income(*[250] * 4), {}, {}) is None


def test_annual_pairs_its_own_revenue():
    cashflow = {"2025-12-31": {"Free Cash Flow": 60.0}, "2024-12-31": {"Free Cash Flow": 40.0}}
    income = {"2025-12-31": {"Total Revenue": 300.0}, "2024-12-31": {"Total Revenue": 200.0}}
    result = trailing_fcf({}, {}, cashflow, income)
    assert (result.fcf, result.revenue) == (60.0, 300.0)


def test_annual_skips_a_year_missing_from_either_statement():
    cashflow = {"2026-09-30": {"Free Cash Flow": 60.0}, "2025-09-30": {"Free Cash Flow": 40.0}}
    income = {"2025-09-30": {"Total Revenue": 200.0}}
    result = trailing_fcf({}, {}, cashflow, income)
    assert (result.fcf, result.revenue) == (40.0, 200.0)


def test_operating_revenue_label_is_accepted():
    income = {"2025-12-31": {"Operating Revenue": 200.0}}
    cashflow = {"2025-12-31": {"Free Cash Flow": 20.0}}
    assert trailing_fcf({}, {}, cashflow, income).revenue == 200.0


def test_negative_fcf_is_preserved():
    # A cash-burning company must read negative, not None — red_flag_cash_burn
    # keys off the sign.
    result = trailing_fcf(quarterly_cashflow(-50, -50, -50, -50), quarterly_income(*[250] * 4), {}, {})
    assert result.fcf == -200


def test_non_numeric_and_missing_statements_return_none():
    assert trailing_fcf(None, None, None, None) is None
    assert trailing_fcf({}, {}, {}, {}) is None
    assert trailing_fcf({"not-a-date": {}, **quarterly_cashflow(1, 1, 1)}, quarterly_income(5, 5, 5), {}, {}) is None
    assert trailing_fcf({"2025-12-31": "not a row"}, {}, {"2025-12-31": {"Free Cash Flow": "n/a"}},
                        {"2025-12-31": {"Total Revenue": 10.0}}) is None


def test_non_positive_revenue_is_not_a_denominator():
    # Both bases must agree here: `if revenue` alone would accept -1.
    for revenue in (0.0, -1.0):
        cashflow = {"2025-12-31": {"Free Cash Flow": 20.0}}
        income = {"2025-12-31": {"Total Revenue": revenue}}
        assert trailing_fcf({}, {}, cashflow, income) is None
        assert trailing_fcf(quarterly_cashflow(*[5] * 4), quarterly_income(*[revenue] * 4), {}, {}) is None


def test_booleans_are_not_numbers():
    # bool is an int subclass; True would otherwise sum as 1.0.
    cashflow = {"2025-12-31": {"Free Cash Flow": True}}
    income = {"2025-12-31": {"Total Revenue": 100.0}}
    assert trailing_fcf({}, {}, cashflow, income) is None


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted({k: v for k, v in globals().items() if k.startswith("test_")}.items()):
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL {name}: {e}")
    sys.exit(1 if failures else 0)


@pytest.mark.parametrize("primary", [None, float("nan"), float("inf"), True])
def test_ocf_alias_recovers_missing_or_invalid_primary(primary):
    assert (
        operating_cashflow({"Operating Cash Flow": primary, "Cash Flow From Continuing Operating Activities": 120})
        == 120
    )

def test_ocf_alias_preserves_zero_and_reported_fcf():
    assert operating_cashflow({"Operating Cash Flow": 0, "Cash Flow From Continuing Operating Activities": 120}) == 0
    row = {
        "Operating Cash Flow": None,
        "Cash Flow From Continuing Operating Activities": 120,
        "Capital Expenditure": -20,
    }
    cf = {"2025-12-31": row}
    income = {"2025-12-31": {"Total Revenue": 300}}
    assert trailing_fcf({}, {}, cf, income).fcf == 100
    assert _extract_trailing_fcf(cf)[0] == 100
    row["Free Cash Flow"] = 80
    assert trailing_fcf({}, {}, cf, income).fcf == 80
    assert _extract_trailing_fcf(cf)[0] == 80


@pytest.mark.parametrize("periods", [
    ["2026-06-30", "2026-03-31", "2025-12-31", "2025-06-30"],
    ["2026-06-30", "2026-06-29", "2026-03-31", "2025-12-31"],
])
def test_gapped_quarters_fall_back_to_annual(periods):
    cf = {p: {"Free Cash Flow": 10} for p in periods}
    income = {p: {"Total Revenue": 100} for p in periods}
    assert trailing_fcf(cf, income, {}, {}) is None
    result = trailing_fcf(cf, income, {max(periods): {"Free Cash Flow": 99}}, {max(periods): {"Total Revenue": 500}})
    assert result == (99, 500)


# Amazon, in millions, from its filings: free cash flow and net sales.
AMAZON = {
    "2026-09-30": (-34_837, 201_944),
    "2026-06-30": (-8_821, 200_606),
    "2026-03-31": (-18_171, 181_519),
    "2025-12-31": (14_937, 213_386),
    "2025-09-30": (430, 180_169),
}
AMAZON_2025 = {"2025-12-31": {"Free Cash Flow": 7_695}}, {"2025-12-31": {"Total Revenue": 716_924}}


def amazon(quarters):
    cashflow = {quarter: {"Free Cash Flow": fcf} for quarter, (fcf, _) in quarters.items()}
    sales = {quarter: {"Total Revenue": revenue} for quarter, (_, revenue) in quarters.items()}
    return trailing_fcf(cashflow, sales, *AMAZON_2025)


@pytest.mark.parametrize("december", [{}, {"2026-12-31": (None, None)}, {"2026-12-31": (None, 230_000)}])
def test_a_new_quarter_without_cash_flow_leaves_the_last_twelve_months(december):
    # Its September 10-Q: 168,300 from operations less 215,192 of purchases.
    assert amazon(AMAZON | december) == (168_300 - 215_192, 797_455)


def test_an_older_year_is_not_shown_when_later_quarters_are_known():
    assert amazon({quarter: row for quarter, row in AMAZON.items() if quarter != "2026-06-30"}) is None


def test_a_full_year_replaces_the_twelve_months_before_it():
    # The 10-K is in, but Yahoo has no cash flow for December on its own yet: September's 12 months are older.
    year = {"2026-12-31": {"Free Cash Flow": -50_000}}, {"2026-12-31": {"Total Revenue": 800_000}}
    cashflow = {quarter: {"Free Cash Flow": fcf} for quarter, (fcf, _) in AMAZON.items()}
    sales = {quarter: {"Total Revenue": revenue} for quarter, (_, revenue) in AMAZON.items()}
    assert trailing_fcf(cashflow, sales, *year) == (-50_000, 800_000)


@pytest.mark.parametrize("today, shown", [(date(2027, 6, 30), True), (date(2027, 7, 31), False)])
def test_a_year_is_shown_for_18_months(set_today, today, shown):
    set_today(today)
    assert (amazon({}) is not None) is shown
    assert (_extract_trailing_fcf(AMAZON_2025[0] | {"2026-12-31": {}})[0] is not None) is shown


def test_53_week_quarter_dates_are_valid_ttm():
    periods = ["2026-07-04", "2026-03-28", "2025-12-27", "2025-09-27"]
    assert trailing_fcf({p: {"Free Cash Flow": 10} for p in periods},
                        {p: {"Total Revenue": 100} for p in periods}, {}, {}) == (40, 400)
