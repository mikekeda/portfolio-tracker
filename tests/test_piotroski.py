from datetime import date

import pytest

from backend.utils.piotroski import get_piotroski_f_score


def passed_of_known(result):
    return result["score"], sum(passed is not None for passed in result["details"].values())


def test_piotroski_uses_alias_for_both_cashflow_checks():
    income = {d: {"Net Income": 50, "Total Revenue": 300, "Gross Profit": 100} for d in ["2025-12-31", "2024-12-31"]}
    bs = {
        d: {
            "Total Assets": 500,
            "Current Assets": 150,
            "Current Liabilities": 100,
            "Long Term Debt": 50,
            "Ordinary Shares Number": 100,
        }
        for d in income
    }
    cf = {"2025-12-31": {"Cash Flow From Continuing Operating Activities": 120}}
    result = get_piotroski_f_score(cf, bs, income)
    assert passed_of_known(result)[1] == 9
    assert result["details"]["Operating cash flow > 0"]
    assert result["details"]["OCF > net income (quality)"]


# Broadcom's annual reports, in millions of dollars and shares.
AVGO_INCOME = {
    "2024-10-31": {"Net Income": 5895, "Total Revenue": 51574, "Gross Profit": 32509},
    "2025-10-31": {"Net Income": 23126, "Total Revenue": 63887, "Gross Profit": 43294},
}
AVGO_BALANCE = {
    "2024-10-31": {
        "Total Assets": 165645,
        "Current Assets": 19595,
        "Current Liabilities": 16697,
        "Long Term Debt": 66282,
        "Ordinary Shares Number": 4686,
    },
    "2025-10-31": {
        "Total Assets": 171092,
        "Current Assets": 31573,
        "Current Liabilities": 18514,
        "Long Term Debt": 61984,
        "Ordinary Shares Number": 4741,
    },
}
AVGO_CASHFLOW = {"2024-10-31": {"Operating Cash Flow": 19962}, "2025-10-31": {"Operating Cash Flow": 27537}}
# All Yahoo had for the year to October 2026 three weeks after the results.
AVGO_HALF_FILLED = {"Total Revenue": 106531, "Diluted EPS": 9.31, "Net Income": None}


@pytest.mark.parametrize(
    "income, balance, cashflow",
    [
        ({}, {}, {}),
        ({"2026-10-31": AVGO_HALF_FILLED}, {}, {}),
        ({"2026-10-31": AVGO_HALF_FILLED}, {"2026-10-31": {"Ordinary Shares Number": 4784}}, {}),
        ({"2026-10-31": AVGO_HALF_FILLED}, {"2026-10-31": {"Total Assets": 203200}}, {}),
        ({"2026-10-31": {"Net Income": 45500}}, {"2026-10-31": {"Total Assets": None}}, {}),
        ({}, {"2026-10-31": {"Total Assets": 203200}}, {}),
        ({}, {}, {"2026-10-31": {"Operating Cash Flow": -1}}),
    ],
    ids=[
        "full-years-only",
        "income",
        "no-profit-or-assets",
        "no-profit",
        "no-assets",
        "balance-first",
        "cash-flow-first",
    ],
)
def test_a_half_filled_new_year_does_not_change_the_score(income, balance, cashflow):
    result = get_piotroski_f_score(AVGO_CASHFLOW | cashflow, AVGO_BALANCE | balance, AVGO_INCOME | income)
    # Everything improved in 2025 except the share count, up from 4,686m to 4,741m.
    assert passed_of_known(result) == (8, 9)
    assert [label for label, passed in result["details"].items() if not passed] == ["No net share issuance"]
    assert result["years"] == ["2025-10-31", "2024-10-31"]


def test_a_new_year_counts_once_profit_and_assets_are_in():
    result = get_piotroski_f_score(
        AVGO_CASHFLOW,
        AVGO_BALANCE | {"2026-10-31": {"Total Assets": 203200}},
        AVGO_INCOME | {"2026-10-31": {"Net Income": -100, "Total Revenue": 106531}},
    )
    assert result["years"] == ["2026-10-31", "2025-10-31"]
    # A loss fails two checks, revenue per dollar of assets rose, and nothing else is known yet.
    assert passed_of_known(result) == (1, 3)
    assert result["details"]["Operating cash flow > 0"] is None


def test_checks_a_bank_cannot_be_given_are_unknown_not_failed():
    # Lloyds, in millions: no revenue, gross profit, long-term debt or current items in its statements.
    income = {"2024-12-31": {"Net Income": 4421}, "2025-12-31": {"Net Income": 4659}}
    balance = {
        "2024-12-31": {"Total Assets": 906697, "Ordinary Shares Number": 60491},
        "2025-12-31": {"Total Assets": 944072, "Ordinary Shares Number": 58760},
    }
    result = get_piotroski_f_score({"2025-12-31": {"Operating Cash Flow": 5701}}, balance, income)
    assert passed_of_known(result) == (5, 5)
    assert [label for label, passed in result["details"].items() if passed is None] == [
        "Long-term debt / assets decreasing",
        "Current ratio increasing YoY",
        "Gross margin increasing YoY",
        "Asset turnover increasing YoY",
    ]


# One year unchanged from the next, except as each case says.
YEAR_INCOME = {"Net Income": 50, "Total Revenue": 300}
YEAR_BALANCE = {"Total Assets": 500, "Long Term Debt": 100, "Ordinary Shares Number": 100}


@pytest.mark.parametrize(
    "check, income, balance, passes",
    [
        ("Net income > 0", {"Net Income": 0}, {}, False),
        ("No net share issuance", {}, {}, True),
        # Debt grows from 100 to 110, but falls from 20% to 11% of assets.
        ("Long-term debt / assets decreasing", {}, {"Total Assets": 1000, "Long Term Debt": 110}, True),
        # Profit grows from 50 to 60, but falls from 10% to 6% of assets.
        ("ROA increasing YoY", {"Net Income": 60}, {"Total Assets": 1000}, False),
    ],
)
def test_checks_at_their_edge(check, income, balance, passes):
    result = get_piotroski_f_score(
        None,
        {"2024-12-31": YEAR_BALANCE, "2025-12-31": YEAR_BALANCE | balance},
        {"2024-12-31": YEAR_INCOME, "2025-12-31": YEAR_INCOME | income},
    )
    assert result["details"][check] is passes


@pytest.mark.parametrize(
    "earlier, later, scored",
    [
        # Broadcom's 53-week 2024 ended on 3 November, 371 days after its 2023.
        ("2023-10-29", "2024-11-03", True),
        # Red Cat moved its year end; Yahoo has no profit for the eight months in between.
        ("2024-04-30", "2025-12-31", False),
    ],
    ids=["53-weeks", "months-missing"],
)
def test_only_years_in_a_row_are_compared(earlier, later, scored):
    income, balance = {earlier: YEAR_INCOME, later: YEAR_INCOME}, {earlier: YEAR_BALANCE, later: YEAR_BALANCE}
    result = get_piotroski_f_score(None, balance, income, as_of=date(2025, 12, 31))
    assert (result is not None) is scored


@pytest.mark.parametrize("today, scored", [(date(2027, 4, 30), True), (date(2027, 5, 31), False)])
def test_a_year_is_scored_for_18_months(set_today, today, scored):
    set_today(today)
    result = get_piotroski_f_score(AVGO_CASHFLOW, AVGO_BALANCE, AVGO_INCOME | {"2026-10-31": AVGO_HALF_FILLED})
    assert (result is not None) is scored


def test_one_full_year_cannot_be_scored():
    income = {"2025-10-31": AVGO_INCOME["2025-10-31"], "2026-10-31": AVGO_HALF_FILLED}
    assert get_piotroski_f_score(AVGO_CASHFLOW, AVGO_BALANCE, income) is None
    assert get_piotroski_f_score(None, None, None) is None
