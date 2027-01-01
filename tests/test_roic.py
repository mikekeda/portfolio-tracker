"""Annual ROIC: after-tax operating profit over the capital invested in the business, worked by hand."""

from datetime import date

import pytest

from backend.utils.roic import get_roic, get_roic_history, roic_year


def income(operating, pretax=None, tax=None):
    """Fields Yahoo leaves out stay out."""
    return {"Operating Income": operating} | {
        name: value for name, value in {"Pretax Income": pretax, "Tax Provision": tax}.items() if value is not None
    }


def balance(assets, current_liabilities, cash):
    return {
        "Total Assets": assets,
        "Current Liabilities": current_liabilities,
        "Cash And Cash Equivalents": cash,
    }


CAPITAL_1000 = balance(1250, 200, 50)
PROFIT_200_TAXED_20 = income(200, pretax=200, tax=40)


def roic(balance_sheet, income_statement, info=None):
    return get_roic(info or {}, {"2025-12-31": balance_sheet}, {"2025-12-31": income_statement})


def test_after_tax_operating_profit_over_invested_capital():
    # 200 less 20% tax is 160, on 1,250 of assets less 200 of current liabilities and 50 of cash.
    assert roic(CAPITAL_1000, PROFIT_200_TAXED_20) == pytest.approx(16)


def test_borrowing_does_not_flatter_roic():
    # The same business with 500 of its capital borrowed at 4%: profit after interest and tax is 144.
    # Return on equity jumps from 16% to 144 / 500 = 29%; return on invested capital must not move.
    assert roic(CAPITAL_1000, income(200, pretax=180, tax=36)) == pytest.approx(16)


@pytest.mark.parametrize(
    "sheet",
    [
        {"Total Debt": 400, "Stockholders Equity": 650, "Cash And Cash Equivalents": 50},
        {"Long Term Debt": 300, "Current Debt": 100, "Stockholders Equity": 650, "Cash And Cash Equivalents": 50},
        # Yahoo stores absent lines as null, and banks report no current liabilities.
        {"Total Assets": 99999, "Long Term Debt": 400, "Current Debt": None, "Stockholders Equity": 600},
        {"Total Assets": 1200, "Current Liabilities": 200},
    ],
    ids=["total-debt", "debt-by-term", "bank", "no-cash-line"],
)
def test_capital_of_1000_is_read_from_each_balance_sheet_layout(sheet):
    assert roic(sheet, PROFIT_200_TAXED_20) == pytest.approx(16)


@pytest.mark.parametrize(
    "pretax, tax, expected",
    [
        (None, None, 15),  # no tax data: the 25% default
        (200, -30, 15),  # a tax credit is not a negative rate
        (-50, 10, 15),  # nor is tax paid in a loss-making year
        (100, 90, 10),  # a one-off 90% charge is capped at half
    ],
)
def test_unusual_tax_does_not_distort_roic(pretax, tax, expected):
    assert roic(CAPITAL_1000, income(200, pretax, tax)) == pytest.approx(expected)


# Yahoo's own totals, which would give a different answer from the statements above.
SUMMARY = {"totalDebt": 400, "debtToEquity": 50, "totalCash": 200, "ebitda": 900}


def test_statements_win_over_yahoos_summary():
    assert roic(CAPITAL_1000, PROFIT_200_TAXED_20, SUMMARY) == pytest.approx(16)


def test_roic_is_unknown_without_the_figures_it_needs():
    assert roic(CAPITAL_1000, {"Pretax Income": 200}) is None
    assert get_roic({"totalDebt": 400}) is None


@pytest.mark.parametrize(
    "profit", [PROFIT_200_TAXED_20, {"Pretax Income": 200}], ids=["profit-known", "no-profit-line"]
)
@pytest.mark.parametrize("current_liabilities", [950, 990], ids=["zero", "negative"])
def test_a_company_with_no_invested_capital_has_no_roic(current_liabilities, profit):
    # Assets of 1,000 less current liabilities and 50 of cash leave nothing to earn a return on.
    assert roic(balance(1000, current_liabilities, 50), profit, SUMMARY) is None


def test_the_latest_year_is_used_whatever_the_key_order():
    sheets = {"2023-12-31": CAPITAL_1000, "2025-12-31": CAPITAL_1000, "2024-12-31": CAPITAL_1000}
    profits = {"2024-12-31": income(100, 100, 20), "2025-12-31": PROFIT_200_TAXED_20, "2023-12-31": income(50, 50, 10)}
    assert get_roic({}, sheets, profits) == pytest.approx(16)
    assert get_roic_history(sheets, profits) == pytest.approx([16, 8, 4])


def test_statements_dated_a_few_days_apart_belong_to_the_same_year():
    sheets = {"2025-12-31": CAPITAL_1000, "2024-12-31": CAPITAL_1000}
    profits = {"2025-12-28": PROFIT_200_TAXED_20, "2024-12-29": income(100, 100, 20)}
    assert get_roic_history(sheets, profits, periods=2) == pytest.approx([16, 8])


YEARS = ("2025-12-31", "2024-12-31", "2023-12-31")


def test_two_good_years_are_not_a_three_year_record():
    sheets = dict.fromkeys(YEARS, CAPITAL_1000)
    assert get_roic_history(sheets, dict.fromkeys(YEARS[:2], PROFIT_200_TAXED_20)) == []
    assert get_roic_history(sheets, dict.fromkeys(YEARS, PROFIT_200_TAXED_20) | {YEARS[1]: {}}) == []
    assert get_roic_history(sheets, None) == get_roic_history({}, {}) == []


def test_a_new_year_without_a_balance_sheet_yet_leaves_roic_at_the_last_full_year():
    sheets = dict.fromkeys(YEARS, CAPITAL_1000) | {"2026-12-31": {"Ordinary Shares Number": 78}}
    profits = dict.fromkeys(YEARS, PROFIT_200_TAXED_20) | {"2026-12-31": {"Total Revenue": 443}}
    assert get_roic(SUMMARY, sheets, profits) == pytest.approx(16)
    assert get_roic_history(sheets, profits) == pytest.approx([16, 16, 16])


@pytest.mark.parametrize(
    "today, roic, history",
    [
        (date(2027, 6, 30), 16, [16, 16, 16]),
        # Yahoo's summary: 900 less 25% tax, on 400 of debt and 800 of equity less 200 of cash.
        (date(2027, 7, 31), 67.5, []),
    ],
)
def test_the_last_full_year_counts_for_18_months(set_today, today, roic, history):
    set_today(today)
    sheets = dict.fromkeys(YEARS, CAPITAL_1000) | {"2026-12-31": {"Ordinary Shares Number": 78}}
    profits = dict.fromkeys(YEARS, PROFIT_200_TAXED_20)
    assert get_roic(SUMMARY, sheets, profits) == pytest.approx(roic)
    assert get_roic_history(sheets, profits) == pytest.approx(history)


def test_a_gap_between_years_still_breaks_the_three_year_record():
    sheets = dict.fromkeys((*YEARS, "2022-12-31"), CAPITAL_1000) | {YEARS[1]: {"Current Liabilities": 200}}
    assert get_roic_history(sheets, dict.fromkeys(sheets, PROFIT_200_TAXED_20)) == []


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="a year without an income statement borrows the year before"
)
def test_a_missing_middle_year_is_not_filled_with_another_years_profit():
    profits = {YEARS[0]: PROFIT_200_TAXED_20, YEARS[2]: PROFIT_200_TAXED_20}
    assert get_roic_history(dict.fromkeys(YEARS, CAPITAL_1000), profits) == []


def test_the_year_shown_is_the_one_roic_covers():
    # Broadcom in December 2026: Yahoo lists the new year before its balance sheet.
    sheets = {"2025-10-31": CAPITAL_1000, "2024-10-31": CAPITAL_1000, "2026-10-31": {}}
    profits = dict.fromkeys(("2026-10-31", "2025-10-31", "2024-10-31"), PROFIT_200_TAXED_20)
    assert roic_year(sheets, profits) == "2025-10-31"
    assert roic_year(sheets | {"2026-10-31": CAPITAL_1000}, profits) == "2026-10-31"


def test_an_estimate_has_no_year():
    assert roic_year({"2025-12-31": CAPITAL_1000}, {"2025-12-31": {"Tax Provision": 5}}) is None
    assert roic_year({"2025-12-31": CAPITAL_1000}, {}) is None
    assert roic_year(None, None) is None
