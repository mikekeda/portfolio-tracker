"""Companyfacts refresh decisions, and quarters filled from filings."""

from contextlib import nullcontext
from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.utils.sec_companyfacts import quarterly_amounts
from scripts import update_sec_features as module


@pytest.mark.parametrize("cik, expected", [("1805385", False), ("2043699", True)])
def test_corrected_cik_refetches_fresh_companyfacts(cik, expected):
    session = Mock()
    session.get.return_value = SimpleNamespace(cik="0001805385", fetched_at=datetime.now())
    session.execute.return_value.scalar.return_value = None
    assert module._should_fetch(session, 4509, cik, force=False) is expected


def annual_facts(profits):
    """SEC facts with 1,000 of assets and 500 of revenue in each year, filed in the February after it."""

    def point(year, value, **start):
        return {"end": f"{year}-12-31", "val": value, "form": "10-K", "filed": f"{year + 1}-02-15", "fp": "FY", **start}

    years = {year: {"start": f"{year}-01-01"} for year in (2022, 2023, 2024, 2025)}
    concepts = {
        "Assets": [point(year, 1000) for year in years],
        "Revenues": [point(year, 500, **start) for year, start in years.items()],
        "NetIncomeLoss": [point(year, profit, **years[year]) for year, profit in profits.items()],
    }
    return {"facts": {"us-gaap": {name: {"units": {"USD": points}} for name, points in concepts.items()}}}


def test_a_filer_that_stops_tagging_net_income_has_no_score():
    def score(profits, as_of=date(2026, 6, 30)):
        return module._f_score_split_safe(annual_facts(profits), None, as_of=as_of)

    # A profit, and a better return on the same assets.
    assert score({2022: 40, 2023: 50, 2024: 60, 2025: 70}) == 2
    assert score({2022: 40, 2023: 50}) is None
    # On a past day, the years filed by then are the current ones.
    assert score({2022: 40, 2023: 50}, as_of=date(2024, 6, 30)) == 2


def filings(**lines):
    """SEC facts from each line's (first day, last day, amount, day filed)."""

    def points(amounts):
        return [
            {"start": start, "end": end, "val": amount, "filed": filed, "form": "10-Q"}
            for start, end, amount, filed in amounts
        ]

    return {"facts": {"us-gaap": {line: {"units": {"USD": points(amounts)}} for line, amounts in lines.items()}}}


def yahoo(cashflow, income):
    return SimpleNamespace(quarterly_cashflow=cashflow, quarterly_income_stmt=income)


def year_to_date(year, amounts):
    """Amounts filed for the year so far, a month after each quarter of a calendar year."""
    ends = (f"{year}-03-31", f"{year}-06-30", f"{year}-09-30", f"{year}-12-31")
    days = (f"{year}-04-30", f"{year}-07-31", f"{year}-10-30", f"{year + 1}-02-06")
    return [(f"{year}-01-01", end, amount, filed) for end, amount, filed in zip(ends, amounts, days)]


# Amazon's 10-Qs and 10-K, in millions. Its spending is not filed as "property, plant and equipment".
AMAZON = filings(
    NetCashProvidedByUsedInOperatingActivities=year_to_date(2025, (17_015, 49_530, 85_055, 139_514))
    + year_to_date(2026, (26_032, 71_419, 113_841)),
    PaymentsToAcquireProductiveAssets=year_to_date(2025, (25_019, 57_202, 92_297, 131_819))
    + year_to_date(2026, (44_203, 98_411, 175_670)),
    Revenues=year_to_date(2025, (155_667, 323_369, 503_538, 716_924)) + year_to_date(2026, (181_519, 382_125, 584_069)),
)


def amazon_with_gaps():
    """Yahoo without December and June, and an older quarter that is no longer needed."""
    cash = {"Operating Cash Flow": None, "Capital Expenditure": None}
    return yahoo(
        {
            "2026-09-30": {"Operating Cash Flow": 42_422, "Capital Expenditure": -77_259},
            "2026-06-30": dict(cash),
            "2026-03-31": {"Operating Cash Flow": 26_032, "Capital Expenditure": -44_203},
            "2025-09-30": {"Operating Cash Flow": 35_525, "Capital Expenditure": -35_095},
            "2025-06-30": dict(cash),
        },
        {
            "2026-09-30": {"Total Revenue": 201_944},
            "2026-06-30": {"Total Revenue": None, "Net Income": 1},
            "2026-03-31": {"Total Revenue": 181_519},
            "2025-12-31": {"Total Revenue": None},
            "2025-09-30": {"Total Revenue": 180_169},
            "2025-06-30": {},
        },
    )


def test_missing_quarters_are_what_the_filings_add_to_the_year_so_far():
    row = amazon_with_gaps()
    module.fill_missing_quarters(row, AMAZON)
    # The year less its first nine months, and the half-year less its first quarter.
    assert row.quarterly_cashflow["2025-12-31"] == {
        "Operating Cash Flow": 139_514 - 85_055,
        "Capital Expenditure": 92_297 - 131_819,
    }
    assert row.quarterly_cashflow["2026-06-30"] == {
        "Operating Cash Flow": 71_419 - 26_032,
        "Capital Expenditure": 44_203 - 98_411,
    }
    assert row.quarterly_income_stmt["2025-12-31"] == {"Total Revenue": 213_386}
    assert row.quarterly_income_stmt["2026-06-30"] == {"Total Revenue": 200_606, "Net Income": 1}
    assert row.quarterly_cashflow["2025-06-30"]["Operating Cash Flow"] is None


@pytest.mark.parametrize("new_filing", [False, True])
def test_the_nightly_run_fills_gaps(monkeypatch, new_filing):
    row = amazon_with_gaps()
    stored = row.quarterly_cashflow
    facts = SimpleNamespace(cik="0001018724", fetched_at=datetime.now(), facts=AMAZON, roic_as_restated=[1])
    session = Mock()
    session.execute.return_value.all.return_value = [(1, "AMZN", "1018724")]
    session.execute.return_value.scalar.return_value = None
    session.get.side_effect = lambda model, _: {"SecCompanyFacts": facts, "InstrumentYahoo": row}[model.__name__]
    row.splits = {}
    monkeypatch.setattr(module, "get_session", lambda: nullcontext(session))
    monkeypatch.setattr(module, "_should_fetch", lambda *_: new_filing)
    monkeypatch.setattr(module, "rate_limited_get", lambda _: AMAZON)
    monkeypatch.setattr(module, "backfill_instrument", lambda *_: 0)
    module.update_sec_features()
    assert row.quarterly_cashflow["2026-06-30"]["Operating Cash Flow"] == 45_387
    # SQLAlchemy saves a JSON column only when it is replaced, not when it is changed in place.
    assert row.quarterly_cashflow is not stored
    session.commit.assert_called()


def test_a_line_that_differs_from_yahoo_is_not_used():
    # Boston Scientific: Yahoo counts more than the equipment line, 256 against 181 for September 2025.
    cash = {"2025-09-30": (1_343, -256), "2025-12-31": (1_364, -425), "2026-03-31": (348, -177)}
    row = yahoo(
        {end: {"Operating Cash Flow": ocf, "Capital Expenditure": capex} for end, (ocf, capex) in cash.items()},
        {"2026-06-30": {}, "2026-09-30": {}},
    )
    module.fill_missing_quarters(
        row,
        filings(
            NetCashProvidedByUsedInOperatingActivities=year_to_date(2025, (541, 1_827, 3_170, 4_534))
            + year_to_date(2026, (348, 1_822, 2_870)),
            PaymentsToAcquirePropertyPlantAndEquipment=year_to_date(2025, (187, 344, 525, 876))
            + year_to_date(2026, (177, 372, 552)),
        ),
    )
    assert row.quarterly_cashflow["2026-06-30"] == {"Operating Cash Flow": 1_474}
    assert row.quarterly_cashflow["2026-09-30"] == {"Operating Cash Flow": 1_048}


def test_a_52_week_quarter_is_found_under_yahoos_month_end():
    # Broadcom's year ended on Sunday 1 November 2026; Yahoo calls that quarter 31 October.
    row = yahoo(
        {"2026-07-31": {"Operating Cash Flow": 14_197}, "2026-04-30": {"Operating Cash Flow": 10_493}},
        {"2026-10-31": {}},
    )
    module.fill_missing_quarters(
        row,
        filings(
            NetCashProvidedByUsedInOperatingActivities=[
                ("2025-11-03", "2026-02-01", 8_260, "2026-03-11"),
                ("2025-11-03", "2026-05-03", 18_753, "2026-06-09"),
                ("2025-11-03", "2026-08-02", 32_950, "2026-09-10"),
                ("2025-11-03", "2026-11-01", 47_239, "2026-12-16"),
            ]
        ),
    )
    assert row.quarterly_cashflow["2026-10-31"] == {"Operating Cash Flow": 14_289}


@pytest.mark.parametrize(
    "known, filled",
    [
        # Nine months of 300, later restated to 250 without a business that was sold: the year still includes it.
        ({"2025-09-30": 100, "2025-06-30": 100.5}, {"2025-12-31": 100}),
        # One quarter that agrees can be chance.
        ({"2025-09-30": 100}, {}),
    ],
)
def test_a_quarter_comes_from_first_filings_that_agree_twice(known, filled):
    row = yahoo(
        {end: {"Operating Cash Flow": amount} for end, amount in known.items()}, {"2025-12-31": {}, "2025-06-30": {}}
    )
    facts = filings(
        NetCashProvidedByUsedInOperatingActivities=[
            *year_to_date(2025, (100, 200, 300, 400)),
            ("2025-01-01", "2025-09-30", 250, "2026-10-30"),
        ]
    )
    # The same year in another currency is a different line.
    facts["facts"]["us-gaap"]["NetCashProvidedByUsedInOperatingActivities"]["units"]["EUR"] = [
        {"start": "2025-01-01", "end": "2025-12-31", "val": 340, "filed": "2026-01-31", "form": "10-K"}
    ]
    module.fill_missing_quarters(row, facts)
    assert {end: cash["Operating Cash Flow"] for end, cash in row.quarterly_cashflow.items()} == known | filled


def test_a_quarter_yahoo_has_under_another_month_is_not_added_twice():
    # Costco's 12-week quarters end on 15 February and 10 May 2026; Yahoo dates them 28 February and 31 May.
    sales = {"2025-11-30": 67_307, "2026-02-28": 69_597, "2026-05-31": 70_527, "2026-11-30": 75_767}
    income = {end: {"Total Revenue": amount} for end, amount in sales.items()}
    row = yahoo({}, dict(income))
    module.fill_missing_quarters(
        row,
        filings(
            Revenues=[
                ("2025-09-01", "2025-11-23", 67_307, "2025-12-17"),
                ("2025-09-01", "2026-02-15", 136_904, "2026-03-11"),
                ("2025-09-01", "2026-05-10", 207_431, "2026-06-03"),
                ("2026-08-31", "2026-11-22", 75_767, "2026-12-16"),
            ]
        ),
    )
    assert row.quarterly_income_stmt == income


def test_a_half_year_is_not_a_quarter():
    facts = filings(
        Revenues=[("2025-01-01", "2025-06-30", 200, "2025-07-31"), ("2025-01-01", "2025-12-31", 400, "2026-02-06")]
    )
    assert quarterly_amounts(facts, "us-gaap", "Revenues") == {}
