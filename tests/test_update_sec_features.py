"""Companyfacts refresh decisions."""
from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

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
