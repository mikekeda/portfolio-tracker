"""Regression coverage for the redesigned Wisesheets P/E page."""

import json
import unittest
from contextlib import nullcontext
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from models import HoldingDaily, Instrument, InstrumentYahoo, PricesDaily
from scripts import scrape_wisesheets_pe as scraper
from test_update_data_postgres import run_in_database

ONE_PERIOD_POINT = {"stock_price": None, "ttm_eps": None, "pe_ratio": 21.0}
MACROTRENDS_POINT = {"stock_price": 40.0, "ttm_eps": 2.0, "pe_ratio": 20.0}
QUARTER_ENDS = ["2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30"]


def page(quarterly, symbol="TEST"):
    data = {"keyMetricsQuarterly": quarterly, "keyMetricsAnnual": [{"date": "2025-09-27", "peRatio": 38.5}]}
    payload = {"props": {"pageProps": {"symbol": symbol, "data": data}}}
    return f'<script id="__NEXT_DATA__" type="application/json">{json.dumps(payload)}</script>'


def closes(prices):
    return [(date.fromisoformat(day), price) for day, price in prices.items()]


def annualised(eps, prices, periods=4):
    """What the page shows: each period's price over that period's EPS alone, times the periods in a year."""
    return {day: prices[day] / (eps[day] * periods) for day in eps}


class WisesheetsPETests(unittest.TestCase):
    def test_reads_quarterly_ratios_at_actual_fiscal_dates(self):
        html = page(
            [
                {"date": "2026-09-26", "peRatio": 40.41113744},
                {"date": "2026-06-27", "peRatio": 34.94827586},
                {"date": "2026-03-28", "peRatio": -8.3},
                {"date": "2025-12-27", "peRatio": None},
                {"date": "2025-09-27", "peRatio": 0},
            ]
        )
        # A loss-making quarter still counts towards its year; an empty or zero one is unknown.
        self.assertEqual(
            scraper.parse_pe_data(html, "TEST"),
            ({"2026-09-26": 40.41113744, "2026-06-27": 34.94827586, "2026-03-28": -8.3}, {"2025-09-27": 38.5}),
        )

    def test_missing_quarterly_series_is_not_no_coverage(self):
        with self.assertRaisesRegex(ValueError, "missing its embedded data"):
            scraper.parse_pe_data("<html>Service unavailable</html>", "TEST")
        with self.assertRaisesRegex(ValueError, "unexpected structure"):
            scraper.parse_pe_data(page([]).replace("keyMetricsQuarterly", "moved"), "TEST")
        self.assertEqual(scraper.parse_pe_data(page([]), "TEST")[0], {})

    def test_rejects_page_for_different_ticker(self):
        with self.assertRaisesRegex(ValueError, "different ticker"):
            scraper.parse_pe_data(page([], symbol="OTHER"), "TEST")

    def test_total_failure_is_visible_to_celery_and_preserves_history(self):
        row = SimpleNamespace(instrument=SimpleNamespace(yahoo_symbol="TEST"))
        session = Mock()
        session.scalar.return_value = 1
        session.execute.return_value.scalars.return_value.all.side_effect = [[row], []]
        with (
            patch.object(scraper, "get_session", return_value=nullcontext(session)),
            patch.object(scraper, "fetch_pe_data", side_effect=ValueError("layout changed")),
            patch.object(scraper, "sleep"),
            self.assertLogs(scraper.logger, level="ERROR"),
            self.assertRaisesRegex(RuntimeError, "updated no instruments"),
        ):
            scraper.update_pe_data(limit=1, onboard_limit=0)
        session.commit.assert_not_called()
        session.rollback.assert_called_once()


@pytest.mark.parametrize(
    "ratios, prices, year_end, published",
    [
        # Uber 2025: a one-off tax gain falls in the September quarter, so no quarter times four is near the year.
        (
            {
                "2024-12-31": 4.6116,
                "2025-03-31": 21.4294,
                "2025-06-30": 35.8846,
                "2025-09-30": 7.702,
                "2025-12-31": 145.9107,
            },
            {"2024-12-31": 60.32, "2025-03-31": 72.86, "2025-06-30": 93.3, "2025-09-30": 97.97, "2025-12-31": 81.71},
            "2025-12-31",
            16.952,
        ),
        # Costco's year ends in a 16-week quarter after three of 12 weeks; 31 August 2025 was a Sunday.
        (
            {
                "2025-08-31": 40.1071,
                "2025-11-23": 49.1197,
                "2026-02-15": 55.5939,
                "2026-05-10": 50.5805,
                "2026-08-30": 34.9589,
            },
            {
                "2025-08-29": 943.32,
                "2025-11-21": 899.01,
                "2026-02-13": 1018.48,
                "2026-05-08": 1008.79,
                "2026-08-28": 945.47,
            },
            "2026-08-30",
            45.423,
        ),
        # BAE Systems reports twice a year.
        (
            {"2024-12-31": 17.4015, "2025-06-30": 29.4766, "2025-12-31": 23.8056},
            {"2024-12-31": 1148.5, "2025-06-30": 1886.5, "2025-12-31": 1714.0},
            "2025-12-31",
            24.841,
        ),
    ],
    ids=["uber", "costco", "bae"],
)
def test_twelve_month_pe_agrees_with_the_published_annual_figure(ratios, prices, year_end, published):
    points = scraper.trailing_pe_points(ratios, {}, closes(prices))
    assert points[year_end]["pe_ratio"] == pytest.approx(published, rel=0.02)


def test_twelve_month_pe_is_the_price_over_the_last_four_quarters():
    prices = dict(zip(QUARTER_ENDS, [100, 100, 100, 100, 150]))
    ratios = annualised(dict(zip(QUARTER_ENDS, [9, 1, 2, 3, 4])), prices)
    # 1 + 2 + 3 + 4 = 10 a share, and the price is 150. The older points lack four quarters behind them.
    assert scraper.trailing_pe_points(ratios, {}, closes(prices)) == {
        "2026-06-30": {"stock_price": 150, "ttm_eps": pytest.approx(10), "pe_ratio": pytest.approx(15)}
    }


def test_a_loss_making_quarter_lowers_the_year():
    prices = dict.fromkeys(QUARTER_ENDS, 100)
    ratios = annualised(dict(zip(QUARTER_ENDS, [9, 2, 2, -1, 2])), prices)
    assert scraper.trailing_pe_points(ratios, {}, closes(prices))["2026-06-30"]["pe_ratio"] == pytest.approx(
        20
    )  # 100 / 5


@pytest.mark.parametrize(
    "eps",
    [
        dict(zip(QUARTER_ENDS, [9, 1, 1, -5, 1])),  # the year as a whole is a loss
        {day: 1 for day in QUARTER_ENDS if day != "2025-12-31"},  # one quarter unknown
    ],
    ids=["loss", "gap"],
)
def test_no_pe_without_four_quarters_of_profit(eps):
    prices = dict.fromkeys(QUARTER_ENDS, 100)
    assert scraper.trailing_pe_points(annualised(eps, prices), {}, closes(prices)) == {}


def test_no_pe_when_the_price_history_has_a_hole():
    prices = dict.fromkeys(QUARTER_ENDS, 100)
    ratios = annualised(dict.fromkeys(QUARTER_ENDS, 1), prices)
    known = {day: price for day, price in prices.items() if day != "2025-12-31"}
    assert scraper.trailing_pe_points(ratios, {}, closes(known)) == {}


def test_no_pe_from_a_close_weeks_before_the_period_end():
    prices = dict.fromkeys(QUARTER_ENDS, 100)
    ratios = annualised(dict.fromkeys(QUARTER_ENDS, 1), prices)
    suspended = {day: price for day, price in prices.items() if day != "2026-06-30"} | {"2026-06-10": 100}
    assert scraper.trailing_pe_points(ratios, {}, closes(suspended)) == {}


def test_no_pe_when_two_halves_cancel_out():
    # CHRT.L: 38p earned in one half and lost in the next leave a rounding residue, not a profit.
    days = ["2025-10-31", "2026-04-30", "2026-10-31"]
    prices = dict.fromkeys(days, 1420.0)
    ratios = {day: 1420.0 / (eps * 2) for day, eps in zip(days, [30.1, 38.000000000000007, -38.0])}
    assert "2026-10-31" not in scraper.trailing_pe_points(ratios, {}, closes(prices))


def test_no_pe_for_a_year_with_an_extra_month():
    # A year end moved from June to July: five months of trading must not pass for four quarters.
    days = ["2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31", "2026-07-31"]
    prices = dict.fromkeys(days, 100)
    assert scraper.trailing_pe_points(annualised(dict.fromkeys(days, 1), prices), {}, closes(prices)) == {}


def test_a_quarter_that_contradicts_the_annual_pe_is_not_used():
    # NatWest 2025: the September ratio implies 40p in one quarter, when the bank reported 67.4p for the year.
    ratios = {
        "2023-12-31": 6.0,
        "2024-03-31": 6.0,
        "2024-06-30": 6.0,
        "2024-09-30": 6.1411,
        "2024-12-31": 6.7017,
        "2025-03-31": 7.0594,
        "2025-06-30": 8.5233,
        "2025-09-30": 3.26,
        "2025-12-31": 9.5853,
        "2026-03-31": 7.6833,
    }
    prices = {
        "2023-12-29": 219.4,
        "2024-03-28": 265.5,
        "2024-06-28": 311.8,
        "2024-09-30": 343.9,
        "2024-12-31": 402.1,
        "2025-03-31": 451.8,
        "2025-06-30": 511.4,
        "2025-09-30": 521.6,
        "2025-12-31": 651.8,
        "2026-03-31": 553.2,
    }
    unchecked = scraper.trailing_pe_points(ratios, {}, closes(prices))
    assert 651.8 / unchecked["2025-12-31"]["pe_ratio"] == pytest.approx(88, abs=1)  # against 67.4 reported

    # 2024 agrees with its annual figure within 2% and stays; every year touching the bad one goes.
    assert list(scraper.trailing_pe_points(ratios, {"2024-12-31": 7.5868, "2025-12-31": 9.5853}, closes(prices))) == [
        "2024-12-31"
    ]


def test_a_profit_that_was_a_loss_for_the_year_is_not_used():
    prices = dict.fromkeys(QUARTER_ENDS, 100)
    ratios = annualised(dict.fromkeys(QUARTER_ENDS, 1), prices)
    assert scraper.trailing_pe_points(ratios, {"2026-06-30": -25.0}, closes(prices)) == {}


def test_merge_replaces_what_the_page_covers_and_keeps_older_twelve_month_history():
    def point(pe):
        return {"stock_price": 60.0, "ttm_eps": 60.0 / pe, "pe_ratio": pe}

    existing = {
        "2015-12-31": MACROTRENDS_POINT,
        "2016-03-31": ONE_PERIOD_POINT,
        "2026-03-28": point(25.0),  # the page no longer supports this one
        "2026-06-27": point(28.0),
        "2026-12-31": ONE_PERIOD_POINT,
    }
    new = {"2026-06-27": point(29.0), "2026-09-26": point(30.0)}
    merged = scraper.merge_pe_history(existing, new, since="2017-01-31")
    assert merged == {"2015-12-31": MACROTRENDS_POINT, **new}
    assert scraper.merge_pe_history(merged, new, since="2017-01-31") == merged


def test_every_stock_is_refreshed_once_per_cycle_even_if_its_history_never_advances(monkeypatch):
    stocks = range(1, 24)
    visited = []

    def nothing_new(http, ticker):
        visited.append(ticker)
        return {}, {}

    monkeypatch.setattr(scraper, "sleep", lambda seconds: None)
    monkeypatch.setattr(scraper, "fetch_pe_data", nothing_new)

    def check(engine):
        with Session(engine) as session:
            for id_ in stocks:
                session.add(
                    Instrument(
                        id=id_,
                        t212_code=f"S{id_}_US_EQ",
                        yahoo_symbol=f"S{id_}",
                        name="",
                        currency="USD",
                        created_at=datetime(2026, 1, 1),
                        updated_at=datetime(2026, 1, 1),
                    )
                )
                session.flush()
                # Two stocks still hold a year-end forecast, which used to put them behind everyone else for good.
                newest = "2026-12-31" if id_ < 3 else "2025-12-31"
                session.add(
                    InstrumentYahoo(
                        instrument_id=id_,
                        info={"quoteType": "EQUITY"},
                        news=[],
                        pes={newest: ONE_PERIOD_POINT},
                        updated_at=datetime(2026, 1, 1),
                        **{
                            key: {}
                            for key in (
                                "cashflow",
                                "balance_sheet",
                                "income_stmt",
                                "earnings",
                                "recommendations",
                                "analyst_price_targets",
                                "splits",
                            )
                        },
                    )
                )
            session.commit()
        monkeypatch.setattr(scraper, "get_session", lambda: Session(engine))
        for night in range(3):  # 23 stocks at about 10 a night

            class Clock(datetime):
                @classmethod
                def now(cls, tz=None):
                    return cls(2026, 12, 28, 2, tzinfo=tz) + timedelta(days=night)

            monkeypatch.setattr(scraper, "datetime", Clock)
            before = len(visited)
            scraper.update_pe_data(limit=10, onboard_limit=0)
            assert 1 <= len(visited) - before <= 10

        nightly = list(visited)
        visited.clear()
        with Session(engine) as session:
            session.add(
                HoldingDaily(
                    instrument_id=20,
                    date=date(2026, 12, 28),
                    quantity=1,
                    avg_price=1,
                    current_price=1,
                    ppl=0,
                    updated_at=datetime(2026, 12, 28),
                )
            )
            session.commit()
        scraper.update_pe_data(limit=None, onboard_limit=0)
        assert sorted(visited) == sorted(nightly) == sorted(f"S{id_}" for id_ in stocks)
        assert visited[0] == "S20"  # held

    run_in_database(check)


def test_refresh_stores_twelve_month_points_built_from_our_own_closes(monkeypatch):
    prices = dict(zip(QUARTER_ENDS, [100.0, 100.0, 100.0, 100.0, 150.0]))
    ratios = annualised(dict(zip(QUARTER_ENDS, [9, 1, 2, 3, 4])), prices)
    monkeypatch.setattr(scraper, "sleep", lambda seconds: None)
    monkeypatch.setattr(scraper, "fetch_pe_data", lambda http, ticker: (ratios, {}))

    def check(engine):
        with Session(engine) as session:
            session.add(
                Instrument(
                    id=1,
                    t212_code="S_US_EQ",
                    yahoo_symbol="S",
                    name="",
                    currency="USD",
                    created_at=datetime(2026, 1, 1),
                    updated_at=datetime(2026, 1, 1),
                )
            )
            session.flush()
            session.add(
                InstrumentYahoo(
                    instrument_id=1,
                    info={"quoteType": "EQUITY"},
                    news=[],
                    updated_at=datetime(2026, 1, 1),
                    pes={"2025-12-31": ONE_PERIOD_POINT, "2024-12-31": MACROTRENDS_POINT},
                    **{
                        key: {}
                        for key in (
                            "cashflow",
                            "balance_sheet",
                            "income_stmt",
                            "earnings",
                            "recommendations",
                            "analyst_price_targets",
                            "splits",
                        )
                    },
                )
            )
            session.add_all(
                PricesDaily(
                    symbol="S",
                    date=date.fromisoformat(day),
                    open_price=1,
                    high_price=1,
                    low_price=1,
                    close_price=close,
                    adj_close_price=1,
                    volume=1,
                    updated_at=datetime(2026, 1, 1),
                )
                for day, close in prices.items()
            )
            session.commit()
        monkeypatch.setattr(scraper, "get_session", lambda: Session(engine))
        scraper.update_pe_data(limit=None, onboard_limit=0)
        with Session(engine) as session:
            stored = session.scalar(select(InstrumentYahoo.pes))
        assert stored == {
            "2024-12-31": MACROTRENDS_POINT,
            "2026-06-30": {"stock_price": 150, "ttm_eps": pytest.approx(10), "pe_ratio": pytest.approx(15)},
        }

    run_in_database(check)


if __name__ == "__main__":
    unittest.main()
