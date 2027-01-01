"""The day a company's results came out, and the price change counted from it."""

import asyncio
from datetime import date, datetime
from types import SimpleNamespace

import pytest

from backend.utils.earnings_dates import announcement_date
from models import EarningsReport, Instrument, PricesDaily
from postgres_helpers import postgres_database

QUARTER_END = date(2026, 9, 30)
FOREIGN = {"report_type": "6-K"}
STAMP = datetime(2026, 12, 31)


@pytest.mark.parametrize(
    "stored, metrics, yahoo, expected",
    [
        # A press release carries its own date: Yahoo has none for Saab and a wrong one for Hensoldt.
        (QUARTER_END, {"report_type": "PR", "release_date": "2026-10-23"}, [], date(2026, 10, 23)),
        (QUARTER_END, {"report_type": "PR", "release_date": "2026-11-05"}, ["2026-10-27"], date(2026, 11, 5)),
        # UK announcements are stored under the day they were made.
        (date(2026, 11, 12), {"report_type": "RNS-TRADING"}, [], date(2026, 11, 12)),
        (date(2026, 11, 12), {"report_type": "RNS-TRADING"}, ["2027-01-20"], date(2026, 11, 12)),
        # SEC filings are stored under the quarter's end: the first results date after it.
        (QUARTER_END, {"report_type": "10-Q"}, ["2027-01-28", "2026-10-28", "2026-07-29"], date(2026, 10, 28)),
        (QUARTER_END, {}, ["2026-10-28 16:00:00-04:00"], date(2026, 10, 28)),  # older rows have no type
        # Results out the day a quarter ends are an earlier one's: Rekor's for 2025 came on 31 March.
        (date(2026, 3, 31), {"report_type": "10-Q"}, ["2026-03-31", "2026-05-11"], date(2026, 5, 11)),
        (QUARTER_END, {"report_type": "10-Q"}, ["2026-10-08"], date(2026, 10, 8)),  # as fast as Delta, the fastest
        (QUARTER_END, {"report_type": "10-Q"}, ["2026-09-29", "2026-12-30"], None),  # 91 days later is the next quarter
        (QUARTER_END, {"report_type": "10-Q"}, [], None),
        # Foreign papers can be stored under the day they were filed, just after the results.
        (date(2026, 12, 2), FOREIGN, ["2026-12-01", "2027-02-23"], date(2026, 12, 1)),  # Scotiabank
        (date(2026, 7, 31), FOREIGN, ["2026-07-30"], date(2026, 7, 30)),  # Sony
        (date(2026, 7, 30), FOREIGN, ["2026-07-29", "2026-10-28"], date(2026, 7, 29)),  # Agnico Eagle
        # Stored under the quarter's end, a week after the results of the quarter before.
        (date(2026, 6, 30), FOREIGN, ["2026-06-23", "2026-07-29"], date(2026, 7, 29)),  # Icon
        # Yahoo does not list the results, only the next ones: no day, rather than one still to come.
        (date(2026, 11, 12), FOREIGN, ["2014-01-31", "2027-02-10"], None),  # Honda
    ],
)
def test_the_day_results_came_out(monkeypatch, stored, metrics, yahoo, expected):
    clock = type("Clock", (date,), {"today": classmethod(lambda cls: date(2027, 1, 1))})
    monkeypatch.setattr("backend.utils.earnings_dates.date", clock)
    assert announcement_date(stored, metrics, dict.fromkeys(yahoo, {})) == expected


def in_database(rows, check):
    async def run():
        async with postgres_database() as factory:
            async with factory() as session:
                for row in rows:
                    session.add(row)
                    await session.flush()
                return await check(session)

    return asyncio.run(run())


def company(symbol, report_date, metrics, closes):
    """Database rows for one company, and the same company as the views receive it."""
    report = EarningsReport(
        instrument_id=1, date=report_date, summary="Results", metrics=metrics, created_at=STAMP, updated_at=STAMP
    )
    rows = [
        Instrument(
            id=1, t212_code=symbol, yahoo_symbol=symbol, name=symbol, currency="EUR", created_at=STAMP, updated_at=STAMP
        ),
        report,
    ]
    for day, close in closes.items():
        prices = dict.fromkeys(("open_price", "high_price", "low_price", "close_price", "adj_close_price"), close)
        rows.append(PricesDaily(symbol=symbol, date=day, volume=1, updated_at=STAMP, **prices))
    yahoo = SimpleNamespace(info={"regularMarketPrice": 120}, earnings={})
    return rows, SimpleNamespace(id=1, yahoo_symbol=symbol, yahoo=yahoo, earnings_reports=[report])


def test_holdings_count_the_change_since_the_press_release():
    from backend.views.portfolio import _get_earnings_signals

    metrics = {"report_type": "PR", "release_date": "2026-10-23"}
    rows, stock = company("SAABY", QUARTER_END, metrics, {date(2026, 10, 22): 90, date(2026, 10, 23): 100})
    signals = in_database(rows, lambda session: _get_earnings_signals(session, [SimpleNamespace(instrument=stock)]))
    assert signals[1]["earnings_announcement_date"] == "2026-10-23"
    assert signals[1]["since_earnings_pct"] == 20.0


def test_the_stock_page_dates_a_uk_announcement_yahoo_does_not_list():
    from backend.views.instrument import _build_earnings_reports

    announced = date(2026, 11, 12)
    rows, stock = company("RR.L", announced, {"report_type": "RNS-TRADING"}, {announced: 1100})
    [report] = in_database(rows, lambda session: _build_earnings_reports(stock, stock.yahoo, session))
    assert (report["announcement_date"], report["price_at_announcement"]) == ("2026-11-12", 1100)
