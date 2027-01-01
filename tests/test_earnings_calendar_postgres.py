"""The calendar's coming results, from Yahoo's real date fields of 31 December 2026, and its past ones."""

import asyncio
from datetime import date, datetime, timezone

from backend.views import earnings as view
from models import EarningsReport, Instrument, InstrumentYahoo
from postgres_helpers import postgres_database


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 31, 12, tzinfo=timezone.utc).astimezone(tz)


def timestamp(*day):
    return int(datetime(*day, 21, tzinfo=timezone.utc).timestamp())


YAHOO = {
    # Yahoo's estimate; earningsTimestamp still holds October's results.
    "MSFT": {
        "earningsTimestamp": timestamp(2026, 10, 28),
        "earningsTimestampStart": timestamp(2027, 1, 27),
        "isEarningsDateEstimate": True,
    },
    # Confirmed by the company.
    "ISRG": {
        "earningsTimestamp": timestamp(2027, 1, 21),
        "earningsTimestampStart": timestamp(2027, 1, 21),
        "isEarningsDateEstimate": False,
    },
    # Yahoo's last known date is long past.
    "SAABY": {"earningsTimestampStart": timestamp(2025, 7, 18), "isEarningsDateEstimate": False},
    # Listed in November: no dates yet.
    "ANT": {},
}


def calendar(monkeypatch, companies):
    """The calendar's events for {symbol: {info, earnings, currency, reports}}, all but info optional."""
    monkeypatch.setattr(view, "datetime", Clock)
    stamps = {"created_at": datetime(2026, 12, 31), "updated_at": datetime(2026, 12, 31)}

    async def load():
        async with postgres_database() as factory:
            async with factory.begin() as session:
                for id_, (symbol, company) in enumerate(companies.items(), start=1):
                    currency = company.get("currency", "USD")
                    session.add(
                        Instrument(
                            id=id_, t212_code=symbol, yahoo_symbol=symbol, name=symbol, currency=currency, **stamps
                        )
                    )
                    await session.flush()
                    empty = ("cashflow", "balance_sheet", "income_stmt", "recommendations")
                    empty += ("analyst_price_targets", "splits", "pes")
                    session.add(
                        InstrumentYahoo(
                            instrument_id=id_,
                            info=company["info"],
                            earnings=dict.fromkeys(company.get("earnings", ()), {}),
                            news=[],
                            updated_at=datetime(2026, 12, 31),
                            **{key: {} for key in empty},
                        )
                    )
                    for day, metrics in company.get("reports", ()):
                        session.add(EarningsReport(instrument_id=id_, date=day, summary="", metrics=metrics, **stamps))
            async with factory() as session:
                return (await view.get_earnings_calendar(session=session))["events"]

    return asyncio.run(load())


def test_the_calendar_shows_the_coming_results_and_which_dates_are_estimates(monkeypatch):
    events = calendar(monkeypatch, {symbol: {"info": info} for symbol, info in YAHOO.items()})
    assert [(event["symbol"], event["date"], event["type"], event["date_is_estimate"]) for event in events] == [
        ("ISRG", "2027-01-21", "upcoming", False),
        ("MSFT", "2027-01-27", "upcoming", True),
    ]


def test_past_results_get_their_own_report_and_only_a_real_period(monkeypatch):
    def report(day, report_type, signal, **extra):
        return day, {"report_type": report_type, "investment_assessment": {"recommendation": signal}, **extra}

    companies = {
        "NVDA": {"earnings": ["2026-11-17"], "reports": [report(date(2026, 10, 25), "10-Q", "buy")]},
        # Last year's results came out the day the next quarter ended.
        "REKR": {"earnings": ["2026-03-31", "2026-05-11"], "reports": [report(date(2026, 3, 31), "10-Q", "avoid")]},
        # Yahoo's day is wrong, the quarter is not.
        "HAG.DE": {
            "earnings": ["2026-10-27"],
            "currency": "EUR",
            "reports": [report(date(2026, 9, 30), "PR", "hold", release_date="2026-11-05")],
        },
        # Stored under the day of the announcement. Nothing is stored for May.
        "NWG.L": {
            "earnings": ["2026-02-13", "2026-05-01"],
            "currency": "GBX",
            "reports": [report(date(2026, 2, 13), "RNS-ANNUAL", "buy")],
        },
        # Stored under the day of filing, a day after the results.
        "BNS": {
            "earnings": ["2026-08-25", "2026-12-01"],
            "reports": [report(date(2026, 8, 26), "6-K", "hold"), report(date(2026, 12, 2), "6-K", "buy")],
        },
    }
    events = calendar(monkeypatch, {symbol: {"info": {}, **company} for symbol, company in companies.items()})
    fields = ("symbol", "date", "currency", "has_report", "signal", "report_period_date")
    assert [tuple(event[field] for field in fields) for event in events] == [
        ("NWG.L", "2026-02-13", "GBX", True, "buy", None),
        ("REKR", "2026-03-31", "USD", False, None, None),
        ("NWG.L", "2026-05-01", "GBX", False, None, None),
        ("REKR", "2026-05-11", "USD", True, "avoid", "2026-03-31"),
        ("BNS", "2026-08-25", "USD", True, "hold", None),
        ("HAG.DE", "2026-10-27", "EUR", True, "hold", "2026-09-30"),
        ("NVDA", "2026-11-17", "USD", True, "buy", "2026-10-25"),
        ("BNS", "2026-12-01", "USD", True, "buy", None),
    ]
