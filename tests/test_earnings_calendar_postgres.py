"""The calendar's upcoming results, from Yahoo's real date fields of 31 December 2026."""

import asyncio
from datetime import datetime, timezone

from backend.views import earnings as view
from models import Instrument, InstrumentYahoo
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


def test_the_calendar_shows_the_coming_results_and_which_dates_are_estimates(monkeypatch):
    monkeypatch.setattr(view, "datetime", Clock)

    async def check():
        async with postgres_database() as factory:
            async with factory.begin() as session:
                for id_, (symbol, info) in enumerate(YAHOO.items(), start=1):
                    created = {"created_at": datetime(2026, 12, 31), "updated_at": datetime(2026, 12, 31)}
                    session.add(
                        Instrument(
                            id=id_, t212_code=symbol, yahoo_symbol=symbol, name=symbol, currency="USD", **created
                        )
                    )
                    await session.flush()
                    empty = ("cashflow", "balance_sheet", "income_stmt", "earnings", "recommendations")
                    empty += ("analyst_price_targets", "splits", "pes")
                    session.add(
                        InstrumentYahoo(
                            instrument_id=id_,
                            info=info,
                            news=[],
                            updated_at=datetime(2026, 12, 31),
                            **{key: {} for key in empty},
                        )
                    )
            async with factory() as session:
                events = (await view.get_earnings_calendar(session=session))["events"]
        assert [(event["symbol"], event["date"], event["type"], event["date_is_estimate"]) for event in events] == [
            ("ISRG", "2027-01-21", "upcoming", False),
            ("MSFT", "2027-01-27", "upcoming", True),
        ]

    asyncio.run(check())
