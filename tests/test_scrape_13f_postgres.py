"""Stored 13F holdings of a stock that is added to the app later."""

from datetime import date, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from models import Form13FFiling, Form13FHolding, Instrument
from scripts import scrape_13f as module
from test_update_data_postgres import run_in_database

ACME, OTHER, UNKNOWN = "037833100", "594918104", "999999999"


def filing(report_date, holdings, accession):
    return {
        "investor": "Example Capital", "cik": "1", "reportDate": report_date, "form": "13F-HR",
        "accessionNumber": accession, "totalValue": 1,
        "holdings": [
            {"issuer": cusip, "cusip": cusip, "titleOfClass": "COM", "value": 100, "shares": shares}
            for cusip, shares in holdings
        ],
    }  # fmt: skip


def stock(number, cusip):
    stamp = datetime(2026, 12, 31)
    return Instrument(
        id=number, t212_code=f"S{number}", yahoo_symbol=f"S{number}", name=f"S{number}", currency="USD",
        isin=f"US{cusip}5", created_at=stamp, updated_at=stamp,
    )  # fmt: skip


def test_earlier_quarters_are_linked_once_the_stock_exists():
    def links(session):
        rows = session.execute(
            select(Form13FFiling.report_date, Form13FHolding.cusip, Form13FHolding.instrument_id, Form13FHolding.shares)
            .join(Form13FHolding)
            .order_by(Form13FFiling.report_date, Form13FHolding.cusip, Form13FHolding.shares)
        )
        return [tuple(row) for row in rows]

    def check(engine):
        june, september = date(2026, 6, 30), date(2026, 9, 30)
        with Session(engine, autoflush=False) as session:
            session.add(stock(1, OTHER))
            session.flush()
            module._save_to_db(session, [filing("2026-06-30", [(ACME, 50), (OTHER, 7), (UNKNOWN, 3)], "a")])
            session.flush()
            assert links(session) == [(june, ACME, None, 50), (june, OTHER, 1, 7), (june, UNKNOWN, None, 3)]

            # One line of the older quarter was linked by hand to another share class.
            filing_id = session.scalar(select(Form13FFiling.id))
            session.add(
                Form13FHolding(filing_id=filing_id, instrument_id=1, issuer=ACME, cusip=ACME, value=1, shares=51)
            )
            session.add(stock(2, ACME))
            session.flush()
            module._save_to_db(session, [filing("2026-09-30", [(ACME, 60)], "b")])
            session.flush()
            assert links(session) == [
                (june, ACME, 2, 50),
                (june, ACME, 1, 51),
                (june, OTHER, 1, 7),
                (june, UNKNOWN, None, 3),
                (september, ACME, 2, 60),
            ]

    run_in_database(check)
