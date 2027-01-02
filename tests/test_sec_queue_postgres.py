"""Which companies the nightly SEC job looks at, with the real dates of late 2026."""

from datetime import date, datetime, timezone
from unittest.mock import Mock

from sqlalchemy.orm import Session, sessionmaker

from models import EarningsReport, Instrument, InstrumentYahoo
from scripts import _earnings_common as common
from scripts import get_earnings_reports as module
from scripts import update_data
from test_update_data_postgres import run_in_database

# Results announced, Yahoo's latest quarter, and the reports we have: (period, type, day read).
COMPANIES = {
    # Announced on 13 October and filed on 3 November. That night's reading found June's report.
    "JPM": ("2026-10-13", date(2026, 9, 30), [(date(2026, 6, 30), "10-Q", datetime(2026, 10, 14))]),
    "MSFT": (
        "2026-10-28",
        date(2026, 9, 30),
        [(date(2026, 9, 30), "10-Q", datetime(2026, 10, 31)), (date(2026, 6, 30), "10-K", datetime(2026, 7, 30))],
    ),
    # Announced again since the last reading, as if Yahoo had not moved its quarter to November yet.
    "CCL": ("2026-12-18", date(2026, 8, 31), [(date(2026, 8, 31), "10-Q", datetime(2026, 9, 30))]),
    # Like JPM, plus a made-up press release: it stands in for the filing, it does not replace it.
    "GS": (
        "2026-10-13",
        date(2026, 9, 30),
        [(date(2026, 6, 30), "10-Q", datetime(2026, 10, 14)), (date(2026, 9, 30), "PR", datetime(2026, 10, 14))],
    ),
    # Yahoo gives no quarter: only the announcement counts.
    "FISV": ("2026-11-03", None, [(date(2026, 9, 30), "10-Q", datetime(2026, 11, 5))]),
    # Foreign reports are stored by filing date. HDFC Bank's is a paper from two weeks before the results.
    "HDB": ("2026-10-17", date(2026, 9, 30), [(date(2026, 10, 4), "6-K", datetime(2026, 10, 18))]),
    "SONY": ("2026-11-05", date(2026, 9, 30), [(date(2026, 11, 5), "6-K", datetime(2026, 11, 6))]),
    "SNDK": ("2026-10-29", date(2026, 10, 2), []),
}


def test_a_company_stays_in_line_until_the_report_of_its_latest_quarter_is_read(monkeypatch):
    read = Mock()
    monkeypatch.setattr(module, "get_earnings_report", read)
    monkeypatch.setattr(common, "PARALLEL_CALLS", 1)  # so they are read in the order of the line

    def check(engine):
        monkeypatch.setattr(update_data, "_get_session_factory", lambda: sessionmaker(engine))
        with Session(engine) as session:
            for id_, (symbol, (announced, quarter, reports)) in enumerate(COMPANIES.items(), start=1):
                info = {"quoteType": "EQUITY"}
                if quarter:
                    midnight = datetime(quarter.year, quarter.month, quarter.day, tzinfo=timezone.utc)
                    info["mostRecentQuarter"] = int(midnight.timestamp())
                names = {"t212_code": symbol, "yahoo_symbol": symbol, "name": symbol}
                session.add(Instrument(id=id_, currency="USD", cik=f"{id_:010}", **names))
                session.flush()
                empty = ("cashflow", "balance_sheet", "income_stmt", "recommendations")
                empty += ("analyst_price_targets", "splits", "pes")
                session.add(
                    InstrumentYahoo(
                        instrument_id=id_, info=info, earnings={announced: {}}, news=[], **{key: {} for key in empty}
                    )
                )
                for period, report_type, read_on in reports:
                    metrics = {"report_type": report_type}
                    session.add(EarningsReport(instrument_id=id_, date=period, metrics=metrics, created_at=read_on))
            session.commit()

        module.get_earnings_reports(limit=10)
        in_line = [call.kwargs["ticker"] for call in read.call_args_list]
        assert in_line[0] == "SNDK"  # never read, so first
        assert set(in_line[1:]) == {"JPM", "GS", "CCL", "HDB"}

    run_in_database(check)
