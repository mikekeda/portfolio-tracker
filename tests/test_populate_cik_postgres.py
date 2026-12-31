"""SEC numbers for instruments: who gets one, and that the nightly jobs run in the right order."""

from unittest.mock import Mock

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from celery_tasks import tasks
from celery_tasks.celery_app import app
from models import Instrument
from scripts import populate_cik, update_data
from test_update_data_postgres import run_in_database

SEC_LIST = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 1067983, "ticker": "BRK-B", "title": "BERKSHIRE HATHAWAY INC"},
    "2": {"cik_str": 12927, "ticker": "BA-PA", "title": "BOEING CO"},
    "3": {"cik_str": 12927, "ticker": "BA", "title": "BOEING CO"},
    "4": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"},
    "5": {"cik_str": 9999999, "ticker": "DEAC", "title": "A NEW COMPANY"},
}


def test_only_us_tickers_without_a_number_get_the_one_sec_lists(monkeypatch):
    monkeypatch.setattr(populate_cik.requests, "get", Mock(return_value=Mock(json=Mock(return_value=SEC_LIST))))
    stored = {
        "AAPL": None,
        "BRK-B": None,
        "BA.PA": None,  # a Paris listing, not Boeing's preferred share
        "DEAC": None,  # DraftKings before its merger, delisted: whoever lists as DEAC next is another company
        "FANUY": None,  # traded over the counter, does not file with the SEC
        "NVDA": "0000000001",  # a number set by hand
    }

    def check(engine):
        monkeypatch.setattr(update_data, "_get_session_factory", lambda: sessionmaker(engine))
        with Session(engine) as session:
            for id_, (symbol, cik) in enumerate(stored.items(), start=1):
                session.add(
                    Instrument(id=id_, t212_code=symbol, yahoo_symbol=symbol, name=symbol, currency="USD", cik=cik)
                )
            session.commit()
        populate_cik.populate_ciks()
        with Session(engine) as session:
            assert dict(session.execute(select(Instrument.yahoo_symbol, Instrument.cik)).all()) == {
                "AAPL": "0000320193",
                "BRK-B": "0001067983",
                "BA.PA": None,
                "DEAC": None,
                "FANUY": None,
                "NVDA": "0000000001",
            }

    run_in_database(check)


def test_new_numbers_are_found_before_the_reports_that_need_them(monkeypatch):
    jobs = {entry["task"]: entry["schedule"] for entry in app.conf.beat_schedule.values()}
    assert set(jobs) <= set(app.tasks)
    numbers, reports = jobs[tasks.populate_ciks_task.name], jobs[tasks.fetch_earnings_reports_task.name]
    assert numbers.day_of_week == reports.day_of_week == set(range(7))
    assert (max(numbers.hour), max(numbers.minute)) < (min(reports.hour), min(reports.minute))

    monkeypatch.setattr(tasks, "populate_ciks", find := Mock())
    tasks.populate_ciks_task()
    find.assert_called_once_with()
