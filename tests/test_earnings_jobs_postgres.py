"""The earnings jobs read several companies at once, and no failure or burst of requests spreads."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from unittest.mock import Mock

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from models import EarningsReport, Instrument
from scripts import _earnings_common as common
from scripts import get_earnings_reports as sec
from scripts import get_uk_earnings_reports as uk
from test_update_data_postgres import hold, run_in_database

DAY = date.today() - timedelta(days=20)
TEXT = "Adjusted operating profit fell to 5.7m. " * 200


def read_sec(monkeypatch):
    filing = {"accessionNumber": "1", "primaryDocument": "q.htm", "reportDate": DAY.isoformat(), "form": "10-Q"}
    monkeypatch.setattr(sec, "get_filing_candidates_any", lambda cik: [filing])
    monkeypatch.setattr(sec, "get_filing_html", lambda *args: TEXT)
    return sec, sec.get_earnings_reports


def read_uk(monkeypatch):
    rows = [{"date": DAY, "headline": "Half Year Results", "url": ""}]
    monkeypatch.setattr(uk, "iter_listing_pages", lambda ticker: [(1, rows)])
    monkeypatch.setattr(uk, "get_announcement_html", lambda *args: TEXT)
    return uk, uk.get_uk_earnings_reports


@pytest.mark.parametrize("job", [read_sec, read_uk])
def test_companies_wait_for_gemini_together_and_fail_alone(monkeypatch, tmp_path, job):
    module, read_all = job(monkeypatch)
    monkeypatch.setattr(common, "PARALLEL_CALLS", 2)
    together = threading.Barrier(2, timeout=10)  # breaks unless two wait at the same time
    waiting, most, log = [], [], Mock()

    def gemini(text, ticker, *args, **kwargs):
        waiting.append(ticker)
        most.append(len(waiting))
        together.wait()
        time.sleep(0.1)  # long enough for a third to show up, if it were allowed to
        waiting.remove(ticker)
        if ticker == "NONE.L":
            return None
        # Postgres refuses a zero byte, so this one fails when it is saved.
        return {"summary": "bad \x00" if ticker == "BAD.L" else "fine", "is_earnings_report": True}

    monkeypatch.setattr(module, "summarize_with_llm", gemini)
    monkeypatch.setattr(module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(module, "logger", log)
    saved = []

    def check(engine):
        with Session(engine) as session:
            for id_, symbol in enumerate(["BAD.L", "ONE.L", "NONE.L", "TWO.L"], start=1):
                hold(session, id_, symbol, {"quoteType": "EQUITY"})
                instrument = session.get(Instrument, id_)
                instrument.cik = str(id_) if module is sec else None
                instrument.yahoo.earnings = {DAY.isoformat(): {}}
            session.commit()
        monkeypatch.setattr(module, "get_session", lambda: Session(engine))
        read_all(limit=10)
        with Session(engine) as session:
            saved.extend(session.scalars(select(Instrument.yahoo_symbol).join(EarningsReport)))

    run_in_database(check)
    assert sorted(saved) == ["ONE.L", "TWO.L"]
    assert max(most) == 2
    text, *figures = log.info.call_args.args
    assert "saved=2" in text % tuple(figures) and "failed=2" in text % tuple(figures)


@pytest.mark.parametrize(
    "module, get, pause",
    [
        (sec, lambda url: sec._sec_get(url, {}), "SEC_PAUSE"),
        (uk, lambda url: uk._investegate_get(url), "INVESTEGATE_PAUSE"),
    ],
    ids=["sec", "investegate"],
)
def test_a_site_gets_one_request_at_a_time(monkeypatch, module, get, pause):
    open_now, most, pauses = [], [], []

    def request(url, **kwargs):
        open_now.append(url)
        most.append(len(open_now))
        time.sleep(0.01)
        open_now.remove(url)
        return Mock()

    monkeypatch.setattr(module.requests, "get", request)
    monkeypatch.setattr(module, "sleep", pauses.append)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(get, "abcdef"))
    assert most == [1] * 6
    assert pauses == [getattr(module, pause)] * 6
