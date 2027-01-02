"""Which SEC filing is read as a company's latest results. Today is 30 December 2026 (conftest)."""

from unittest.mock import Mock

import pytest

from scripts import get_earnings_reports as module


@pytest.mark.parametrize(
    "filings, read",
    [
        # Newest first, as SEC lists them; a form 4 is an insider's trade.
        ([("4", "2026-12-01"), ("10-Q", "2026-11-05"), ("10-Q", "2026-08-05"), ("10-K", "2026-02-10")], ["2026-11-05"]),
        # Left the stock exchange in 2014 and has not reported since.
        ([("4", "2014-12-01"), ("10-Q", "2014-08-14"), ("10-K", "2014-03-31")], []),
        # Moved abroad: the annual report counts, not the last quarterly one from before.
        ([("6-K", "2026-11-20"), ("20-F", "2026-04-30"), ("10-Q", "2019-11-05")], ["2026-11-20", "2026-04-30"]),
        # Advantest, no longer listed in the US.
        ([("6-K", "2016-04-01"), ("20-F", "2015-06-25")], []),
        # Late with its annual report, but still filing: 18 months are allowed.
        ([("10-K", "2025-07-15")], ["2025-07-15"]),
    ],
    ids=["us", "stopped", "moved-abroad", "stopped-abroad", "late"],
)
def test_only_a_company_that_still_reports_has_a_latest_filing(monkeypatch, filings, read):
    forms, filed = zip(*filings)
    recent = {key: list(filed) for key in ("accessionNumber", "primaryDocument", "filingDate")}
    recent["reportDate"] = ["2014-06-30"] * len(filed)  # the day filed counts, not the period
    response = Mock(json=Mock(return_value={"filings": {"recent": {"form": list(forms), **recent}}}))
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))
    assert [filing["accessionNumber"] for filing in module.get_filing_candidates_any("0000074818")] == read


FILING = {
    "accessionNumber": "0001-26-000001",
    "primaryDocument": "cover.htm",
    "reportDate": "2026-09-30",
    "form": "6-K",
}


def sec_answers(index):
    """requests.get for a 6-K whose results are in an exhibit; `index` answers for its list of files."""

    def get(url, **kwargs):
        if url.endswith("index.json"):
            return index()
        return Mock(content=b"<p>cover</p>" if url.endswith("cover.htm") else b"<p>results</p>")

    return get


def file_list():
    files = [{"name": "cover.htm", "size": "8000"}, {"name": "ex99.htm", "size": "20000"}]
    return Mock(json=Mock(return_value={"directory": {"item": files}}))


def test_an_unreadable_file_list_saves_nothing_so_the_next_night_gets_the_results(monkeypatch, tmp_path):
    monkeypatch.setattr(module, "DATA_DIR", tmp_path)

    def unavailable():
        return Mock(raise_for_status=Mock(side_effect=module.requests.HTTPError("503")))

    monkeypatch.setattr(module.requests, "get", sec_answers(unavailable))
    with pytest.raises(module.requests.RequestException):
        module.get_filing_html("1", "SNY", FILING)
    assert list((tmp_path / "SNY").iterdir()) == []

    monkeypatch.setattr(module.requests, "get", sec_answers(file_list))
    assert "results" in module.get_filing_html("1", "SNY", FILING)


def test_the_nightly_job_saves_nothing_for_a_company_whose_file_list_fails(monkeypatch, tmp_path):
    def timeout():
        raise module.requests.Timeout("index")

    monkeypatch.setattr(module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(module, "get_filing_candidates_any", Mock(return_value=[FILING]))
    monkeypatch.setattr(module.requests, "get", sec_answers(timeout))
    summarize = Mock()
    monkeypatch.setattr(module, "summarize_with_llm", summarize)
    session = Mock()
    session.execute.return_value.scalars.return_value.all.return_value = []  # no report stored for the quarter

    assert module.get_earnings_report(ticker="SNY", cik="1", session=session, instrument_id=1) == module.OUTCOME_FAILED
    assert not session.add.called and not summarize.called
    assert list((tmp_path / "SNY").iterdir()) == []
