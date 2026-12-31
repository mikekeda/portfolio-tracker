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
