"""Press releases kept on disk between runs."""

from contextlib import nullcontext
from datetime import date
from unittest.mock import Mock

from scripts import ingest_earnings_pr as module

RELEASED = date(2026, 11, 5)


def test_a_corrected_link_is_downloaded_and_the_same_link_is_not(monkeypatch, tmp_path):
    pages = {"https://ir.example.com/teaser": b"teaser", "https://ir.example.com/full": b"full results"}
    fetch = Mock(side_effect=lambda url: (pages[url], "text/html"))
    monkeypatch.setattr(module, "_fetch", fetch)

    def read(url):
        return module._download(url, tmp_path, module._cache_stem(url, RELEASED))[0]

    assert read("https://ir.example.com/teaser") == b"teaser"
    assert read("https://ir.example.com/full") == b"full results"
    assert read("https://ir.example.com/full") == b"full results"
    assert fetch.call_count == 2
    assert all(path.name.startswith("2026-11-05_PR_") for path in tmp_path.iterdir())


def test_ingesting_reads_the_copy_of_its_own_link(monkeypatch, tmp_path):
    # An instrument, then no report stored yet.
    found = [Mock(scalar_one_or_none=Mock(return_value=row)) for row in (Mock(id=1), None) * 2]
    monkeypatch.setattr(module, "get_session", lambda: nullcontext(Mock(execute=Mock(side_effect=found))))
    monkeypatch.setattr(module, "DATA_DIR", tmp_path)
    download = Mock(return_value=(b"too short to be a release", "html"))
    monkeypatch.setattr(module, "_download", download)
    for link in ("https://ir.example.com/teaser", "https://ir.example.com/full"):
        module.ingest(link, "ACME", date(2026, 9, 30), RELEASED)
    first, second = (call.args[2] for call in download.call_args_list)
    assert first != second
