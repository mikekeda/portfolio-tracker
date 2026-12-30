from datetime import date

import pytest


@pytest.fixture(autouse=True)
def set_today(monkeypatch):
    """Fix the day annual figures are aged from, so dated examples never expire; a test can move it."""

    def set_today(day):
        clock = type("Clock", (date,), {"today": classmethod(lambda cls: day)})
        monkeypatch.setattr("backend.utils.statement_trends.date", clock)

    set_today(date(2026, 12, 30))
    return set_today
