"""A data source that goes quiet must be reported, because scores only fall silently."""

import asyncio
import logging
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from config import TIMEZONE
from models import FeaturesDaily, Instrument
from postgres_helpers import postgres_database
from scripts import update_features

TODAY = datetime.now(TIMEZONE).date()
STAMP = datetime(2026, 1, 1)


def reported(caplog, pegs_by_day, forward_pes_by_day=None):
    """Error messages after storing 100 instruments a day, the first n of each day having the feature."""

    async def check():
        async with postgres_database() as factory, factory() as session:
            session.add_all(
                Instrument(
                    id=i,
                    t212_code=f"S{i}",
                    yahoo_symbol=f"S{i}",
                    name="",
                    currency="USD",
                    created_at=STAMP,
                    updated_at=STAMP,
                )
                for i in range(100)
            )
            await session.flush()
            for days_ago, pegs in pegs_by_day.items():
                forward_pes = (forward_pes_by_day or {}).get(days_ago, 100)
                session.add_all(
                    FeaturesDaily(
                        instrument_id=i,
                        date=TODAY - timedelta(days=days_ago),
                        peg=1.0 if i < pegs else None,
                        forward_pe=1.0 if i < forward_pes else None,
                        updated_at=STAMP,
                    )
                    for i in range(100)
                )
            await session.commit()
            await update_features._report_lost_features(session, TODAY)

    caplog.clear()
    with caplog.at_level(logging.ERROR):
        asyncio.run(check())
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]


def test_a_feature_that_disappears_is_named(caplog):
    # 2 December 2026: PEG fell from 89% to 1% of its coverage overnight and nothing said so.
    messages = reported(caplog, {2: 90, 1: 80, 0: 1})
    assert len(messages) == 1
    assert "peg" in messages[0] and "90" in messages[0]


def test_losing_a_third_is_enough(caplog):
    assert len(reported(caplog, {1: 90, 0: 60})) == 1


def test_the_nightly_job_reports_what_it_just_stored(monkeypatch, caplog):
    async def check():
        async with postgres_database() as factory:
            async with factory.begin() as session:
                session.add_all(
                    Instrument(
                        id=i,
                        t212_code=f"S{i}",
                        yahoo_symbol=f"S{i}",
                        name="",
                        currency="USD",
                        created_at=STAMP,
                        updated_at=STAMP,
                    )
                    for i in range(60)
                )
                await session.flush()
                session.add_all(
                    FeaturesDaily(instrument_id=i, date=TODAY - timedelta(days=1), peg=1.0, updated_at=STAMP)
                    for i in range(60)
                )
            without_peg = AsyncMock(return_value={"holdings": [{"yahoo_symbol": f"S{i}"} for i in range(60)]})
            monkeypatch.setattr(update_features, "build_portfolio", without_peg)
            monkeypatch.setattr(update_features, "get_session", factory)
            await update_features.update_features()

    with caplog.at_level(logging.ERROR):
        asyncio.run(check())
    assert [record.getMessage() for record in caplog.records if "peg" in record.getMessage()]


def test_the_report_repeats_while_the_better_days_are_recent(caplog):
    assert len(reported(caplog, {5: 90, 1: 1, 0: 1})) == 1


@pytest.mark.parametrize(
    "pegs_by_day",
    [
        {1: 90, 0: 85},  # ordinary movement
        {1: 1, 0: 90},  # back again
        {1: 40, 0: 0},  # too few to judge
        {9: 90, 0: 1},  # last week's news
        {0: 90},  # first day
    ],
)
def test_ordinary_days_are_quiet(caplog, pegs_by_day):
    assert reported(caplog, pegs_by_day) == []
