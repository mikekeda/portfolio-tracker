"""The nightly review job asks again only when it should, and both pages show what it settled on."""

import asyncio
import threading
import time
from datetime import date, datetime
from unittest.mock import AsyncMock

from sqlalchemy import func, select

from backend.utils import review_history
from backend.views import portfolio as holdings_view
from config import TIMEZONE
from models import Instrument, MarketMetricsDaily, PositionReview
from postgres_helpers import postgres_database
from scripts import run_position_review as job

THESIS = {
    "summary": "Compounder",
    "target_weight_min_pct": 1,
    "target_weight_max_pct": 5,
    "horizon_years": 10,
    "authored_on": "2026-07-06",
}
HOLDING = {
    "yahoo_symbol": "ACME",
    "quantity": 1,
    "roic": 20.0,
    "roic_ttm_trend": 1.0,
    "free_cashflow_yield": 4.0,
    "thesis_rule_eval": {"buy_rules_met": [], "sell_rules_met": [], "allocation_status": "in_band"},
}


NOW = datetime(2026, 12, 1)


def instrument(id_, symbol):
    names = {"t212_code": f"{symbol}_US_EQ", "yahoo_symbol": symbol, "name": symbol}
    return Instrument(id=id_, currency="USD", thesis=THESIS, created_at=NOW, updated_at=NOW, **names)


def test_a_changed_action_is_checked_the_next_night_and_then_shown(monkeypatch):
    held, answers, asked = dict(HOLDING), [], []
    monkeypatch.setattr(review_history, "RECENT_REVIEWS", 3)  # fewer than the test stores
    monkeypatch.setattr(job, "build_portfolio", AsyncMock(side_effect=lambda *a, **k: {"holdings": [held]}))

    def answer(ctx, ticker):
        asked.append(ctx)
        action = answers.pop(0)
        return action and {
            "position_action": action,
            "thesis_status": "intact",
            "signal_strength": "low",
            "confidence": 0.8,
            "rationale": "",
            "headline": "",
            "model": "gemini-3.6-flash",
            "prompt_version": 7,
        }

    monkeypatch.setattr(job, "generate_assessment", answer)

    async def check():
        async with postgres_database() as factory:
            monkeypatch.setattr(job, "get_session", factory)
            async with factory.begin() as session:
                session.add(instrument(1, "ACME"))
                # Fear & Greed fell from greed to 38, then rose to 44: still fear. Today's reading can change yet.
                days = [date(2026, 12, day) for day in (1, 2, 3)] + [datetime.now(TIMEZONE).date()]
                for day, reading in zip(days, (60.0, 38.0, 44.0, 80.0)):
                    session.add(MarketMetricsDaily(date=day, fear_greed_index=reading, vix=18.0, updated_at=NOW))

            async def night(*new_answers, **moved):
                """Run the job; return how often it asked, and what Holdings then shows."""
                held.update(moved)
                answers[:] = new_answers
                before = len(asked)
                await job.run_position_reviews()
                assert not answers
                async with factory() as session:
                    row = (await holdings_view._get_position_reviews(session, [1]))[1]
                return len(asked) - before, row["review_action"], row["review_pending_action"]

            assert await night("hold") == (1, "hold", None)
            assert asked[0]["macro_regime"] == {"fear_greed": "fear", "vix_elevated": False}
            assert await night() == (0, "hold", None)
            assert await night(free_cashflow_yield=3.0) == (0, "hold", None)  # only the price moved
            assert await night("add", roic_ttm_trend=-2.0) == (1, "hold", "add")
            assert await night(None) == (1, "hold", "add")  # Gemini failed, so the check is repeated
            assert await night("add") == (1, "add", None)
            assert await night() == (0, "add", None)
            assert await night("trim", roic=12.0) == (1, "add", "trim")
            # Back on the inputs of the confirmed review: still asked, or the trim would stay pending.
            assert await night("add", roic=20.0) == (1, "add", None)
            assert await night() == (0, "add", None)

            async with factory() as session:
                assert await session.scalar(select(func.count(PositionReview.id))) == 5
                stored = await session.scalar(select(PositionReview).order_by(PositionReview.id).limit(1))
                assert stored.model == "gemini-3.6-flash"
                assert stored.payload["prompt_version"] == 7 and "model" not in stored.payload
                assert await holdings_view._get_position_reviews(session, [2]) == {}

    asyncio.run(check())


def test_reviews_wait_for_gemini_together_and_fail_alone(monkeypatch):
    symbols = ["BAD", "ONE", "NONE", "TWO"]
    holdings = [HOLDING | {"yahoo_symbol": symbol} for symbol in symbols]
    monkeypatch.setattr(job, "build_portfolio", AsyncMock(return_value={"holdings": holdings}))
    monkeypatch.setattr(job, "PARALLEL_CALLS", 2)
    together = threading.Barrier(2, timeout=10)  # breaks unless two wait at the same time
    waiting, most = [], []

    def answer(ctx, ticker):
        waiting.append(ticker)
        most.append(len(waiting))
        together.wait()
        time.sleep(0.1)  # long enough for a third to show up, if it were allowed to
        waiting.remove(ticker)
        # Postgres refuses a zero byte, so this one fails when it is saved.
        rationale = "bad \x00" if ticker == "BAD" else ""
        review = {"position_action": "hold", "thesis_status": "intact", "signal_strength": "low", "confidence": 0.8}
        return None if ticker == "NONE" else review | {"rationale": rationale, "headline": ticker, "model": "m"}

    monkeypatch.setattr(job, "generate_assessment", answer)

    async def check():
        async with postgres_database() as factory:
            monkeypatch.setattr(job, "get_session", factory)
            async with factory.begin() as session:
                session.add_all(instrument(id_, symbol) for id_, symbol in enumerate(symbols, start=1))
            await job.run_position_reviews()
            async with factory() as session:
                stored = await session.scalars(select(PositionReview))
                # Each answer is saved for the stock it was asked about.
                return {(symbols[review.instrument_id - 1], review.payload["headline"]) for review in stored}

    assert asyncio.run(check()) == {("ONE", "ONE"), ("TWO", "TWO")}
    assert max(most) == 2
