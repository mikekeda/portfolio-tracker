"""The nightly review job asks again only when it should, and both pages show what it settled on."""

import asyncio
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
                now = datetime(2026, 12, 1)
                session.add(
                    Instrument(
                        id=1,
                        t212_code="ACME_US_EQ",
                        yahoo_symbol="ACME",
                        name="Acme",
                        currency="USD",
                        thesis=THESIS,
                        created_at=now,
                        updated_at=now,
                    )
                )
                # Fear & Greed fell from greed to 38, then rose to 44: still fear. Today's reading can change yet.
                days = [date(2026, 12, day) for day in (1, 2, 3)] + [datetime.now(TIMEZONE).date()]
                for day, reading in zip(days, (60.0, 38.0, 44.0, 80.0)):
                    session.add(MarketMetricsDaily(date=day, fear_greed_index=reading, vix=18.0, updated_at=now))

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
