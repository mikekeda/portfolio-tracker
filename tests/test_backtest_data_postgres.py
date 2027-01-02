"""Backtest data for the years before our own daily features, when only SEC filings have figures."""

import asyncio
from datetime import date, datetime

import pytest

from backend.agent.backtest.data import features_for_date, load_market_data
from backend.agent.rules_strategy import RulesStrategy
from backend.agent.types import AgentLimits
from models import CurrencyRateDaily, Instrument, PricesDaily, SecFeaturesDaily
from postgres_helpers import postgres_database

DAY = date(2020, 6, 30)
STAMP = datetime(2026, 12, 31)


def quality(roic):
    """Whether the rules strategy accepts a company with this return on capital and no screener score."""

    async def load():
        async with postgres_database() as factory:
            async with factory.begin() as session:
                session.add(
                    Instrument(
                        id=1,
                        t212_code="ACME",
                        yahoo_symbol="ACME",
                        name="Acme",
                        currency="USD",
                        created_at=STAMP,
                        updated_at=STAMP,
                    )
                )
                await session.flush()
                prices = dict.fromkeys(("open_price", "high_price", "low_price", "close_price", "adj_close_price"), 10)
                session.add(PricesDaily(symbol="ACME", date=DAY, volume=1, updated_at=STAMP, **prices))
                session.add(
                    CurrencyRateDaily(from_currency="USD", to_currency="GBP", date=DAY, rate=0.8, updated_at=STAMP)
                )
                session.add(SecFeaturesDaily(instrument_id=1, date=DAY, roic=roic, updated_at=STAMP))
            async with factory() as session:
                return await load_market_data(session, DAY, DAY)

    features = features_for_date(asyncio.run(load()), DAY, ["ACME"])
    return RulesStrategy(AgentLimits.from_config())._quality_ok(features.loc["ACME"])


@pytest.mark.parametrize("roic, accepted", [(30.0, True), (2.0, False), (None, True)])
def test_years_with_sec_figures_only_can_be_judged(roic, accepted):
    assert quality(roic) is accepted
