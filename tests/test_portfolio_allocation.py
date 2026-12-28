"""Allocation percentages stored with the daily portfolio snapshot."""

import asyncio
from datetime import date, datetime
from types import SimpleNamespace

import pytest

from backend.views.portfolio import get_portfolio_allocations
from data import ETF_COUNTRY_ALLOCATION, ETF_SECTOR_ALLOCATION
from models import PortfolioDaily
from postgres_helpers import postgres_database
from scripts import update_data as module

US_TECH = {"quoteType": "EQUITY", "country": "United States", "sector": "Technology"}
UK_BANK = {"quoteType": "EQUITY", "country": "United Kingdom", "sector": "Financial Services"}


def holding(symbol, currency, info, quantity, price):
    return SimpleNamespace(
        quantity=quantity,
        current_price=price,
        instrument=SimpleNamespace(yahoo_symbol=symbol, currency=currency, yahoo=SimpleNamespace(info=info)),
    )


def allocate(monkeypatch, *holdings, invested):
    monkeypatch.setattr(module, "get_rates", lambda session: {"GBP": 1.0, "GBX": 0.01, "USD": 0.75})
    scalars = SimpleNamespace(all=lambda: list(holdings))
    session = SimpleNamespace(execute=lambda query: SimpleNamespace(scalars=lambda: scalars))
    return module.get_portfolio_allocation(session, invested, date(2026, 6, 30))


def test_pence_and_dollar_holdings_are_weighted_in_pounds(monkeypatch):
    # 100 shares at 250p are £250; 10 shares at $100 are £750.
    result = allocate(
        monkeypatch,
        holding("BANK.L", "GBX", UK_BANK, 100, 250),
        holding("TECH", "USD", US_TECH, 10, 100),
        invested=1000,
    )
    assert result["currency"] == {"GBP": 25.0, "USD": 75.0}
    assert result["country"] == {"United Kingdom": 25.0, "United States": 75.0}
    assert result["sector"] == {"Financial Services": 25.0, "Technology": 75.0}
    assert result["etf_equity"] == {"EQUITY": 100.0}


def test_etf_value_is_spread_over_its_countries_and_sectors(monkeypatch):
    monkeypatch.setitem(ETF_COUNTRY_ALLOCATION, "FUND.L", {"United States": 60, "Japan": 40})
    monkeypatch.setitem(ETF_SECTOR_ALLOCATION, "FUND.L", {"Technology": 100})
    result = allocate(
        monkeypatch,
        holding("FUND.L", "GBP", {"quoteType": "ETF"}, 5, 100),
        holding("BANK.L", "GBP", UK_BANK, 5, 100),
        invested=1000,
    )
    assert result["country"] == {"United States": 30.0, "Japan": 20.0, "United Kingdom": 50.0}
    assert result["sector"] == {"Technology": 50.0, "Financial Services": 50.0}
    assert result["etf_equity"] == {"ETF": 50.0, "EQUITY": 50.0}


@pytest.mark.parametrize("table", [ETF_COUNTRY_ALLOCATION, ETF_SECTOR_ALLOCATION], ids=["country", "sector"])
def test_every_etf_breakdown_adds_up_to_100_percent(table):
    totals = {symbol: sum(weights.values()) for symbol, weights in table.items()}
    assert {symbol: total for symbol, total in totals.items() if abs(total - 100) > 1} == {}


def test_country_and_sector_tables_cover_the_same_etfs():
    assert set(ETF_COUNTRY_ALLOCATION) == set(ETF_SECTOR_ALLOCATION)


@pytest.mark.parametrize("blank", [{}, {"quoteType": None}, {"quoteType": ""}, {"quoteType": "NONE"}])
def test_profile_refresh_without_a_quote_type_keeps_the_stored_one(blank):
    fresh = {"currentPrice": 12.0, **blank}
    assert module._preserve_profile(US_TECH, fresh, "TECH")["quoteType"] == "EQUITY"


def test_a_new_quote_type_from_yahoo_wins_over_the_stored_one():
    assert module._preserve_profile(US_TECH, {"quoteType": "ETF"}, "TECH")["quoteType"] == "ETF"


def test_allocations_endpoint_serves_the_last_day_that_has_a_breakdown():
    def snapshot(day, value, **allocations):
        return PortfolioDaily(
            date=date(2026, 9, day),
            value=value,
            unrealised_profit=0,
            realised_profit=0,
            cash=0,
            invested=value,
            updated_at=datetime(2026, 9, day),
            **allocations,
        )

    async def served():
        async with postgres_database() as factory:
            async with factory.begin() as session:
                session.add(snapshot(15, 900, sector_allocation={"Old": 100.0}))
                session.add(snapshot(16, 1000, sector_allocation={"Technology": 100.0}))
                session.add(snapshot(17, 1100))
            async with factory() as session:
                return await get_portfolio_allocations(session)

    result = asyncio.run(served())
    assert result["sector_allocation"] == {"Technology": 100.0}
    assert (result["as_of"], result["total_value"]) == ("2026-09-16", 1000)
