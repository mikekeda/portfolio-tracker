"""Percent changes drawn side by side must be measured in one currency."""

import asyncio
from datetime import date, datetime, timedelta

import pytest

from backend.views import chart, instrument, portfolio
from config import BENCHES, TIMEZONE
from models import CurrencyRateDaily, Instrument, PortfolioDaily, PricesDaily
from postgres_helpers import postgres_database

STAMP = datetime(2026, 1, 1)
MONDAY = date.today() - timedelta(days=date.today().weekday() + 7)
DAYS = [MONDAY, MONDAY + timedelta(days=1), MONDAY + timedelta(days=2)]
SP500, NASDAQ = BENCHES  # quoted in pounds and in dollars

CLOSES = {
    SP500: [50.0, 52.0, 55.0],
    NASDAQ: [100.0, 105.0, 110.0],
    "US": [20.0, 21.0, 22.0],
    "PENCE.L": [500.0, 500.0, 550.0],
    "CRH": [80.0, 84.0, 88.0],  # an index member we price without having it as an instrument
}
CURRENCIES = {SP500: "GBP", NASDAQ: "USD", "US": "USD", "PENCE.L": "GBX"}
# A dollar falls from 80p to 75p. Tuesday has no rate, so Monday's still counts.
DOLLAR = {DAYS[0]: 0.80, DAYS[2]: 0.75}


def on_market(call):
    async def run():
        async with postgres_database() as factory, factory() as session:
            for i, (symbol, currency) in enumerate(CURRENCIES.items()):
                session.add(
                    Instrument(
                        id=i,
                        t212_code=symbol,
                        yahoo_symbol=symbol,
                        name="",
                        currency=currency,
                        created_at=STAMP,
                        updated_at=STAMP,
                    )
                )
            for symbol, closes in CLOSES.items():
                for day, close in zip(DAYS, closes):
                    fields = ("open_price", "high_price", "low_price", "close_price", "adj_close_price")
                    session.add(
                        PricesDaily(symbol=symbol, date=day, volume=1, updated_at=STAMP, **dict.fromkeys(fields, close))
                    )
            for day, rate in DOLLAR.items():
                session.add(
                    CurrencyRateDaily(date=day, from_currency="USD", to_currency="GBP", rate=rate, updated_at=STAMP)
                )
            for day in DAYS:
                session.add(
                    PortfolioDaily(
                        date=day,
                        value=100,
                        unrealised_profit=0,
                        realised_profit=0,
                        cash=0,
                        invested=100,
                        twrr=0,
                        updated_at=STAMP,
                    )
                )
            await session.commit()
            return await call(session)

    return asyncio.run(run())


def test_dashboard_compares_both_index_funds_in_pounds():
    history = on_market(lambda s: portfolio.get_portfolio_history(days=None, session=s))["history"]
    # Nasdaq: $100 at 80p is £80, $105 is £84, $110 at 75p is £82.50. In dollars it would look like +5% and +10%.
    assert [day["benchmark_return_pct"] for day in history] == [
        pytest.approx([0, 0]),
        pytest.approx([4, 5]),
        pytest.approx([10, 3.125]),
    ]


def test_drawdown_counts_what_the_currency_took():
    history = on_market(lambda s: portfolio.get_portfolio_underwater(days=None, session=s))["history"]
    # From £84 to £82.50, though the dollar price is at its high.
    assert [day["benchmark_dd_pct"] for day in history] == [
        pytest.approx([0, 0]),
        pytest.approx([0, 0]),
        pytest.approx([0, (82.5 / 84 - 1) * 100]),
    ]


async def chart_payload(session, symbol):
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload

    stock = await session.scalar(
        select(Instrument).where(Instrument.yahoo_symbol == symbol).options(selectinload(Instrument.yahoo))
    )
    return await instrument._chart_payload(session, stock, DAYS[0])


@pytest.mark.parametrize(
    "symbol, sp500, nasdaq",
    [
        # Dollars: £50 is $62.50 and £55 is $73.33; the Nasdaq fund already trades in dollars.
        ("US", 55 / 0.75 / (50 / 0.80), 1.10),
        # Pounds, whether the quote is in pounds or pence.
        ("PENCE.L", 1.10, 82.5 / 80),
    ],
)
def test_stock_page_draws_the_indices_in_the_stocks_own_currency(symbol, sp500, nasdaq):
    payload = on_market(lambda s: chart_payload(s, symbol))
    first, last = DAYS[0].isoformat(), DAYS[2].isoformat()
    assert payload["prices"][last] == CLOSES[symbol][2]
    assert payload["benchmarks"][SP500][last] / payload["benchmarks"][SP500][first] == pytest.approx(sp500)
    assert payload["benchmarks"][NASDAQ][last] / payload["benchmarks"][NASDAQ][first] == pytest.approx(nasdaq)


def test_chart_page_can_ask_for_pounds_and_shows_quoted_prices_otherwise():
    symbols = "US,PENCE.L"

    def values(data):
        return {symbol: [point["value"] for point in points] for symbol, points in data["data"].items()}

    quoted = on_market(lambda s: chart.get_chart_prices(symbols, days=30, session=s))
    assert values(quoted) == {"US": CLOSES["US"], "PENCE.L": CLOSES["PENCE.L"]}

    pounds = on_market(lambda s: chart.get_chart_prices(symbols, days=30, in_gbp=True, session=s))
    assert values(pounds) == {"US": pytest.approx([16, 16.8, 16.5]), "PENCE.L": pytest.approx([5, 5, 5.5])}


def test_the_last_rate_before_the_period_counts_on_its_first_day(monkeypatch):
    monkeypatch.setitem(globals(), "DOLLAR", {DAYS[0] - timedelta(days=3): 0.80})
    since_monday = (datetime.now(TIMEZONE).date() - DAYS[0]).days
    pounds = on_market(lambda s: chart.get_chart_prices("US", days=since_monday, in_gbp=True, session=s))
    assert [point["value"] for point in pounds["data"]["US"]] == pytest.approx([16, 16.8, 17.6])


def test_an_index_member_without_an_instrument_is_in_dollars():
    pounds = on_market(lambda s: chart.get_chart_prices("CRH", days=30, in_gbp=True, session=s))
    assert [point["value"] for point in pounds["data"]["CRH"]] == pytest.approx([64, 67.2, 66])


def test_a_symbol_without_a_known_currency_comes_back_empty():
    pounds = on_market(lambda s: chart.get_chart_prices("US,UNKNOWN", days=30, in_gbp=True, session=s))
    assert len(pounds["data"]["US"]) == 3 and pounds["data"]["UNKNOWN"] == []


def test_an_index_fund_is_not_compared_with_itself():
    assert list(on_market(lambda s: chart_payload(s, NASDAQ))["benchmarks"]) == [SP500]


def test_a_price_without_any_exchange_rate_is_left_out_not_taken_at_par(monkeypatch):
    monkeypatch.setitem(globals(), "DOLLAR", {DAYS[1]: 0.80})
    pounds = on_market(lambda s: chart.get_chart_prices("US", days=30, in_gbp=True, session=s))
    assert [(point["date"], point["value"]) for point in pounds["data"]["US"]] == [
        (DAYS[1].isoformat(), pytest.approx(16.8)),
        (DAYS[2].isoformat(), pytest.approx(17.6)),
    ]
