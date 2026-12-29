"""Market breadth compares the two latest trading sessions, however far apart holidays push them."""

import asyncio
from datetime import date, datetime

import pytest

from backend.utils import market_breadth
from models import MarketMetricsDaily, PricesDaily
from postgres_helpers import postgres_database
from utils import market_data

STOCKS = ["A", "B", "C", "D"]
# Friday 25 December 2026 is a market holiday, so no session falls between the 24th and the 28th.
CHRISTMAS = {
    date(2026, 12, 22): dict(A=9, B=11, C=11, D=11),
    date(2026, 12, 23): dict(A=10, B=10, C=10, D=10),
    date(2026, 12, 24): dict(A=11, B=9, C=10, D=12),
    date(2026, 12, 28): dict(A=12, B=8, C=11, D=13),
}


def closes_before(today):
    """Closes stored by `today`, whose own bar is never in the table."""
    return {day: closes for day, closes in CHRISTMAS.items() if day < today}


def with_rows(monkeypatch, today, rows, check):
    """Run `check(session)` on a database holding `rows`, with the clock at 20:30 on `today`."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(today.year, today.month, today.day, 20, 30, tzinfo=tz)

    monkeypatch.setattr(market_data, "datetime", Clock)
    monkeypatch.setattr(market_breadth, "datetime", Clock)
    monkeypatch.setattr(market_data, "SP500", STOCKS)

    async def run():
        async with postgres_database() as factory, factory() as session:
            session.add_all(rows)
            await session.commit()
            return await check(session)

    return asyncio.run(run())


def breadth(monkeypatch, today, bars):
    # Raw prices stay flat: a dividend or split moves them without the stock really rising or falling.
    raw = dict.fromkeys(("open_price", "high_price", "low_price", "close_price"), 10)
    # Newest first, because the table promises no order.
    rows = [
        PricesDaily(symbol=symbol, date=day, volume=1, updated_at=datetime(2026, 12, 29), adj_close_price=close, **raw)
        for day, closes in sorted(bars.items(), reverse=True)
        for symbol, close in closes.items()
    ]
    return with_rows(monkeypatch, today, rows, market_data.gen_market_breadth_indicator)


@pytest.mark.parametrize(
    "today, expected",
    [
        (date(2026, 12, 24), -0.5),  # 23rd against 22nd: A up; B, C, D down
        (date(2026, 12, 28), 0.25),  # 24th against 23rd: A, D up; B down; C flat
        (date(2026, 12, 29), 0.5),  # 28th against 24th: A, C, D up; B down
    ],
)
def test_a_holiday_weekend_does_not_hide_the_last_two_sessions(monkeypatch, today, expected):
    assert breadth(monkeypatch, today, closes_before(today)) == expected


@pytest.mark.parametrize(
    "today, previous, latest",
    [
        (date(2026, 9, 8), date(2026, 9, 3), date(2026, 9, 4)),  # Tuesday after Labor Day
        (date(2026, 9, 9), date(2026, 9, 4), date(2026, 9, 8)),  # Wednesday after Labor Day
        (date(2026, 11, 30), date(2026, 11, 25), date(2026, 11, 27)),  # Monday after Thanksgiving
        (date(2001, 9, 17), date(2001, 9, 7), date(2001, 9, 10)),  # exchanges shut 11-14 September 2001
        (date(2001, 9, 18), date(2001, 9, 10), date(2001, 9, 17)),
    ],
)
def test_other_market_closures(monkeypatch, today, previous, latest):
    # One up, three down: (1 - 3) / 4
    bars = {previous: dict.fromkeys(STOCKS, 5), latest: dict(A=4, B=4, C=6, D=4)}
    assert breadth(monkeypatch, today, bars) == -0.5


@pytest.mark.parametrize("day", [date(2026, 12, 24), date(2026, 12, 28)])
def test_a_stock_without_both_closes_is_left_out(monkeypatch, day):
    # Without D on either day: A and C up, B down, out of three
    bars = CHRISTMAS | {day: {symbol: close for symbol, close in CHRISTMAS[day].items() if symbol != "D"}}
    assert breadth(monkeypatch, date(2026, 12, 29), bars) == pytest.approx(1 / 3)


def test_other_markets_do_not_count(monkeypatch):
    # London trades on Thanksgiving. A, B, C up, D down from the 25th to the 27th: (3 - 1) / 4
    london = ["X.L", "Y.L", "Z.L"]
    bars = {
        date(2026, 11, 25): dict.fromkeys(STOCKS + london, 5),
        date(2026, 11, 26): dict.fromkeys(london, 4),
        date(2026, 11, 27): dict(A=6, B=6, C=6, D=4) | dict.fromkeys(london, 3),
    }
    assert breadth(monkeypatch, date(2026, 11, 30), bars) == 0.5


def test_a_part_loaded_day_is_not_a_session(monkeypatch):
    # Only one of four stocks has the 28th, so the answer is still the 24th against the 23rd
    bars = CHRISTMAS | {date(2026, 12, 28): dict(B=8)}
    assert breadth(monkeypatch, date(2026, 12, 29), bars) == 0.25


@pytest.mark.parametrize("bars", [{}, {date(2026, 12, 28): CHRISTMAS[date(2026, 12, 28)]}])
def test_unknown_breadth_is_empty_not_neutral(monkeypatch, bars):
    assert breadth(monkeypatch, date(2026, 12, 29), bars) is None


@pytest.mark.parametrize("live, expected", [(None, 0.4), (0.0, 0.3)])
def test_rolling_mean_skips_unknown_but_counts_zero(monkeypatch, live, expected):
    # Stored days add up to 1.2: over three when today is unknown, over four when today is a genuine zero
    stored = {date(2026, 12, 22): 0.6, date(2026, 12, 23): 0.3, date(2026, 12, 24): 0.3}
    rows = [
        MarketMetricsDaily(date=day, market_breadth_indicator=value, updated_at=datetime(2026, 12, 29))
        for day, value in stored.items()
    ]
    rolled = with_rows(
        monkeypatch, date(2026, 12, 28), rows, lambda s: market_breadth.compute_live_rolling_breadth(s, live)
    )
    assert rolled == pytest.approx(expected)
