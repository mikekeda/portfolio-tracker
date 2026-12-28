"""Technical indicators, checked against a public example, hand arithmetic or a second method."""

import asyncio
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from backend.utils import technical
from backend.utils.technical import (
    _fx_growth_factor,
    calculate_bb_width,
    calculate_bb_width_percentile,
    calculate_gc_within_sma50,
    calculate_relative_strength_vs_spy,
    calculate_rsi,
    calculate_sma,
    calculate_technical_indicators_for_symbols,
    calculate_volume_contraction,
    calculate_volume_ratio,
    find_golden_cross_in_last_n_days,
)
from config import SPY, TIMEZONE
from models import CurrencyRateDaily, PricesDaily
from postgres_helpers import postgres_database

# Closes of the StockCharts ChartSchool RSI example, and the 14-day RSI by its rule: the first averages
# are plain 14-day means, then Wilder smoothing. (Libraries that smooth from zero give other values.)
EXAMPLE_CLOSES = [
    44.3389, 44.0902, 44.1497, 43.6124, 44.3278, 44.8264, 45.0955, 45.4245, 45.8433, 46.0826, 45.8931,
    46.0328, 45.6140, 46.2820, 46.2820, 46.0028, 46.0328, 46.4116, 46.2222, 45.6439, 46.2122, 46.2521,
    45.7137, 46.4515, 45.7835, 45.3548, 44.0288, 44.1783, 44.2181, 44.5672, 43.4205, 42.6628, 43.1314,
]  # fmt: skip
EXAMPLE_RSI = [
    70.53, 66.32, 66.55, 69.41, 66.36, 57.97, 62.93, 63.26, 56.06, 62.38, 54.71, 50.42, 39.99, 41.46, 41.87,
    45.46, 37.30, 33.08, 37.77,
]  # fmt: skip


def random_walk(days, seed=3, volatility=0.015):
    steps = np.random.default_rng(seed).normal(0.0004, volatility, days)
    return list(100 * np.cumprod(1 + steps))


# --- RSI ---


@pytest.mark.parametrize("closes, expected", list(enumerate(EXAMPLE_RSI, start=15)))
def test_rsi_follows_wilders_definition_on_a_public_example(closes, expected):
    assert calculate_rsi(EXAMPLE_CLOSES[:closes]) == pytest.approx(expected, abs=0.01)


def test_rsi_extremes_and_midpoint():
    assert calculate_rsi([100 + day for day in range(30)]) == 100
    assert calculate_rsi([100 - day for day in range(30)]) == pytest.approx(0)
    # Seven £1 gains and seven £1 losses: average gain equals average loss.
    assert calculate_rsi([100, 101] * 7 + [100]) == pytest.approx(50)


def test_rsi_needs_fourteen_price_changes():
    assert calculate_rsi(EXAMPLE_CLOSES[:14]) is None
    assert calculate_rsi(EXAMPLE_CLOSES[:15]) is not None


# --- Moving averages and crosses ---


def test_sma_averages_only_the_latest_closes():
    assert calculate_sma([1000, 1, 2, 3], 3) == 2
    assert calculate_sma([1, 2], 3) is None


def test_distance_from_sma50_is_a_signed_fraction():
    # 49 closes of 100 and one of 150 average 101; one of 50 averages 99.
    assert calculate_gc_within_sma50([100] * 49 + [150]) == pytest.approx(49 / 101)
    assert calculate_gc_within_sma50([100] * 49 + [50]) == pytest.approx(-49 / 99)
    assert calculate_gc_within_sma50([100] * 49) is None


@pytest.mark.parametrize("new_level", [200, 50], ids=["golden", "death"])
@pytest.mark.parametrize("days_at_new_level, expected", [(1, 0), (2, 1), (60, 59), (90, None)])
def test_cross_age_counts_sessions_since_the_averages_crossed(new_level, days_at_new_level, expected):
    # After a long flat stretch, the 50-day average leaves the 200-day one on the first day of the move.
    prices = [100] * 250 + [new_level] * days_at_new_level
    assert find_golden_cross_in_last_n_days(prices, 60) == expected


@pytest.mark.parametrize("seed", range(12))
def test_cross_age_agrees_with_rolling_averages_from_pandas(seed):
    prices = pd.Series(random_walk(420, seed))
    above = (prices.rolling(50).mean() > prices.rolling(200).mean())[199:].to_numpy()
    changes = np.flatnonzero(above[1:] != above[:-1])
    age = len(above) - 2 - changes[-1] if len(changes) else None
    expected = age if age is not None and age < 60 else None
    assert find_golden_cross_in_last_n_days(list(prices), 60) == expected


def test_steady_trend_and_short_history_have_no_cross():
    assert find_golden_cross_in_last_n_days([100 + day for day in range(300)], 60) is None
    assert find_golden_cross_in_last_n_days([100] * 198 + [200], 60) is None


# --- Bollinger Band width ---


def test_band_width_is_four_population_deviations_over_the_average():
    # Ten closes of 90 and ten of 110: mean 100, deviation 10, bands at 80 and 120.
    assert calculate_bb_width([90, 110] * 10, 20) == pytest.approx(0.40)
    assert calculate_bb_width([5000] + [90, 110] * 10, 20) == pytest.approx(0.40)
    assert calculate_bb_width([90, 110] * 9 + [90], 20) is None


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("share", [0.1, 0.3, 0.9])
def test_width_percentile_agrees_with_numpy(seed, share):
    prices = pd.Series(random_walk(400, seed))
    widths = (4 * prices.rolling(20).std(ddof=0) / prices.rolling(20).mean()).iloc[-126:]
    result = calculate_bb_width_percentile(list(prices), 20, 126, share)
    lower, upper = (np.percentile(widths, share * 100, method=side) for side in ("lower", "higher"))
    assert lower * (1 - 1e-9) <= result <= upper * (1 + 1e-9)


def test_quiet_stock_is_inside_its_tightest_30_percent_and_a_volatile_one_is_not():
    calm, wild = random_walk(200, volatility=0.002), random_walk(200, volatility=0.03)
    for prices, tight in [(wild + calm[:25], True), (calm + wild[:25], False)]:
        threshold = calculate_bb_width_percentile(prices, 20, 126, 0.30)
        assert bool(calculate_bb_width(prices, 20) <= threshold) is tight


def test_width_percentile_needs_the_full_lookback():
    # 126 widths of 20 closes each need at least 145 closes.
    assert calculate_bb_width_percentile(random_walk(144), 20, 126, 0.30) is None
    assert calculate_bb_width_percentile(random_walk(146), 20, 126, 0.30) is not None


# --- Volume ---


def test_volume_ratio_compares_today_with_the_twenty_days_before():
    assert calculate_volume_ratio([100] * 20 + [250]) == 2.5
    assert calculate_volume_ratio([9999] + [100] * 20 + [250]) == 2.5
    assert calculate_volume_ratio([100] * 20) is None
    assert calculate_volume_ratio([0] * 20 + [250]) is None


def test_volume_contracts_when_the_last_month_is_quieter_than_the_quarter():
    assert calculate_volume_contraction([100] * 40 + [99] * 20) is True
    assert calculate_volume_contraction([100] * 40 + [101] * 20) is False
    assert calculate_volume_contraction([100] * 60) is False
    # Volume before the 60-day window is irrelevant.
    assert calculate_volume_contraction([9999] * 50 + [100] * 40 + [200] * 20) is False
    assert calculate_volume_contraction([100] * 59) is None


# --- Relative strength in pounds ---


def test_relative_strength_is_the_lead_over_the_benchmark_in_percent():
    # £100 became £200 in the stock and £125 in the benchmark: 200/125 is a 60% lead.
    stock, benchmark = [7] + [100] * 125 + [200], [9] + [100] * 125 + [125]
    assert calculate_relative_strength_vs_spy(stock, benchmark) == pytest.approx(60)
    # A dollar that lost 10% leaves a UK holder with £180: 180/125 is a 44% lead.
    assert calculate_relative_strength_vs_spy(stock, benchmark, 0.9) == pytest.approx(44)
    assert calculate_relative_strength_vs_spy(benchmark, stock) == pytest.approx(-37.5)


def test_relative_strength_needs_six_months_of_both_series():
    assert calculate_relative_strength_vs_spy([100] * 125, [100] * 126) is None
    assert calculate_relative_strength_vs_spy([100] * 126, [100] * 125) is None
    assert calculate_relative_strength_vs_spy([100] * 126, []) is None


def test_fx_growth_spans_the_same_window_as_the_prices():
    sessions = [day.date() for day in pd.bdate_range("2026-01-05", periods=130)]
    window_start = sessions[-126]
    rates = {
        sessions[0]: 0.50,  # before the window
        window_start - timedelta(days=1): 0.75,  # none on the first day itself, so the last known one applies
        sessions[-1]: 0.90,
        sessions[-1] + timedelta(days=1): 5.0,  # after the window
    }
    assert _fx_growth_factor((list(rates), list(rates.values())), sessions) == pytest.approx(0.90 / 0.75)


# --- Database assembly ---


def price_rows(symbol, closes, volumes, last_day):
    days = pd.bdate_range(end=last_day, periods=len(closes))
    return [
        PricesDaily(
            symbol=symbol,
            date=day.date(),
            open_price=1,
            high_price=1,
            low_price=1,
            close_price=close * 3,  # indicators must use the adjusted close, not this
            adj_close_price=close,
            volume=volume,
            updated_at=datetime(2026, 1, 1),
        )
        for day, close, volume in zip(days, closes, volumes)
    ]


def test_every_field_holds_the_indicator_it_is_named_after():
    today = datetime.now(TIMEZONE).date()
    closes, volumes = random_walk(280, seed=2), [100 + day % 7 for day in range(280)]

    async def run():
        async with postgres_database() as factory:
            async with factory.begin() as session:
                session.add_all(price_rows("ACME", closes, volumes, today))
            async with factory() as session:
                return await calculate_technical_indicators_for_symbols(["ACME"], session)

    fields = asyncio.run(run())[1]["ACME"]
    series, traded = pd.Series(closes), pd.Series(volumes)
    average, deviation = series.rolling(20).mean(), series.rolling(20).std(ddof=0)
    widths = 4 * deviation / average
    for days in (20, 50, 200):
        assert fields[f"sma_{days}"] == pytest.approx(series.tail(days).mean())
    assert fields["gc_within_sma50_frac"] == pytest.approx(closes[-1] / series.tail(50).mean() - 1)
    assert fields["bb_width_20"] == pytest.approx(widths.iloc[-1])
    assert fields["bb_width_20_p30_6m"] == pytest.approx(np.percentile(widths.tail(126), 30, method="lower"))
    assert fields["volume_ratio"] == pytest.approx(volumes[-1] / traded.iloc[-21:-1].mean())
    assert fields["vol20_lt_vol60"] == (traded.tail(20).mean() < traded.tail(60).mean())
    above = (series.rolling(50).mean() > series.rolling(200).mean()).tail(81).to_numpy()
    crossings = np.flatnonzero(above[1:] != above[:-1])
    assert fields["gc_days_since"] == 79 - crossings[-1]
    assert fields["rs_6m_vs_spy"] is None  # no benchmark prices stored


def test_indicators_are_built_per_symbol_from_adjusted_closes_in_pounds(monkeypatch):
    today = datetime.now(TIMEZONE).date()
    doubled, volumes = [100.0] * 125 + [200.0], [100] * 125 + [250]
    calculate = technical.calculate_rsi

    def rsi_that_fails_on_one_stock(prices, *args):
        if prices[0] == 13:
            raise ValueError("corrupt series")
        return calculate(prices, *args)

    monkeypatch.setattr(technical, "calculate_rsi", rsi_that_fails_on_one_stock)

    async def run():
        async with postgres_database() as factory:
            async with factory.begin() as session:
                for symbol, closes in {
                    "BAD": [13.0] * 126,
                    "USD_STOCK": doubled,
                    "GBX_STOCK": doubled,
                    SPY: [100.0] * 125 + [125.0],
                }.items():
                    # Newest first, so the result cannot rely on insertion order.
                    session.add_all(reversed(price_rows(symbol, closes, volumes, today)))
                for day, rate in [(today - timedelta(days=300), 0.80), (today - timedelta(days=1), 0.72)]:
                    session.add(
                        CurrencyRateDaily(
                            from_currency="USD", to_currency="GBP", date=day, rate=rate, updated_at=datetime(2026, 1, 1)
                        )
                    )
            async with factory() as session:
                return await calculate_technical_indicators_for_symbols(
                    ["BAD", "USD_STOCK", "GBX_STOCK"], session, {"USD_STOCK": "USD", "GBX_STOCK": "GBX"}
                )

    rsi, indicators = asyncio.run(run())
    assert set(rsi) == set(indicators) == {"USD_STOCK", "GBX_STOCK"}
    assert rsi["USD_STOCK"] == 100
    assert indicators["USD_STOCK"]["sma_20"] == pytest.approx(105)  # nineteen closes of 100, one of 200
    assert indicators["USD_STOCK"]["sma_50"] == pytest.approx(102)
    assert indicators["USD_STOCK"]["sma_200"] is None
    assert indicators["USD_STOCK"]["volume_ratio"] == 2.5
    # 200/125 is +60% in local terms; the dollar's fall from 0.80 to 0.72 takes a tenth off the stock.
    assert indicators["GBX_STOCK"]["rs_6m_vs_spy"] == pytest.approx(60)
    assert indicators["USD_STOCK"]["rs_6m_vs_spy"] == pytest.approx(44)
