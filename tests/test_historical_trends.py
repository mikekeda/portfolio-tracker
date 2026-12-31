"""Analyst and P/E trends shown on Holdings, on histories short enough to work out by hand.

Analyst histories here cover at most a year: how older months should count is an open bug (B2 in docs/reviews).
"""

from datetime import datetime
from types import SimpleNamespace

import pytest
from dateutil.relativedelta import relativedelta

from backend.views._shared import calculate_historical_trends
from config import TIMEZONE

TODAY = datetime.now(TIMEZONE).date()


def trends(recommendations=None, pes=None, trailing_pe=None, price=100.0):
    info = {"trailingPE": trailing_pe, "currentPrice": price}
    yahoo = SimpleNamespace(recommendations=recommendations, pes=pes, info=info)
    return calculate_historical_trends(SimpleNamespace(instrument=SimpleNamespace(yahoo=yahoo)))


def month(ago):
    return (TODAY.replace(day=1) - relativedelta(months=ago)).isoformat()


def ratings(strong_buy=0, buy=0, hold=0, sell=0, strong_sell=0):
    return {"strongBuy": strong_buy, "buy": buy, "hold": hold, "sell": sell, "strongSell": strong_sell}


def test_a_shift_from_hold_to_strong_buy_is_the_full_scale_up():
    # Scores run from -1 (all strong sell) to +1 (all strong buy): 0, 0.5, 1 rises in a straight line.
    history = {month(0): ratings(strong_buy=8), month(2): ratings(hold=8), month(1): ratings(buy=8)}
    result = trends(history)
    assert result["recommendation_delta_12m"] == pytest.approx(1)
    assert result["recommendation_trend"] == pytest.approx(1)


def test_downgrades_are_negative_and_weighted_by_strength():
    # Eight analysts each month: (2*4 + 4) / 16 = 0.75 falls to (4 - 1 - 2*2) / 16 = -0.0625.
    before, after = ratings(strong_buy=4, buy=4), ratings(buy=4, hold=1, sell=1, strong_sell=2)
    result = trends({month(1): before, month(0): after})
    assert result["recommendation_delta_12m"] == pytest.approx(-0.8125)
    assert result["recommendation_trend"] == pytest.approx(-1)


def test_trend_measures_how_steady_the_change_was():
    # Scores 0, 1, 0.5 against months 1, 2, 3: covariance 0.5, spreads sqrt(2) and sqrt(0.5), correlation 0.5.
    result = trends({month(2): ratings(hold=8), month(1): ratings(strong_buy=8), month(0): ratings(buy=8)})
    assert result["recommendation_trend"] == pytest.approx(0.5)
    assert result["recommendation_delta_12m"] == pytest.approx(0.5)


def test_more_analysts_with_the_same_view_is_no_change():
    result = trends({month(1): ratings(buy=2, sell=2), month(0): ratings(buy=20, sell=20)})
    assert result["recommendation_delta_12m"] == result["recommendation_trend"] == 0


def test_months_nobody_rated_are_skipped():
    history = {month(3): ratings(), month(2): ratings(hold=5), month(1): ratings(buy=1), month(0): ratings()}
    assert trends(history)["recommendation_delta_12m"] == pytest.approx(0.5)


def quarterly(*newest_first):
    """{date: P/E} for quarter ends counting back from three weeks ago."""
    latest = TODAY - relativedelta(weeks=3)
    return {
        (latest - relativedelta(months=3 * age)).isoformat(): {"stock_price": 100.0, "pe_ratio": pe}
        for age, pe in enumerate(newest_first)
    }


def test_pe_trends_against_a_steady_past():
    result = trends(pes=quarterly(*[20] * 12), trailing_pe=25)
    assert result["avg_pe"] == pytest.approx(20)
    assert result["pe_1y_trend_pct"] == pytest.approx(25)  # 20 to 25
    assert result["pe_5y_avg_vs_current_pct"] == pytest.approx(-20)  # the average is a fifth below today
    assert result["pe_basis_matches"] is True


def test_average_pe_weighs_earnings_yields_not_multiples():
    # Yields of 10% and 2.5% average 6.25%, a P/E of 16. Averaging the multiples would say 25.
    assert trends(pes=quarterly(*[40, 10] * 4), trailing_pe=40)["avg_pe"] == pytest.approx(16)


def test_one_year_trend_compares_with_the_last_figure_known_a_year_ago():
    # Three weeks, then 3, 6, 9 and 12 months earlier: only the fifth figure is a full year old.
    assert trends(pes=quarterly(30, 28, 26, 24, 15, 12, 10, 10), trailing_pe=30)["pe_1y_trend_pct"] == pytest.approx(
        100
    )


def test_no_one_year_trend_from_a_figure_that_is_years_old():
    # Profitable now and two years ago, with losses in between: nothing to compare a year back.
    history = quarterly(20, 20) | {(TODAY - relativedelta(years=2)).isoformat(): {"stock_price": 100.0, "pe_ratio": 60}}
    result = trends(pes=history, trailing_pe=20)
    assert result["pe_basis_matches"] is True
    assert result["pe_1y_trend_pct"] is None


def test_forward_estimates_and_losses_do_not_count_as_history():
    history = quarterly(*[20] * 8)
    history[(TODAY + relativedelta(months=6)).isoformat()] = {"stock_price": 100.0, "pe_ratio": 5}
    history[(TODAY - relativedelta(months=2)).isoformat()] = {"stock_price": 100.0, "pe_ratio": -8}
    history[(TODAY - relativedelta(years=6)).isoformat()] = {"stock_price": 100.0, "pe_ratio": 500}
    result = trends(pes=history, trailing_pe=20)
    assert result["avg_pe"] == pytest.approx(20)
    assert result["pe_1y_trend_pct"] == pytest.approx(0)


def test_a_stock_that_halved_on_the_same_earnings_is_cheap_against_its_history():
    result = trends(pes=quarterly(*[20] * 12), trailing_pe=10, price=50.0)
    assert result["pe_1y_trend_pct"] == pytest.approx(-50)
    assert result["pe_5y_avg_vs_current_pct"] == pytest.approx(100)  # the average is twice today's


def test_no_trend_when_yahoo_and_the_history_measure_different_earnings():
    result = trends(pes=quarterly(*[20] * 12), trailing_pe=40)
    assert result["pe_basis_matches"] is False
    assert result["pe_1y_trend_pct"] is None and result["pe_5y_avg_vs_current_pct"] is None
    assert result["avg_pe"] == pytest.approx(20)  # still a fact about the past


@pytest.mark.parametrize("trailing_pe", [None, -5])
def test_loss_making_or_unknown_pe_has_an_average_but_no_trend(trailing_pe):
    result = trends(pes=quarterly(*[20] * 12), trailing_pe=trailing_pe)
    assert result["avg_pe"] == pytest.approx(20)
    assert result["pe_1y_trend_pct"] is None and result["pe_5y_avg_vs_current_pct"] is None


def test_a_holding_without_yahoo_data_has_no_trends():
    result = calculate_historical_trends(SimpleNamespace(instrument=SimpleNamespace(yahoo=None)))
    assert set(result.values()) == {None}
