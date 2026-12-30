"""Momentum must survive a holiday on the day it looks back to: markets close on different days."""

import pandas as pd
import pytest

from backend.agent.backtest.data import compute_technicals
from config import SPY

ROWS = 260


def prices(**columns):
    """One row per weekday, the last being the decision day."""
    return pd.DataFrame(columns, index=pd.bdate_range(end="2026-12-28", periods=ROWS).date)


def stock(closed=()):
    """150 today, 120 a month ago, 100 six months ago and 60 a year ago, without a price `closed` rows back."""
    close = [60 if ago >= 252 else 100 if ago >= 126 else 120 if ago >= 21 else 150 for ago in range(ROWS)]
    return [None if ago in closed else close[ago] for ago in reversed(range(ROWS))]


def index_fund(closed=()):
    """110 now, 100 six months ago and before."""
    return [None if ago in closed else (100 if ago >= 126 else 110) for ago in reversed(range(ROWS))]


def today(technicals, name):
    return technicals[name]["US"].iloc[-1]


# 126 and 127 together are Christmas Day and Boxing Day in London.
@pytest.mark.parametrize("closed", [(), (21,), (126,), (252,), (21, 126, 252), (126, 127)])
def test_a_closed_market_on_the_look_back_day_does_not_erase_momentum(closed):
    technicals = compute_technicals(prices(US=stock(closed), **{SPY: index_fund()}).astype(float))
    assert today(technicals, "mom_12_1") == pytest.approx(120 / 60 - 1)  # from a year ago to a month ago
    assert today(technicals, "mom_6m") == pytest.approx(150 / 100 - 1)
    assert today(technicals, "rs_6m_vs_spy") == pytest.approx(0.50 - 0.10)


@pytest.mark.parametrize("closed", [(0,), (126,)])
def test_a_london_holiday_does_not_erase_strength_against_the_index(closed):
    technicals = compute_technicals(prices(US=stock(), **{SPY: index_fund(closed)}).astype(float))
    assert today(technicals, "rs_6m_vs_spy") == pytest.approx(0.50 - 0.10)


def test_a_long_suspension_is_not_bridged():
    # No price for three weeks around the day six months ago: any figure would describe another period.
    technicals = compute_technicals(prices(US=stock(range(120, 135)), **{SPY: index_fund()}).astype(float))
    assert pd.isna(today(technicals, "mom_6m"))


def test_a_stock_that_did_not_trade_today_has_no_momentum_today():
    technicals = compute_technicals(prices(US=stock((0,)), **{SPY: index_fund()}).astype(float))
    assert pd.isna(today(technicals, "mom_6m"))
