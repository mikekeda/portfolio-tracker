"""Daily returns behind the DCF model's own beta, measured in pounds."""

from datetime import date

import pytest

from backend.utils.dcf import _daily_returns_gbp

MON, TUE, WED, NEXT_WED = date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 9), date(2026, 12, 16)


def test_a_return_includes_the_move_of_the_currency():
    # $10 at 80p is £8; Tuesday's $11 still at 80p is £8.80; Wednesday's $11 at 75p is £8.25.
    returns = _daily_returns_gbp({MON: 10, TUE: 11, WED: 11}, ([MON, WED], [0.80, 0.75]))
    assert returns == {TUE: pytest.approx(0.10), WED: pytest.approx(8.25 / 8.80 - 1)}


def test_pence_need_no_rate():
    assert _daily_returns_gbp({MON: 200, TUE: 210}, None) == {TUE: pytest.approx(0.05)}


def test_no_return_before_the_first_rate_or_across_a_long_gap():
    prices = {MON: 10, TUE: 11, WED: 12, NEXT_WED: 24}
    assert _daily_returns_gbp(prices, ([TUE], [0.80])) == {WED: pytest.approx(12 / 11 - 1)}
    assert _daily_returns_gbp(prices, ([], [])) == {}
