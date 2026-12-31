"""Unit tests for the historical P/E helpers.

Pure stdlib — runnable without the app's dependencies:

    python tests/test_pe_history.py
    pytest tests/test_pe_history.py
"""

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.utils.pe_history import (
    MIN_PE_SAMPLE,
    avg_pe,
    basis_matches,
    harmonic_mean_pe,
    pe_series,
)

TODAY = date(2026, 8, 2)


def pes(*pairs):
    return {day: {"stock_price": 100.0, "pe_ratio": pe} for day, pe in pairs}


def quarterly(count, pe):
    """`count` quarter-ends counting backwards from start, all at the same P/E."""
    out = {}
    year, month = 2026, 6
    for _ in range(count):
        out[date(year, month, 30).isoformat()] = {"stock_price": 100.0, "pe_ratio": pe}
        month -= 3
        if month <= 0:
            month += 12
            year -= 1
    return out


def test_pe_series_excludes_forward_estimates_and_stale_points():
    data = pes(("2026-12-31", 40.0), ("2026-06-30", 20.0), ("2019-06-30", 10.0))
    got = pe_series(data, TODAY, years=5)
    # The 2026-12-31 key is a Wisesheets forward estimate; 2019 is outside 5y.
    assert [d.isoformat() for d, _ in got] == ["2026-06-30"], got


def test_pe_series_leaves_out_ratios_measured_on_one_quarter():
    # Stored without a price: Uber's December 2025 quarter alone reads 145.9, its twelve months 17.0.
    data = pes(("2025-12-31", 17.0)) | {"2026-03-31": {"stock_price": None, "ttm_eps": None, "pe_ratio": 145.9}}
    assert pe_series(data, TODAY, years=5) == [(date(2025, 12, 31), 17.0)]


def test_pe_series_drops_non_positive_and_sorts_oldest_first():
    data = pes(("2026-06-30", 20.0), ("2025-06-30", -5.0), ("2024-06-30", 10.0))
    assert [pe for _, pe in pe_series(data, TODAY, years=5)] == [10.0, 20.0]


def test_harmonic_mean_is_not_dragged_by_a_trough_quarter():
    # A single 400x quarter would pull an arithmetic mean to ~85; the harmonic
    # mean of the earnings yields stays near the typical multiple.
    values = [10.0] * (MIN_PE_SAMPLE - 1) + [400.0]
    got = harmonic_mean_pe(values)
    assert got is not None and got < 12.0, got
    assert sum(values) / len(values) > 45.0


def test_harmonic_mean_needs_a_minimum_sample():
    assert harmonic_mean_pe([10.0] * (MIN_PE_SAMPLE - 1)) is None
    assert harmonic_mean_pe([]) is None
    assert harmonic_mean_pe([10.0] * MIN_PE_SAMPLE) is not None


def test_avg_pe_matches_harmonic_mean_of_the_series():
    data = quarterly(MIN_PE_SAMPLE, 25.0)
    assert abs(avg_pe(data, TODAY) - 25.0) < 1e-9
    assert avg_pe({}, TODAY) is None


def yahoo(price, trailing_pe):
    return {"currentPrice": price, "trailingPE": trailing_pe}


def test_a_price_fall_is_not_another_kind_of_earnings():
    # Nvidia: 12 months of earnings were 9.34 a share in October at $210.96, and 9.31 in December at $136.67.
    october = {"2026-10-25": {"stock_price": 210.96, "pe_ratio": 22.597}}
    assert basis_matches(october, date(2026, 12, 31), yahoo(136.67, 14.68)) is True


def test_a_stock_split_is_not_another_kind_of_earnings():
    # Ten for one: a tenth of the price and of the earnings, until the history is refreshed.
    assert basis_matches(quarterly(4, 20.0), TODAY, yahoo(10.0, 20.0)) is True


def test_different_earnings_do_not_match():
    # At the same price, against a P/E of 20 on 5 a share in the history.
    history = quarterly(4, 20.0)
    assert basis_matches(history, TODAY, yahoo(100.0, 30.5)) is True  # 3.28 a share: 34.4% below
    assert basis_matches(history, TODAY, yahoo(100.0, 31.0)) is False  # 3.23 a share: 35.5% below
    assert basis_matches(history, TODAY, yahoo(100.0, 12.5)) is False  # 8 a share, and a P/E 37.5% below


def test_a_moderate_change_of_pe_is_enough_during_a_split():
    # Two for one, and the price up 30% since: 10 a share became 5.
    assert basis_matches(quarterly(4, 10.0), TODAY, yahoo(65.0, 13.0)) is True


def test_basis_is_judged_by_the_newest_profitable_point_known_today():
    # Forward estimates, losses and single quarters are not twelve months of earnings to compare with.
    history = pes(("2026-03-31", 40.0), ("2026-06-30", 20.0), ("2026-07-15", -8.0), ("2026-12-31", 5.0))
    history["2026-07-31"] = {"stock_price": None, "ttm_eps": None, "pe_ratio": 90.0}
    assert basis_matches(history, TODAY, yahoo(100.0, 20.0)) is True
    assert basis_matches(history, TODAY, yahoo(100.0, 40.0)) is False


def test_basis_matches_is_false_without_a_recent_scraped_point():
    # Nine months before 2 August 2026 is 2 November 2025.
    assert basis_matches(pes(("2025-11-02", 20.0)), TODAY, yahoo(100.0, 20.0)) is True
    assert basis_matches(pes(("2025-11-01", 20.0)), TODAY, yahoo(100.0, 20.0)) is False


def test_basis_is_unknown_without_a_trailing_pe_or_a_price():
    assert basis_matches(quarterly(4, 20.0), TODAY, yahoo(None, 20.0)) is None
    assert basis_matches(quarterly(4, 20.0), TODAY, yahoo(100.0, None)) is None
    assert basis_matches(quarterly(4, 20.0), TODAY, yahoo(100.0, -5.0)) is None


def test_yahoo_can_give_the_price_under_its_other_name():
    info = {"regularMarketPrice": 100.0, "trailingPE": 20.0}
    assert basis_matches(quarterly(4, 20.0), TODAY, info) is True


def test_leap_day_does_not_crash_the_window_shift():
    data = pes(("2024-02-29", 15.0))
    # Shifting 5y off a 29 Feb `today` has no same-day counterpart; it clamps to
    # the 28th rather than raising, and the window still spans the point.
    assert [pe for _, pe in pe_series(data, date(2028, 2, 29), years=5)] == [15.0]
    assert [pe for _, pe in pe_series(data, date(2029, 2, 28), years=5)] == [15.0]
    assert pe_series(data, date(2029, 3, 1), years=5) == []


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted({k: v for k, v in globals().items() if k.startswith("test_")}.items()):
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL {name}: {e}")
    sys.exit(1 if failures else 0)
