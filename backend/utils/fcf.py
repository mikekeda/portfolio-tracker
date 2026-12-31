"""Free cash flow and its matching revenue, read from cached Yahoo statements.

Yahoo's `info["freeCashflow"]` is a *levered* figure — net of debt service — and
understates statement FCF by more than 30% for 21% of the universe (MSFT 25%,
GOOGL 31%), so margins and yields built on it are wrong. Both figures returned
here span the same periods and are in the reporting currency, which makes the
ratio FX-immune.

Stock-based compensation is deliberately not deducted: these feed quality gates
calibrated on conventional unlevered FCF margin. `utils/dcf.py` does deduct it,
because dilution matters when discounting to a per-share value.
"""

from datetime import date
from typing import Any, Iterable, NamedTuple, Optional

QUARTERS_PER_YEAR = 4

# 18 months: a year, plus the six months AIM companies have to publish the next one.
MAX_ANNUAL_AGE_DAYS = 550

# Yahoo labels the top line differently across statement vintages.
_REVENUE_LABELS = ("Total Revenue", "Operating Revenue")


class TrailingFcf(NamedTuple):
    """Free cash flow and revenue over the same periods, in the reporting currency."""

    fcf: float
    revenue: float


def _number(value: Any) -> Optional[float]:
    """Finite float, or None for absent, NaN, infinite or non-numeric values."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _rows(statement: Optional[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Period rows keyed by ISO date, skipping anything not shaped like a row."""
    if not isinstance(statement, dict):
        return {}
    return {period: row for period, row in statement.items() if isinstance(row, dict)}


def operating_cashflow(row: dict[str, Any]) -> Optional[float]:
    """Yahoo's OCF labels; preserve a valid zero and reject non-finite values."""
    for label in ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities"):
        value = _number(row.get(label))
        if value is not None:
            return value
    return None


def _period_fcf(row: dict[str, Any]) -> Optional[float]:
    """One period's FCF, derived from cash flow and capex when not reported directly."""
    reported = _number(row.get("Free Cash Flow"))
    if reported is not None:
        return reported

    ocf = operating_cashflow(row)
    capex = _number(row.get("Capital Expenditure"))
    if ocf is None or capex is None:
        return None
    return ocf + capex  # Yahoo signs capex negative


def _period_revenue(row: dict[str, Any]) -> Optional[float]:
    """One period's revenue, or None when no known label carries a number."""
    for label in _REVENUE_LABELS:
        revenue = _number(row.get(label))
        if revenue is not None:
            return revenue
    return None


def is_current_year(year_end: str, as_of: Optional[date] = None) -> bool:
    """Whether annual figures to `year_end` are recent enough to show as current on `as_of` (default today)."""
    return ((as_of or date.today()) - date.fromisoformat(year_end)).days <= MAX_ANNUAL_AGE_DAYS


def latest_four_quarters(periods: Iterable[str]) -> list[str]:
    """The four newest quarter ends, newest first; empty unless they are four quarters in a row."""
    quarters = sorted(periods, reverse=True)[:QUARTERS_PER_YEAR]
    if len(quarters) < QUARTERS_PER_YEAR:
        return []
    try:
        dates = [date.fromisoformat(q) for q in quarters]
    except (TypeError, ValueError):
        return []
    # Allow 52/53-week fiscal calendars, but not a missing quarter or duplicate
    # period variants. Four quarter ends normally span about 273 days.
    if (dates[0] - dates[-1]).days > 290 or any(
        not 70 <= (newer - older).days <= 110 for newer, older in zip(dates, dates[1:])
    ):
        return []
    return quarters


def _by_period(cashflow: Optional[dict[str, Any]], income_stmt: Optional[dict[str, Any]]) -> dict[str, TrailingFcf]:
    """Free cash flow and revenue of every period that has both.

    Both sides read the identical key set and need no `info` field to be
    consistent with the statements — Yahoo reports VALE and PBR revenue in BRL
    there while their statements are in USD.
    """
    cashflow_rows, income_rows = _rows(cashflow), _rows(income_stmt)
    periods = {}
    for period in cashflow_rows.keys() & income_rows.keys():
        fcf, revenue = _period_fcf(cashflow_rows[period]), _period_revenue(income_rows[period])
        if fcf is not None and revenue is not None:
            periods[period] = TrailingFcf(fcf, revenue)
    return periods


def trailing_fcf(
    quarterly_cashflow: Optional[dict[str, Any]],
    quarterly_income_stmt: Optional[dict[str, Any]],
    cashflow: Optional[dict[str, Any]],
    income_stmt: Optional[dict[str, Any]],
) -> Optional[TrailingFcf]:
    """Latest free cash flow and matching revenue, trailing-twelve-month where possible.

    Falls back to the most recent fiscal year when the last four quarters aren't
    cached (Yahoo omits quarterly statements for ~19% of the universe, mostly
    non-US listings). None when that year is out of date or a later quarter is known.
    """
    years = {year: row for year, row in _by_period(cashflow, income_stmt).items() if row.revenue > 0}
    newest_year = max(years, default="")

    quarters = _by_period(quarterly_cashflow, quarterly_income_stmt)
    last_four = latest_four_quarters(quarters)
    revenue = sum(quarters[quarter].revenue for quarter in last_four)
    if revenue > 0 and last_four[0] >= newest_year:
        return TrailingFcf(sum(quarters[quarter].fcf for quarter in last_four), revenue)

    if newest_year and newest_year >= max(quarters, default="") and is_current_year(newest_year):
        return years[newest_year]
    return None
