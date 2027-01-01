"""Multi-period trends from quarterly statements.

Everything else in the fundamentals stack reads a single TTM snapshot, which
cannot tell a decade of compounding from one cyclical rebound. These helpers are
the only place a direction is measured.

Pure stdlib — keep it importable without the venv so `tests/` can cover it.
"""

from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

from backend.utils.fcf import is_current_year, latest_four_quarters

QUARTERS_PER_YEAR = 4
# Trends are measured as newest-minus-oldest over four quarters rather than an
# OLS slope: four points is too few for a regression to mean anything.
TREND_QUARTERS = 4
# Below two YoY pairs the average is just one comparison, which `revenue_growth`
# already carries.
MIN_YOY_PAIRS = 2
# Yahoo can date a quarter some days later in `info` than in the statements; the next one is 82 or more later.
SAME_QUARTER = timedelta(days=45)


def most_recent_quarter(info: dict[str, Any]) -> Optional[date]:
    """Yahoo's mostRecentQuarter as a date. It is a Unix timestamp, not an ISO string."""
    raw = info.get("mostRecentQuarter")
    if raw is None:
        return None
    try:
        return datetime.fromtimestamp(int(raw), tz=timezone.utc).date()
    except (TypeError, ValueError, OSError):
        return None


def newer_quarter(info: dict[str, Any], report_date: date) -> Optional[date]:
    """End of the newest quarter Yahoo has results for, if it is later than `report_date`."""
    quarter = most_recent_quarter(info)
    return quarter if quarter and quarter > report_date else None


def sorted_periods(statement: Optional[dict[str, Any]]) -> list[str]:
    """Period keys newest first."""
    if not statement:
        return []
    return sorted(statement, reverse=True)


def _margin(is_stmt: dict[str, Any], numerator_keys: tuple[str, ...]) -> Optional[float]:
    """Margin as a percentage of revenue for one period."""
    revenue = is_stmt.get("Total Revenue") or is_stmt.get("Operating Revenue")
    if not revenue:
        return None

    for key in numerator_keys:
        value = is_stmt.get(key)
        if value is not None:
            return value / revenue * 100.0
    return None


def margin_series(
    quarterly_income_stmt: Optional[dict[str, Any]],
    numerator_keys: tuple[str, ...],
    quarters: int = TREND_QUARTERS,
) -> list[float]:
    """Margin percentages, newest first. Empty unless every quarter is computable."""
    periods = sorted_periods(quarterly_income_stmt)[:quarters]
    if len(periods) < quarters:
        return []

    series = [_margin(quarterly_income_stmt[p], numerator_keys) for p in periods]  # type: ignore[index]
    return [] if any(v is None for v in series) else series  # type: ignore[misc]


def trend(series: list[float]) -> Optional[float]:
    """Change from oldest to newest across the series, in the series' own units.

    Positive means improving. None when the series is too short to have a
    direction — never 0, which would read as "flat".
    """
    if len(series) < 2:
        return None
    return series[0] - series[-1]


def gross_margin_trend(quarterly_income_stmt: Optional[dict[str, Any]]) -> Optional[float]:
    """Percentage-point change in gross margin over the last four quarters."""
    return trend(margin_series(quarterly_income_stmt, ("Gross Profit",)))


def operating_margin_trend(quarterly_income_stmt: Optional[dict[str, Any]]) -> Optional[float]:
    """Percentage-point change in operating margin over the last four quarters."""
    return trend(margin_series(quarterly_income_stmt, ("Operating Income", "EBIT")))


def _operating_rows(income_stmt: Optional[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Periods with both operating income and revenue."""
    # Yahoo lists a new quarter weeks before its operating income. Not EBIT: that includes investment gains.
    return {
        period: row
        for period, row in (income_stmt or {}).items()
        if row.get("Operating Income") is not None and (row.get("Total Revenue") or 0) > 0
    }


def operating_margin_ttm(quarterly_income_stmt: Optional[dict[str, Any]]) -> Optional[float]:
    """Operating income as a percentage of revenue over the last four quarters with figures.

    None when those aren't four quarters in a row.
    """
    rows = _operating_rows(quarterly_income_stmt)
    quarters = latest_four_quarters(rows)
    if not quarters:
        return None
    return sum(rows[q]["Operating Income"] for q in quarters) / sum(rows[q]["Total Revenue"] for q in quarters) * 100.0


def operating_margin(
    info: dict[str, Any],
    quarterly_income_stmt: Optional[dict[str, Any]],
    income_stmt: Optional[dict[str, Any]],
) -> Optional[float]:
    """Operating margin in percent over the last twelve months: the lower of Yahoo's own figure and the statements.

    Without four quarters the fiscal year stands in. Yahoo's counts alone while it covers a newer quarter.
    """
    rows, margin = _operating_rows(quarterly_income_stmt), operating_margin_ttm(quarterly_income_stmt)
    if margin is None:
        rows = _operating_rows(income_stmt)
        margin = _margin(rows[max(rows)], ("Operating Income",)) if rows else None
    yahoo = info.get("operatingMargins")
    # Yahoo sends 0 when it has no figure.
    if not yahoo:
        return margin if rows and is_current_year(max(rows)) else None
    if margin is None or newer_quarter(info, date.fromisoformat(max(rows)) + SAME_QUARTER):
        return yahoo * 100.0
    # Either can leave out charges or part of the revenue; the lower one flatters least.
    return min(yahoo * 100.0, margin)


def revenue_growth_yoy_avg(quarterly_income_stmt: Optional[dict[str, Any]]) -> Optional[float]:
    """Mean year-on-year quarterly revenue growth, as a percentage.

    Averages up to four YoY comparisons to smooth the single-period growth that
    makes a cyclical rebound look like durable compounding.

    Yahoo populates revenue for only 5 quarters however many columns it returns,
    which yields exactly one pair — matching `revenue_growth` to within 1pp for
    91 of 110 instruments measured. Hence MIN_YOY_PAIRS: below it this restates a
    field we already have. Stays None until merged history reaches 6 quarters.
    """
    periods = sorted_periods(quarterly_income_stmt)

    rates: list[float] = []
    for i in range(TREND_QUARTERS):
        if i + QUARTERS_PER_YEAR >= len(periods):
            break
        current = quarterly_income_stmt[periods[i]]  # type: ignore[index]
        year_ago = quarterly_income_stmt[periods[i + QUARTERS_PER_YEAR]]  # type: ignore[index]
        now = current.get("Total Revenue") or current.get("Operating Revenue")
        then = year_ago.get("Total Revenue") or year_ago.get("Operating Revenue")
        if not now or not then or then <= 0:
            break
        rates.append((now / then - 1) * 100.0)

    if len(rates) < MIN_YOY_PAIRS:
        return None
    return sum(rates) / len(rates)


def eps_next_quarter_growth(estimates: Optional[dict[str, Any]], horizon: str = "+1q") -> Optional[float]:
    """Consensus EPS growth for the next quarter, as a percentage."""
    row = ((estimates or {}).get("earnings_estimate") or {}).get(horizon)
    if not row:
        return None

    growth = row.get("growth")
    return growth * 100.0 if growth is not None else None


def eps_revision_ratio(estimates: Optional[dict[str, Any]], horizon: str = "0q") -> Optional[float]:
    """Net 30-day EPS revision breadth in [-1, 1], or None when nobody revised.

    +1 means every revision was upward. `estimates` is the payload stored by
    update_data; `horizon` keys into yfinance's eps_revisions frame.
    """
    revisions = (estimates or {}).get("eps_revisions") or {}
    row = revisions.get(horizon)
    if not row:
        return None

    up = row.get("upLast30days")
    down = row.get("downLast30days")
    if up is None or down is None:
        return None

    total = up + down
    if total <= 0:
        return None
    return (up - down) / total
