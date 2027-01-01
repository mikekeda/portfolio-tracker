"""When a stored earnings report was made public."""

from datetime import date
from typing import Any, Mapping, Optional

# Nobody reports a quarter within days of its end: results that close belong to an earlier one.
MIN_DAYS_TO_RESULTS = 5
# Annual reports can follow the year's end by almost three months.
MAX_DAYS_TO_RESULTS = 90
# A foreign paper (6-K) filed this soon after results, with no others due for a while, holds those results.
FILED_AFTER_RESULTS_DAYS = 10
NEXT_RESULTS_DAYS = 60


def announcement_date(report_date: date, metrics: dict[str, Any], yahoo_earnings: Mapping[str, Any]) -> Optional[date]:
    """The day the results in a report came out, or None when it isn't known.

    `report_date` is the day of the announcement for UK reports, the end of the period for most
    others, and the day of filing for some foreign ones. `yahoo_earnings` is
    InstrumentYahoo.earnings, keyed by results date, past and coming.
    """
    report_type = metrics.get("report_type") or ""  # the oldest reports have none
    if report_type == "PR":
        return date.fromisoformat(metrics["release_date"])
    if report_type.startswith("RNS-"):
        return report_date
    # Days from the report to each results day.
    gaps = {(day - report_date).days: day for day in (date.fromisoformat(stamp[:10]) for stamp in yahoo_earnings)}
    earliest = 0 if report_type == "6-K" else MIN_DAYS_TO_RESULTS
    gap = min((days for days in gaps if earliest <= days <= MAX_DAYS_TO_RESULTS), default=None)
    if report_type == "6-K" and (gap is None or gap > NEXT_RESULTS_DAYS):
        gap = max((days for days in gaps if -FILED_AFTER_RESULTS_DAYS <= days < 0), default=gap)
    return gaps[gap] if gap is not None and gaps[gap] <= date.today() else None
