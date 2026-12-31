"""Historical P/E helpers shared by the InstrumentYahoo model and the view layer.

`InstrumentYahoo.pes` is a {"YYYY-MM-DD": {"pe_ratio": float, "stock_price": float, …}}
map merged from Macrotrends and Wisesheets. A point without a stock_price is an older
Wisesheets ratio on a single period's earnings, sometimes under the wrong date, or a
forward estimate; neither belongs in a historical statistic.
"""

from datetime import date, datetime
from typing import Any, Optional

# A P/E diverges as earnings approach zero, so one trough quarter dominates an
# arithmetic mean; average the earnings yield and invert instead.
MIN_PE_SAMPLE = 8
# Yahoo `trailingPE` is partly adjusted-EPS while the scraped series is GAAP;
# past this the comparison measures the basis gap rather than a re-rating.
MAX_BASIS_DIVERGENCE = 0.35
BASIS_LOOKBACK_MONTHS = 9


def _shift_years(d: date, years: int) -> date:
    """Same calendar day `years` earlier, clamping 29 Feb onto 28 Feb."""
    try:
        return d.replace(year=d.year - years)
    except ValueError:
        return d.replace(year=d.year - years, day=28)


def _shift_months(d: date, months: int) -> date:
    """Same calendar day `months` earlier, clamping onto the last valid day."""
    total = d.year * 12 + (d.month - 1) - months
    year, month = divmod(total, 12)
    day = min(d.day, [31, 29 if year % 4 == 0 and (year % 100 or year % 400 == 0) else 28,
                      31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month])
    return date(year, month + 1, day)


def trailing_points(pes: dict[str, Any]) -> dict[str, Any]:
    """The points of `pes` measured on twelve months of earnings."""
    return {day: entry for day, entry in pes.items() if entry["stock_price"] is not None}


def pe_series(pes: dict[str, Any], today: date, years: int) -> list[tuple[date, float]]:
    """Positive historical P/Es within `years` of `today`, oldest first."""
    start = _shift_years(today, years)

    series: list[tuple[date, float]] = []
    for key, entry in trailing_points(pes).items():
        period_end = datetime.strptime(key, "%Y-%m-%d").date()
        if period_end < start or period_end > today:
            continue
        pe = float(entry["pe_ratio"])
        if pe > 0:
            series.append((period_end, pe))

    series.sort()
    return series


def harmonic_mean_pe(values: list[float]) -> Optional[float]:
    """Harmonic mean of P/Es — the arithmetic mean of the earnings yields, inverted."""
    if len(values) < MIN_PE_SAMPLE:
        return None
    return len(values) / sum(1.0 / pe for pe in values)


def avg_pe(pes: dict[str, Any], today: date, years: int = 5) -> Optional[float]:
    """Representative P/E over the trailing `years`, or None below MIN_PE_SAMPLE."""
    if not pes:
        return None
    return harmonic_mean_pe([pe for _, pe in pe_series(pes, today, years)])


def basis_matches(pes: dict[str, Any], today: date, info: dict[str, Any]) -> Optional[bool]:
    """Whether the trailing P/E in Yahoo's `info` rests on the same kind of earnings as the history.

    None without a trailing P/E or a price. False when the history has no point in the last
    BASIS_LOOKBACK_MONTHS, or both its P/E and its earnings per share differ beyond
    MAX_BASIS_DIVERGENCE: any current-vs-history comparison is then noise.
    """
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    current_pe = info.get("trailingPE")
    if not price or not current_pe or current_pe <= 0:
        return None

    first, last = _shift_months(today, BASIS_LOOKBACK_MONTHS).isoformat(), today.isoformat()
    recent = [day for day, entry in trailing_points(pes).items() if first <= day <= last and entry["pe_ratio"] > 0]
    if not recent:
        return False
    latest = pes[max(recent)]
    # Either will do: a price move shifts only the P/E, a stock split only the earnings per share.
    pe_change = current_pe / latest["pe_ratio"]
    eps_change = price / latest["stock_price"] / pe_change
    return min(abs(pe_change - 1.0), abs(eps_change - 1.0)) <= MAX_BASIS_DIVERGENCE
