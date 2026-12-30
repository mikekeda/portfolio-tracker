"""
Shared view-layer helpers used across multiple routers:
currency rates, closes in one currency, historical trend calculation, and the PRICE_COLUMN constant.
"""

from datetime import date, datetime, timedelta
from typing import Collection

import numpy as np
from dateutil.relativedelta import relativedelta
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.utils.fx import FX_SCAN_WINDOW_DAYS, latest_rates_to_gbp, rate_history, rate_on
from backend.utils.pe_history import BASIS_LOOKBACK_MONTHS, basis_matches, harmonic_mean_pe, pe_series
from config import CURRENCIES, GBP_FACTORS, PRICE_FIELD, TIMEZONE
from data import QQQ, SP500
from models import HoldingDaily, Instrument, PricesDaily

# SQLAlchemy column expression for the configured price field (used in chart and portfolio queries)
PRICE_COLUMN = getattr(PricesDaily, PRICE_FIELD.lower().replace(" ", "_") + "_price").label("price")


async def get_rates(session: AsyncSession) -> dict[str, float]:
    """Latest available exchange rate into GBP per currency, including pence units.

    Callers must subscript the result rather than defaulting a miss to 1.0 —
    valuing a foreign holding at parity silently inflates the whole portfolio.
    """
    return {**GBP_FACTORS, **await latest_rates_to_gbp(session, CURRENCIES)}


async def closes_in(
    session: AsyncSession, symbols: Collection[str], start: date, currency: str = "GBP"
) -> dict[str, dict[date, float]]:
    """Closes per symbol from `start` on, oldest first, converted at the exchange rate of each day.

    A day without a rate uses the last one known; days before the first rate are left out.
    """
    # Index members are priced for market breadth without being instruments; both indices trade in dollars.
    quoted = dict.fromkeys({*SP500, *QQQ}.intersection(symbols), "USD")
    quoted |= {
        row.yahoo_symbol: row.currency
        for row in await session.execute(
            select(Instrument.yahoo_symbol, Instrument.currency).where(Instrument.yahoo_symbol.in_(symbols))
        )
    }
    rates = await rate_history(session, [*quoted.values(), currency], start - timedelta(days=FX_SCAN_WINDOW_DAYS))

    def to_gbp(source: str, day: date) -> float | None:
        return GBP_FACTORS.get(source) or rate_on(rates[source], day)

    closes: dict[str, dict[date, float]] = {symbol: {} for symbol in symbols}
    for row in await session.execute(
        select(PricesDaily.symbol, PricesDaily.date, PRICE_COLUMN)
        .where(PricesDaily.symbol.in_(quoted), PricesDaily.date >= start)
        .order_by(PricesDaily.date)
    ):
        source, target = to_gbp(quoted[row.symbol], row.date), to_gbp(currency, row.date)
        if source and target:
            closes[row.symbol][row.date] = row.price * source / target
    return closes


def calculate_historical_trends(holding: HoldingDaily) -> dict[str, float | bool | None]:
    """Recommendation and P/E trend metrics from the yahoo object's history.

    Also returns `avg_pe`, the 5-year representative multiple: it falls out of
    the same parse as the trends, and every key here is spliced into the
    holdings response, so callers need not compute it separately.
    """
    trends: dict[str, float | bool | None] = {
        "recommendation_trend": None,
        "recommendation_delta_12m": None,
        "pe_1y_trend_pct": None,
        "pe_5y_avg_vs_current_pct": None,
        "avg_pe": None,
        "pe_basis_matches": None,
    }

    if holding.instrument.yahoo is None:
        return trends

    # --- 1. Recommendation Trend ---
    recs = holding.instrument.yahoo.recommendations
    trends["recommendation_trend"] = 0.0
    trends["recommendation_delta_12m"] = 0.0
    if recs and len(recs) >= 2:
        items = sorted(recs.items())
        sb = np.array([m.get("strongBuy", 0) for _, m in items], dtype=float)
        b = np.array([m.get("buy", 0) for _, m in items], dtype=float)
        h = np.array([m.get("hold", 0) for _, m in items], dtype=float)
        s = np.array([m.get("sell", 0) for _, m in items], dtype=float)
        ss = np.array([m.get("strongSell", 0) for _, m in items], dtype=float)
        tot = sb + b + h + s + ss
        mask = tot > 0
        if mask.sum() >= 2:
            score = (2 * sb + b - s - 2 * ss)[mask] / (2 * tot[mask])
            x = np.arange(score.size, dtype=float)
            if score.std() != 0:
                trends["recommendation_trend"] = float(np.corrcoef(x, score)[0, 1])
            # The correlation only says the drift is monotone; this says whether
            # it is large enough to be worth acting on.
            trends["recommendation_delta_12m"] = float(score[-1] - score[0])

    # --- 2. PE Trend and PE vs History ---
    pes = holding.instrument.yahoo.pes
    current_pe = holding.instrument.yahoo.info.get("trailingPE")

    if not pes:
        return trends

    # Parsing `pes` dominated this function, so the basis check, the 1y trend and
    # the 5y average all read one series rather than reparsing per statistic.
    today = datetime.now(TIMEZONE).date()
    series = pe_series(pes, today, years=5)
    avg_pe_5y = harmonic_mean_pe([pe for _, pe in series])
    trends["avg_pe"] = avg_pe_5y

    # Yahoo's trailingPE and the scraped series must be on a comparable EPS basis
    # before either can be read as a re-rating.
    if current_pe and current_pe > 0:
        trends["pe_basis_matches"] = basis_matches(series, today, current_pe)
    if trends["pe_basis_matches"]:
        one_year_ago = today - relativedelta(years=1)
        # Loss-making years leave gaps, and the last P/E before one says nothing about the past year.
        oldest = one_year_ago - relativedelta(months=BASIS_LOOKBACK_MONTHS)
        past_pe = next((pe for d, pe in reversed(series) if oldest <= d <= one_year_ago), None)
        if past_pe:
            trends["pe_1y_trend_pct"] = (current_pe / past_pe - 1) * 100

        if avg_pe_5y:
            trends["pe_5y_avg_vs_current_pct"] = (avg_pe_5y / current_pe - 1) * 100

    return trends
