"""Refresh historical P/E ratios from public Wisesheets pages.

Usage:
    python -m scripts.scrape_wisesheets_pe          # a small batch
    python -m scripts.scrape_wisesheets_pe --all    # every stock, held first (about four hours)
"""

import argparse
import json
import math
from bisect import bisect_right
from datetime import date, datetime
from time import sleep
from typing import Any

import requests
from bs4 import BeautifulSoup  # type: ignore[import-untyped]
from sqlalchemy import func, or_, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from backend.utils.pe_history import trailing_points
from config import TIMEZONE, logger
from data import STOCKS_DELISTED, WISESHEETS_NO_PE
from models import HoldingDaily, Instrument, InstrumentYahoo, PricesDaily
from scripts.update_data import get_session

# A fiscal year of 52-53 weeks or 12 months, give or take a week.
YEAR_DAYS = (357, 378)
# Widest spread between periods of one year (Costco: 12 and 16 weeks); more means one is missing.
MAX_PERIOD_SPREAD = 1.5
# Period ends fall on weekends and holidays.
MAX_CLOSE_AGE_DAYS = 7
# Rebuilt years agree with the page's annual P/E within 5%; past this, one of its periods is wrong.
MAX_ANNUAL_GAP = 0.15
# Beyond this the year's profit is close to nothing and the multiple says nothing.
MAX_PE = 1000


def build_url(ticker: str) -> str:
    return f"https://www.wisesheets.io/pe-ratio/{ticker.strip().upper()}"


def _ratios(rows: Any) -> dict[str, float]:
    if not isinstance(rows, list):
        raise ValueError("Wisesheets P/E history is not a list")
    ratios: dict[str, float] = {}
    for row in rows:
        period_end = date.fromisoformat(row["date"]).isoformat()
        ratio = row["peRatio"]
        if ratio is None:
            continue
        if type(ratio) not in (int, float) or not math.isfinite(ratio):
            raise ValueError("Wisesheets returned an invalid P/E ratio")
        if ratio != 0:
            ratios[period_end] = float(ratio)
    return ratios


def parse_pe_data(html: str, ticker: str) -> tuple[dict[str, float], dict[str, float]]:
    """Read the series behind the page's tables: {period end: P/E} by period and by fiscal year.

    A period's ratio is the price over that single period's EPS times the periods in a year,
    negative after a loss. `trailing_pe_points` turns them into twelve-month figures.
    """
    script = BeautifulSoup(html, "html.parser").select_one("script#__NEXT_DATA__")
    if script is None or not script.string:
        raise ValueError("Wisesheets page is missing its embedded data")
    try:
        page = json.loads(script.string)["props"]["pageProps"]
        if page["symbol"].upper() != ticker.strip().upper():
            raise ValueError("Wisesheets returned data for a different ticker")
        return _ratios(page["data"]["keyMetricsQuarterly"]), _ratios(page["data"]["keyMetricsAnnual"])
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("Wisesheets quarterly P/E payload has an unexpected structure") from exc


def fetch_pe_data(http: requests.Session, ticker: str) -> tuple[dict[str, float], dict[str, float]]:
    response = http.get(build_url(ticker), timeout=(5, 20))
    response.raise_for_status()
    return parse_pe_data(response.text, ticker)


def _year_of_periods(days: list[date], last: int) -> int | None:
    """How many periods ending at `days[last]` make up a year, or None when one is missing."""
    for count in range(1, last + 1):
        covered = (days[last] - days[last - count]).days
        if covered >= YEAR_DAYS[0]:
            lengths = [(days[k] - days[k - 1]).days for k in range(last - count + 1, last + 1)]
            complete = covered <= YEAR_DAYS[1] and max(lengths) <= MAX_PERIOD_SPREAD * min(lengths)
            return count if complete else None
    return None


def trailing_pe_points(
    ratios: dict[str, float], annual: dict[str, float], closes: list[tuple[date, float]]
) -> dict[str, dict[str, float]]:
    """Twelve-month P/E at each period end, from the page's single-period ratios.

    `closes` are (date, close) oldest first, adjusted for splits. Left out are period ends
    without a full year of periods behind them, a close, or a meaningful profit, and years
    built on a period that contradicts the page's own annual P/E.
    """
    days = sorted(date.fromisoformat(day) for day in ratios)
    close_days = [day for day, _ in closes]

    prices, eps = [], []
    for day in days:
        k = bisect_right(close_days, day) - 1
        price = closes[k][1] if k >= 0 and (day - close_days[k]).days <= MAX_CLOSE_AGE_DAYS else None
        prices.append(price)
        eps.append(price / ratios[day.isoformat()] if price else None)

    years, ttm_eps = {}, {}
    for last in range(len(days)):
        count = _year_of_periods(days, last)
        year = range(last - count + 1, last + 1) if count else ()
        if year and all(eps[k] is not None for k in year):
            years[last], ttm_eps[last] = year, sum(eps[k] for k in year) / count

    suspect: set[int] = set()
    for last, year in years.items():
        published = annual.get(days[last].isoformat())
        if published and abs(ttm_eps[last] / prices[last] * published - 1) > MAX_ANNUAL_GAP:
            suspect.update(year)

    return {
        days[last].isoformat(): {
            "stock_price": prices[last],
            "ttm_eps": ttm_eps[last],
            "pe_ratio": prices[last] / ttm_eps[last],
        }
        for last, year in years.items()
        if ttm_eps[last] > prices[last] / MAX_PE and not suspect.intersection(year)
    }


def merge_pe_history(cached: dict[str, Any], points: dict[str, dict[str, float]], since: str) -> dict[str, Any]:
    """The refreshed points from `since` on, after whatever twelve-month history is older."""
    return {day: entry for day, entry in trailing_points(cached).items() if day < since} | points


def _closes(session: Session, ticker: str) -> list[tuple[date, float]]:
    rows = session.execute(
        select(PricesDaily.date, PricesDaily.close_price).where(PricesDaily.symbol == ticker).order_by(PricesDaily.date)
    )
    return [(row.date, row.close_price) for row in rows]


def update_pe_data(limit: int | None = 100, onboard_limit: int = 40) -> None:
    """Refresh P/E histories from Wisesheets, about `limit` a night so that each stock gets its turn.

    `limit=None` refreshes every stock at once. Equities without a history are onboarded
    separately, `onboard_limit` a night, held first.
    """
    # WISESHEETS_NO_PE gaps are often temporary (new IPOs Wisesheets hasn't onboarded);
    # probing once a week auto-detects coverage arriving without nightly error noise.
    skip = STOCKS_DELISTED if datetime.now(TIMEZONE).weekday() == 6 else STOCKS_DELISTED | WISESHEETS_NO_PE

    with get_session() as session:
        held_ids = select(HoldingDaily.instrument_id).where(
            HoldingDaily.date == select(func.max(HoldingDaily.date)).scalar_subquery(),
            HoldingDaily.quantity > 0,
        )
        refreshable = (InstrumentYahoo.pes != {}, Instrument.yahoo_symbol.notin_(skip))
        total = session.scalar(
            select(func.count()).select_from(InstrumentYahoo).join(InstrumentYahoo.instrument).where(*refreshable)
        )
        # A fixed turn each, not oldest first: stocks Wisesheets stops updating would stay oldest and block the rest.
        nights = max(1, math.ceil(total / limit)) if limit else 1
        tonight = datetime.now(TIMEZONE).date().toordinal() % nights
        refresh_query = (
            select(InstrumentYahoo)
            .join(InstrumentYahoo.instrument)
            .where(*refreshable, InstrumentYahoo.instrument_id % nights == tonight)
            .order_by(InstrumentYahoo.instrument_id.in_(held_ids).desc(), InstrumentYahoo.instrument_id)
            .options(selectinload(InstrumentYahoo.instrument))
        )
        rows = session.execute(refresh_query).scalars().all()

        # Onboarding gets its own budget: sharing one queue meant seeding only
        # ran with capacity left after every refresh (limit − populated ≈ 1/night,
        # reaching 0 as coverage grows) — NFLX/SPOT/DUOL sat uncovered for months.
        # Dot-free equities only (seeding sticks to Wisesheets' safest coverage);
        # currently-held instruments are seeded first. 40 keeps the nightly run
        # (~20 s/ticker, 150 total) inside the 02:00→03:00 slot before pies sync.
        onboarding_query = (
            select(InstrumentYahoo)
            .join(InstrumentYahoo.instrument)
            .where(
                or_(InstrumentYahoo.pes.is_(None), InstrumentYahoo.pes == {}),
                func.coalesce(InstrumentYahoo.info["quoteType"].astext, "EQUITY") == "EQUITY",
                Instrument.yahoo_symbol.is_not(None),
                Instrument.yahoo_symbol.not_like("%.%"),
                Instrument.yahoo_symbol.notin_(skip),
            )
            .order_by(Instrument.id.in_(held_ids).desc(), InstrumentYahoo.updated_at.nulls_first())
            .limit(onboard_limit)
            .options(selectinload(InstrumentYahoo.instrument))
        )
        rows += session.execute(onboarding_query).scalars().all()
        tickers = [row.instrument.yahoo_symbol for row in rows][:10]
        logger.info("Found %s instruments to update: %s,...", len(rows), tickers)

        updated = no_data = failed = 0
        with requests.Session() as http:
            for row in rows:
                ticker = row.instrument.yahoo_symbol
                try:
                    ratios, annual = fetch_pe_data(http, ticker)
                    points = trailing_pe_points(ratios, annual, _closes(session, ticker))
                    if not points:
                        no_data += 1
                        logger.info("No usable P/E for %s; keeping cached history", ticker)
                    else:
                        session.execute(
                            update(InstrumentYahoo)
                            .where(InstrumentYahoo.instrument_id == row.instrument_id)
                            .values(
                                pes=merge_pe_history(row.pes or {}, points, since=min(ratios)),
                                updated_at=datetime.now(TIMEZONE),
                            )
                        )
                        session.commit()
                        updated += 1
                        logger.info("Updated %s: %d twelve-month P/E points", ticker, len(points))
                except (requests.RequestException, SQLAlchemyError, ValueError) as exc:
                    failed += 1
                    logger.error("Failed to refresh quarterly P/E for %s: %s", ticker, exc)
                    session.rollback()
                    sleep(20)
                    continue

                sleep(15)

        logger.info("Wisesheets P/E refresh: %d updated, %d without data, %d failed", updated, no_data, failed)
        if failed and not updated:
            raise RuntimeError(f"Wisesheets P/E refresh updated no instruments ({failed} failures)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="refresh every stock instead of a small batch")
    update_pe_data(limit=None if parser.parse_args().all else 10)
