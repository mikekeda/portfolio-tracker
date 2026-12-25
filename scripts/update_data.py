"""
Data Update Script for Trading212 Portfolio Manager
==================================================
Updates all database tables with fresh data from Trading212 API and Yahoo Finance.
"""

import concurrent.futures
import logging
import math
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache, partial
from typing import Any, Generator, Literal, Optional, TypeAlias, TypedDict, Union, cast

import numpy as np
import pandas as pd
import requests
from curl_cffi import CurlError
import yfinance as yf  # type: ignore[import-untyped]
from yfinance.exceptions import YFException  # type: ignore[import-untyped]
from dateutil.relativedelta import relativedelta
from sqlalchemy import case, create_engine, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert  # Added for bulk upsert
from sqlalchemy.orm import Session, selectinload, sessionmaker
from sqlalchemy.sql import func

from backend.utils.fx import FX_SCAN_WINDOW_DAYS

from config import (
    BATCH_SIZE_YF,
    CURRENCIES,
    DB_HOST,
    DB_NAME,
    DB_PASSWORD,
    DB_PORT,
    DB_USER,
    HISTORY_YEARS,
    PATTERN_MULTI,
    REQUEST_RETRY,
    SPY,
    TIMEZONE,
    DAYS_PER_YEAR,
    RISK_FREE_RATE,
    TRADING212_API_KEY,
    logger,
)
from utils.insider import compute_insider_signal
from data import ETF_COUNTRY_ALLOCATION, ETF_SECTOR_ALLOCATION, QQQ, SP500, STOCKS_ALIASES, STOCKS_DELISTED, STOCKS_SUFFIX
from models import (
    CurrencyRateDaily,
    HoldingDaily,
    Instrument,
    InstrumentMetricsDaily,
    InstrumentYahoo,
    PortfolioDaily,
    PricesDaily,
    TransactionAction,
    TransactionHistory,
)

# yfinance can emit very noisy per-symbol error logs on known delisted/legacy tickers.
# We keep our own aggregated error reporting and suppress third-party spam.
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("yfinance.shared").setLevel(logging.CRITICAL)
logging.getLogger("yfinance.multi").setLevel(logging.CRITICAL)


# GET /api/v0/equity/metadata/instruments
class T212Instrument(TypedDict):
    id: int
    addedOn: str  # ISO8601
    currencyCode: str  # e.g. "USD"
    isin: str
    maxOpenQuantity: int
    name: str
    shortName: str
    ticker: str  # e.g. "AAPL_US_EQ"
    type: Literal[
        "STOCK", "ETF", "FUND", "ETC", "ETN", "ADR", "REIT", "ETF_LEVERAGED", "ETF_INVERSE", "ETF_COMPLEX"
    ]  # expand if needed
    workingScheduleId: int


# GET /api/v0/equity/portfolio
class T212Position(TypedDict):
    id: int
    averagePrice: float
    currentPrice: float
    frontend: Literal["API", "WEB", "MOBILE"]  # docs example shows "API"
    fxPpl: float
    initialFillDate: str  # ISO8601
    maxBuy: float
    maxSell: float
    pieQuantity: float
    ppl: float
    quantity: float
    ticker: str


# GET /api/v0/equity/account/cash
class T212Portfolio(TypedDict):
    id: int
    blocked: float
    free: float
    invested: float
    pieCash: float
    ppl: float
    result: float
    total: float


class YahooData(TypedDict):
    info: dict[str, Any]
    cashflow: dict[str, dict[str, Optional[int]]]
    earnings: dict[str, dict[str, Optional[float]]]
    recommendations: dict[str, dict[str, int]]
    analyst_price_targets: dict[str, float]
    splits: dict[str, float]
    news: list[dict[str, Any]]
    balance_sheet: dict[str, dict[str, Optional[int]]]
    income_stmt: dict[str, dict[str, Optional[int]]]
    # None = not fetched (failed, or an ETF); [] = fetched and Yahoo had none.
    insider_transactions: Optional[list[dict[str, Any]]]
    quarterly_cashflow: dict[str, dict[str, Optional[int]]]
    quarterly_balance_sheet: dict[str, dict[str, Optional[int]]]
    quarterly_income_stmt: dict[str, dict[str, Optional[int]]]
    # None = the gate skipped the fetch; {} = fetched and Yahoo had nothing.
    estimates: Optional[dict[str, Any]]


TRADING212_API_RESPONSE: TypeAlias = list[Union[T212Instrument, T212Position]]

# Sized so the weekday schedule covers the whole universe daily:
# 9 runs/day x 150 = 1350 refreshes vs ~1035 tracked instruments. Each profile
# is ~8 Yahoo endpoints, so bigger batches raise the 429/rate-limit risk —
# watch for "Empty Yahoo info" warnings before raising further.
YAHOO_UPDATE_LIMIT = 150
YAHOO_UPDATE_INTERVAL_DAYS = 1
# Estimates move weekly at most — fetching them on the daily profile track would
# add ~450 calls per run for no new information.
ESTIMATES_INTERVAL_DAYS = 7
# Fallback for the instruments Yahoo gives no mostRecentQuarter: statements this
# old mean a new quarter is almost certainly out.
QUARTER_STALE_DAYS = 100
# mostRecentQuarter is the fiscal period end while statement keys are normalised
# to calendar quarter-ends, so non-calendar filers sit a few days apart forever.
QUARTER_MATCH_TOLERANCE_DAYS = 15
# Yahoo has no weekend/holiday FX bars; a week spans any long weekend, so the
# batch always carries a usable close forward into the non-trading days.
FX_LOOKBACK_DAYS = 7
PRICE_OVERLAP_DAYS = 7
# Rows a refetch hasn't restated by then never will be, so stop the daily full-history download.
SPLIT_REFETCH_DAYS = 14

# PostgreSQL caps a statement at 65535 bind parameters and a price row binds 9,
# so anything past ~7200 rows per INSERT is rejected outright.
DB_CHUNK_ROWS = 5000

_BAD_NUMERIC_STRINGS = frozenset({"infinity", "-infinity", "inf", "-inf", "nan"})

# Static company facts from Yahoo's asset-profile module, which drops out of
# otherwise-healthy responses taking all of them at once. Carried forward, not cleared.
_PROFILE_FIELDS = frozenset(
    {"sector", "industry", "country", "longBusinessSummary", "financialCurrency", "website", "fullTimeEmployees"}
)


@lru_cache(maxsize=1)
def _get_session_factory() -> sessionmaker:
    """Create and cache the database engine and session factory."""
    db_url = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    engine = create_engine(db_url, echo=False, pool_pre_ping=True)

    # from models import Pie, PieInstrument, TransactionHistory
    # TransactionHistory.__table__.create(bind=engine, checkfirst=True)

    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """Context manager for database sessions."""
    SessionLocal = _get_session_factory()
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def convert_ticker(t212: str, currency: str) -> str:
    """Convert a Trading 212 code to a Yahoo Finance symbol (example: 'BARCl_EQ' -> 'BARC.L').

    `currency` resolves codes Trading 212 sends without an exchange tag.
    """
    if t212 in STOCKS_DELISTED:
        raise ValueError(f"{t212} is delisted")

    if not t212.endswith("_EQ"):
        raise ValueError(f"Unknown format: {t212}")

    core = t212[:-3]  # strip _EQ

    m = PATTERN_MULTI.match(core)
    if m:
        sym, tag = m.group("sym"), m.group("tag")
    elif core[-1].islower() or core[-1].isnumeric():  # single‑letter tag
        sym, tag = core[:-1], core[-1]
    elif t212 == "IITU_EQ":
        return core
    elif currency in ("GBX", "GBP"):
        # Untagged codes (IWFM_EQ) carry no exchange; a sterling quote means LSE.
        return STOCKS_ALIASES.get(core, core) + ".L"
    else:
        raise ValueError(f"Cannot parse: {t212} (currency {currency})")

    sym = sym.rstrip("_")
    sym = STOCKS_ALIASES.get(sym, sym)
    suffix = STOCKS_SUFFIX.get(tag)
    if suffix is None:
        raise ValueError(f"No Yahoo suffix for tag {tag} in {t212}")

    return sym + suffix


def _fetch_rates_batch(currencies: tuple[str, ...]) -> dict[str, float]:
    """Latest available X->GBP rate per currency, from Yahoo's GBP pairs in one batch.

    Same source as scripts/backfill_currency_rates.py, so live rows and
    backfilled history are drawn on the same scale.
    """
    symbols = {f"GBP{currency}=X": currency for currency in currencies}
    frame = yf.download(
        list(symbols), period=f"{FX_LOOKBACK_DAYS}d", progress=False, auto_adjust=True, group_by="column"
    )
    if frame.empty:
        # latest_rates_to_gbp() reads the most recent row per currency, so a
        # skipped day degrades to a slightly stale rate rather than a failure.
        logger.warning("Yahoo returned no FX data — leaving today's rates unwritten")
        return {}

    closes = frame["Close"]
    if isinstance(closes, pd.Series):  # a single-symbol download comes back flat
        closes = closes.to_frame(next(iter(symbols)))

    rates = {}
    for symbol, currency in symbols.items():
        series = closes[symbol].dropna() if symbol in closes else pd.Series(dtype=float)
        if series.empty:
            # Downstream code treats a missing rate as "unconvertible" and emits
            # None; one exotic currency must not fail the whole nightly update.
            logger.warning("No Yahoo FX bar for %s in %dd — skipping", symbol, FX_LOOKBACK_DAYS)
            continue
        # Yahoo quotes GBP->X; invert since we want X->GBP.
        rates[currency] = 1.0 / float(series.iloc[-1])

    return rates


def update_currency_rates(currencies: tuple[str, ...]) -> dict[str, float]:
    """Get currency exchange rates to GBP with database caching."""
    today = datetime.now(TIMEZONE).date()

    rates = _fetch_rates_batch(currencies)

    with get_session() as session:
        for currency in rates:
            existing = (
                session.query(CurrencyRateDaily)
                .filter(
                    CurrencyRateDaily.from_currency == currency,
                    CurrencyRateDaily.to_currency == "GBP",
                    CurrencyRateDaily.date == today,
                )
                .first()
            )

            if existing:
                logger.info("Updated rate %s: %s", currency, rates[currency])
                existing.rate = rates[currency]
                existing.updated_at = datetime.now(TIMEZONE)
            else:
                currency_rate = CurrencyRateDaily(
                    from_currency=currency, to_currency="GBP", rate=rates[currency], date=today
                )
                session.add(currency_rate)

    rates.update({"GBX": 0.01, "GBP": 1.0})

    return rates


# Holdings and Instruments


def request_json(url: str, headers: dict[str, str], retries: int = REQUEST_RETRY) -> TRADING212_API_RESPONSE:
    """Make HTTP request with retries."""
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code == 200:
                return r.json()
            logger.warning("HTTP %s for %s: %s", r.status_code, url, r.text)
        except requests.RequestException as exc:
            logger.warning("Request error for %s: %s", url, exc)
        if attempt < retries - 1:
            time.sleep(2**attempt)
    raise RuntimeError(f"Failed to GET {url} after {retries} attempts")


def _blank(value: Any) -> bool:
    """Whether a profile field carries no usable value: absent, null or empty text.

    Yahoo degrades both ways — FISV lost the keys outright, Leonardo's German
    listing kept `sector` as an empty string.
    """
    return value is None or (isinstance(value, str) and not value.strip())


def _preserve_profile(cached: dict[str, Any], fresh: dict[str, Any], symbol: str) -> dict[str, Any]:
    """Fresh Yahoo info, with profile fields carried over from `cached` where blank.

    Yahoo intermittently returns a healthy quote payload whose asset-profile module
    is missing; replacing wholesale would drop the sector a screener needs and the
    financialCurrency the FX correction needs.
    """
    if not cached:
        return fresh

    recovered = {
        key: cached[key]
        for key in _PROFILE_FIELDS
        if _blank(fresh.get(key)) and not _blank(cached.get(key))
    }
    if not recovered:
        return fresh

    logger.warning("Yahoo profile missing for %s — keeping cached %s", symbol, ", ".join(sorted(recovered)))
    return {**fresh, **recovered}


def _insider_columns(transactions: Optional[list[dict[str, Any]]], as_of: date) -> dict[str, Any]:
    """InstrumentMetricsDaily insider columns to write, or {} when the fetch didn't happen.

    {} leaves an existing row's values alone and a new row NULL, so a failed fetch
    is never stored as "no insider activity".
    """
    if transactions is None:
        return {}
    signal = compute_insider_signal(transactions, as_of)
    return {
        "insider_buy_count_90d": signal["buy_count"],
        "insider_sell_count_90d": signal["sell_count"],
        "insider_net_value_90d": signal["net_value"],
    }


@lru_cache()
def fetch_holdings() -> dict[str, T212Position]:
    """Fetch portfolio holdings from Trading212 API."""
    logger.info("Fetching portfolio from Trading212 API")
    url = "https://live.trading212.com/api/v0/equity/portfolio"
    raw = cast(
        list[T212Position],
        request_json(url, {"Authorization": TRADING212_API_KEY}),
    )
    holdings = {h["ticker"]: h for h in raw if h["ticker"] not in STOCKS_DELISTED}

    return holdings


def update_holdings() -> list[HoldingDaily]:
    """Update holdings in the database."""
    created = 0
    updated = 0
    result = []
    current_date = datetime.now(TIMEZONE).date()

    holdings = fetch_holdings()

    with get_session() as session:
        instruments = session.query(Instrument).order_by(Instrument.updated_at).all()

        instruments_dict = {i.t212_code: i for i in instruments}  # convert to dict t212_code: instrument

        # Prioritize instruments that have NO InstrumentYahoo (backfill) - these cause 500s on portfolio page.
        # Then include instruments whose InstrumentYahoo row is older than the refresh cutoff.
        # Cap at YAHOO_UPDATE_LIMIT.
        instruments_without_yahoo_ids: set[int] = set(
            session.execute(
                select(Instrument.id)
                .outerjoin(InstrumentYahoo, Instrument.id == InstrumentYahoo.instrument_id)
                .where(InstrumentYahoo.instrument_id.is_(None))
                .where(Instrument.yahoo_symbol.isnot(None))
                .where(Instrument.yahoo_symbol.notin_(STOCKS_DELISTED))
            )
            .scalars()
            .all()
        )
        # Freshness is tracked in profile_fetched_at, NOT updated_at: the nightly
        # PE scrapers bump updated_at without fetching, which starved every
        # PE-covered instrument out of this queue for two months (metrics frozen
        # since 2026-04-29). NULL = never fetched since the column was added.
        cutoff = datetime.now(TIMEZONE) - timedelta(days=YAHOO_UPDATE_INTERVAL_DAYS)
        stale_yahoo_ids: list[int] = list(
            session.execute(
                select(InstrumentYahoo.instrument_id)
                .join(Instrument, Instrument.id == InstrumentYahoo.instrument_id)
                .where(
                    or_(
                        InstrumentYahoo.profile_fetched_at.is_(None),
                        InstrumentYahoo.profile_fetched_at < cutoff,
                    )
                )
                .where(Instrument.yahoo_symbol.notin_(STOCKS_DELISTED))
                .order_by(InstrumentYahoo.profile_fetched_at.asc().nulls_first())
            )
            .scalars()
            .all()
        )
        # ~20x more instruments are tracked than held, so with a budget of
        # YAHOO_UPDATE_LIMIT per run current holdings go first (stable sort
        # keeps oldest-first order within each group).
        held_instrument_ids = {i.id for i in instruments if i.t212_code in holdings}
        stale_yahoo_ids.sort(key=lambda inst_id: inst_id not in held_instrument_ids)

        id_to_yahoo_symbol: dict[int, str] = {i.id: i.yahoo_symbol for i in instruments if i.yahoo_symbol}
        symbols_to_fetch: list[str] = []
        symbols_seen: set[str] = set()
        for inst_id in list(instruments_without_yahoo_ids) + stale_yahoo_ids:
            if len(symbols_to_fetch) >= YAHOO_UPDATE_LIMIT:
                break
            sym = id_to_yahoo_symbol.get(inst_id)
            if sym and sym not in symbols_seen:
                symbols_to_fetch.append(sym)
                symbols_seen.add(sym)

        if instruments_without_yahoo_ids:
            logger.info(
                "Backfilling InstrumentYahoo for %d instruments missing Yahoo data",
                len(instruments_without_yahoo_ids),
            )
        # Newest stored quarterly period per symbol, and who is due an estimates
        # refresh — both gate extra yfinance calls inside the fetch workers.
        stored_quarters: dict[str, Optional[date]] = {}
        estimates_due: set[str] = set()
        estimates_cutoff = datetime.now(TIMEZONE) - timedelta(days=ESTIMATES_INTERVAL_DAYS)
        fetch_ids = [iid for iid, sym in id_to_yahoo_symbol.items() if sym in symbols_seen]
        # The cutoff comparison stays in SQL: the column is a naive `timestamp`,
        # so an aware cutoff can only be compared server-side.
        for inst_id, income, cashflow, balance, est_due in session.execute(
            select(
                InstrumentYahoo.instrument_id,
                InstrumentYahoo.quarterly_income_stmt,
                InstrumentYahoo.quarterly_cashflow,
                InstrumentYahoo.quarterly_balance_sheet,
                or_(
                    InstrumentYahoo.estimates_fetched_at.is_(None),
                    InstrumentYahoo.estimates_fetched_at < estimates_cutoff,
                ),
            ).where(InstrumentYahoo.instrument_id.in_(fetch_ids))
        ).all():
            sym = id_to_yahoo_symbol.get(inst_id)
            if not sym:
                continue
            stored_quarters[sym] = _oldest_statement_period(income, cashflow, balance)
            if est_due:
                estimates_due.add(sym)

        yahoo_datas = get_yahoo_ticker_data(symbols_to_fetch, stored_quarters, estimates_due)

        # One query each instead of one per instrument. .all() is load-bearing: an
        # unconsumed result never populates the identity map session.get() reads.
        session.scalars(select(InstrumentYahoo).where(InstrumentYahoo.instrument_id.in_(fetch_ids))).all()
        metrics_by_instrument = {
            row.instrument_id: row
            for row in session.scalars(
                select(InstrumentMetricsDaily).where(
                    InstrumentMetricsDaily.instrument_id.in_(fetch_ids),
                    InstrumentMetricsDaily.date == current_date,
                )
            ).all()
        }

        # Delete sold holdings
        deleted = (
            session.query(HoldingDaily)
            .filter(
                HoldingDaily.instrument_id.notin_({i.id for i in instruments if i.t212_code in holdings}),
                HoldingDaily.date == current_date,
            )
            .delete(synchronize_session=False)
        )
        if deleted:
            logger.warning("Deleted %s HoldingDaily", deleted)

        # Update instruments
        for instrument in instruments:
            yahoo_symbol = str(instrument.yahoo_symbol)
            if yahoo_symbol not in yahoo_datas:
                # This stock was recently updated or wasn't selected for update because of the limit
                continue

            payload = yahoo_datas[yahoo_symbol]
            yahoo_data = payload["info"]

            # Upsert InstrumentYahoo (detached Yahoo blobs)
            yahoo_row = session.get(InstrumentYahoo, instrument.id)
            if not yahoo_data:
                # A transient yfinance failure returns empty payloads — keep the
                # cached blobs (and don't create a row with an empty info, which
                # would break quoteType lookups downstream).
                logger.warning("Empty Yahoo info for %s — keeping cached data", yahoo_symbol)
                if yahoo_row:
                    # Count the failed attempt as a fetch so one dead symbol
                    # doesn't hog the front of the queue every run.
                    yahoo_row.profile_fetched_at = datetime.now(TIMEZONE)
                continue
            if yahoo_row:
                yahoo_row.info = _preserve_profile(yahoo_row.info, yahoo_data, yahoo_symbol)
                # Fetch failures past the info stage (e.g. the flaky
                # get_earnings_dates) return empty dicts — don't wipe cached data.
                if payload["cashflow"]:
                    yahoo_row.cashflow = payload["cashflow"]
                if payload["earnings"]:
                    yahoo_row.earnings = payload["earnings"]
                # TODO: Keep only 12 - 24 recommendations
                yahoo_row.recommendations = {
                    **yahoo_row.recommendations,
                    **payload["recommendations"],
                }
                if payload["analyst_price_targets"]:
                    yahoo_row.analyst_price_targets = payload["analyst_price_targets"]
                if payload["splits"]:
                    yahoo_row.splits = payload["splits"]
                if payload["news"]:
                    yahoo_row.news = payload["news"]  # TODO: Keep old news?
                if payload["balance_sheet"]:
                    yahoo_row.balance_sheet = payload["balance_sheet"]
                if payload["income_stmt"]:
                    yahoo_row.income_stmt = payload["income_stmt"]
                # Empty means the quarter gate skipped the fetch. Merge, don't
                # replace: Yahoo exposes ~5 quarters, so history must accumulate.
                if payload["quarterly_cashflow"]:
                    yahoo_row.quarterly_cashflow = {
                        **yahoo_row.quarterly_cashflow,
                        **payload["quarterly_cashflow"],
                    }
                if payload["quarterly_balance_sheet"]:
                    yahoo_row.quarterly_balance_sheet = {
                        **yahoo_row.quarterly_balance_sheet,
                        **payload["quarterly_balance_sheet"],
                    }
                if payload["quarterly_income_stmt"]:
                    yahoo_row.quarterly_income_stmt = {
                        **yahoo_row.quarterly_income_stmt,
                        **payload["quarterly_income_stmt"],
                    }
                if payload["estimates"] is not None:
                    if payload["estimates"]:
                        yahoo_row.estimates = payload["estimates"]
                    # Bump on attempt, not success — names with no analyst
                    # coverage would otherwise re-request on every refresh.
                    yahoo_row.estimates_fetched_at = datetime.now(TIMEZONE)
                yahoo_row.profile_fetched_at = datetime.now(TIMEZONE)
            else:
                session.add(
                    InstrumentYahoo(
                        instrument_id=instrument.id,
                        info=yahoo_data,
                        cashflow=payload["cashflow"],
                        earnings=payload["earnings"],
                        recommendations=payload["recommendations"],
                        analyst_price_targets=payload["analyst_price_targets"],
                        splits=payload["splits"],
                        news=payload["news"],
                        pes={},  # Populated by scrape_wisesheets_pe / scrape_macrotrends_pe
                        balance_sheet=payload["balance_sheet"],
                        income_stmt=payload["income_stmt"],
                        quarterly_cashflow=payload["quarterly_cashflow"],
                        quarterly_balance_sheet=payload["quarterly_balance_sheet"],
                        quarterly_income_stmt=payload["quarterly_income_stmt"],
                        estimates=payload["estimates"] or {},
                        profile_fetched_at=datetime.now(TIMEZONE),
                        estimates_fetched_at=(
                            datetime.now(TIMEZONE) if payload["estimates"] is not None else None
                        ),
                    )
                )

            # Upsert InstrumentMetricsDaily for this date (market facts)
            insider = _insider_columns(payload["insider_transactions"], current_date)
            metrics_row = metrics_by_instrument.get(instrument.id)
            if metrics_row:
                metrics_row.market_cap = yahoo_data.get("marketCap")
                metrics_row.pe_ratio = yahoo_data.get("trailingPE")
                metrics_row.institutional = yahoo_data.get("heldPercentInstitutions")
                metrics_row.beta = yahoo_data.get("beta")
                for column, value in insider.items():
                    setattr(metrics_row, column, value)
                metrics_row.updated_at = datetime.now(TIMEZONE)
            else:
                session.add(
                    InstrumentMetricsDaily(
                        instrument_id=instrument.id,
                        date=current_date,
                        market_cap=yahoo_data.get("marketCap"),
                        pe_ratio=yahoo_data.get("trailingPE"),
                        institutional=yahoo_data.get("heldPercentInstitutions"),
                        beta=yahoo_data.get("beta"),
                        **insider,
                    )
                )

        # Loaded after the delete above, which runs with synchronize_session=False
        # and would otherwise leave sold rows sitting stale in this map.
        holdings_by_instrument = {
            row.instrument_id: row
            for row in session.scalars(select(HoldingDaily).where(HoldingDaily.date == current_date)).all()
        }

        # Update holdings
        for t212_code, holding in holdings.items():
            instrument = instruments_dict[t212_code]

            if holding:
                existing_holding = holdings_by_instrument.get(instrument.id)

                if existing_holding:
                    # Update existing holding
                    existing_holding.quantity = holding["quantity"]
                    existing_holding.avg_price = holding["averagePrice"]
                    existing_holding.current_price = holding["currentPrice"]
                    existing_holding.ppl = holding["ppl"]
                    existing_holding.fx_ppl = holding["fxPpl"] or 0
                    existing_holding.updated_at = datetime.now(TIMEZONE)
                    result.append(existing_holding)
                    updated += 1
                else:
                    # Create new holding record
                    new_holding = HoldingDaily(
                        instrument_id=instrument.id,
                        quantity=holding["quantity"],
                        avg_price=holding["averagePrice"],
                        current_price=holding["currentPrice"],
                        ppl=holding["ppl"],
                        fx_ppl=holding["fxPpl"] or 0,
                        date=current_date,
                    )
                    session.add(new_holding)
                    result.append(new_holding)
                    created += 1

    logger.info("Created %s holdings, updated %s holdings", created, updated)

    return result


def update_instruments(isins: set[tuple[str, str]]) -> list[Instrument]:
    """Update instruments in the database from Trading212 API."""
    logger.info("Fetching instruments from Trading212 API")
    instruments = []
    url = "https://live.trading212.com/api/v0/equity/metadata/instruments"
    instruments_from_api = cast(
        list[T212Instrument],
        request_json(url, {"Authorization": TRADING212_API_KEY}),
    )
    holdings_from_api = fetch_holdings()
    tickers = set(holdings_from_api.keys())

    with get_session() as session:
        created = 0
        updated = 0
        matched_isins: set[tuple[str, str]] = set()
        for instrument in instruments_from_api:
            requested = (instrument["isin"], instrument["currencyCode"])
            if requested in isins:
                matched_isins.add(requested)
            if instrument["ticker"] in tickers or requested in isins:
                existing = session.query(Instrument).filter(Instrument.t212_code == instrument["ticker"]).first()

                try:
                    if existing:
                        existing.name = instrument["name"]
                        existing.currency = instrument["currencyCode"]
                        existing.yahoo_symbol = convert_ticker(instrument["ticker"], instrument["currencyCode"])
                        existing.isin = instrument["isin"]
                        existing.updated_at = datetime.now(TIMEZONE)
                        instruments.append(existing)
                        updated += 1
                    else:
                        # Create new instrument only
                        new_instrument = Instrument(
                            t212_code=instrument["ticker"],
                            name=instrument["name"],
                            currency=instrument["currencyCode"],
                            yahoo_symbol=convert_ticker(instrument["ticker"], instrument["currencyCode"]),
                            isin=instrument["isin"],
                        )
                        session.add(new_instrument)
                        instruments.append(new_instrument)
                        created += 1
                except Exception:
                    logger.exception(
                        "Failed to upsert instrument (isin=%s, ticker=%s)",
                        instrument.get("isin"),
                        instrument.get("ticker"),
                    )
                    raise

    logger.info("Created %s instruments, updated %s instruments", created, updated)

    # A wrong ISIN or a currency the pair isn't listed in matches nothing, and the
    # instrument would otherwise go missing without a trace.
    unmatched = isins - matched_isins
    if unmatched:
        logger.warning("No Trading212 instrument for requested pairs: %s", sorted(unmatched))

    return instruments


def _update_prices(session: Session, tickers: list[str], start: date) -> set[str]:
    """Update price data from Yahoo Finance, returning the tickers that stored rows.

    Tickers missing from the result got nothing back from Yahoo; an empty set
    means the upsert failed and the open transaction was rolled back.
    """
    if not tickers:
        return set()

    now = datetime.now(TIMEZONE)

    preview = tickers[:10]
    logger.info(
        "Downloading prices (start: %s) for %d tickers (first 10: %s)",
        start.strftime("%Y-%m-%d"),
        len(tickers),
        preview,
    )

    df = yf.download(
        tickers=tickers,
        start=start.strftime("%Y-%m-%d"),
        end=now.astimezone(timezone.utc).date().isoformat(),  # exclusive: never store today's partial bar
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=False,
    ).rename(columns={"Adj Close": "Adj_Close"})

    # Bulk upsert
    all_price_data = []
    stored: set[str] = set()
    for ticker in df.columns.get_level_values(0).unique():
        # Yahoo pads non-traded days on thin lines with NaN prices but Volume=0,
        # so dropna(how="all") let them through and stored NaN closes.
        tdf = df[ticker].dropna(subset=["Close", "Adj_Close"])
        tdf = tdf.loc[[dt.date() < now.astimezone(timezone.utc).date() for dt in tdf.index]]
        if not tdf.empty:
            stored.add(ticker)
        for dt, row in tdf.iterrows():
            all_price_data.append(
                {
                    "symbol": ticker,
                    "date": dt.date(),
                    "open_price": float(row["Open"]),
                    "high_price": float(row["High"]),
                    "low_price": float(row["Low"]),
                    "close_price": float(row["Close"]),
                    "adj_close_price": float(row["Adj_Close"]),
                    "volume": int(row["Volume"]) if not pd.isna(row["Volume"]) else 0,
                    "updated_at": now,
                }
            )

    for offset in range(0, len(all_price_data), DB_CHUNK_ROWS):
        insert_stmt = pg_insert(PricesDaily).values(all_price_data[offset : offset + DB_CHUNK_ROWS])

        # Define what to do ON CONFLICT (i.e., when symbol/date key exists)
        # We update the existing row with the new values
        on_conflict_stmt = insert_stmt.on_conflict_do_update(
            index_elements=["symbol", "date"],  # This is the UniqueConstraint
            set_={
                "open_price": insert_stmt.excluded.open_price,
                "high_price": insert_stmt.excluded.high_price,
                "low_price": insert_stmt.excluded.low_price,
                "close_price": insert_stmt.excluded.close_price,
                "adj_close_price": insert_stmt.excluded.adj_close_price,
                "volume": insert_stmt.excluded.volume,
                "updated_at": insert_stmt.excluded.updated_at,
            },
        )

        try:
            session.execute(on_conflict_stmt)
        except Exception as e:
            logger.error("Failed to bulk upsert prices for %s: %s", tickers, e)
            # Rolls back the whole open transaction, so callers must commit per batch.
            session.rollback()
            return set()

    return stored


def _price_fetch_start(latest: date, refreshed: Optional[datetime], today: date) -> Optional[date]:
    """Choose a daily overlap or a missing-completed-session catch-up."""
    if refreshed is None or refreshed.date() < today:
        return min(latest, today - timedelta(days=PRICE_OVERLAP_DAYS))
    last_weekday = today - timedelta(days=[3, 1, 1, 1, 1, 1, 2][today.weekday()])
    start = latest + timedelta(days=1)
    return start if start <= last_weekday else None


def _split_stale_history(splits: Optional[dict[str, Any]], first_date: date, oldest_write: datetime) -> Optional[str]:
    """Find a recent split that may leave stored history on an older scale.

    Check the oldest write anywhere in the history, not just the first row's write.
    A write on the ex-date may precede the adjustment, so allow one further refresh.
    Splits older than SPLIT_REFETCH_DAYS are ignored; history still unrestated
    by then needs a manual repair (scripts/fix_*.sql).
    """
    today = datetime.now(timezone.utc).date()
    for stamp, factor in sorted((splits or {}).items()):
        try:
            split_date = date.fromisoformat(str(stamp)[:10])
        except ValueError:
            continue
        recent = today - timedelta(days=SPLIT_REFETCH_DAYS) <= split_date <= today
        if factor and recent and first_date < split_date and oldest_write.date() <= split_date:
            return str(stamp)[:10]
    return None


def _full_history_starts(session: Session, symbols: list[str]) -> dict[str, date]:
    """Earliest stored date for symbols whose stored history predates a later split."""
    if not symbols:
        return {}
    splits_by_symbol = dict(
        session.execute(
            select(Instrument.yahoo_symbol, InstrumentYahoo.splits)
            .join(InstrumentYahoo, InstrumentYahoo.instrument_id == Instrument.id)
            .where(Instrument.yahoo_symbol.in_(symbols))
        ).all()
    )
    candidates = [s for s in symbols if splits_by_symbol.get(s)]
    if not candidates:
        return {}
    history = session.execute(
        select(PricesDaily.symbol, func.min(PricesDaily.date), func.min(PricesDaily.updated_at))
        .where(PricesDaily.symbol.in_(candidates))
        .group_by(PricesDaily.symbol)
    ).all()
    starts = {}
    for symbol, first_date, oldest_write in history:
        split = _split_stale_history(splits_by_symbol[symbol], first_date, oldest_write)
        if split:
            logger.warning("%s: stored prices predate the %s split; refetching from %s", symbol, split, first_date)
            starts[symbol] = first_date
    return starts


def update_prices(tickers_to_add: Optional[set[str]] = None) -> None:
    """Update stored/instrument prices and seed index members by default."""

    if tickers_to_add is None:
        tickers_to_add = set(SP500) | set(QQQ)

    today = datetime.now(timezone.utc).date()

    with get_session() as session:
        tickers = {
            t for t in session.scalars(select(Instrument.yahoo_symbol)).all()
            if t and t not in STOCKS_DELISTED
        }

        existing_prices = (
            session.query(
                PricesDaily.symbol,
                func.max(PricesDaily.date).label("max_date"),
                func.max(PricesDaily.updated_at).filter(PricesDaily.date < today).label("refreshed_at"),
            )
            .where(PricesDaily.symbol.notin_(STOCKS_DELISTED))
            .group_by(PricesDaily.symbol)
            .order_by(func.max(PricesDaily.date))
            .all()
        )

        # Checked on the daily pass only, so a row Yahoo no longer serves cannot trigger a refetch every run.
        full_history = _full_history_starts(
            session, [row.symbol for row in existing_prices if row.refreshed_at is None or row.refreshed_at.date() < today]
        )
        pending: dict[date, list[str]] = defaultdict(list)
        for row in existing_prices:
            start = full_history.get(row.symbol) or _price_fetch_start(row.max_date, row.refreshed_at, today)
            if start is not None:
                pending[start].append(row.symbol)
        logger.info(
            "Prices due for %d/%d stored symbols (daily overlap, catch-up or split refetch)",
            sum(len(symbols) for symbols in pending.values()),
            len(existing_prices),
        )

        # Batch by start date so a lagging or split symbol cannot pull current neighbours into a longer download.
        # Commit each batch so failed batches remain due without replaying successful ones.
        for start in sorted(pending):
            symbols = pending[start]
            for i in range(0, len(symbols), BATCH_SIZE_YF):
                _update_prices(session, symbols[i : i + BATCH_SIZE_YF], start)
                session.commit()

        # Get prices for new tickers
        new_tickers = sorted((tickers_to_add | tickers) - STOCKS_DELISTED - {row.symbol for row in existing_prices})
        start = today - timedelta(days=HISTORY_YEARS * 366)  # 10 years of data
        for i in range(0, len(new_tickers), BATCH_SIZE_YF):
            batch = new_tickers[i : i + BATCH_SIZE_YF]
            stored = _update_prices(session, batch, start)
            session.commit()
            missing = set(batch) - stored
            if missing:
                logger.warning("No price history stored for new symbols: %s; will retry next run", sorted(missing))


def scrub_for_json(obj):
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj

    # Yahoo sometimes returns "Infinity"/"NaN" as strings for ratios with near-zero denominators.
    if isinstance(obj, str) and obj.strip().lower() in _BAD_NUMERIC_STRINGS:
        return None

    if isinstance(obj, dict):
        return {k.date().isoformat() if isinstance(k, datetime) else str(k): scrub_for_json(v) for k, v in obj.items()}

    return obj


def _fetch_estimates(ticker: yf.Ticker) -> dict[str, Any]:
    """Analyst estimate revisions and forward estimates, or {} if unavailable.

    These share yfinance's flaky-module behaviour with the holders endpoints, so
    a failure here must not cost the rest of the profile.
    """
    estimates: dict[str, Any] = {}
    for key, attr in (
        ("eps_revisions", "eps_revisions"),
        ("earnings_estimate", "earnings_estimate"),
        ("growth_estimates", "growth_estimates"),
    ):
        try:
            frame = getattr(ticker, attr)
            if frame is not None and not frame.empty:
                estimates[key] = scrub_for_json(frame.to_dict(orient="index"))
        except Exception as e:  # noqa: BLE001 — yfinance raises a wide variety here
            logger.debug("No %s for %s: %s", attr, ticker.ticker, e)
    return estimates


def _newest_period(statement: Optional[dict[str, Any]]) -> Optional[date]:
    """Newest period date in a statement payload, whose keys are ISO date strings."""
    if not statement:
        return None
    try:
        return max(date.fromisoformat(k[:10]) for k in statement)
    except ValueError:
        return None


def _oldest_statement_period(*statements: Optional[dict[str, Any]]) -> Optional[date]:
    """A current income statement cannot hide a lagging cash-flow/balance sheet.

    Ignore structurally unavailable modules (e.g. some financial companies).
    All-empty or malformed non-empty payloads force a retry at the normal
    profile refresh cadence. Per-module support tracking remains separate.
    """
    periods = [_newest_period(statement) for statement in statements if statement]
    return min(periods) if periods and all(periods) else None


def _quarterly_due(stored_quarter: Optional[date], latest_quarter: Optional[date]) -> bool:
    """Whether quarterly statements need refetching.

    Yahoo omits mostRecentQuarter for ~44 instruments; for those fall back to the
    age of what we hold, so they still refresh instead of either freezing forever
    or refetching on every run.
    """
    if stored_quarter is None:
        return True
    if latest_quarter is not None:
        return (latest_quarter - stored_quarter).days > QUARTER_MATCH_TOLERANCE_DAYS
    return (datetime.now(TIMEZONE).date() - stored_quarter).days > QUARTER_STALE_DAYS


def most_recent_quarter(info: dict[str, Any]) -> Optional[date]:
    """Yahoo's mostRecentQuarter as a date. It is a Unix timestamp, not an ISO string."""
    raw = info.get("mostRecentQuarter")
    if raw is None:
        return None
    try:
        return datetime.fromtimestamp(int(raw), tz=timezone.utc).date()
    except (TypeError, ValueError, OSError):
        return None


def fetch_profile_for_ticker(
    ticker: yf.Ticker,
    stored_quarters: Optional[dict[str, Optional[date]]] = None,
    estimates_due: Optional[set[str]] = None,
) -> tuple[str, YahooData]:
    yahoo_data: YahooData = {
        "info": {},
        "cashflow": {},
        "earnings": {},
        "recommendations": {},
        "analyst_price_targets": {},
        "splits": {},
        "news": [],
        "balance_sheet": {},
        "income_stmt": {},
        "insider_transactions": None,
        "quarterly_cashflow": {},
        "quarterly_balance_sheet": {},
        "quarterly_income_stmt": {},
        "estimates": None,
    }

    try:
        yahoo_data["info"] = scrub_for_json(ticker.info)

        if yahoo_data["info"].get("quoteType") == "ETF":
            # ETF don't have cashflow, earnings, recommendations, analyst_price_targets, splits
            return ticker.ticker, yahoo_data

        # Ahead of the flaky modules: the split-refetch window in update_prices needs it promptly.
        try:
            yahoo_data["splits"] = scrub_for_json(ticker.splits.to_dict())
        except Exception as exc:  # noqa: BLE001 — yfinance raises a wide variety here
            logger.warning("Failed splits for %s; keeping cached splits: %s", ticker.ticker, exc)

        data = ticker.cashflow.to_dict()
        yahoo_data["cashflow"] = scrub_for_json(data)

        # Annual balance sheet + income statement power the Piotroski F-Score (needs YoY deltas).
        yahoo_data["balance_sheet"] = scrub_for_json(ticker.balance_sheet.to_dict())
        yahoo_data["income_stmt"] = scrub_for_json(ticker.income_stmt.to_dict())

        # Quarterly statements only when the reported quarter has moved past what
        # we already store — they change 4x a year, the profile refreshes daily.
        stored_quarter = (stored_quarters or {}).get(ticker.ticker)
        latest_quarter = most_recent_quarter(yahoo_data["info"])
        if _quarterly_due(stored_quarter, latest_quarter):
            for module in ("quarterly_cashflow", "quarterly_balance_sheet", "quarterly_income_stmt"):
                try:
                    yahoo_data[module] = scrub_for_json(getattr(ticker, module).to_dict())
                except Exception as exc:
                    logger.warning("Failed %s for %s; keeping cached statement: %s", module, ticker.ticker, exc)

        # Estimates move weekly at most; same reasoning, separate gate.
        if estimates_due is None or ticker.ticker in estimates_due:
            yahoo_data["estimates"] = _fetch_estimates(ticker)

        # Yahoo's holders modules are by far the flakiest part of yfinance
        # (404s, KeyErrors, empty frames — see ranaroussi/yfinance#1904). Wrap
        # in its own try so a single bad response doesn't taint the rest of
        # the profile fetch. UK/EU tickers will simply return [].
        try:
            insider_df = ticker.insider_transactions
            yahoo_data["insider_transactions"] = (
                scrub_for_json(insider_df.to_dict(orient="records"))
                if insider_df is not None and not insider_df.empty
                else []
            )
        except Exception as e:  # noqa: BLE001 — yfinance throws every exception type imaginable here
            logger.debug("No insider_transactions for %s: %s", ticker.ticker, e)

        try:
            data = ticker.get_earnings_dates(limit=40)
        except KeyError as e:
            logger.warning("Failed to get earnings for %s: %s", ticker.ticker, e)
            return ticker.ticker, yahoo_data

        if data is None:
            # ETFs don't have earnings
            yahoo_data["earnings"] = {}
        else:
            # Yahoo occasionally lists the same earnings timestamp twice (e.g. AGN.AS)
            # and orient="index" requires a unique index.
            data = data[~data.index.duplicated(keep="first")]
            yahoo_data["earnings"] = scrub_for_json(data.to_dict(orient="index"))

        data = ticker.recommendations.to_dict(orient="index")
        data = {
            datetime.now(TIMEZONE).date().replace(day=1) + relativedelta(months=int(v.pop("period").rstrip("m"))): v
            for k, v in data.items()
        }
        yahoo_data["recommendations"] = scrub_for_json(data)

        yahoo_data["analyst_price_targets"] = ticker.analyst_price_targets

        # Fetch and store news
        yahoo_data["news"] = ticker.get_news()
    except (ValueError, AttributeError) as e:
        logger.warning("Problem with parsing DataFrame %s: %s", ticker.ticker, e)
    except (CurlError, YFException) as e:
        # Throttling or a Yahoo outage: return the partial profile (the consumer keeps cached
        # blobs) so one symbol, or Yahoo being down, can't abort the T212 snapshot.
        logger.warning("Yahoo error fetching %s: %s", ticker.ticker, e)

    return ticker.ticker, yahoo_data


def get_yahoo_ticker_data(
    symbols: list[str],
    stored_quarters: Optional[dict[str, Optional[date]]] = None,
    estimates_due: Optional[set[str]] = None,
) -> dict[str, YahooData]:
    """Update Yahoo Finance data for all holdings.

    ``stored_quarters`` and ``estimates_due`` gate the quarterly-statement and
    estimate fetches; omitting them fetches everything for every symbol.
    """
    logger.info("Fetching %s Yahoo Finance profiles (first 10: %s)", len(symbols), symbols[:10])
    yahoo_data: dict[str, YahooData] = {}
    fetch = partial(fetch_profile_for_ticker, stored_quarters=stored_quarters, estimates_due=estimates_due)

    # Fetch in batches
    for i in range(0, len(symbols), BATCH_SIZE_YF):
        batch = symbols[i : i + BATCH_SIZE_YF]

        # Use yfinance's batch download capability
        tickers = yf.Tickers(" ".join(batch))

        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
            results = executor.map(fetch, tickers.tickers.values())

            for ticker, data in results:
                yahoo_data[ticker] = data

    quarterly_fetched = sum(1 for d in yahoo_data.values() if d["quarterly_income_stmt"])
    estimates_fetched = sum(1 for d in yahoo_data.values() if d["estimates"])
    logger.info(
        "Yahoo profiles: %d fetched, quarterly_fetched=%d, estimates_fetched=%d",
        len(yahoo_data),
        quarterly_fetched,
        estimates_fetched,
    )
    return yahoo_data


def get_rates(session: Session) -> dict[str, float]:
    """Latest available exchange rate into GBP per currency, including pence units.

    Sync mirror of ``backend.utils.fx.latest_rates_to_gbp``: keyed on the newest
    stored row rather than today's, so a skipped currency degrades to a slightly
    stale rate instead of a KeyError in get_portfolio_allocation.
    """
    newest = select(func.max(CurrencyRateDaily.date)).where(CurrencyRateDaily.to_currency == "GBP").scalar_subquery()
    rows = session.execute(
        select(CurrencyRateDaily.from_currency, CurrencyRateDaily.rate)
        .where(
            CurrencyRateDaily.from_currency.in_(CURRENCIES),
            CurrencyRateDaily.to_currency == "GBP",
            CurrencyRateDaily.date >= newest - FX_SCAN_WINDOW_DAYS,
        )
        .distinct(CurrencyRateDaily.from_currency)
        .order_by(CurrencyRateDaily.from_currency, CurrencyRateDaily.date.desc())
    ).all()

    return {"GBX": 0.01, "GBP": 1.0, "GBp": 0.01, **{currency: rate for currency, rate in rows}}


def get_portfolio_allocation(
    session: Session, portfolio_value: float, snapshot_date: date
) -> dict[str, dict[str, float]]:
    """Get portfolio allocation per country, sector, currency and etf/equity split"""
    allocations: dict[str, dict[str, float]] = {
        "country": defaultdict(float),
        "sector": defaultdict(float),
        "currency": defaultdict(float),
        "etf_equity": defaultdict(float),
    }

    rates = get_rates(session)

    holdings_result = session.execute(
        select(HoldingDaily)
        .join(Instrument)
        .filter(HoldingDaily.date == snapshot_date)
        .order_by(Instrument.name)
        .options(selectinload(HoldingDaily.instrument).selectinload(Instrument.yahoo))
    )
    holdings = holdings_result.scalars().all()

    for h in holdings:
        instrument = h.instrument
        yahoo_symbol = instrument.yahoo_symbol
        info = instrument.yahoo.info

        gbp_value = h.quantity * h.current_price * rates[instrument.currency]
        allocations["etf_equity"][info["quoteType"]] += gbp_value
        allocations["currency"][instrument.currency] += gbp_value

        if info["quoteType"] == "EQUITY":
            allocations["country"][info.get("country") or "Other"] += gbp_value
            allocations["sector"][info.get("sector") or "Other"] += gbp_value
        elif info["quoteType"] == "ETF":
            for country, percent in ETF_COUNTRY_ALLOCATION[yahoo_symbol].items():
                allocations["country"][country] += gbp_value * percent / 100
            for sector, percent in ETF_SECTOR_ALLOCATION[yahoo_symbol].items():
                allocations["sector"][sector] += gbp_value * percent / 100
        else:
            raise ValueError(f"Unknown quoteType '{info['quoteType']}' for {yahoo_symbol}")

    allocations["currency"]["GBP"] += allocations["currency"].pop("GBX", 0.0)
    for country in allocations["country"]:
        allocations["country"][country] = round(100 * allocations["country"][country] / portfolio_value, 2)
    for sector in allocations["sector"]:
        allocations["sector"][sector] = round(100 * allocations["sector"][sector] / portfolio_value, 2)
    for currency in allocations["currency"]:
        allocations["currency"][currency] = round(100 * allocations["currency"][currency] / portfolio_value, 2)
    for quote_type in allocations["etf_equity"]:
        allocations["etf_equity"][quote_type] = round(100 * allocations["etf_equity"][quote_type] / portfolio_value, 2)

    return allocations


def update_portfolio():
    """Update portfolio."""
    logger.info("Fetching account cash from Trading212 API")
    snapshot_date = datetime.now(TIMEZONE).date()
    url = "https://live.trading212.com/api/v0/equity/account/cash"
    portfolio_from_api = cast(
        T212Portfolio,
        request_json(url, {"Authorization": TRADING212_API_KEY}),
    )
    cash = sum(
        [
            portfolio_from_api["free"] or 0,
            portfolio_from_api["pieCash"] or 0,
            portfolio_from_api["blocked"] or 0,
        ]
    )

    with get_session() as session:
        # Check if snapshot already exists for this date
        existing_snapshot = session.query(PortfolioDaily).filter(PortfolioDaily.date == snapshot_date).first()
        allocations = get_portfolio_allocation(session, portfolio_from_api["total"] - cash, snapshot_date)
        risk_metrics = calculate_portfolio_risk_metrics(session, snapshot_date)

        # Calculate positions stats
        holdings = session.query(HoldingDaily).filter(HoldingDaily.date == snapshot_date).all()
        positions_total = len(holdings)
        positions_winning = sum(1 for h in holdings if h.ppl > 0)

        if existing_snapshot:
            # Update existing snapshot
            existing_snapshot.value = portfolio_from_api["total"]
            existing_snapshot.unrealised_profit = portfolio_from_api["ppl"]
            existing_snapshot.realised_profit = portfolio_from_api["result"]
            existing_snapshot.cash = cash
            existing_snapshot.invested = portfolio_from_api["invested"]
            existing_snapshot.country_allocation = allocations["country"]
            existing_snapshot.sector_allocation = allocations["sector"]
            existing_snapshot.currency_allocation = allocations["currency"]
            existing_snapshot.etf_equity_split = allocations["etf_equity"]
            existing_snapshot.sharpe_ratio = risk_metrics["sharpe"]
            existing_snapshot.sortino_ratio = risk_metrics["sortino"]
            existing_snapshot.beta = risk_metrics["beta"]
            existing_snapshot.positions_total = positions_total
            existing_snapshot.positions_winning = positions_winning
            existing_snapshot.updated_at = datetime.now(TIMEZONE)
        else:
            # Create new snapshot
            snapshot = PortfolioDaily(
                date=snapshot_date,
                value=portfolio_from_api["total"],
                unrealised_profit=portfolio_from_api["ppl"],
                realised_profit=portfolio_from_api["result"],
                cash=cash,
                invested=portfolio_from_api["invested"],
                country_allocation=allocations["country"],
                sector_allocation=allocations["sector"],
                currency_allocation=allocations["currency"],
                etf_equity_split=allocations["etf_equity"],
                sharpe_ratio=risk_metrics["sharpe"],
                sortino_ratio=risk_metrics["sortino"],
                beta=risk_metrics["beta"],
                positions_total=positions_total,
                positions_winning=positions_winning,
            )
            session.add(snapshot)


def calculate_portfolio_risk_metrics(session: Session, snapshot_date: date) -> dict[str, Optional[float]]:
    """
    Sharpe, Sortino and Beta on a cash-flow-neutral daily return series.

    Raw ``PortfolioDaily.value.pct_change()`` treats a deposit as a daily
    return (a £10k top-up on a £70k book shows as +14%). Those spikes inflate
    ``excess_returns.mean()`` but never enter downside deviation (they're
    positive), which makes Sharpe and Sortino meaningless.

    Instead, daily factors are computed the same way TWRR does in
    ``scripts/update_returns.py``::

        factor_t = value_t / (value_{t-1} + net_cash_flow_t)

    so deposits/withdrawals pass through cleanly. The resulting series is the
    same wealth-index concept used for Max DD and the Underwater chart.
    """
    start_date = snapshot_date - timedelta(days=365)

    # 1. Portfolio total value, calendar-daily (PortfolioDaily has a row per day).
    portfolio_history = (
        session.query(PortfolioDaily.date, PortfolioDaily.value)
        .filter(PortfolioDaily.date >= start_date, PortfolioDaily.date <= snapshot_date)
        .order_by(PortfolioDaily.date)
        .all()
    )
    if len(portfolio_history) < 2:
        return {"sharpe": None, "sortino": None, "beta": None}

    # 2. Net daily cash flows (deposit +, withdrawal -) over the same window.
    cash_flow_rows = (
        session.query(
            func.date(TransactionHistory.timestamp).label("day"),
            func.sum(
                case(
                    (TransactionHistory.action == TransactionAction.DEPOSIT, TransactionHistory.total),
                    # abs(): CSV-imported withdrawals store Total negative, API-synced ones positive.
                    else_=-func.abs(TransactionHistory.total),
                )
            ).label("net_flow"),
        )
        .filter(
            TransactionHistory.action.in_([TransactionAction.DEPOSIT, TransactionAction.WITHDRAWAL]),
            func.date(TransactionHistory.timestamp) >= start_date,
            func.date(TransactionHistory.timestamp) <= snapshot_date,
        )
        .group_by(func.date(TransactionHistory.timestamp))
        .all()
    )
    cash_flows: dict[date, float] = {r.day: float(r.net_flow) for r in cash_flow_rows}

    # 3. Cash-flow-neutral daily returns. Convention matches update_returns.py:
    #    the flow is applied at the start of the day, so it enters the denominator.
    portfolio_returns: list[float] = []
    portfolio_dates: list[date] = []
    for (_, prev_v), (curr_d, curr_v) in zip(portfolio_history, portfolio_history[1:]):
        denominator = prev_v + cash_flows.get(curr_d, 0.0)
        if denominator > 0 and curr_v > 0:
            portfolio_returns.append(curr_v / denominator - 1.0)
            portfolio_dates.append(curr_d)

    if len(portfolio_returns) < 2:
        return {"sharpe": None, "sortino": None, "beta": None}

    returns_s = pd.Series(portfolio_returns, index=pd.Index(portfolio_dates))

    # Annualise over calendar days (TWRR's DAYS_PER_YEAR convention), and always:
    # gating on sample size put a daily ratio and an annualised one in one column.
    annualization_factor = np.sqrt(DAYS_PER_YEAR)

    risk_free_rate_daily = (1 + RISK_FREE_RATE) ** (1 / DAYS_PER_YEAR) - 1
    excess_returns = returns_s - risk_free_rate_daily

    sharpe_ratio: Optional[float] = (
        float((excess_returns.mean() / excess_returns.std()) * annualization_factor)
        if excess_returns.std() != 0
        else None
    )

    # Target semideviation (Sortino & Price): RMS of below-target excess returns
    # over ALL days, not the std of the negative subset around its own mean.
    downside_std = float(np.sqrt((excess_returns.clip(upper=0.0) ** 2).mean()))
    sortino_ratio: Optional[float] = (
        float((excess_returns.mean() / downside_std) * annualization_factor)
        if downside_std != 0 and not np.isnan(downside_std)
        else None
    )

    # 5. Beta: benchmark (SPY) daily returns aligned to the portfolio dates.
    #    Benchmark trades on weekdays only, so ffill from benchmark onto the
    #    portfolio's calendar-day index and inner-join on shared dates.
    benchmark_prices = (
        session.query(PricesDaily.date, PricesDaily.adj_close_price)
        .filter(PricesDaily.symbol == SPY, PricesDaily.date >= start_date, PricesDaily.date <= snapshot_date)
        .order_by(PricesDaily.date)
        .all()
    )
    beta: Optional[float] = None
    if len(benchmark_prices) >= 2:
        benchmark_df = pd.DataFrame(benchmark_prices, columns=["date", "price"]).set_index("date")
        bench_aligned = benchmark_df["price"].reindex(pd.Index(portfolio_dates), method="ffill")
        bench_returns = bench_aligned.pct_change().dropna()
        joined = pd.concat([returns_s.rename("p"), bench_returns.rename("b")], axis=1).dropna()
        if len(joined) >= 20:
            covariance = joined["p"].cov(joined["b"])
            variance = cast(float, joined["b"].var())
            if variance != 0:
                beta = float(covariance / variance)

    return {"sharpe": sharpe_ratio, "sortino": sortino_ratio, "beta": beta}


def update_data():
    """Update all data in the database."""
    logger.info("Starting data update process")

    try:
        # 1. Update rates
        update_currency_rates(CURRENCIES)

        # 2. Update instruments
        # _isins_to_add: (isin, currencyCode) must match Trading 212 equity metadata exactly
        # (see update_instruments: same ISIN can list twice with different currencies).
        # LSE stocks quoted in pence (UI shows "p…") use currencyCode "GBX", not "GBP".
        _isins_to_add: set[tuple[str, str]] = set()
        update_instruments(_isins_to_add)

        # 3. Update holdings
        update_holdings()

        # 4. Update prices
        update_prices()

        # 5. Update portfolio
        update_portfolio()
    finally:
        fetch_holdings.cache_clear()


if __name__ == "__main__":
    update_data()
