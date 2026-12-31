"""
Rebuild the PortfolioDaily values stored for the days before live Trading212 snapshots.

Those days (18 April 2024 to 29 August 2025) were filled in from the transaction ledger by a
script that multiplied share counts as traded by closes already adjusted for later splits, and
that added a withdrawal to cash instead of taking it off. This recalculates value, cash, invested
and unrealised_profit from the same ledger, then Sharpe, Sortino and beta on every row that looks
back over a rebuilt day. realised_profit doesn't depend on prices and is left alone.

The replaced figures are kept in the table portfolio_daily_before_split_fix. While it exists the
script won't run again; drop it once the new figures are confirmed.

Usage:
    python scripts/fix_presplit_portfolio_values.py --dry-run   # calculate and report, write nothing
    python scripts/fix_presplit_portfolio_values.py
    python scripts/fix_presplit_portfolio_values.py --restore   # put the old figures back
    python scripts/update_returns.py --rebuild                  # after either: refill MWRR, TWRR and alpha
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from statistics import median
from typing import Optional

from sqlalchemy import func, inspect, select, text
from sqlalchemy.orm import Session

from backend.utils.fx import RateHistory, rate_on
from backend.utils.splits import cumulative_split_factor
from config import GBP_FACTORS, logger
from models import (
    CurrencyRateDaily,
    HoldingDaily,
    Instrument,
    InstrumentYahoo,
    PortfolioDaily,
    PricesDaily,
    TransactionAction,
    TransactionHistory,
)
from scripts.update_data import calculate_portfolio_risk_metrics, get_session
from scripts.update_returns import compute_returns, load_daily_cash_flows

BUYS = {TransactionAction.MARKET_BUY, TransactionAction.LIMIT_BUY}
SELLS = {TransactionAction.MARKET_SELL, TransactionAction.LIMIT_SELL}
# Spin-offs in Yahoo's split feed: earlier closes were adjusted, share counts did not change.
PRICE_ONLY_EVENTS = {("ILMN", date(2024, 6, 25))}
# Trade price over that day's unadjusted close; outside this a split is missing from the feed.
TRADE_PRICE_BAND = (0.8, 1.25)
QUANTITY_DUST = 1e-6
# Trailing window of calculate_portfolio_risk_metrics.
RISK_WINDOW_DAYS = 365
# Covers the last close and rate before the first day.
MARKET_LEAD_DAYS = 10
BACKUP_TABLE = "portfolio_daily_before_split_fix"
REPLACED_COLUMNS = ("value", "cash", "invested", "unrealised_profit", "sharpe_ratio", "sortino_ratio", "beta")


@dataclass(frozen=True)
class Listing:
    symbol: str
    currency: str
    splits: dict[date, float]

    def share_factor(self, day: date) -> float:
        """What one share held overnight becomes on `day`."""
        return 1.0 if (self.symbol, day) in PRICE_ONLY_EVENTS else self.splits.get(day, 1.0)


@dataclass
class Position:
    quantity: float = 0.0  # shares as they were on the day, not today's split-adjusted ones
    cost: float = 0.0
    last_price: float = 0.0  # GBP per share in the latest trade


@dataclass(frozen=True)
class AccountDay:
    cash: float
    invested: float
    unrealised_profit: float

    @property
    def value(self) -> float:
        return self.cash + self.invested + self.unrealised_profit


def unadjusted_close(listing: Listing, closes: dict[str, RateHistory], day: date) -> Optional[float]:
    """Last close known on `day` in the listing's currency, as quoted then; None without one."""
    close = rate_on(closes.get(listing.symbol, ([], [])), day)
    return None if close is None else close * cumulative_split_factor(listing.splits, day)


def check_trade_prices(
    transactions: list[TransactionHistory], listings: dict[str, Listing], closes: dict[str, RateHistory]
) -> None:
    """Raise ValueError naming the stocks whose trades don't match their closes."""
    ratios: dict[str, list[float]] = defaultdict(list)
    for trade in transactions:
        listing = listings.get(trade.isin)
        if listing is None or trade.action not in BUYS | SELLS:
            continue
        close = unadjusted_close(listing, closes, trade.timestamp.date())
        if close is not None:
            ratios[listing.symbol].append(trade.price / close)
    low, high = TRADE_PRICE_BAND
    odd = {symbol: round(median(found), 3) for symbol, found in ratios.items() if not low < median(found) < high}
    if odd:
        raise ValueError(f"Trade prices don't match closes, is a split missing? Trade over close: {odd}")


def apply_trade(position: Position, trade: TransactionHistory) -> None:
    """Add a buy, or take a sale off at average cost."""
    if trade.action in BUYS:
        position.quantity += trade.quantity
        position.cost += trade.total
    else:
        held = position.quantity
        # Shares can arrive without a purchase in the ledger, such as those from a spin-off.
        if trade.quantity > held + QUANTITY_DUST:
            logger.warning(
                "%s: sold %.6f shares on %s, only %.6f in the ledger",
                trade.ticker,
                trade.quantity,
                trade.timestamp.date(),
                held,
            )
        position.quantity = max(held - trade.quantity, 0.0)
        position.cost *= position.quantity / held if held else 0.0
    position.last_price = trade.total / trade.quantity


def rebuild_days(
    transactions: list[TransactionHistory],
    listings: dict[str, Listing],
    closes: dict[str, RateHistory],
    rates: dict[str, RateHistory],
    last: date,
) -> dict[date, AccountDay]:
    """The account on every day from the first transaction to `last`, in GBP.

    `transactions` are in time order and `listings` is keyed by ISIN; a stock without a listing
    or a close is valued at its latest trade.
    """
    by_day: dict[date, list[TransactionHistory]] = defaultdict(list)
    for transaction in transactions:
        if transaction.timestamp.date() <= last:
            by_day[transaction.timestamp.date()].append(transaction)
    check_trade_prices([t for entries in by_day.values() for t in entries], listings, closes)

    cash = 0.0
    positions: dict[str, Position] = defaultdict(Position)
    days: dict[date, AccountDay] = {}
    day = min(by_day)
    while day <= last:
        for isin, position in positions.items():
            factor = listings[isin].share_factor(day) if isin in listings else 1.0
            position.quantity *= factor
            position.last_price /= factor

        for transaction in by_day.get(day, []):
            # abs(): CSV-imported withdrawals are stored negative, API-synced ones positive.
            cash += transaction.total if transaction.action.is_cash_positive() else -abs(transaction.total)
            if transaction.action in BUYS | SELLS:
                apply_trade(positions[transaction.isin], transaction)
                if positions[transaction.isin].quantity < QUANTITY_DUST:
                    del positions[transaction.isin]

        market_value = 0.0
        for isin, position in positions.items():
            listing = listings.get(isin)
            price = unadjusted_close(listing, closes, day) if listing else None
            if price is None:
                market_value += position.quantity * position.last_price
            else:
                rate = GBP_FACTORS.get(listing.currency) or rate_on(rates[listing.currency], day)
                market_value += position.quantity * price * rate
        invested = sum(position.cost for position in positions.values())
        days[day] = AccountDay(cash, invested, market_value - invested)
        day += timedelta(days=1)
    return days


def load_listings(session: Session, isins: set[str]) -> dict[str, Listing]:
    rows = session.execute(
        select(Instrument.isin, Instrument.yahoo_symbol, Instrument.currency, InstrumentYahoo.splits)
        .outerjoin(InstrumentYahoo, InstrumentYahoo.instrument_id == Instrument.id)
        .where(Instrument.isin.in_(isins), Instrument.yahoo_symbol.is_not(None))
    ).all()
    return {
        isin: Listing(
            symbol,
            currency,
            {date.fromisoformat(stamp[:10]): float(factor) for stamp, factor in (splits or {}).items() if factor},
        )
        for isin, symbol, currency, splits in rows
    }


def load_history(session: Session, key, day, value, *conditions) -> dict[str, RateHistory]:
    """{key: (days, values)} in day order."""
    history: dict[str, RateHistory] = defaultdict(lambda: ([], []))
    for name, stamp, number in session.execute(select(key, day, value).where(*conditions).order_by(day)):
        history[name][0].append(stamp)
        history[name][1].append(number)
    return dict(history)


def rebuild_from_database(session: Session, last: date) -> dict[date, AccountDay]:
    """rebuild_days() on the stored ledger, closes, splits and rates."""
    transactions = session.scalars(
        select(TransactionHistory).order_by(TransactionHistory.timestamp, TransactionHistory.id)
    ).all()
    listings = load_listings(session, {t.isin for t in transactions if t.isin})
    start = transactions[0].timestamp.date() - timedelta(days=MARKET_LEAD_DAYS)
    closes = load_history(
        session,
        PricesDaily.symbol,
        PricesDaily.date,
        PricesDaily.close_price,
        PricesDaily.symbol.in_({listing.symbol for listing in listings.values()}),
        PricesDaily.date.between(start, last),
    )
    rates = load_history(
        session,
        CurrencyRateDaily.from_currency,
        CurrencyRateDaily.date,
        CurrencyRateDaily.rate,
        CurrencyRateDaily.to_currency == "GBP",
        CurrencyRateDaily.date.between(start, last),
    )
    return rebuild_days(transactions, listings, closes, rates, last)


def latest_returns(session: Session) -> str:
    """The newest row's returns as update_returns.py would store them now."""
    snapshots = [
        (row.date, row.value)
        for row in session.execute(select(PortfolioDaily.date, PortfolioDaily.value).order_by(PortfolioDaily.date))
    ]
    [(_, mwrr, twrr)] = compute_returns(snapshots, load_daily_cash_flows(session), {snapshots[-1][0]})
    return f"TWRR {twrr:.2f}%, MWRR {mwrr:.2f}% a year"


def back_up(session: Session, last: date) -> None:
    """Copy the figures about to be replaced; raise RuntimeError if an earlier copy is still there."""
    if inspect(session.connection()).has_table(BACKUP_TABLE):
        raise RuntimeError(f"{BACKUP_TABLE} exists: this fix has already run. Use --restore to undo it.")
    session.execute(
        text(
            f"CREATE TABLE {BACKUP_TABLE} AS SELECT date, {', '.join(REPLACED_COLUMNS)}"
            " FROM portfolio_daily WHERE date <= :last"
        ),
        {"last": last},
    )


def restore() -> None:
    """Put the replaced figures back and drop the copy."""
    with get_session() as session:
        columns = ", ".join(f"{name} = old.{name}" for name in REPLACED_COLUMNS)
        restored = session.execute(
            text(f"UPDATE portfolio_daily SET {columns} FROM {BACKUP_TABLE} old WHERE old.date = portfolio_daily.date")
        ).rowcount
        session.execute(text(f"DROP TABLE {BACKUP_TABLE}"))
    logger.info("Restored %d rows. Now run scripts/update_returns.py --rebuild", restored)


def fix_values(dry_run: bool) -> None:
    """Rebuild the rows before the first live snapshot and the risk figures that depend on them."""
    with get_session() as session:
        first_live = session.scalar(select(func.min(HoldingDaily.date)))
        days = rebuild_from_database(session, first_live)
        last_risk_day = first_live - timedelta(days=1) + timedelta(days=RISK_WINDOW_DAYS)
        rows = session.scalars(
            select(PortfolioDaily).where(PortfolioDaily.date <= last_risk_day).order_by(PortfolioDaily.date)
        ).all()
        returns_before = latest_returns(session)
        back_up(session, last_risk_day)

        rebuilt = [row for row in rows if row.date < first_live]
        for row in rebuilt:
            new = days[row.date]
            # Month ends are enough to judge the change by.
            if (row.date + timedelta(days=1)).day == 1 or row is rebuilt[0] or row is rebuilt[-1]:
                logger.info(
                    "%s  £%10.2f -> £%10.2f (%+.1f%%)",
                    row.date,
                    row.value,
                    new.value,
                    100 * (new.value / row.value - 1),
                )
            row.value, row.cash = new.value, new.cash
            row.invested, row.unrealised_profit = new.invested, new.unrealised_profit
        session.flush()

        for row in rows:
            risk = calculate_portfolio_risk_metrics(session, row.date)
            row.sharpe_ratio, row.sortino_ratio, row.beta = risk["sharpe"], risk["sortino"], risk["beta"]
        session.flush()

        live = next(row for row in rows if row.date == first_live)
        logger.info(
            "Check on the first live day, %s: rebuilt £%.2f, Trading212 £%.2f (%+.2f%%)",
            first_live,
            days[first_live].value,
            live.value,
            100 * (days[first_live].value / live.value - 1),
        )
        logger.info("Returns before: %s", returns_before)
        logger.info("Returns after:  %s", latest_returns(session))
        logger.info("%d days rebuilt, risk figures recalculated on %d", len(rebuilt), len(rows))
        if dry_run:
            session.rollback()
            logger.info("Dry run: nothing was saved")
        else:
            logger.info("Saved. Now run scripts/update_returns.py --rebuild")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild account values stored before live snapshots began")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Calculate and report, then roll back")
    mode.add_argument("--restore", action="store_true", help="Put the replaced figures back")
    args = parser.parse_args()
    if args.restore:
        restore()
    else:
        fix_values(args.dry_run)


if __name__ == "__main__":
    main()
