"""
Fill missing HoldingDaily / PortfolioDaily days by rolling the last live snapshot forward.

Trading212's portfolio endpoints are live-only, so a missed day can't be refetched.
Each target day is rebuilt from the nearest earlier live snapshot (the anchor):
quantities, cost basis and cash through TransactionHistory, valuation through
PricesDaily closes and CurrencyRateDaily. Portfolio totals are the anchor's T212
figures plus the reconstructed change, so T212's own baseline is kept. fx_ppl is
carried from the anchor (T212's booking-rate split isn't reconstructable),
allocations are copied from it, and mwrr/twrr are left NULL for update_returns.py.

The first live day after each gap is rebuilt too, without writing, and its drift
against the real snapshot is logged as an error bound for the filled days.

Usage:
    python scripts/fix_snapshot_gaps.py --dry-run
    python scripts/fix_snapshot_gaps.py
    python scripts/fix_snapshot_gaps.py --redo 2026-11-03 2026-11-06   # also replace these live days
    python scripts/update_returns.py                                     # then fill mwrr/twrr
"""

import argparse
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, selectinload

from config import TIMEZONE, logger
from models import (
    CurrencyRateDaily,
    HoldingDaily,
    Instrument,
    PortfolioDaily,
    PricesDaily,
    TransactionAction,
    TransactionHistory,
)
from scripts.update_data import calculate_portfolio_risk_metrics, get_session

BUYS = {TransactionAction.MARKET_BUY, TransactionAction.LIMIT_BUY}
SELLS = {TransactionAction.MARKET_SELL, TransactionAction.LIMIT_SELL}
CASH_IN = {
    TransactionAction.DEPOSIT,
    TransactionAction.INTEREST,
    TransactionAction.DIVIDEND,
    TransactionAction.DIVIDEND_PROPERTY,
    TransactionAction.DIVIDEND_TAX_EXEMPT,
}
# A close this far from the anchor's T212 price means a split or a mismatched listing, not a market move.
MAX_PRICE_RATIO = 1.6
# Weekends and exchange holidays price off the last close; older than this the series has a hole.
MAX_PRICE_AGE_DAYS = 7
MAX_FX_AGE_DAYS = 7
QTY_EPSILON = 1e-9
# Trailing window of calculate_portfolio_risk_metrics.
RISK_WINDOW_DAYS = 365


@dataclass
class Position:
    instrument: Instrument
    quantity: float
    avg_price: float
    cost: float  # GBP; T212 "invested" basis, so value - cost = ppl
    fx_ppl: float
    anchor_price: float | None  # None for positions opened after the anchor


@dataclass
class DayBuild:
    holdings: list[dict]
    cost: float
    ppl: float
    cash_delta: float
    realised_delta: float


class Series:
    """Last value on or before a day, per key, within a max age."""

    def __init__(self, rows: list[tuple[str, date, float]], what: str, max_age: int):
        self.what, self.max_age = what, max_age
        self.data: dict[str, tuple[list[date], list[float]]] = {}
        for key, day, value in sorted(rows, key=lambda r: (r[0], r[1])):
            dates, values = self.data.setdefault(key, ([], []))
            dates.append(day)
            values.append(value)

    def at(self, key: str, day: date) -> float:
        dates, values = self.data.get(key, ([], []))
        i = bisect_right(dates, day) - 1
        if i < 0 or (day - dates[i]).days > self.max_age:
            raise LookupError(f"No {self.what} for {key} within {self.max_age}d of {day}")
        return values[i]


def _unit(currency: str) -> float:
    return 0.01 if currency == "GBX" else 1.0


def _priced_on(day: date) -> date:
    """Friday for weekend days: T212 holds valuations flat, while weekend FX rows carry thin quotes."""
    return day - timedelta(days=max(0, day.isoweekday() - 5))


def find_targets(session: Session, redo: set[date]) -> tuple[set[date], set[date], list[date]]:
    """Days to rebuild for holdings and portfolio, plus the live holdings days."""
    first, last = session.execute(select(func.min(HoldingDaily.date), func.max(HoldingDaily.date))).one()
    live = sorted(session.scalars(select(HoldingDaily.date).distinct()))
    portfolio_days = set(session.scalars(select(PortfolioDaily.date).where(PortfolioDaily.date >= first)))
    calendar = {first + timedelta(days=n) for n in range((last - first).days + 1)}

    bad = sorted(d for d in redo if d not in calendar or d == first)
    if bad:
        raise ValueError(f"--redo days must lie after {first} and on/before {last}: {bad}")
    holdings = (calendar - set(live)) | redo
    portfolio = (calendar - portfolio_days) | redo
    return holdings, portfolio, live


def group_by_anchor(targets: set[date], live: list[date]) -> list[tuple[date, list[date], date | None]]:
    """(anchor, contiguous target days, first live day after them) per gap."""
    anchors = [d for d in live if d not in targets]
    groups: dict[date, list[date]] = {}
    for day in sorted(targets):
        groups.setdefault(anchors[bisect_left(anchors, day) - 1], []).append(day)
    out = []
    for anchor, days in groups.items():
        i = bisect_right(anchors, days[-1])
        out.append((anchor, days, anchors[i] if i < len(anchors) else None))
    return out


def load_market(session: Session, symbols: set[str], currencies: set[str], start: date, end: date) -> tuple[Series, Series]:
    lo = start - timedelta(days=max(MAX_PRICE_AGE_DAYS, MAX_FX_AGE_DAYS))
    prices = session.execute(
        select(PricesDaily.symbol, PricesDaily.date, PricesDaily.close_price).where(
            PricesDaily.symbol.in_(symbols), PricesDaily.date >= lo, PricesDaily.date <= end
        )
    ).all()
    rates = session.execute(
        select(CurrencyRateDaily.from_currency, CurrencyRateDaily.date, CurrencyRateDaily.rate).where(
            CurrencyRateDaily.from_currency.in_(currencies),
            CurrencyRateDaily.to_currency == "GBP",
            CurrencyRateDaily.date >= lo,
            CurrencyRateDaily.date <= end,
        )
    ).all()
    return Series(prices, "close", MAX_PRICE_AGE_DAYS), Series(rates, "GBP rate", MAX_FX_AGE_DAYS)


class Roller:
    """Rolls one anchor snapshot forward a day at a time."""

    def __init__(self, session: Session, anchor_day: date, last_day: date):
        anchor_rows = session.scalars(
            select(HoldingDaily)
            .where(HoldingDaily.date == anchor_day)
            .options(selectinload(HoldingDaily.instrument))
        ).all()
        # Capped at the anchor day's end: rows rewritten later (split fixes) lose their snapshot time.
        day_end = datetime.combine(anchor_day + timedelta(days=1), datetime.min.time())
        cutoff = min(max(h.updated_at for h in anchor_rows), day_end)
        self.trades = session.scalars(
            select(TransactionHistory)
            .where(
                TransactionHistory.timestamp > cutoff,
                TransactionHistory.timestamp < datetime.combine(last_day + timedelta(days=1), datetime.min.time()),
            )
            .order_by(TransactionHistory.timestamp, TransactionHistory.id)
        ).all()
        isins = {t.isin for t in self.trades if t.action in BUYS | SELLS}
        self.by_isin = {i.isin: i for i in session.scalars(select(Instrument).where(Instrument.isin.in_(isins)))}

        instruments = [h.instrument for h in anchor_rows] + list(self.by_isin.values())
        self.prices, self.fx = load_market(
            session,
            {i.yahoo_symbol for i in instruments},
            {i.currency for i in instruments} - {"GBP", "GBX"},
            anchor_day,
            last_day,
        )
        self.positions: dict[int, Position] = {}
        for h in anchor_rows:
            value = h.quantity * h.current_price * self._to_gbp(h.instrument.currency, anchor_day)
            self.positions[h.instrument_id] = Position(
                h.instrument, h.quantity, h.avg_price, value - h.ppl, h.fx_ppl, h.current_price
            )
        self.anchor_cost = sum(p.cost for p in self.positions.values())
        self.anchor_ppl = sum(h.ppl for h in anchor_rows)
        self.cash_delta = 0.0
        self.realised_delta = 0.0
        self._next_trade = 0
        logger.info(
            "Anchor %s: %d positions, snapshot at %s, %d transactions to replay",
            anchor_day, len(anchor_rows), cutoff, len(self.trades),
        )

    def _to_gbp(self, currency: str, day: date) -> float:
        return _unit(currency) * (1.0 if currency in ("GBP", "GBX") else self.fx.at(currency, _priced_on(day)))

    def _apply(self, trade: TransactionHistory) -> None:
        action = trade.action
        if action in CASH_IN:
            self.cash_delta += trade.total
        elif action == TransactionAction.WITHDRAWAL:
            self.cash_delta -= abs(trade.total)
        elif action in BUYS:
            instrument = self.by_isin[trade.isin]
            cost = trade.total - trade.total_fees
            pos = self.positions.get(instrument.id)
            if pos is None:
                self.positions[instrument.id] = Position(instrument, trade.quantity, trade.price, cost, 0.0, None)
            else:
                held = pos.quantity + trade.quantity
                pos.avg_price = (pos.quantity * pos.avg_price + trade.quantity * trade.price) / held
                pos.quantity = held
                pos.cost += cost
            self.cash_delta -= trade.total
        elif action in SELLS:
            instrument = self.by_isin[trade.isin]
            pos = self.positions[instrument.id]
            remaining = pos.quantity - trade.quantity
            pos.cost *= max(remaining, 0.0) / pos.quantity
            pos.quantity = remaining
            if remaining <= QTY_EPSILON:
                del self.positions[instrument.id]
            self.cash_delta += trade.total
            self.realised_delta += trade.result or 0.0
        else:
            raise ValueError(f"Can't roll a snapshot across {action.name} on {trade.timestamp} ({trade.ticker})")

    def build(self, day: date) -> DayBuild:
        while self._next_trade < len(self.trades) and self.trades[self._next_trade].timestamp.date() <= day:
            self._apply(self.trades[self._next_trade])
            self._next_trade += 1

        holdings = []
        for instrument_id, pos in self.positions.items():
            inst = pos.instrument
            price = self.prices.at(inst.yahoo_symbol, _priced_on(day))
            if pos.anchor_price and not 1 / MAX_PRICE_RATIO <= price / pos.anchor_price <= MAX_PRICE_RATIO:
                raise ValueError(
                    f"{inst.yahoo_symbol} {day}: close {price} vs anchor {pos.anchor_price} — split or bad price?"
                )
            value = pos.quantity * price * self._to_gbp(inst.currency, day)
            holdings.append(
                {
                    "instrument_id": instrument_id,
                    "date": day,
                    "quantity": pos.quantity,
                    "avg_price": pos.avg_price,
                    "current_price": price,
                    "ppl": value - pos.cost,
                    "fx_ppl": pos.fx_ppl,
                }
            )
        return DayBuild(
            holdings,
            cost=sum(p.cost for p in self.positions.values()),
            ppl=sum(h["ppl"] for h in holdings),
            cash_delta=self.cash_delta,
            realised_delta=self.realised_delta,
        )


def portfolio_fields(anchor: PortfolioDaily, roller: Roller, build: DayBuild) -> dict:
    invested_delta = build.cost - roller.anchor_cost
    unrealised_delta = build.ppl - roller.anchor_ppl
    # Delta on T212's value, not cash + invested + unrealised: older rows don't satisfy that identity.
    return {
        "value": anchor.value + build.cash_delta + invested_delta + unrealised_delta,
        "cash": anchor.cash + build.cash_delta,
        "invested": anchor.invested + invested_delta,
        "unrealised_profit": anchor.unrealised_profit + unrealised_delta,
        "realised_profit": anchor.realised_profit + build.realised_delta,
        # Composition barely moves inside a gap, and the static ETF tables drop sold ETFs (CBRX.L).
        "country_allocation": anchor.country_allocation,
        "sector_allocation": anchor.sector_allocation,
        "currency_allocation": anchor.currency_allocation,
        "etf_equity_split": anchor.etf_equity_split,
    }


def write_day(
    session: Session, day: date, build: DayBuild, fields: dict | None, holdings: bool, portfolio: bool
) -> None:
    now = datetime.now(TIMEZONE)
    if holdings:
        session.execute(delete(HoldingDaily).where(HoldingDaily.date == day))
        session.bulk_insert_mappings(HoldingDaily, [{**h, "updated_at": now} for h in build.holdings])
        session.flush()
    if portfolio:
        session.execute(delete(PortfolioDaily).where(PortfolioDaily.date == day))
        row = PortfolioDaily(
            date=day,
            **fields,
            positions_total=len(build.holdings),
            positions_winning=sum(1 for h in build.holdings if h["ppl"] > 0),
            updated_at=now,
        )
        session.add(row)
        session.flush()
        risk = calculate_portfolio_risk_metrics(session, day)
        row.sharpe_ratio, row.sortino_ratio, row.beta = risk["sharpe"], risk["sortino"], risk["beta"]
        session.flush()


def refresh_later_risk(session: Session, rebuilt: set[date]) -> int:
    """Recompute Sharpe/Sortino/beta on live rows whose trailing window now includes rebuilt days."""
    rows = session.scalars(
        select(PortfolioDaily).where(PortfolioDaily.date > min(rebuilt)).order_by(PortfolioDaily.date)
    ).all()
    count = 0
    for row in rows:
        if row.date in rebuilt or not any(0 < (row.date - d).days <= RISK_WINDOW_DAYS for d in rebuilt):
            continue
        risk = calculate_portfolio_risk_metrics(session, row.date)
        row.sharpe_ratio, row.sortino_ratio, row.beta = risk["sharpe"], risk["sortino"], risk["beta"]
        count += 1
    session.flush()
    return count


def fix_snapshot_gaps(redo: set[date], dry_run: bool) -> None:
    with get_session() as session:
        holding_targets, portfolio_targets, live = find_targets(session, redo)
        targets = holding_targets | portfolio_targets
        if not targets:
            logger.info("No HoldingDaily / PortfolioDaily gaps")
            return
        logger.info(
            "Holdings to build: %s", [d.isoformat() for d in sorted(holding_targets)] or "none"
        )
        logger.info(
            "Portfolio to build: %s", [d.isoformat() for d in sorted(portfolio_targets)] or "none"
        )

        for anchor_day, days, check_day in group_by_anchor(targets, live):
            roller = Roller(session, anchor_day, check_day or days[-1])
            anchor_pf = session.scalar(select(PortfolioDaily).where(PortfolioDaily.date == anchor_day))
            if anchor_pf is None and portfolio_targets & set(days):
                raise LookupError(f"No PortfolioDaily row on anchor {anchor_day}; can't roll cash forward")

            for day in days:
                build = roller.build(day)
                fields = portfolio_fields(anchor_pf, roller, build) if anchor_pf else None
                live_pf = session.scalar(select(PortfolioDaily.value).where(PortfolioDaily.date == day))
                logger.info(
                    "%s %s  %2d positions  value £%s%s  [%s]",
                    day, day.strftime("%a"), len(build.holdings),
                    f"{fields['value']:,.2f}" if fields else "-",
                    f" (live £{live_pf:,.2f})" if live_pf is not None else "",
                    ", ".join(n for n, on in (("holdings", day in holding_targets), ("portfolio", day in portfolio_targets)) if on),
                )
                write_day(session, day, build, fields, day in holding_targets, day in portfolio_targets)

            if check_day:
                build = roller.build(check_day)
                live_pf = session.scalar(select(PortfolioDaily.value).where(PortfolioDaily.date == check_day))
                if anchor_pf and live_pf:
                    recon = portfolio_fields(anchor_pf, roller, build)["value"]
                    logger.info(
                        "Check %s: rebuilt £%s vs live £%s (%+.2f%%)",
                        check_day, f"{recon:,.2f}", f"{live_pf:,.2f}", 100 * (recon / live_pf - 1),
                    )

        if portfolio_targets:
            refreshed = refresh_later_risk(session, portfolio_targets)
            logger.info("Recomputed Sharpe/Sortino/beta on %d later rows", refreshed)

        if dry_run:
            session.rollback()
            logger.info("Dry run — rolled back")
        else:
            logger.info("Committed. Run scripts/update_returns.py to fill mwrr/twrr on the new rows.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill missing HoldingDaily / PortfolioDaily days")
    parser.add_argument("--redo", nargs="*", type=date.fromisoformat, default=[], help="Live days to rebuild too")
    parser.add_argument("--dry-run", action="store_true", help="Build and report, then roll back")
    args = parser.parse_args()
    fix_snapshot_gaps(set(args.redo), args.dry_run)


if __name__ == "__main__":
    main()
