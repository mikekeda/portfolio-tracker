"""Account values rebuilt from the ledger, against cases worked by hand."""

from datetime import date, datetime, timedelta

import pytest
from sqlalchemy import inspect, select
from sqlalchemy.orm import Session, sessionmaker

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
from scripts import fix_presplit_portfolio_values as module
from scripts import update_data
from test_update_data_postgres import run_in_database

MONDAY = date(2024, 6, 3)
STAMP = datetime(2026, 12, 31)


def day(offset):
    return MONDAY + timedelta(days=offset)


def entry(offset, action, total, isin=None, quantity=0.0, price=None):
    moment = datetime.combine(day(offset), datetime.min.time()) + timedelta(hours=15)
    return TransactionHistory(
        timestamp=moment, action=action, total=total, isin=isin, quantity=quantity, price=price, updated_at=STAMP
    )


def deposit(offset, total):
    return entry(offset, TransactionAction.DEPOSIT, total)


def buy(offset, quantity, price, total, isin="US1"):
    return entry(offset, TransactionAction.MARKET_BUY, total, isin, quantity, price)


def sell(offset, quantity, price, total, isin="US1"):
    return entry(offset, TransactionAction.MARKET_SELL, total, isin, quantity, price)


def history(values):
    """{offset: value} as the (days, values) pair the lookups read."""
    return [day(offset) for offset in sorted(values)], [values[offset] for offset in sorted(values)]


def rebuild(transactions, last, closes=None, splits=None, currency="USD", rate=0.8, symbol="ACME"):
    listing = module.Listing(symbol, currency, splits or {})
    return module.rebuild_days(
        transactions, {"US1": listing}, {symbol: history(closes or {})}, {"USD": history({-30: rate})}, day(last)
    )


def test_shares_bought_before_a_split_keep_their_value_through_it():
    # One share at $1,000; Yahoo later divides every earlier close by ten.
    days = rebuild(
        [deposit(0, 1000), buy(0, 1, 1000, 800)],
        last=4,
        closes={0: 100, 1: 110, 2: 110, 3: 110, 4: 120},
        splits={day(3): 10.0},
    )
    assert [days[day(n)].value for n in range(5)] == pytest.approx([1000, 1080, 1080, 1080, 1160])


def test_shares_bought_and_sold_around_a_split_are_counted_in_the_shares_of_the_day():
    # 1 old share becomes 10, one more is bought after the split, then 11 are sold.
    days = rebuild(
        [deposit(0, 1000), buy(0, 1, 1000, 800), buy(3, 1, 100, 80), sell(4, 11, 100, 880)],
        last=4,
        closes={0: 100, 3: 100, 4: 100},
        splits={day(3): 10.0},
    )
    assert days[day(3)].value == pytest.approx(1000)
    assert (days[day(4)].cash, days[day(4)].invested) == pytest.approx((1000, 0))


def test_a_spin_off_changes_the_earlier_price_but_not_the_share_count():
    # Yahoo records Illumina's spin-off of Grail on 25 June 2024 as a 1.028 "split".
    spin_off = (date(2024, 6, 25) - MONDAY).days
    days = rebuild(
        [deposit(0, 100), buy(0, 1, 102.8, 82.24), sell(spin_off + 1, 1, 100, 80)],
        last=spin_off + 1,
        closes={0: 100, spin_off: 100, spin_off + 1: 100},
        splits={date(2024, 6, 25): 1.028},
        symbol="ILMN",
    )
    assert days[day(0)].value == pytest.approx(100)
    assert days[day(spin_off)].value == pytest.approx(100 - 82.24 + 80)
    assert days[day(spin_off + 1)].invested == 0


def test_withdrawals_reduce_cash_whichever_sign_they_are_stored_with():
    from_csv, from_api = (entry(1, TransactionAction.WITHDRAWAL, total) for total in (-25, 10))
    days = rebuild([deposit(0, 100), from_csv, from_api], last=1)
    assert days[day(1)].cash == pytest.approx(100 - 25 - 10)


def test_a_partial_sale_removes_cost_in_proportion_and_the_parts_add_up():
    days = rebuild([deposit(0, 1000), buy(0, 2, 100, 160), sell(1, 1, 150, 120)], last=1, closes={0: 100, 1: 150})
    result = days[day(1)]
    assert (result.cash, result.invested, result.unrealised_profit) == pytest.approx((960, 80, 40))
    assert result.value == pytest.approx(1080)


def test_weekends_use_the_last_close():
    days = rebuild([deposit(4, 100), buy(4, 1, 100, 80)], last=6, closes={4: 100})
    assert days[day(6)].value == pytest.approx(100)


def test_a_stock_without_closes_is_valued_at_its_last_trade():
    days = rebuild([deposit(0, 100), buy(0, 4, 25, 80)], last=1)
    assert days[day(1)].value == pytest.approx(100)


def test_a_split_missing_from_the_feed_stops_the_rebuild():
    with pytest.raises(ValueError, match="ACME"):
        rebuild([deposit(0, 1000), buy(0, 1, 1000, 800)], last=0, closes={0: 100})


def test_shares_that_were_never_bought_can_be_sold():
    # Spin-off shares arrive without a ledger row: the sale adds its cash and leaves no holding.
    spun_off = sell(1, 2, 100, 160, isin="US2")
    days = rebuild([deposit(0, 100), buy(0, 1, 100, 80), spun_off, sell(1, 3, 100, 240)], last=1, closes={0: 100})
    assert (days[day(1)].cash, days[day(1)].invested) == pytest.approx((420, 0))
    assert days[day(1)].value == pytest.approx(420)


LAST_WRONG_DAY = 39
LAST_DAY = LAST_WRONG_DAY + 20
STORED = {"value": 111.0, "cash": 11.0, "invested": 100.0, "unrealised_profit": 0.0, "sharpe_ratio": -9.0}


def seed(engine):
    """One share worth $1,000 split ten for one on day 30, wrong rows to day 39, live rows after."""
    with Session(engine) as session:
        session.add_all(
            [
                Instrument(id=1, t212_code="ACME_US_EQ", yahoo_symbol="ACME", name="Acme", isin="US1", currency="USD"),
                deposit(0, 1000),
                buy(0, 1, 1000, 800),
                CurrencyRateDaily(from_currency="USD", to_currency="GBP", date=day(0), rate=0.8, updated_at=STAMP),
            ]
        )
        session.flush()
        unused = ("info", "cashflow", "earnings", "recommendations", "analyst_price_targets", "news", "pes")
        blobs = dict.fromkeys(unused + ("balance_sheet", "income_stmt"), {})
        session.add(InstrumentYahoo(instrument_id=1, splits={day(30).isoformat(): 10.0}, updated_at=STAMP, **blobs))
        for offset in range(LAST_DAY + 1):
            close = 100 + offset % 3
            live = offset > LAST_WRONG_DAY
            session.add(
                PricesDaily(
                    symbol="ACME",
                    date=day(offset),
                    open_price=close,
                    high_price=close,
                    low_price=close,
                    close_price=close,
                    adj_close_price=close,
                    volume=1,
                    updated_at=STAMP,
                )
            )
            row = STORED | {"value": 200 + 8.0 * close} if live else STORED
            session.add(PortfolioDaily(date=day(offset), realised_profit=5.0, twrr=1.0, updated_at=STAMP, **row))
            if live:
                session.add(
                    HoldingDaily(
                        instrument_id=1,
                        date=day(offset),
                        quantity=10,
                        avg_price=100,
                        current_price=close,
                        ppl=0,
                        fx_ppl=0,
                        updated_at=STAMP,
                    )
                )
        session.commit()


def stored(engine):
    with Session(engine) as session:
        return {
            row.date: {name: getattr(row, name) for name in STORED} | {"realised": row.realised_profit}
            for row in session.scalars(select(PortfolioDaily))
        }


def test_a_run_rewrites_only_the_days_before_live_values_and_can_be_undone(monkeypatch):
    def check(engine):
        monkeypatch.setattr(update_data, "_get_session_factory", lambda: sessionmaker(engine, autoflush=False))
        seed(engine)
        before = stored(engine)

        module.fix_values(dry_run=True)
        assert stored(engine) == before
        assert not inspect(engine).has_table(module.BACKUP_TABLE)

        module.fix_values(dry_run=False)
        after = stored(engine)
        first, last_wrong, live = after[day(0)], after[day(LAST_WRONG_DAY)], after[day(LAST_WRONG_DAY + 1)]
        assert (first["value"], first["cash"], first["invested"]) == pytest.approx((1000, 200, 800))
        assert last_wrong["value"] == pytest.approx(200 + 8 * (100 + LAST_WRONG_DAY % 3))
        assert last_wrong["unrealised_profit"] == pytest.approx(last_wrong["value"] - 1000)
        assert last_wrong["realised"] == 5
        # Live values stay; the risk figures that look back over the rebuilt days do not.
        assert live["value"] == before[day(LAST_WRONG_DAY + 1)]["value"]
        assert live["sharpe_ratio"] != STORED["sharpe_ratio"]

        with pytest.raises(RuntimeError, match=module.BACKUP_TABLE):
            module.fix_values(dry_run=False)
        assert stored(engine) == after

        module.restore()
        assert stored(engine) == before
        assert not inspect(engine).has_table(module.BACKUP_TABLE)

    run_in_database(check)
