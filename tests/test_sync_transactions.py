"""History fetch failures must not masquerade as successful empty imports."""
from contextlib import contextmanager
from datetime import datetime, timedelta
from unittest.mock import Mock

import pytest
import requests

from scripts import sync_transactions as module


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(module.time, "sleep", lambda _: None)


@pytest.mark.parametrize("page", [1, 2])
def test_404_on_any_page_is_a_failed_fetch(monkeypatch, page):
    ok = Mock(status_code=200)
    ok.json.return_value = {"items": [{"reference": "first"}], "nextPagePath": "?cursor=next"}
    missing = Mock(status_code=404)
    missing.raise_for_status.side_effect = requests.HTTPError("404")
    monkeypatch.setattr(module.requests, "get", Mock(side_effect=[ok] * (page - 1) + [missing]))
    with pytest.raises(requests.HTTPError):
        module._fetch_all_pages("/api/v0/equity/history/orders")


def test_successful_empty_page_is_valid_but_malformed_response_is_not(monkeypatch):
    monkeypatch.setattr(module, "_get", Mock(return_value={"items": [], "nextPagePath": None}))
    assert module._fetch_all_pages("/history") == []
    monkeypatch.setattr(module, "_get", Mock(return_value={"error": "unavailable"}))
    with pytest.raises(ValueError, match="Invalid history"):
        module._fetch_all_pages("/history")


def prepare_sync(monkeypatch):
    session = Mock()
    empty = Mock()
    empty.scalars.return_value.all.return_value = []
    latest = datetime(2026, 9, 17, 7)
    dated = Mock()
    dated.scalar.return_value = latest
    session.execute.side_effect = [empty, empty, dated, dated, dated]
    @contextmanager
    def db():
        yield session
    monkeypatch.setattr(module, "get_session", db)
    return session, latest


def test_incremental_sync_uses_seven_day_overlap(monkeypatch):
    _, latest = prepare_sync(monkeypatch)
    fetch = Mock(return_value=[])
    monkeypatch.setattr(module, "_fetch_all_pages", fetch)
    module.sync_transactions(dry_run=True)
    assert len(fetch.call_args_list) == 3
    assert all(call.kwargs["stop_before"] == latest - timedelta(days=7) for call in fetch.call_args_list)


def test_fetch_failure_propagates_without_import_or_commit(monkeypatch):
    session, _ = prepare_sync(monkeypatch)
    monkeypatch.setattr(module, "_fetch_all_pages", Mock(side_effect=requests.HTTPError("down")))
    importer = Mock()
    monkeypatch.setattr(module, "_import_orders", importer)
    with pytest.raises(requests.HTTPError):
        module.sync_transactions()
    importer.assert_not_called()
    session.commit.assert_not_called()


def test_failed_item_rolls_back_its_feed_but_commits_independent_feeds(monkeypatch):
    session, _ = prepare_sync(monkeypatch)
    monkeypatch.setattr(module, "_fetch_all_pages", Mock(return_value=[]))
    def bad_import(*args):
        args[-1]["errors"] = 1
    monkeypatch.setattr(module, "_import_orders", bad_import)
    with pytest.raises(RuntimeError, match="orders rolled back; successful feeds committed"):
        module.sync_transactions()
    assert session.commit.call_count == 2


def test_overlap_recovers_late_cash_and_skips_existing_reference(monkeypatch):
    monkeypatch.setattr(module, "_find_semantic_duplicate", Mock(return_value=None))
    stats = {"cash_imported": 0, "cash_skipped": 0, "dedup_skipped": 0, "errors": 0}
    session = Mock()
    ids = {"already-imported"}
    existing = {"reference": "already-imported", "dateTime": "2026-09-16T07:00:00Z",
                "type": "DEPOSIT", "amount": 100}
    late = {**existing, "reference": "late", "dateTime": "2026-09-13T07:00:00Z"}
    module._import_cash([existing, late, late], ids, session, stats)
    assert stats == {"cash_imported": 1, "cash_skipped": 2, "dedup_skipped": 0, "errors": 0}
    assert session.add.call_args.args[0].timestamp == datetime(2026, 9, 13, 7)


def test_since_mode_preserves_explicit_cutoff(monkeypatch):
    prepare_sync(monkeypatch)
    fetch = Mock(return_value=[])
    monkeypatch.setattr(module, "_fetch_all_pages", fetch)
    since = datetime(2025, 1, 1)
    module.sync_transactions(dry_run=True, since=since)
    assert all(call.kwargs["stop_before"] == since for call in fetch.call_args_list)


def test_failed_feed_retains_cursor_and_other_feeds_commit_in_postgres(monkeypatch):
    import asyncio

    from sqlalchemy import create_engine, select, text
    from sqlalchemy.orm import Session

    from models import TransactionAction, TransactionHistory
    from postgres_helpers import postgres_database

    raw = {
        "orders": [
            {"order": {"id": 10, "side": "BUY", "ticker": "TEST_US_EQ"},
             "fill": {"id": 11, "filledAt": "2026-09-17T07:00:00Z", "quantity": 1,
                      "price": 20, "walletImpact": {"netValue": 20}}},
            {"order": {"id": 12, "side": "BUY"}},  # No date: reject this feed.
        ],
        "transactions": [{"reference": "cash-1", "dateTime": "2026-09-17T07:00:00Z",
                          "type": "DEPOSIT", "amount": 100}],
        "dividends": [{"reference": "div-1", "paidOn": "2026-09-17T07:00:00Z",
                       "ticker": "TEST_US_EQ", "amount": 5}],
    }
    fetch = Mock(side_effect=lambda path, **kwargs: raw[path.rsplit("/", 1)[-1]])
    monkeypatch.setattr(module, "_fetch_all_pages", fetch)

    def exercise(engine):
        @contextmanager
        def db():
            with Session(engine) as session:
                try:
                    yield session
                    session.commit()
                except Exception:
                    session.rollback()
                    raise

        monkeypatch.setattr(module, "get_session", db)
        old_date = datetime(2026, 9, 1, 7)
        with db() as session:
            session.add(TransactionHistory(csv_id="old-order", timestamp=old_date,
                        action=TransactionAction.MARKET_BUY, ticker="TEST", quantity=1, total=10))

        with pytest.raises(RuntimeError, match="orders rolled back"):
            module.sync_transactions()
        with db() as session:
            assert set(session.scalars(select(TransactionHistory.csv_id))) == {"old-order", "cash-1", "div-1"}

        # An unchanged order watermark retries the rejected interval even after the other feeds advance.
        fetch.reset_mock()
        with pytest.raises(RuntimeError, match="orders rolled back"):
            module.sync_transactions()
        assert fetch.call_args_list[0].kwargs["stop_before"] == old_date - timedelta(days=7)
        with db() as session:
            assert len(list(session.scalars(select(TransactionHistory.csv_id)))) == 3

        raw["orders"].pop()
        stats = module.sync_transactions()
        assert stats["order_imported"] == 1 and stats["cash_imported"] == stats["div_imported"] == 0
        with db() as session:
            assert len(list(session.scalars(select(TransactionHistory.csv_id)))) == 4

    async def run():
        async with postgres_database() as factory:
            async with factory() as session:
                schema = await session.scalar(text("SELECT current_schema()"))
                url = session.bind.url.set(drivername="postgresql+psycopg2")
            engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
            try:
                exercise(engine)
            finally:
                engine.dispose()

    asyncio.run(run())


def run_against_postgres(exercise):
    """Call `exercise(session)` with an empty real schema, committing nothing afterwards."""
    import asyncio

    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import Session

    from postgres_helpers import postgres_database

    async def run():
        async with postgres_database() as factory:
            async with factory() as session:
                schema = await session.scalar(text("SELECT current_schema()"))
                url = session.bind.url.set(drivername="postgresql+psycopg2")
            engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
            try:
                with Session(engine) as session:
                    exercise(session)
            finally:
                engine.dispose()

    asyncio.run(run())


NOON = datetime(2026, 9, 17, 12)


def stored(csv_id, **changes):
    from models import TransactionAction, TransactionHistory

    row = {
        "timestamp": NOON,
        "action": TransactionAction.MARKET_BUY,
        "ticker": "ACME",
        "quantity": 10.0,
        "total": 250.0,
    }
    return TransactionHistory(csv_id=csv_id, updated_at=NOON, **(row | changes))


@pytest.mark.parametrize(
    "difference, same",
    [
        ({}, True),
        ({"quantity": 10.00005, "total": 250.005}, True),  # exports round differently
        ({"quantity": 9.99995, "total": 249.995}, True),
        ({"quantity": 10.000234}, False),  # as far apart as two real Stellantis fills in one second
        ({"quantity": 10.01}, False),
        ({"quantity": 9.99}, False),
        ({"total": 250.05}, False),
        ({"total": 249.95}, False),
        ({"timestamp": NOON + timedelta(seconds=1)}, False),
        ({"ticker": "OTHER"}, False),
        ({"ticker": None}, False),
        ({"csv_id": "api:order:1:fill:1"}, False),  # two fills in one second are two trades
    ],
    ids=[
        "identical",
        "rounded-up",
        "rounded-down",
        "split-fill",
        "more-shares",
        "fewer-shares",
        "costs-more",
        "costs-less",
        "second",
        "ticker",
        "no-ticker",
        "api-row",
    ],
)
def test_only_the_same_trade_from_another_export_is_a_duplicate(difference, same):
    from models import TransactionAction

    def exercise(session):
        session.add(stored(**({"csv_id": "EOF123"} | difference)))
        session.flush()
        match = module._find_semantic_duplicate(
            session, action=TransactionAction.MARKET_BUY, ticker="ACME", timestamp=NOON, quantity=10.0, total=250.0
        )
        assert (match is not None) is same
        # The same amounts on the other side of the trade are never a match.
        assert (
            module._find_semantic_duplicate(
                session, action=TransactionAction.MARKET_SELL, ticker="ACME", timestamp=NOON, quantity=10.0, total=250.0
            )
            is None
        )

    run_against_postgres(exercise)


def test_dealing_costs_are_stored_as_negative_pounds():
    taxes = [
        {"name": "CURRENCY_CONVERSION_FEE", "quantity": 0.38, "currency": "GBP", "chargedAt": "2026-09-17"},
        {"name": "STAMP_DUTY_RESERVE_TAX", "quantity": -1.2, "currency": "GBP", "chargedAt": "2026-09-18"},
        {"name": "FRENCH_TRANSACTION_TAX", "quantity": 0, "currency": "GBP", "chargedAt": "2026-09-18"},
    ]
    fees = module._build_fees({"fill": {"walletImpact": {"taxes": taxes}}}, "USD")
    assert [(fee["name"], fee["quantity"], fee["currency"], fee["timeCharged"]) for fee in fees] == [
        ("CURRENCY_CONVERSION_FEE", -0.38, "GBP", "2026-09-17"),
        ("STAMP_DUTY_RESERVE_TAX", -1.2, "GBP", "2026-09-18"),
    ]
    assert module._build_fees({"fill": {"walletImpact": {"taxes": []}}}, "USD") is None
    assert module._build_fees({}, "USD") is None


def test_deposits_without_a_ticker_are_matched_too():
    from models import TransactionAction

    def exercise(session):
        deposit = {"action": TransactionAction.DEPOSIT, "ticker": None, "quantity": 0.0, "total": 500.0}
        session.add(stored("EOF1", **deposit))
        session.flush()
        assert module._find_semantic_duplicate(session, timestamp=NOON, **deposit).csv_id == "EOF1"

    run_against_postgres(exercise)


def test_importing_orders_keeps_split_fills_and_skips_what_the_csv_already_had():
    from sqlalchemy import select

    from models import TransactionAction, TransactionHistory

    def fill(order_id, fill_id, when, quantity, value, side="BUY"):
        return {
            "order": {"id": order_id, "side": side, "type": "MARKET", "ticker": "ACME_US_EQ"},
            "fill": {"id": fill_id, "filledAt": when, "quantity": quantity, "price": 25,
                     "walletImpact": {"netValue": value, "taxes": [
                         {"name": "CURRENCY_CONVERSION_FEE", "quantity": 0.38, "chargedAt": when}]}},
        }  # fmt: skip

    raw = [
        fill(1, 11, "2026-09-17T12:00:00Z", 10, 250),  # already imported from the CSV
        fill(2, 21, "2026-09-18T13:00:00+01:00", 4, 100),  # one order filled in two equal parts, same second
        fill(2, 22, "2026-09-18T13:00:00+01:00", 4, 100),
    ]

    def exercise(session):
        session.add(stored("EOF123"))
        session.flush()
        stats = dict.fromkeys(("errors", "order_skipped", "dedup_skipped", "order_imported"), 0)
        existing = {"EOF123"}
        arguments = (raw, existing, {"ACME_US_EQ": "ACME"}, {"ACME_US_EQ": "USD"}, session, stats)
        module._import_orders(*arguments)
        session.flush()
        assert (stats["dedup_skipped"], stats["order_imported"], stats["errors"]) == (1, 2, 0)
        module._import_orders(*arguments)  # the nightly overlap sees the same fills again
        session.flush()

        rows = session.scalars(select(TransactionHistory).order_by(TransactionHistory.id)).all()
        assert [row.csv_id for row in rows] == ["EOF123", "api:order:2:fill:21", "api:order:2:fill:22"]
        for row in rows[1:]:
            assert (row.action, row.ticker, row.quantity, row.total) == (TransactionAction.MARKET_BUY, "ACME", 4, 100)
            assert row.timestamp == datetime(2026, 9, 18, 12)  # British Summer Time stored as UTC
            assert [(cost["quantity"], cost["currency"]) for cost in row.fees] == [(-0.38, "GBP")]

    run_against_postgres(exercise)


def test_an_order_that_never_filled_is_not_a_transaction():
    from sqlalchemy import select

    from models import TransactionHistory

    def order(order_id, **changes):
        details = {"id": order_id, "side": "BUY", "type": "LIMIT", "ticker": "ACME_US_EQ",
                   "createdAt": "2026-09-17T12:00:00Z"}  # fmt: skip
        return {"order": details | changes}

    raw = [
        order(1, status="CANCELLED"),
        order(2, status="CANCELLED", filledQuantity=0, filledValue=0),
        order(3, status="FILLED", filledQuantity=4, filledValue=100),  # sent without a fill record
    ]

    def exercise(session):
        stats = dict.fromkeys(("errors", "order_skipped", "dedup_skipped", "order_imported"), 0)
        module._import_orders(raw, set(), {"ACME_US_EQ": "ACME"}, {"ACME_US_EQ": "USD"}, session, stats)
        session.flush()
        assert (stats["order_skipped"], stats["order_imported"], stats["errors"]) == (2, 1, 0)
        [row] = session.scalars(select(TransactionHistory))
        assert (row.csv_id, row.quantity, row.total) == ("api:order:3", 4, 100)

    run_against_postgres(exercise)


@pytest.mark.parametrize("sent", [10, -10])
def test_withdrawals_are_stored_as_money_leaving_like_the_csv_does(sent):
    from sqlalchemy import select

    from models import TransactionAction, TransactionHistory

    def cash(reference, when, kind, amount):
        return {"reference": reference, "dateTime": when, "type": kind, "amount": amount}

    raw = [
        cash("w1", "2026-09-17T12:00:00Z", "WITHDRAW", sent),  # the CSV export already had this one
        cash("w2", "2026-09-18T12:00:00Z", "WITHDRAW", sent),
        cash("d1", "2026-09-18T12:00:00Z", "DEPOSIT", 500),
    ]

    def exercise(session):
        session.add(stored("csv-1", action=TransactionAction.WITHDRAWAL, ticker=None, quantity=0.0, total=-10.0))
        session.flush()
        stats = dict.fromkeys(("errors", "cash_skipped", "dedup_skipped", "cash_imported"), 0)
        module._import_cash(raw, {"csv-1"}, session, stats)
        session.flush()
        assert (stats["dedup_skipped"], stats["cash_imported"], stats["errors"]) == (1, 2, 0)
        rows = session.scalars(select(TransactionHistory).where(TransactionHistory.csv_id.in_(["w2", "d1"])))
        assert {row.csv_id: row.total for row in rows} == {"w2": -10, "d1": 500}

    run_against_postgres(exercise)
