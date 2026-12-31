"""Recent price repair, quarterly refresh and update-run cleanup."""
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from yfinance.exceptions import YFDataException

from scripts import update_data as module


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 9, 17, 8, tzinfo=timezone.utc).astimezone(tz)


def test_price_download_refetches_completed_bars_and_excludes_today(monkeypatch):
    monkeypatch.setattr(module, "datetime", Clock)
    frame = pd.DataFrame({("TEST", field): values for field, values in {
        "Open": [1, 2], "High": [2, 3], "Low": [1, 2], "Close": [2, 3],
        "Adj Close": [2, 3], "Volume": [10, 20],
    }.items()}, index=pd.to_datetime(["2026-09-16", "2026-09-17"]))
    download = Mock(return_value=frame)
    monkeypatch.setattr(module.yf, "download", download)
    session = Mock()
    assert module._update_prices(session, ["TEST"], date(2026, 9, 10)) == {"TEST"}
    assert download.call_args.kwargs["end"] == "2026-09-17"
    params = session.execute.call_args.args[0].compile().params
    assert params["date_m0"] == date(2026, 9, 16)
    assert params["close_price_m0"] == 2
    assert "date_m1" not in params


@pytest.fixture(autouse=True)
def no_split_refetch(monkeypatch):
    original = module._full_history_starts
    monkeypatch.setattr(module, "_full_history_starts", Mock(return_value={}))
    return original


def test_scheduler_overlaps_even_when_newest_bar_is_today(monkeypatch):
    monkeypatch.setattr(module, "datetime", Clock)
    session = Mock()
    session.scalars.return_value.all.return_value = ["TEST"]
    session.query.return_value.where.return_value.group_by.return_value.order_by.return_value.all.return_value = [
        SimpleNamespace(symbol="TEST", max_date=date(2026, 9, 17), refreshed_at=datetime(2026, 9, 16, 22))]
    @contextmanager
    def db():
        yield session
    monkeypatch.setattr(module, "get_session", db)
    download = Mock()
    monkeypatch.setattr(module, "_update_prices", download)
    module.update_prices(set())
    assert download.call_args_list[0].args == (session, ["TEST"], date(2026, 9, 10))


@pytest.mark.parametrize("latest, refreshed, today, expected", [
    (date(2026, 9, 16), datetime(2026, 9, 16, 23, 59), date(2026, 9, 17), date(2026, 9, 10)),
    (date(2026, 9, 16), datetime(2026, 9, 17, 0, 1), date(2026, 9, 17), None),
    (date(2026, 9, 15), datetime(2026, 9, 17, 0, 1), date(2026, 9, 17), date(2026, 9, 16)),
    (date(2026, 9, 18), datetime(2026, 9, 20, 0, 1), date(2026, 9, 20), None),
    (date(2026, 9, 18), datetime(2026, 9, 21, 0, 1), date(2026, 9, 21), None),
    (date(2026, 9, 16), datetime(2026, 9, 17, 23), date(2026, 9, 18), date(2026, 9, 11)),
    (date(2026, 8, 1), None, date(2026, 9, 17), date(2026, 8, 1)),
])
def test_price_overlap_once_per_utc_day_and_catch_up(latest, refreshed, today, expected):
    assert module._price_fetch_start(latest, refreshed, today) == expected


def test_intraday_run_retries_only_failed_or_lagging_symbols(monkeypatch):
    monkeypatch.setattr(module, "datetime", Clock)
    rows = [SimpleNamespace(symbol=symbol, max_date=date(2026, 9, 16),
                            refreshed_at=datetime(2026, 9, 16, 22))
            for symbol in ("GOOD", "FAILED", "LAGGING")]
    rows[2].max_date = date(2026, 9, 15)
    session = Mock()
    session.scalars.return_value.all.return_value = [row.symbol for row in rows]
    session.query.return_value.where.return_value.group_by.return_value.order_by.return_value.all.return_value = rows

    @contextmanager
    def db():
        yield session

    def store(session, symbols, start):
        for row in rows:
            if row.symbol in symbols and row.symbol != "FAILED":
                row.refreshed_at = datetime(2026, 9, 17, 0, 30)
        return set(symbols) - {"FAILED"}

    monkeypatch.setattr(module, "get_session", db)
    download = Mock(side_effect=store)
    monkeypatch.setattr(module, "_update_prices", download)
    module.update_prices(set())
    assert set(download.call_args_list[0].args[1]) == {"GOOD", "FAILED", "LAGGING"}
    download.reset_mock()
    module.update_prices(set())
    calls = [(call.args[1], call.args[2]) for call in download.call_args_list[:2]]
    assert calls == [(["FAILED"], date(2026, 9, 10)), (["LAGGING"], date(2026, 9, 16))]


@pytest.mark.parametrize("splits, first_date, first_written, expected", [
    # Oldest row written long before a recent split, recent rows refetched on the new scale.
    ({"2026-09-10": 2.793}, date(2015, 10, 5), datetime(2025, 10, 12, 9), "2026-09-10"),
    # Already refetched after the split, or the split predates stored history.
    ({"2026-09-10": 2.793}, date(2015, 10, 5), datetime(2026, 9, 11, 0, 5), None),
    ({"2024-06-10": 10.0}, date(2024, 7, 1), datetime(2024, 7, 2), None),
    # Written on the ex-date may predate Yahoo's rescale: refetch once more.
    ({"2026-09-14": 2.0}, date(2016, 1, 4), datetime(2026, 9, 14, 0, 1), "2026-09-14"),
    ({"not-a-date": 2.0, "2026-09-14": None}, date(2016, 1, 4), datetime(2020, 1, 1), None),
    (None, date(2016, 1, 4), datetime(2020, 1, 1), None),
    # TOELY in production: Yahoo stopped serving the line at the split, so refetches never restate it.
    ({"2026-09-03": 5.0}, date(2010, 1, 5), datetime(2026, 9, 1, 22), "2026-09-03"),
    ({"2026-09-02": 5.0}, date(2010, 1, 5), datetime(2026, 9, 1, 22), None),
])
def test_split_after_oldest_write_requires_full_history(monkeypatch, splits, first_date, first_written, expected):
    monkeypatch.setattr(module, "datetime", Clock)
    assert module._split_stale_history(splits, first_date, first_written) == expected


def test_split_day_refetches_history_but_future_event_does_not(monkeypatch):
    monkeypatch.setattr(module, "datetime", Clock)
    # Yahoo can already restate prior closes on the ex-date even though today's bar is excluded.
    assert module._split_stale_history({"2026-09-17": 2}, date(2015, 1, 1), datetime(2025, 1, 1)) == "2026-09-17"
    assert module._split_stale_history({"2026-09-18": 2}, date(2015, 1, 1), datetime(2025, 1, 1)) is None


def test_refreshed_first_row_cannot_hide_stale_split_history_in_postgres(monkeypatch, no_split_refetch):
    import asyncio

    from sqlalchemy import update
    from models import Instrument, InstrumentYahoo, PricesDaily
    from postgres_helpers import postgres_database

    monkeypatch.setattr(module, "datetime", Clock)

    async def check():
        async with postgres_database() as factory:
            async with factory.begin() as session:
                session.add(Instrument(id=1, t212_code="TEST", yahoo_symbol="TEST", name="Test", currency="USD",
                                       created_at=datetime(2026, 9, 16), updated_at=datetime(2026, 9, 16)))
                await session.flush()
                session.add(InstrumentYahoo(instrument_id=1, splits={"2026-09-14": 2}, news=[],
                    updated_at=datetime(2026, 9, 16), **{key: {} for key in (
                        "info", "cashflow", "earnings", "recommendations", "analyst_price_targets", "pes",
                        "balance_sheet", "income_stmt",
                    )}))
                for day, written in [(date(2020, 1, 2), datetime(2026, 9, 16)),
                                     (date(2020, 1, 3), datetime(2026, 9, 10))]:
                    session.add(PricesDaily(symbol="TEST", date=day, updated_at=written,
                        open_price=1, high_price=1, low_price=1, close_price=1, adj_close_price=1, volume=1))
            async with factory.begin() as session:
                assert await session.run_sync(no_split_refetch, ["TEST"]) == {"TEST": date(2020, 1, 2)}
                await session.execute(update(PricesDaily).values(updated_at=datetime(2026, 9, 16)))
                assert await session.run_sync(no_split_refetch, ["TEST"]) == {}

    asyncio.run(check())


def test_split_refetch_gets_its_own_full_history_batch(monkeypatch):
    monkeypatch.setattr(module, "datetime", Clock)
    rows = [SimpleNamespace(symbol=symbol, max_date=date(2026, 9, 16), refreshed_at=datetime(2026, 9, 16, 22))
            for symbol in ("AVB", "CURRENT")]
    session = Mock()
    session.scalars.return_value.all.return_value = [row.symbol for row in rows]
    session.query.return_value.where.return_value.group_by.return_value.order_by.return_value.all.return_value = rows

    @contextmanager
    def db():
        yield session

    split_check = Mock(return_value={"AVB": date(2015, 10, 5)})
    monkeypatch.setattr(module, "_full_history_starts", split_check)
    monkeypatch.setattr(module, "get_session", db)
    download = Mock(return_value=set())
    monkeypatch.setattr(module, "_update_prices", download)
    module.update_prices(set())
    assert split_check.call_args.args[1] == ["AVB", "CURRENT"]
    calls = [(call.args[1], call.args[2]) for call in download.call_args_list[:2]]
    assert calls == [(["AVB"], date(2015, 10, 5)), (["CURRENT"], date(2026, 9, 10))]


def test_split_check_skips_symbols_already_refreshed_today(monkeypatch):
    monkeypatch.setattr(module, "datetime", Clock)
    rows = [SimpleNamespace(symbol="DONE", max_date=date(2026, 9, 16), refreshed_at=datetime(2026, 9, 17, 0, 30))]
    session = Mock()
    session.scalars.return_value.all.return_value = ["DONE"]
    session.query.return_value.where.return_value.group_by.return_value.order_by.return_value.all.return_value = rows

    @contextmanager
    def db():
        yield session

    split_check = Mock(return_value={})
    monkeypatch.setattr(module, "_full_history_starts", split_check)
    monkeypatch.setattr(module, "get_session", db)
    monkeypatch.setattr(module, "_update_prices", Mock(return_value=set()))
    module.update_prices(set())
    assert split_check.call_args.args[1] == []


def test_lagging_statement_drives_quarter_retry():
    current = {"2026-06-30": {"value": 1}}
    old = {"2026-03-31": {"value": 1}}
    stored = module._oldest_statement_period(current, old, current)
    assert module._quarterly_due(stored, date(2026, 6, 30))
    assert module._oldest_statement_period({}, current, None) == date(2026, 6, 30)
    assert module._oldest_statement_period({}, None, {}) is None


@pytest.mark.parametrize(
    "stored, latest, due",
    [
        (date(2026, 6, 30), date(2026, 6, 30), False),  # Yahoo has nothing newer yet
        (date(2026, 6, 30), date(2026, 9, 26), True),
        (date(2026, 9, 30), date(2026, 9, 5), False),  # PepsiCo's quarters end early; ours are calendar ones
        (date(2026, 6, 30), date(2019, 12, 31), True),  # Yahoo's date stopped moving: go by our own data's age
        (date(2026, 9, 30), date(2019, 12, 31), False),
        (date(2026, 6, 30), None, True),
        (None, date(2026, 9, 30), True),
    ],
)
def test_statements_are_due_by_the_new_quarter_or_by_their_own_age(monkeypatch, stored, latest, due):
    today = type("Clock", (datetime,), {"now": classmethod(lambda cls, tz=None: cls(2026, 11, 20, tzinfo=tz))})
    monkeypatch.setattr(module, "datetime", today)
    assert module._quarterly_due(stored, latest) is due


@pytest.mark.parametrize(
    "info, usable",
    [
        ({"trailingPegRatio": None}, False),  # what yfinance returns when Yahoo sends nothing
        ({"quoteType": "NONE", "symbol": "HOLX", "marketCap": None}, False),
        ({}, False),
        ({"quoteType": "ETF", "regularMarketPrice": 63.75}, True),
        ({"quoteType": "EQUITY", "marketCap": 23933745152}, True),  # acquired: no price any more
    ],
)
def test_an_answer_without_a_price_or_a_market_cap_is_not_a_profile(info, usable):
    assert module._has_quote(info) is usable


def test_failed_quarterly_module_does_not_discard_other_statements(monkeypatch):
    frame = pd.DataFrame({pd.Timestamp("2026-06-30"): {"value": 1}})
    class Ticker:
        ticker = "TEST"
        info = {"mostRecentQuarter": 1782777600}
        cashflow = balance_sheet = income_stmt = frame
        quarterly_balance_sheet = quarterly_income_stmt = frame
        @property
        def quarterly_cashflow(self):
            raise RuntimeError("provider failed")
    _, payload = module.fetch_profile_for_ticker(Ticker(), {}, set())
    assert payload["quarterly_cashflow"] == {}
    assert "2026-06-30" in payload["quarterly_balance_sheet"]
    assert "2026-06-30" in payload["quarterly_income_stmt"]


def _raise(exc):
    def fail(self, *args, **kwargs):
        raise exc
    return fail


def _profile_ticker(**overrides):
    frame = pd.DataFrame({pd.Timestamp("2026-06-30"): {"value": 1}})
    attrs = {
        "ticker": "TEST",
        "info": {"quoteType": "EQUITY", "mostRecentQuarter": 1782777600},
        "splits": pd.Series({pd.Timestamp("2026-09-14"): 2.0}),
        "cashflow": frame, "balance_sheet": frame, "income_stmt": frame,
        "quarterly_cashflow": frame, "quarterly_balance_sheet": frame, "quarterly_income_stmt": frame,
        "insider_transactions": None,
        "recommendations": pd.DataFrame(columns=["period"]),
        "analyst_price_targets": {},
        "get_earnings_dates": lambda self, limit: None,
        "get_news": lambda self: [],
        **overrides,
    }
    return type("Ticker", (), attrs)()


def test_yahoo_outage_returns_partial_profile_instead_of_aborting():
    outage = YFDataException("*** YAHOO! FINANCE IS CURRENTLY DOWN! ***")
    _, payload = module.fetch_profile_for_ticker(_profile_ticker(get_news=_raise(outage)), {}, set())
    assert payload["income_stmt"] and payload["splits"] == {"2026-09-14": 2.0}
    assert payload["news"] == []


def test_splits_do_not_depend_on_flaky_modules_or_block_them():
    _, payload = module.fetch_profile_for_ticker(_profile_ticker(recommendations=None), {}, set())
    assert payload["splits"] == {"2026-09-14": 2.0}
    broken_splits = _profile_ticker(splits=property(_raise(RuntimeError("history failed"))))
    _, payload = module.fetch_profile_for_ticker(broken_splits, {}, set())
    assert payload["splits"] == {} and payload["income_stmt"]


def test_an_etf_gets_its_splits_but_no_company_figures():
    _, payload = module.fetch_profile_for_ticker(_profile_ticker(info={"quoteType": "ETF"}), {}, set())
    assert payload["splits"] == {"2026-09-14": 2.0}
    assert payload["income_stmt"] == {} and payload["quarterly_income_stmt"] == {}


def test_failed_insider_fetch_is_not_stored_as_no_activity():
    failed = _profile_ticker(insider_transactions=property(_raise(RuntimeError("holders 404"))))
    assert module.fetch_profile_for_ticker(failed, {}, set())[1]["insider_transactions"] is None
    empty = _profile_ticker(insider_transactions=pd.DataFrame())
    assert module.fetch_profile_for_ticker(empty, {}, set())[1]["insider_transactions"] == []
    etf = _profile_ticker(info={"quoteType": "ETF"})
    assert module.fetch_profile_for_ticker(etf, {}, set())[1]["insider_transactions"] is None

    assert module._insider_columns(None, date(2026, 11, 25)) == {}
    assert module._insider_columns([], date(2026, 11, 25)) == {
        "insider_buy_count_90d": 0, "insider_sell_count_90d": 0, "insider_net_value_90d": 0.0,
    }


def test_update_failure_clears_cached_holdings(monkeypatch):
    monkeypatch.setattr(module, "update_currency_rates", Mock(side_effect=RuntimeError("offline")))
    holdings = Mock()
    monkeypatch.setattr(module, "fetch_holdings", holdings)
    with pytest.raises(RuntimeError, match="offline"):
        module.update_data()
    holdings.cache_clear.assert_called_once()


@pytest.mark.parametrize("failed_stage", [None, "rates", "instruments", "holdings", "prices", "portfolio"])
def test_pipeline_order_and_cache_cleanup_at_every_stage(monkeypatch, failed_stage):
    calls = []
    stages = [("rates", "update_currency_rates"), ("instruments", "update_instruments"),
              ("holdings", "update_holdings"), ("prices", "update_prices"), ("portfolio", "update_portfolio")]

    def stage(name):
        def run(*args):
            calls.append(name)
            if name == failed_stage:
                raise RuntimeError(name)
        return run

    for name, function in stages:
        monkeypatch.setattr(module, function, stage(name))
    holdings = Mock()
    holdings.cache_clear.side_effect = lambda: calls.append("clear")
    monkeypatch.setattr(module, "fetch_holdings", holdings)
    if failed_stage:
        with pytest.raises(RuntimeError, match=failed_stage):
            module.update_data()
        expected = [name for name, _ in stages]
        expected = expected[:expected.index(failed_stage) + 1]
    else:
        module.update_data()
        expected = [name for name, _ in stages]
    assert calls == expected + ["clear"]


@pytest.mark.parametrize("day", [17, 19])  # Thursday and Saturday's Friday close.
@pytest.mark.parametrize("midnight", ["success", "partial", "missed"])
def test_morning_then_eight_preserves_daily_overlap_and_split_checks(monkeypatch, day, midnight):
    from celery_tasks import tasks

    today = date(2026, 9, day)
    completed = today - timedelta(days=1)
    run_at = datetime(2026, 9, day, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(module, "datetime", SimpleNamespace(now=lambda tz: run_at.astimezone(tz)))
    session = Mock()
    rows = [SimpleNamespace(symbol=s, max_date=completed - timedelta(days=1),
                            refreshed_at=run_at.replace(tzinfo=None) - timedelta(days=1))
            for s in ("CURRENT", "SPLIT", "LATE")]
    session.scalars.return_value.all.return_value = [r.symbol for r in rows]
    session.query.return_value.where.return_value.group_by.return_value.order_by.return_value.all.return_value = rows

    @contextmanager
    def db():
        yield session

    def split_starts(session, symbols):
        return {"SPLIT": date(2020, 1, 2)} if "SPLIT" in symbols else {}

    def store(session, symbols, start):
        stored = set()
        for row in rows:
            if row.symbol not in symbols:
                continue
            if run_at.hour == 0 and midnight == "partial" and row.symbol == "SPLIT":
                continue
            row.refreshed_at = run_at.replace(tzinfo=None)
            if row.symbol != "LATE" or run_at.hour >= 8:
                row.max_date = completed
            stored.add(row.symbol)
        return stored

    monkeypatch.setattr(module, "get_session", db)
    split_check = Mock(side_effect=split_starts)
    monkeypatch.setattr(module, "_full_history_starts", split_check)
    download = Mock(side_effect=store)
    monkeypatch.setattr(module, "_update_prices", download)
    # Exercise the actual task entry point, with broker/Yahoo/DB work isolated.
    monkeypatch.setattr(tasks, "update_prices", module.update_prices)
    monkeypatch.setattr(module, "SP500", [])
    monkeypatch.setattr(module, "QQQ", [])

    if midnight != "missed":
        module.update_prices(set())
    download.reset_mock()
    split_check.reset_mock()
    run_at = run_at.replace(hour=5, minute=45)
    tasks.catch_up_prices_task.run()
    calls = {symbol: call.args[2] for call in download.call_args_list for symbol in call.args[1]}
    if midnight == "missed":
        assert calls == {"SPLIT": date(2020, 1, 2), "CURRENT": today - timedelta(days=7),
                         "LATE": today - timedelta(days=7)}
        assert set(split_check.call_args.args[1]) == {"CURRENT", "SPLIT", "LATE"}
    elif midnight == "partial":
        assert calls == {"SPLIT": date(2020, 1, 2), "LATE": completed}
        assert split_check.call_args.args[1] == ["SPLIT"]
    else:
        assert calls == {"LATE": completed}
        assert split_check.call_args.args[1] == []

    download.reset_mock()
    run_at = run_at.replace(hour=8, minute=0)
    module.update_prices(set())
    download.assert_called_once_with(session, ["LATE"], completed)
    assert split_check.call_args.args[1] == []
    module.update_prices(set())
    assert download.call_count == 1


@pytest.mark.parametrize("tickers", [None, {"VMRK", "RDDT", "AVB"}])
def test_new_symbols_batch_retry_and_warn(monkeypatch, caplog, tickers):
    monkeypatch.setattr(module, "datetime", Clock)
    monkeypatch.setattr(module, "BATCH_SIZE_YF", 1)
    monkeypatch.setattr(module, "SP500", ["VMRK", "AVB"])
    monkeypatch.setattr(module, "QQQ", ["RDDT", "VMRK"])
    session = Mock()
    session.scalars.return_value.all.return_value = ["AVB"]
    session.query.return_value.where.return_value.group_by.return_value.order_by.return_value.all.return_value = []

    @contextmanager
    def db():
        yield session

    monkeypatch.setattr(module, "get_session", db)
    download = Mock(side_effect=lambda session, symbols, start: set(symbols) - {"VMRK"})
    monkeypatch.setattr(module, "_update_prices", download)
    # No VMRK broker instrument exists, and a caller accidentally includes a retired line.
    module.update_prices(tickers)
    assert [c.args[1] for c in download.call_args_list] == [["RDDT"], ["VMRK"]]
    assert session.commit.call_count == 2
    assert "No price history stored for new symbols" in caplog.text and "VMRK" in caplog.text
    download.reset_mock()
    module.update_prices({"VMRK"})
    assert download.call_args.args[1] == ["VMRK"]
