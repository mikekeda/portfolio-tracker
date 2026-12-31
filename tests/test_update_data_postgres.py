"""Exercise the critical updater's real writes with external APIs replaced."""

import asyncio
from datetime import date, datetime, timezone
from unittest.mock import Mock

import pandas as pd
import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from models import HoldingDaily, Instrument, InstrumentMetricsDaily, InstrumentYahoo, PortfolioDaily, PricesDaily
from postgres_helpers import postgres_database
from scripts import update_data as module


class Clock(datetime):
    day = 17

    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 9, cls.day, 8, tzinfo=timezone.utc).astimezone(tz)


def run_in_database(check):
    async def run():
        async with postgres_database() as factory:
            async with factory() as session:
                schema = await session.scalar(text("SELECT current_schema()"))
                url = session.bind.url.set(drivername="postgresql+psycopg2")
            engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
            try:
                check(engine)
            finally:
                engine.dispose()
    asyncio.run(run())


def price(symbol, day, value=10):
    return PricesDaily(symbol=symbol, date=date(2026, 9, day), updated_at=datetime(2026, 9, day, 14),
                       open_price=value, high_price=value, low_price=value, close_price=value,
                       adj_close_price=value, volume=100)


def frame(symbol, days, value=20):
    return pd.DataFrame({(symbol, field): [value] * len(days) for field in
                         ("Open", "High", "Low", "Close", "Adj Close", "Volume")},
                        index=pd.to_datetime([f"2026-09-{day:02}" for day in days]))


def test_real_price_writes_repair_then_skip_and_catch_up_only_lagging_symbol(monkeypatch):
    monkeypatch.setattr(module, "datetime", Clock)
    monkeypatch.setattr(Clock, "day", 17)

    def check(engine):
        monkeypatch.setattr(module, "_get_session_factory", lambda: sessionmaker(
            engine, autoflush=False, expire_on_commit=False))
        with Session(engine) as session:
            session.add_all([price("CURRENT", 16), price("LAGGING", 15)])
            session.commit()

        available = {"CURRENT": [15, 16, 17], "LAGGING": [15]}

        def download(**kwargs):
            return pd.concat([frame(symbol, available[symbol]) for symbol in kwargs["tickers"]], axis=1, sort=True)

        fetch = Mock(side_effect=download)
        monkeypatch.setattr(module.yf, "download", fetch)
        module.update_prices(set())
        assert set(fetch.call_args.kwargs["tickers"]) == {"CURRENT", "LAGGING"}
        assert fetch.call_args.kwargs["start"] == "2026-09-10"
        with Session(engine) as session:
            rows = list(session.scalars(select(PricesDaily)))
            assert len(rows) == 3
            assert all(row.date < date(2026, 9, 17) and row.close_price == 20 for row in rows)

        available["LAGGING"] = [16]
        module.update_prices(set())
        assert fetch.call_args.kwargs["tickers"] == ["LAGGING"]
        assert fetch.call_args.kwargs["start"] == "2026-09-16"
        module.update_prices(set())
        assert fetch.call_count == 2
        with Session(engine) as session:
            assert len(list(session.scalars(select(PricesDaily)))) == 4

        monkeypatch.setattr(Clock, "day", 18)
        module.update_prices(set())
        assert fetch.call_count == 3
        assert set(fetch.call_args.kwargs["tickers"]) == {"CURRENT", "LAGGING"}
        assert fetch.call_args.kwargs["start"] == "2026-09-11"

    run_in_database(check)


def test_late_insert_failure_rolls_back_whole_batch_and_keeps_prior_commit(monkeypatch):
    monkeypatch.setattr(module, "datetime", Clock)
    monkeypatch.setattr(module, "DB_CHUNK_ROWS", 1)
    fetch = Mock(return_value=frame("GOOD", [16]))
    monkeypatch.setattr(module.yf, "download", fetch)

    def check(engine):
        with Session(engine) as session:
            assert module._update_prices(session, ["GOOD"], date(2026, 9, 10)) == {"GOOD"}
            session.commit()
            fetch.return_value = frame("FAILED", [15, 16])
            execute = session.execute
            calls = 0

            def fail_second_insert(statement, *args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("Simulated failure after the first chunk was written")
                return execute(statement, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(session, "execute", fail_second_insert)
                assert module._update_prices(session, ["FAILED"], date(2026, 9, 10)) == set()
            session.commit()
            assert list(session.scalars(select(PricesDaily.symbol))) == ["GOOD"]
            assert module._update_prices(session, ["FAILED"], date(2026, 9, 10)) == {"FAILED"}
            session.commit()
            assert len(list(session.scalars(select(PricesDaily)))) == 3

    run_in_database(check)


def test_quarter_refresh_preserves_failed_module_and_updates_broker_holding(monkeypatch):
    monkeypatch.setattr(module, "datetime", Clock)
    current, previous = "2026-06-30", "2026-03-31"

    def check(engine):
        monkeypatch.setattr(module, "_get_session_factory", lambda: sessionmaker(
            engine, autoflush=False, expire_on_commit=False))
        with Session(engine) as session:
            session.add(Instrument(id=1, t212_code="TEST_US_EQ", yahoo_symbol="TEST", name="Test", currency="USD"))
            session.flush()
            session.add(InstrumentYahoo(instrument_id=1, news=[], splits={},
                info={"quoteType": "EQUITY"},
                quarterly_income_stmt={current: {"Total Revenue": 100, "Operating Income": 7},
                                       previous: {"Total Revenue": 90}},
                quarterly_balance_sheet={current: {"Total Assets": 200}},
                # The newest quarter was filled from an SEC filing: Yahoo is still asked for it.
                quarterly_cashflow={current: {"Operating Cash Flow": 40}, previous: {
                    "Operating Cash Flow": 30, "Capital Expenditure": -9, "Free Cash Flow": None}},
                profile_fetched_at=datetime(2026, 9, 1), **{key: {} for key in (
                    "cashflow", "earnings", "recommendations", "analyst_price_targets", "pes",
                    "balance_sheet", "income_stmt",
                )}))
            session.commit()

        payload = {key: {} for key in ("cashflow", "balance_sheet", "income_stmt", "earnings",
            "recommendations", "analyst_price_targets", "splits", "quarterly_balance_sheet")}
        payload.update(info={"quoteType": "EQUITY", "regularMarketPrice": 12}, news=[], estimates=None,
                       insider_transactions=None,
                       # A new quarter, a restated one, and figures that are missing or empty this time.
                       quarterly_income_stmt={"2026-09-30": {"Total Revenue": 110},
                                              current: {"Total Revenue": 101}},
                       quarterly_cashflow={previous: {"Operating Cash Flow": None, "Capital Expenditure": 0}})
        fetch = Mock(return_value={"TEST": payload})
        monkeypatch.setattr(module, "get_yahoo_ticker_data", fetch)
        monkeypatch.setattr(module, "fetch_holdings", Mock(return_value={"TEST_US_EQ": {
            "quantity": 3, "averagePrice": 10, "currentPrice": 12, "ppl": 6, "fxPpl": 0,
        }}))
        module.update_holdings()
        assert fetch.call_args.args[1] == {"TEST": date(2026, 3, 31)}
        with Session(engine) as session:
            cached = session.get(InstrumentYahoo, 1)
            assert cached.quarterly_cashflow == {current: {"Operating Cash Flow": 40}, previous: {
                "Operating Cash Flow": 30, "Capital Expenditure": 0, "Free Cash Flow": None}}
            assert cached.quarterly_balance_sheet == {current: {"Total Assets": 200}}
            assert cached.quarterly_income_stmt == {"2026-09-30": {"Total Revenue": 110},
                                                    current: {"Total Revenue": 101, "Operating Income": 7},
                                                    previous: {"Total Revenue": 90}}
            holding = session.scalar(select(HoldingDaily))
            assert holding.quantity == 3 and holding.current_price == 12
            assert holding.date == date(2026, 9, 17)

    run_in_database(check)


@pytest.mark.parametrize("answer", [{"trailingPegRatio": None}, {"quoteType": "NONE", "symbol": "TEST"}])
def test_an_empty_yahoo_answer_leaves_the_stored_profile_and_todays_metrics(monkeypatch, answer):
    monkeypatch.setattr(module, "datetime", Clock)
    profile = {"quoteType": "EQUITY", "regularMarketPrice": 12, "marketCap": 5000, "trailingPE": 20, "beta": 1.1}
    blobs = ("cashflow", "earnings", "recommendations", "analyst_price_targets", "balance_sheet", "income_stmt",
             "splits", "quarterly_cashflow", "quarterly_balance_sheet", "quarterly_income_stmt")  # fmt: skip

    def check(engine):
        monkeypatch.setattr(module, "_get_session_factory", lambda: sessionmaker(
            engine, autoflush=False, expire_on_commit=False))
        with Session(engine) as session:
            session.add(Instrument(id=1, t212_code="TEST_US_EQ", yahoo_symbol="TEST", name="Test", currency="USD"))
            session.flush()
            session.add(InstrumentYahoo(instrument_id=1, info=profile, news=[], pes={},
                                        profile_fetched_at=datetime(2026, 9, 1), **{key: {} for key in blobs}))
            session.add(InstrumentMetricsDaily(instrument_id=1, date=date(2026, 9, 17), market_cap=5000, pe_ratio=20,
                                               beta=1.1, institutional=0.7))
            session.commit()

        payload = {key: {} for key in blobs} | {
            "info": answer, "news": [], "estimates": None, "insider_transactions": None}
        monkeypatch.setattr(module, "get_yahoo_ticker_data", Mock(return_value={"TEST": payload}))
        monkeypatch.setattr(module, "fetch_holdings", Mock(return_value={"TEST_US_EQ": {
            "quantity": 3, "averagePrice": 10, "currentPrice": 12, "ppl": 6, "fxPpl": 0,
        }}))
        module.update_holdings()
        with Session(engine) as session:
            stored = session.get(InstrumentYahoo, 1)
            assert stored.info == profile
            assert stored.profile_fetched_at.date() == date(2026, 9, 17)  # waits its turn before the next try
            metrics = session.scalar(select(InstrumentMetricsDaily))
            assert (metrics.market_cap, metrics.pe_ratio, metrics.beta, metrics.institutional) == (5000, 20, 1.1, 0.7)
            assert session.scalar(select(HoldingDaily)).quantity == 3

    run_in_database(check)


ACCOUNT = {
    "total": 1100.0,
    "free": 60.0,
    "pieCash": 30.0,
    "blocked": None,
    "ppl": 200.0,
    "result": 5.0,
    "invested": 800.0,
}
STOCK = {"quoteType": "EQUITY", "country": "United Kingdom", "sector": "Industrials"}


def hold(session, instrument_id, symbol, info):
    """A £505 holding today, with a Yahoo row unless `info` is None."""
    stamp = datetime(2026, 9, 17)
    session.add(
        Instrument(
            id=instrument_id,
            t212_code=symbol,
            yahoo_symbol=symbol,
            name=symbol,
            currency="GBX",
            created_at=stamp,
            updated_at=stamp,
        )
    )
    session.flush()
    if info is not None:
        session.add(
            InstrumentYahoo(
                instrument_id=instrument_id,
                info=info,
                news=[],
                updated_at=stamp,
                **{
                    key: {}
                    for key in (
                        "cashflow",
                        "income_stmt",
                        "balance_sheet",
                        "earnings",
                        "recommendations",
                        "analyst_price_targets",
                        "splits",
                        "pes",
                    )
                },
            )
        )
    session.add(
        HoldingDaily(
            instrument_id=instrument_id,
            date=date(2026, 9, 17),
            quantity=10,
            avg_price=5000,
            current_price=5050,
            ppl=5,
            fx_ppl=0,
            updated_at=stamp,
        )
    )


def portfolio_rows(engine):
    with engine.connect() as connection:
        return (
            connection.execute(
                text(
                    "SELECT value, cash, invested, unrealised_profit, realised_profit, positions_total, "
                    "positions_winning, country_allocation, sector_allocation, currency_allocation, etf_equity_split "
                    "FROM portfolio_daily WHERE date = '2026-09-17'"
                )
            )
            .mappings()
            .all()
        )


def use_account(monkeypatch, engine, **changes):
    monkeypatch.setattr(module, "datetime", Clock)
    monkeypatch.setattr(
        module, "_get_session_factory", lambda: sessionmaker(engine, autoflush=False, expire_on_commit=False)
    )
    monkeypatch.setattr(module, "request_json", Mock(return_value={**ACCOUNT, **changes}))


@pytest.mark.parametrize(
    "symbol, info",
    [
        ("NEWETF.L", {"quoteType": "ETF"}),  # not in data.py's tables yet
        ("PARTIAL.L", {"country": "United Kingdom"}),  # Yahoo sent no quoteType
        ("NEW.L", None),  # bought before its first Yahoo profile
    ],
    ids=["unknown-etf", "no-quote-type", "no-yahoo-row"],
)
def test_account_value_is_saved_even_when_one_holding_breaks_allocations(monkeypatch, symbol, info):
    monkeypatch.setattr(Clock, "day", 17)

    def check(engine):
        use_account(monkeypatch, engine)
        with Session(engine) as session:
            hold(session, 1, "GOOD.L", STOCK)
            hold(session, 2, symbol, info)
            session.commit()

        with pytest.raises((KeyError, AttributeError)):  # still loud: the task must be seen to fail
            module.update_portfolio()

        [row] = portfolio_rows(engine)
        assert (row["value"], row["cash"], row["invested"]) == (1100, 90, 800)
        assert (row["unrealised_profit"], row["realised_profit"]) == (200, 5)
        assert (row["positions_total"], row["positions_winning"]) == (2, 2)
        assert row["country_allocation"] is None and row["sector_allocation"] is None
        assert row["currency_allocation"] is None and row["etf_equity_split"] is None

    run_in_database(check)


def test_later_run_updates_todays_snapshot_and_a_failure_keeps_its_allocations(monkeypatch):
    monkeypatch.setattr(Clock, "day", 17)
    everything = {
        "country_allocation": {"United Kingdom": 50.0},
        "sector_allocation": {"Industrials": 50.0},
        "currency_allocation": {"GBP": 50.0},
        "etf_equity_split": {"EQUITY": 50.0},
    }

    def check(engine):
        with Session(engine) as session:
            hold(session, 1, "GOOD.L", STOCK)
            session.commit()

        use_account(monkeypatch, engine)  # £505 of the £1,010 invested
        module.update_portfolio()
        [row] = portfolio_rows(engine)
        assert row["value"] == 1100 and {key: row[key] for key in everything} == everything

        with Session(engine) as session:
            hold(session, 2, "NEW.L", None)
            session.commit()
        use_account(monkeypatch, engine, total=1200.0)
        with pytest.raises(AttributeError):
            module.update_portfolio()
        [row] = portfolio_rows(engine)
        assert row["value"] == 1200 and row["positions_total"] == 2
        assert {key: row[key] for key in everything} == everything

    run_in_database(check)


def test_snapshot_stores_its_risk_metrics_and_leaves_other_days_alone(monkeypatch):
    monkeypatch.setattr(Clock, "day", 17)
    monkeypatch.setattr(
        module, "calculate_portfolio_risk_metrics", lambda *args: {"sharpe": 1.1, "sortino": 2.2, "beta": 0.9}
    )
    yesterday = {
        "value": 1000.0,
        "country_allocation": {"Japan": 100.0},
        "sector_allocation": {"Energy": 100.0},
        "currency_allocation": {"JPY": 100.0},
        "etf_equity_split": {"ETF": 100.0},
    }

    def check(engine):
        with Session(engine) as session:
            hold(session, 1, "GOOD.L", STOCK)
            session.add(
                PortfolioDaily(
                    date=date(2026, 9, 16), unrealised_profit=0, realised_profit=0, cash=0, invested=1000, **yesterday
                )
            )
            session.commit()
        use_account(monkeypatch, engine)
        module.update_portfolio()
        with Session(engine) as session:
            before, today = session.scalars(select(PortfolioDaily).order_by(PortfolioDaily.date)).all()
            assert {key: getattr(before, key) for key in yesterday} == yesterday
            assert (today.sharpe_ratio, today.sortino_ratio, today.beta) == (1.1, 2.2, 0.9)
            assert today.country_allocation == {"United Kingdom": 50.0}

    run_in_database(check)
