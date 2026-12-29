"""Jensen's alpha as stored by the returns job, against a case worked by hand."""

from datetime import date, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from config import SPY
from models import PortfolioDaily, PricesDaily, TransactionAction, TransactionHistory
from scripts import update_data
from scripts import update_returns as module
from test_update_data_postgres import run_in_database

LEFTOVER = 99.0  # an alpha stored by an earlier formula


def rebuilt_alphas(monkeypatch, values, closes, beta):
    """{day: alpha} after a rebuild, for {day: account value}, {day: benchmark close} and beta(day)."""
    monkeypatch.setattr(module, "RISK_FREE_RATE", 0.04)
    first, stamp = min(values), datetime(2026, 7, 1)
    stored = {}

    def check(engine):
        monkeypatch.setattr(update_data, "_get_session_factory", lambda: sessionmaker(engine, autoflush=False))
        with Session(engine) as session:
            session.add(
                TransactionHistory(
                    timestamp=datetime(first.year, first.month, first.day, 9),
                    action=TransactionAction.DEPOSIT,
                    quantity=0,
                    total=values[first],
                    updated_at=stamp,
                )
            )
            for day, value in values.items():
                session.add(
                    PortfolioDaily(
                        date=day,
                        value=value,
                        unrealised_profit=0,
                        realised_profit=0,
                        cash=0,
                        invested=values[first],
                        beta=beta(day),
                        jensens_alpha=LEFTOVER,
                        updated_at=stamp,
                    )
                )
            for day, close in closes.items():
                session.add(
                    PricesDaily(
                        symbol=SPY,
                        date=day,
                        open_price=close,
                        high_price=close,
                        low_price=close,
                        close_price=close,
                        adj_close_price=close,
                        volume=1,
                        updated_at=stamp,
                    )
                )
            session.commit()
        module.update_returns(rebuild=True)
        with Session(engine) as session:
            stored.update(session.execute(select(PortfolioDaily.date, PortfolioDaily.jensens_alpha)).all())

    run_in_database(check)
    return stored


def every_day(first, last):
    return [first + timedelta(days=age) for age in range((last - first).days + 1)]


def test_rebuilt_alpha_follows_the_formula_and_leaves_no_old_values(monkeypatch):
    # The account grows 15% a year and the benchmark 10%, with 4% risk-free and a beta of 1.2:
    # alpha = 15 - (4 + 1.2 * (10 - 4)) = 3.8.
    start = date(2025, 1, 1)
    days = every_day(start, start + timedelta(days=399))
    without_beta = days[390]
    alphas = rebuilt_alphas(
        monkeypatch,
        values={day: 10_000 * 1.15 ** ((day - start).days / 365.25) for day in days},
        closes={day: 100 * 1.10 ** ((day - start).days / 365.25) for day in days},
        beta=lambda day: None if day == without_beta else 1.2,
    )
    assert alphas[days[399]] == pytest.approx(3.8, abs=0.01)
    assert alphas[days[100]] is None  # no year of history yet to judge
    assert alphas[without_beta] is None
    assert LEFTOVER not in alphas.values()


def test_alpha_never_uses_a_benchmark_price_from_the_future(monkeypatch):
    # A flat account with a beta of 1 trails the benchmark by exactly the benchmark's own return:
    # alpha = 0 - (4 + 1 * (return - 4)) = -return.
    days = every_day(date(2025, 5, 1), date(2026, 6, 8))
    closes = {}
    for day in days:
        if day.weekday() < 5:
            closes[day] = 80 if day < date(2025, 6, 2) else 100 if day < date(2026, 6, 8) else 125
    alphas = rebuilt_alphas(monkeypatch, dict.fromkeys(days, 10_000), closes, beta=lambda day: 1.0)
    # Sunday: the last close is Friday's 100, as it was a year before. Monday's 125 is not known yet.
    assert alphas[date(2026, 6, 7)] == pytest.approx(0, abs=0.05)
    assert alphas[date(2026, 6, 8)] == pytest.approx(-25, abs=0.05)
    # A Monday whose year began on a Sunday: that Sunday's last close was Friday's 80, so 80 to 100.
    assert alphas[date(2026, 6, 1)] == pytest.approx(-25, abs=0.05)
