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

START = date(2025, 1, 1)
LEFTOVER = 99.0  # an alpha stored by an earlier formula


def test_rebuilt_alpha_follows_the_formula_and_leaves_no_old_values(monkeypatch):
    # The account grows 15% a year and the benchmark 10%, with 4% risk-free and a beta of 1.2:
    # alpha = 15 - (4 + 1.2 * (10 - 4)) = 3.8.
    monkeypatch.setattr(module, "RISK_FREE_RATE", 0.04)
    stamp, without_beta = datetime(2026, 3, 1), START + timedelta(days=390)

    def check(engine):
        monkeypatch.setattr(update_data, "_get_session_factory", lambda: sessionmaker(engine, autoflush=False))
        with Session(engine) as session:
            session.add(
                TransactionHistory(
                    timestamp=datetime(2025, 1, 1, 9),
                    action=TransactionAction.DEPOSIT,
                    quantity=0,
                    total=10_000,
                    updated_at=stamp,
                )
            )
            for age in range(400):
                day, years = START + timedelta(days=age), age / 365.25
                session.add(
                    PortfolioDaily(
                        date=day,
                        value=10_000 * 1.15**years,
                        unrealised_profit=0,
                        realised_profit=0,
                        cash=0,
                        invested=10_000,
                        beta=None if day == without_beta else 1.2,
                        jensens_alpha=LEFTOVER,
                        updated_at=stamp,
                    )
                )
                level = 100 * 1.10**years
                session.add(
                    PricesDaily(
                        symbol=SPY,
                        date=day,
                        open_price=level,
                        high_price=level,
                        low_price=level,
                        close_price=level,
                        adj_close_price=level,
                        volume=1,
                        updated_at=stamp,
                    )
                )
            session.commit()

        module.update_returns(rebuild=True)
        with Session(engine) as session:
            stored = dict(session.execute(select(PortfolioDaily.date, PortfolioDaily.jensens_alpha)).all())
        assert stored[START + timedelta(days=399)] == pytest.approx(3.8, abs=0.01)
        assert stored[START + timedelta(days=100)] is None  # no year of history yet to judge
        assert stored[without_beta] is None
        assert LEFTOVER not in stored.values()

    run_in_database(check)
