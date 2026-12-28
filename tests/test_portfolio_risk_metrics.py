"""Sharpe, Sortino and beta of the account, checked against their textbook definitions."""

import math
import statistics
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy.orm import Session

from config import SPY
from models import PortfolioDaily, PricesDaily, TransactionAction, TransactionHistory
from scripts import update_data as module
from test_update_data_postgres import run_in_database

TODAY = date(2026, 6, 30)
DAYS = 365.25  # snapshots are taken every calendar day, so a year is the average calendar year
DAILY_RISK_FREE = 1.04 ** (1 / DAYS) - 1


@pytest.fixture(autouse=True)
def fixed_risk_free_rate(monkeypatch):
    monkeypatch.setattr(module, "RISK_FREE_RATE", 0.04)


class Rows:
    """A query whose filters are ignored and whose rows are given."""

    def __init__(self, rows):
        self.rows = rows

    def __getattr__(self, name):
        return lambda *args, **kwargs: self

    def all(self):
        return self.rows


def measure(values, flows=None, benchmark=()):
    """Metrics for {day: account value}, {day: deposit or -withdrawal} and [(day, benchmark close)]."""
    flow_rows = [SimpleNamespace(day=day, net_flow=amount) for day, amount in (flows or {}).items()]
    results = [list(values.items()), flow_rows, list(benchmark)]
    session = SimpleNamespace(query=lambda *columns: Rows(results.pop(0)))
    return module.calculate_portfolio_risk_metrics(session, TODAY)


def account(returns, flows=None, start=10_000.0):
    """Daily values ending today, with each flow invested from the start of its day."""
    first = TODAY - timedelta(days=len(returns))
    values = {first: start}
    for offset, change in enumerate(returns, start=1):
        day = first + timedelta(days=offset)
        values[day] = (values[day - timedelta(days=1)] + (flows or {}).get(day, 0.0)) * (1 + change)
    return values


def test_ratios_of_an_alternating_account_worked_by_hand():
    # 200 days of +2% then -1%. The 4% risk-free rate is 0.0107386% a day.
    # Mean excess 0.5% - 0.0107386% = 0.4892614%. Sample deviation 1.5% * sqrt(200/199) = 1.5037641%.
    # Downside: half the days miss by 1.0107386%, so sqrt(1.0107386%^2 / 2) = 0.7147001%.
    result = measure(account([0.02, -0.01] * 100))
    assert result["sharpe"] == pytest.approx(0.4892614 / 1.5037641 * math.sqrt(DAYS), rel=1e-6)
    assert result["sortino"] == pytest.approx(0.4892614 / 0.7147001 * math.sqrt(DAYS), rel=1e-6)


def test_ratios_agree_with_the_standard_library_on_irregular_returns():
    returns = np.random.default_rng(7).normal(0.0005, 0.012, 300).tolist()
    excess = [change - DAILY_RISK_FREE for change in returns]
    shortfall = math.sqrt(statistics.fmean([min(change, 0) ** 2 for change in excess]))
    result = measure(account(returns))
    assert result["sharpe"] == pytest.approx(
        statistics.fmean(excess) / statistics.stdev(excess) * math.sqrt(DAYS), rel=1e-9
    )
    assert result["sortino"] == pytest.approx(statistics.fmean(excess) / shortfall * math.sqrt(DAYS), rel=1e-9)


def test_money_moved_in_or_out_changes_no_metric():
    returns = np.random.default_rng(7).normal(0.0005, 0.012, 300).tolist()
    flows = {TODAY - timedelta(days=200): 50_000.0, TODAY - timedelta(days=30): -20_000.0}
    benchmark = closes(weekday_market())
    untouched = measure(account(returns), benchmark=benchmark)
    moved = measure(account(returns, flows), flows, benchmark)
    assert None not in untouched.values()
    assert moved == pytest.approx(untouched, rel=1e-9)


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="a flow dated on a day without a snapshot is counted as profit"
)
def test_deposit_on_a_day_without_a_snapshot_is_not_profit():
    returns = np.random.default_rng(7).normal(0.0005, 0.012, 60).tolist()
    missing = TODAY - timedelta(days=30)
    flows = {missing: 10_000.0}
    deposited, untouched = account(returns, flows), account(returns)
    del deposited[missing], untouched[missing]
    assert measure(deposited, flows)["sharpe"] == pytest.approx(measure(untouched)["sharpe"], rel=0.02)


def weekday_market(days=364, seed=5):
    """{day: benchmark return}, zero at weekends when nothing trades."""
    rng = np.random.default_rng(seed)
    calendar = [TODAY - timedelta(days=offset) for offset in range(days - 1, -1, -1)]
    return {day: float(rng.normal(0.0004, 0.01)) if day.weekday() < 5 else 0.0 for day in calendar}


def closes(market):
    """[(day, close)] on trading days only, starting the day before the first return."""
    level, first = 100.0, min(market)
    series = [(first - timedelta(days=1), level)]
    for day, change in market.items():
        level *= 1 + change
        if day.weekday() < 5:
            series.append((day, level))
    return series


def average_beta(beta, booked_late=0.0):
    """Mean beta over twenty simulated years of an account with exposure `beta`.

    `booked_late` is the share of each day's variance the benchmark records on the next trading day.
    With late booking a single year is noisy however beta is measured, so tests judge the average.
    """
    readings = []
    for seed in range(20):
        early, late = weekday_market(seed=2 * seed + 1000), weekday_market(seed=2 * seed + 1001)
        returns, booked, carried = [], {}, 0.0
        for day in early:
            on_time, afterwards = early[day] * (1 - booked_late) ** 0.5, late[day] * booked_late**0.5
            returns.append(beta * (on_time + afterwards))
            booked[day] = on_time + carried if day.weekday() < 5 else 0.0
            carried = afterwards if day.weekday() < 5 else carried
        readings.append(measure(account(returns), benchmark=closes(booked))["beta"])
    return statistics.fmean(readings)


@pytest.mark.parametrize("beta", [1.5, 1.0, 0.0, -0.5])
def test_beta_recovers_a_known_exposure(beta):
    assert average_beta(beta) == pytest.approx(beta, abs=0.05)


def test_an_account_that_is_the_benchmark_has_a_beta_of_exactly_one():
    market = weekday_market()
    result = measure(account(list(market.values())), benchmark=closes(market))
    assert result["beta"] == pytest.approx(1, rel=1e-9)


def test_beta_counts_us_moves_made_after_the_london_close():
    assert average_beta(1.2, booked_late=0.5) == pytest.approx(1.2, abs=0.2)


@pytest.mark.parametrize("days, has_beta", [(10, False), (40, True)])
def test_beta_is_withheld_on_a_few_days_of_history(days, has_beta):
    market = weekday_market(days)
    result = measure(account([r + 0.001 for r in market.values()]), benchmark=closes(market))
    assert (result["beta"] is not None) is has_beta
    assert result["sharpe"] is not None


def test_ratios_that_divide_by_zero_are_withheld():
    assert measure(account([0.0] * 60))["sharpe"] is None  # never moves: no risk to divide by
    rising = measure(account([0.001, 0.003] * 30))
    assert rising["sortino"] is None and rising["sharpe"] > 0  # never falls short: no downside
    market = weekday_market(60)
    still = [(day, 100.0) for day, _ in closes(market)]
    assert measure(account(list(market.values())), benchmark=still)["beta"] is None


def test_a_single_snapshot_has_no_metrics():
    assert measure({TODAY: 10_000.0}) == {"sharpe": None, "sortino": None, "beta": None}


def test_real_rows_net_flows_by_sign_and_stay_within_one_year():
    market = weekday_market(300)
    deposit, csv_withdrawal, api_withdrawal = (TODAY - timedelta(days=age) for age in (200, 100, 50))
    flows = {deposit: 5_000.0, csv_withdrawal: -1_000.0, api_withdrawal: -2_000.0, TODAY: 800.0}
    values = account(list(market.values()), flows)

    def check(engine):
        with Session(engine) as session:
            stamp = datetime(2026, 6, 30)

            def snapshot(day, value):
                session.add(
                    PortfolioDaily(
                        date=day,
                        value=value,
                        unrealised_profit=0,
                        realised_profit=0,
                        cash=0,
                        invested=1,
                        updated_at=stamp,
                    )
                )

            def transaction(day, action, total):
                session.add(
                    TransactionHistory(
                        timestamp=datetime(day.year, day.month, day.day, 9),
                        action=action,
                        quantity=0,
                        total=total,
                        updated_at=stamp,
                    )
                )

            def price(symbol, day, close):
                session.add(
                    PricesDaily(
                        symbol=symbol,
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

            for day, value in values.items():
                snapshot(day, value)
            for age, value in [(370, 1.0), (369, 900_000.0)]:  # over a year old: must not count
                snapshot(TODAY - timedelta(days=age), value)
            transaction(deposit, TransactionAction.DEPOSIT, 2_000.0)
            transaction(deposit, TransactionAction.DEPOSIT, 3_000.0)
            transaction(csv_withdrawal, TransactionAction.WITHDRAWAL, -1_000.0)  # CSV exports store these negative
            transaction(api_withdrawal, TransactionAction.WITHDRAWAL, 2_000.0)  # the API stores them positive
            transaction(TODAY, TransactionAction.DEPOSIT, 800.0)
            transaction(TODAY - timedelta(days=10), TransactionAction.DIVIDEND, 4_000.0)  # return, not a flow
            for day, close in closes(market):
                price(SPY, day, close)
                price("OTHER", day, 1 + day.day)
            session.commit()
            result = module.calculate_portfolio_risk_metrics(session, TODAY)

        excess = [change - DAILY_RISK_FREE for change in market.values()]
        sharpe = statistics.fmean(excess) / statistics.stdev(excess) * math.sqrt(DAYS)
        assert result["sharpe"] == pytest.approx(sharpe, rel=1e-6)
        assert result["beta"] == pytest.approx(1.0, abs=0.5)  # near zero if other symbols' prices leaked in

    run_in_database(check)
