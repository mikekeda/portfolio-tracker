"""The Risk page's figures, checked by hand on designed returns or recomputed from the raw daily series."""

import asyncio
from dataclasses import replace
from datetime import date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from backend.agent.constraints import _cluster_headroom_gbp
from backend.agent.types import AgentLimits, PortfolioState
from backend.views import risk
from backend.views.risk import build_risk_payload
from config import SPY, TAG_CLUSTER_SOFT_CAPS
from models import CurrencyRateDaily, HoldingDaily, Instrument, PortfolioDaily, PricesDaily
from postgres_helpers import postgres_database

DAYS = 400
TRADING_DAYS = 252
# Two repeating patterns with zero mean and exactly zero correlation.
PATTERN_A, PATTERN_B = np.tile([1, -1, 1, -1], DAYS // 4), np.tile([1, 1, -1, -1], DAYS // 4)


class Market:
    """Price, currency and holding rows in the shape the page loads them."""

    def __init__(self):
        self.dates = [day.date() for day in pd.bdate_range("2025-01-02", periods=DAYS + 1)]
        self.holdings, self.instruments, self.prices, self.fx = [], [], [], []
        self.add_fx("USD", np.zeros(DAYS), 0.80)

    def add_fx(self, currency, returns, last):
        self.fx = [row for row in self.fx if row[1] != currency]
        self.fx += [(day, currency, rate) for day, rate in zip(self.dates, self._levels(returns, last))]

    def add(self, symbol, returns, currency="GBP", price=100.0, quantity=None, tags=(), skip=()):
        """An instrument, held when `quantity` is given. Shorter `returns` mean a later listing."""
        dates = self.dates[-len(returns) - 1 :]
        self.prices += [
            (symbol, day, level) for day, level in zip(dates, self._levels(returns, price)) if day not in skip
        ]
        self.instruments.append(SimpleNamespace(yahoo_symbol=symbol, currency=currency))
        if quantity is not None:
            self.holdings.append(
                SimpleNamespace(
                    t212_code=symbol + "_EQ",
                    name=symbol,
                    currency=currency,
                    yahoo_symbol=symbol,
                    tags=list(tags),
                    thesis=None,
                    quantity=quantity,
                    current_price=price,
                )
            )

    def payload(self, etf_holdings=None):
        return build_risk_payload(
            self.dates[-1], self.holdings, self.instruments, self.prices, self.fx, etf_holdings or {}
        )

    @staticmethod
    def _levels(returns, last):
        levels = np.concatenate([[1.0], np.cumprod(1 + np.asarray(returns, dtype=float))])
        return (levels * last / levels[-1]).tolist()


def by_symbol(payload):
    return {row["symbol"]: row for row in payload["holdings"]}


def annual_volatility(daily):
    return float(np.std(daily) * np.sqrt(TRADING_DAYS))


@pytest.fixture
def two_holdings():
    """£4,000 at 2% a day and £6,000 at 1% a day, uncorrelated."""
    market = Market()
    market.add("BOLD", 0.02 * PATTERN_A, quantity=40)
    market.add("CALM", 0.01 * PATTERN_B, quantity=60)
    return market


def test_values_are_in_pounds_whatever_the_quote_currency():
    market = Market()
    market.add("DOLLARS", 0.01 * PATTERN_A, "USD", price=50.0, quantity=10)  # $500 at 0.80 is £400
    market.add("PENCE.L", 0.01 * PATTERN_B, "GBX", price=120.0, quantity=500)  # 60,000p is £600
    payload = market.payload()
    rows = by_symbol(payload)
    assert (rows["DOLLARS"]["value_gbp"], rows["PENCE.L"]["value_gbp"]) == (400, 600)
    assert rows["DOLLARS"]["weight"] == pytest.approx(0.4)
    assert payload["portfolio"]["total_value_gbp"] == 1000


def test_risk_shares_and_volatility_worked_by_hand(two_holdings):
    # Daily variance (0.4 * 2%)^2 + (0.6 * 1%)^2 = 0.000064 + 0.000036 = 0.0001: a 1% day, 64% of it BOLD's.
    payload = two_holdings.payload()
    rows = by_symbol(payload)
    assert payload["portfolio"]["annual_volatility"] == pytest.approx(0.01 * np.sqrt(252), rel=1e-6)
    assert rows["BOLD"]["risk_contribution"] == pytest.approx(0.64)
    assert rows["CALM"]["risk_contribution"] == pytest.approx(0.36)
    # Share of risk over share of money.
    assert rows["BOLD"]["beta_to_portfolio"] == pytest.approx(1.6)
    assert rows["CALM"]["beta_to_portfolio"] == pytest.approx(0.6)
    # Hierarchical risk parity splits two uncorrelated assets by inverse variance, 1:4, whatever is held now.
    assert rows["BOLD"]["hrp_weight"] == pytest.approx(0.2)
    assert rows["CALM"]["hrp_weight"] == pytest.approx(0.8)
    # Compounding loses half the annual variance; 1 / (0.64^2 + 0.36^2) is 1.85 equal risks.
    assert payload["portfolio"]["variance_drag"] == pytest.approx(0.0126, rel=1e-6)
    assert payload["portfolio"]["risk_concentration_bets"] == pytest.approx(1 / 0.5392)
    # The first price has no return, so the model starts a day later.
    first, last = two_holdings.dates[1].isoformat(), two_holdings.dates[-1].isoformat()
    assert payload["window"] == {"start": first, "end": last, "n_obs": DAYS, "n_assets": 2}


def test_shares_of_money_risk_and_risk_parity_each_add_up_to_one():
    market, rng = Market(), np.random.default_rng(4)
    shared = rng.normal(0, 0.01, DAYS)
    for position in range(8):
        returns = position / 8 * shared + rng.normal(0, 0.01, DAYS)
        market.add(f"S{position}", returns, quantity=10 * (position + 1))
    rows = market.payload()["holdings"]
    for field in ("weight", "risk_contribution", "hrp_weight"):
        assert sum(row[field] for row in rows) == pytest.approx(1)
    assert [row["risk_contribution"] for row in rows] == sorted(
        (row["risk_contribution"] for row in rows), reverse=True
    )


def test_adding_a_thousand_pounds_moves_volatility_as_the_raw_series_say(two_holdings):
    two_holdings.add("HEDGE", 0.001 - 0.02 * PATTERN_A)  # watched, not held, and drifting upwards
    two_holdings.add("NEW_LISTING", 0.01 * PATTERN_A[:299])  # too short a record to judge
    payload = two_holdings.payload()
    rows, bold, calm = by_symbol(payload), 0.02 * PATTERN_A, 0.01 * PATTERN_B
    now = annual_volatility((4000 * bold + 6000 * calm) / 10000)
    more_bold = annual_volatility((5000 * bold + 6000 * calm) / 11000)
    more_calm = annual_volatility((4000 * bold + 7000 * calm) / 11000)
    with_hedge = annual_volatility((4000 * bold + 6000 * calm - 1000 * bold) / 11000)
    assert rows["BOLD"]["next_1k_vol_delta_bp"] == pytest.approx((more_bold - now) * 1e4, abs=0.01)
    assert rows["CALM"]["next_1k_vol_delta_bp"] == pytest.approx((more_calm - now) * 1e4, abs=0.01)
    assert payload["candidates"] == {"HEDGE": pytest.approx((with_hedge - now) * 1e4, abs=0.01)}
    assert payload["candidates"]["HEDGE"] < rows["CALM"]["next_1k_vol_delta_bp"] < 0


def test_breakeven_return_offsets_the_variance_a_small_addition_brings(two_holdings):
    # Growth is return minus half the variance, so the hurdle is half the variance added per pound.
    bold, calm = 0.02 * PATTERN_A, 0.01 * PATTERN_B
    two_holdings.add("WATCHED", 0.001 + 0.03 * PATTERN_A)
    payload = two_holdings.payload()
    shown = {symbol: row["breakeven_excess_return"] for symbol, row in by_symbol(payload).items()}
    shown |= payload["candidate_breakeven"]
    account, step = 0.4 * bold + 0.6 * calm, 1e-6
    for symbol, series in [("BOLD", bold), ("CALM", calm), ("WATCHED", 0.03 * PATTERN_A)]:
        added = np.var(account * (1 - step) + series * step) - np.var(account)
        assert shown[symbol] == pytest.approx(added * TRADING_DAYS / 2 / step, abs=1e-4)
    assert shown["WATCHED"] > shown["BOLD"] > 0 > shown["CALM"]


def test_currency_moves_are_part_of_a_foreign_holdings_risk():
    market = Market()
    market.add_fx("USD", 0.01 * PATTERN_A, 0.80)
    market.add("FLAT_IN_DOLLARS", np.zeros(DAYS), "USD", quantity=125)
    market.add("STERLING", 0.01 * PATTERN_B, quantity=100)
    rows = by_symbol(market.payload())
    # Both are £10,000 and move 1% a day in pounds, one of them only through the exchange rate.
    assert rows["FLAT_IN_DOLLARS"]["risk_contribution"] == pytest.approx(0.5, abs=1e-6)


def test_at_todays_weight_the_conviction_band_equals_todays_share_of_risk(two_holdings):
    two_holdings.holdings[0].thesis = {
        "summary": "Compounder",
        "horizon_years": 10,
        "conviction": "high",
        "target_weight_min_pct": 20,
        "target_weight_max_pct": 40,  # exactly what is held
    }
    rows = by_symbol(two_holdings.payload())
    # The band is a straight-line reading at today's beta, so it is exact only at the weight held now.
    assert rows["BOLD"]["band_risk_max"] == pytest.approx(rows["BOLD"]["risk_contribution"])
    assert 0 < rows["BOLD"]["band_risk_min"] < rows["BOLD"]["band_risk_max"]
    assert rows["BOLD"]["conviction"] == "high"
    assert rows["CALM"]["conviction"] is rows["CALM"]["band_risk_min"] is None


def test_a_holding_without_an_exchange_rate_is_never_valued_one_for_one(two_holdings):
    two_holdings.add("FRANCS", 0.01 * PATTERN_A, "CHF", quantity=10)
    payload = two_holdings.payload()
    assert payload["portfolio"]["total_value_gbp"] == 10000
    assert [(row["symbol"], row["value_gbp"]) for row in payload["excluded"]] == [("FRANCS", None)]


def test_watched_instruments_without_prices_are_ignored(two_holdings):
    two_holdings.instruments += [
        SimpleNamespace(yahoo_symbol=None, currency="USD"),
        SimpleNamespace(yahoo_symbol="NO_PRICES", currency="USD"),
    ]
    assert set(by_symbol(two_holdings.payload())) == {"BOLD", "CALM"}


def test_benchmark_volatility_is_its_own_and_needs_no_holding(two_holdings):
    two_holdings.add(SPY, 0.005 * PATTERN_A)
    benchmark = two_holdings.payload()["portfolio"]["benchmark_volatility"]
    assert benchmark == pytest.approx(0.005 * np.sqrt(TRADING_DAYS), rel=0.002)


@pytest.mark.parametrize("returns, modelled", [(299, False), (300, True)])
def test_young_listings_are_named_and_left_out_of_the_model(two_holdings, returns, modelled):
    two_holdings.add("YOUNG", 0.03 * PATTERN_A[:returns], quantity=20)
    payload = two_holdings.payload()
    assert ("YOUNG" in by_symbol(payload)) is modelled
    assert payload["portfolio"]["total_value_gbp"] == 12000
    assert payload["portfolio"]["model_value_gbp"] == (12000 if modelled else 10000)
    assert [(row["symbol"], row["value_gbp"]) for row in payload["excluded"]] == ([] if modelled else [("YOUNG", 2000)])
    if not modelled:
        assert "299" in payload["excluded"][0]["reason"]
        assert payload["window"]["n_obs"] == DAYS  # the rest keep their full history


def test_risk_parity_gives_two_near_identical_stocks_one_share_between_them():
    # Inverse variance would give each of these equally volatile stocks a third.
    market, rng = Market(), np.random.default_rng(8)
    shared = rng.normal(0, 0.01, DAYS)
    for symbol, returns in [
        ("TWIN_1", shared + rng.normal(0, 0.0003, DAYS)),
        ("TWIN_2", shared + rng.normal(0, 0.0003, DAYS)),
        ("LONER", rng.permutation(shared)),
    ]:
        market.add(symbol, returns, quantity=10)
    weights = {symbol: row["hrp_weight"] for symbol, row in by_symbol(market.payload()).items()}
    assert weights == {
        "TWIN_1": pytest.approx(0.25, abs=0.02),
        "TWIN_2": pytest.approx(0.25, abs=0.02),
        "LONER": pytest.approx(0.50, abs=0.02),
    }


def test_positions_that_move_together_are_reported_as_one_bet():
    market, rng = Market(), np.random.default_rng(8)
    shared = rng.normal(0, 0.01, DAYS)
    twin_1, twin_2 = (shared + rng.normal(0, 0.004, DAYS) for _ in range(2))
    market.add("TWIN_1", twin_1, quantity=30)
    market.add("TWIN_2", twin_2, quantity=30)
    market.add("LONER", rng.normal(0, 0.01, DAYS), quantity=40)
    groups = market.payload()["groups"]
    [twins] = groups["correlated"]
    assert set(twins["symbols"]) == {"TWIN_1", "TWIN_2"} and groups["independent_count"] == 1
    assert twins["value_weight"] == pytest.approx(0.6)
    assert twins["avg_corr"] == pytest.approx(np.corrcoef(twin_1, twin_2)[0, 1])
    assert twins["risk_share"] > twins["value_weight"]


# --- Tags: exposure, alerts, and which are closed to new money ---


def test_tag_rows_show_money_and_risk_and_exempt_funds_from_theme_caps(monkeypatch):
    monkeypatch.setattr(risk, "TAG_CLUSTER_SOFT_CAPS", {"semiconductor": 45, "defense": 60, "etf": 80, "space": 5})
    monkeypatch.setattr(risk, "TAG_RISK_ALERT_PCT", {"semiconductor": 75, "defense": 25})
    market = Market()
    market.add("CHIPS", 0.02 * PATTERN_A, quantity=40, tags=["semiconductor", "untracked"])
    market.add("CHIP_FUND", 0.02 * PATTERN_A, quantity=10, tags=["semiconductor", "etf"])
    market.add("DEFENCE", 0.01 * PATTERN_B, quantity=50, tags=["defense"])
    payload = market.payload()
    rows = {row["tag"]: row for row in payload["clusters"]}
    assert list(rows) == ["semiconductor", "defense", "etf"]  # riskiest first: 80%, 20% and 16%
    chips, defence, funds = rows["semiconductor"], rows["defense"], rows["etf"]
    # Half the money is in chips, but only the 40% held directly counts towards a theme cap.
    assert (chips["value_weight"], chips["gated_weight"], chips["soft_cap"]) == pytest.approx((0.5, 0.4, 0.45))
    assert (funds["value_weight"], funds["gated_weight"], funds["soft_cap"]) == pytest.approx((0.1, 0.1, 0.8))
    risk_shares = {symbol: row["risk_contribution"] for symbol, row in by_symbol(payload).items()}
    assert chips["risk_share"] == pytest.approx(risk_shares["CHIPS"] + risk_shares["CHIP_FUND"])
    assert chips["risk_share"] == pytest.approx(0.8, abs=0.01)  # moves twice as much as the other half
    assert (chips["risk_alert"], chips["risk_alert_breached"]) == (0.75, True)
    assert (defence["risk_alert"], defence["risk_alert_breached"]) == (0.25, False)
    assert (funds["risk_alert"], funds["risk_alert_breached"]) == (None, False)
    assert payload["capped_tags"] == []


def test_page_and_agent_agree_on_what_is_closed_to_new_money():
    seen = set()
    for seed in range(25):
        rng, market = np.random.default_rng(seed), Market()
        tags = {
            f"S{n}": [tag for tag in TAG_CLUSTER_SOFT_CAPS if tag != "etf" and rng.random() < 0.35] for n in range(6)
        }
        tags["S0"].append("etf")
        values = {symbol: float(rng.integers(1, 40) * 100) for symbol in tags}
        for symbol, value in values.items():
            market.add(symbol, rng.normal(0, 0.01, DAYS), quantity=value / 100, tags=tags[symbol])
        page = {row["symbol"]: bool(row["blocked_tags"]) for row in market.payload()["holdings"]}
        agent = agent_blocks(values, tags, AgentLimits.from_config().cluster_caps)
        assert page == agent, seed
        seen |= set(page.values())
    assert seen == {True, False}  # the random books must exercise both answers


def agent_blocks(values, tags, caps, cash=0.0):
    """{symbol: whether the trade agent would refuse to add to it}."""
    total = sum(values.values()) + cash
    state = PortfolioState(
        date=date(2026, 6, 30),
        total_value_gbp=total,
        cash_gbp=cash,
        weights={symbol: value / total for symbol, value in values.items()},
        quantities=dict.fromkeys(values, 1.0),
        currencies={},
        tags=tags,
        etf_symbols=frozenset(symbol for symbol, its_tags in tags.items() if "etf" in its_tags),
    )
    limits = replace(AgentLimits.from_config(), cluster_caps=caps)
    return {symbol: _cluster_headroom_gbp(symbol, state.weights, state, limits)[0] <= 0 for symbol in values}


@pytest.mark.parametrize(
    "cash, closed",
    [
        (0.0, True),  # £4,000 of chips is 40% of £10,000
        pytest.param(
            4000.0,
            False,  # and 29% of £14,000
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="the page measures tag weights without cash, the agent with it",
            ),
        ),
    ],
    ids=["fully-invested", "holding-cash"],
)
def test_tag_caps_are_measured_against_the_whole_account(monkeypatch, cash, closed):
    caps, stamp = {"semiconductor": 35}, datetime(2026, 7, 1)
    values, tags = {"CHIPS": 4000.0, "OTHER": 6000.0}, {"CHIPS": ["semiconductor"], "OTHER": []}
    monkeypatch.setattr(risk, "TAG_CLUSTER_SOFT_CAPS", caps)
    monkeypatch.setattr(risk, "_cache", {"payload": None, "fetched_at": 0.0})
    market = Market()
    market.add("CHIPS", 0.02 * PATTERN_A, quantity=40)
    market.add("OTHER", 0.01 * PATTERN_B, quantity=60)
    today = market.dates[-1]

    async def page():
        async with postgres_database() as factory:
            async with factory.begin() as session:
                for number, holding in enumerate(market.holdings, start=1):
                    symbol = holding.yahoo_symbol
                    session.add(
                        Instrument(
                            id=number,
                            t212_code=symbol,
                            yahoo_symbol=symbol,
                            name=symbol,
                            currency="GBP",
                            tags=tags[symbol],
                            created_at=stamp,
                            updated_at=stamp,
                        )
                    )
                await session.flush()
                for number, holding in enumerate(market.holdings, start=1):
                    session.add(
                        HoldingDaily(
                            instrument_id=number,
                            date=today,
                            quantity=holding.quantity,
                            avg_price=100,
                            current_price=100,
                            ppl=0,
                            fx_ppl=0,
                            updated_at=stamp,
                        )
                    )
                for symbol, day, price in market.prices:
                    session.add(
                        PricesDaily(
                            symbol=symbol,
                            date=day,
                            open_price=price,
                            high_price=price,
                            low_price=price,
                            close_price=price,
                            adj_close_price=price,
                            volume=1,
                            updated_at=stamp,
                        )
                    )
                session.add(
                    CurrencyRateDaily(from_currency="USD", to_currency="GBP", date=today, rate=0.8, updated_at=stamp)
                )
                session.add(
                    PortfolioDaily(
                        date=today,
                        value=10000 + cash,
                        cash=cash,
                        invested=10000,
                        unrealised_profit=0,
                        realised_profit=0,
                        updated_at=stamp,
                    )
                )
            async with factory() as session:
                return await risk.get_risk(session)

    assert agent_blocks(values, tags, caps, cash)["CHIPS"] is closed
    assert bool(by_symbol(asyncio.run(page()))["CHIPS"]["blocked_tags"]) is closed


# --- Data-quality warnings ---


@pytest.mark.parametrize("missing_days, severity", [(5, None), (6, "high")])
def test_a_long_hole_in_the_prices_is_flagged(two_holdings, missing_days, severity):
    hole = two_holdings.dates[100 : 100 + missing_days]
    two_holdings.add("GAPPY", 0.01 * PATTERN_B, quantity=10, skip=hole)
    warnings = two_holdings.payload()["warnings"]
    assert warnings["severity"] == severity
    assert warnings["gap_lumped"] == ([{"symbol": "GAPPY", "max_gap_days": 6}] if severity else [])


@pytest.mark.parametrize("jumping, severity", [(1, "info"), (2, "info"), (3, "high")])
def test_one_huge_move_is_news_but_three_on_one_day_look_like_bad_data(jumping, severity):
    market = Market()
    for position in range(4):
        returns = np.random.default_rng(position).normal(0, 0.01, DAYS)
        if position < jumping:
            returns[200] = 0.75
        if position == 3:
            returns[100] = -0.80  # a crash on a day of its own
        market.add(f"S{position}", returns, quantity=10)
    warnings = market.payload()["warnings"]
    assert warnings["severity"] == severity
    found = [(row["symbol"], row["value"]) for row in warnings["extreme_returns"]]
    assert found[0] == ("S3", -0.80)  # largest first
    assert set(found[1:]) == {(f"S{position}", 0.75) for position in range(jumping)}


# --- Looking through funds ---


def test_fund_constituents_are_added_to_direct_holdings():
    market = Market()
    market.add("ACME", 0.02 * PATTERN_A, quantity=20)  # £2,000 held directly
    market.add("FUND", 0.01 * PATTERN_B, quantity=80)  # £8,000, a quarter of it ACME
    market.add("OTHER", 0.01 * PATTERN_A)
    market.add("TINY", 0.01 * PATTERN_A)  # £4 of it: too small to list
    constituents = {"ACME": 25.0, "OTHER": 10.0, "TINY": 0.05, "UNPRICED": 5.0}
    result = market.payload({"FUND": constituents})["look_through"]
    weights = {row["symbol"]: row["weight"] for row in result["exposures"]}
    # ACME 2,000 + 2,000; OTHER 800; the fund keeps the 65% it could not break down.
    assert weights == {
        "ACME": pytest.approx(0.40),
        "OTHER": pytest.approx(0.08),
        "FUND": pytest.approx(0.52),
    }
    assert result["funds"] == [{"symbol": "FUND", "enumerated_pct": 35.0}]
    assert {row["symbol"]: row["held_directly"] for row in result["exposures"]} == {
        "ACME": True,
        "OTHER": False,
        "FUND": False,
    }
    risk_shares = {row["symbol"]: row["risk_contribution"] for row in result["exposures"]}
    assert sum(risk_shares.values()) == pytest.approx(1)
    assert result["residual_risk_share"] == pytest.approx(risk_shares["FUND"])
    daily = 0.40 * 0.02 * PATTERN_A + 0.08 * 0.01 * PATTERN_A + 0.52 * 0.01 * PATTERN_B
    assert result["annual_volatility"] == pytest.approx(annual_volatility(daily), rel=0.002)


def test_no_fund_data_means_no_look_through(two_holdings):
    assert two_holdings.payload()["look_through"] is None
