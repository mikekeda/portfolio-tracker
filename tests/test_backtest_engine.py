"""Fills and the leak check of the backtest, on small markets worked by hand."""

from types import SimpleNamespace

import pandas as pd
import pytest

from backend.agent.backtest.data import MarketData, compute_technicals
from backend.agent.backtest.engine import run_backtest
from backend.agent.types import AgentLimits, TradeIntent
from scripts import run_backtest as script

FIRST_DECISION = 260  # a stock can be traded after a year of prices
LIMITS = AgentLimits(max_daily_turnover=0.05, min_holdings=1, max_position_weight=1.0, min_trade_gbp=0, fx_fee=0.0)


def market(days=300, **prices):
    """A market in pounds; each stock has one price, or {day number: price from then on}."""
    index = [day.date() for day in pd.bdate_range("2024-01-01", periods=days)]
    columns = {}
    for symbol, price in prices.items():
        steps = price if isinstance(price, dict) else {0: price}
        columns[symbol] = pd.Series(steps).reindex(range(days)).ffill().set_axis(index)
    frame = pd.DataFrame(columns, dtype=float)
    return MarketData(
        gbp_prices=frame,
        currencies=dict.fromkeys(prices, "GBP"),
        tags={},
        etf_symbols=frozenset(),
        technicals=compute_technicals(frame),
        fundamentals=pd.DataFrame(),
    )


class Scripted:
    """Buys given weights on its first day, then asks to exit one stock every day it is still held."""

    name = "scripted"

    def __init__(self, buy, exit_symbol=None, first_day=None):
        self.buy, self.exit_symbol, self.first_day = buy, exit_symbol, first_day

    def propose(self, d, features, state):
        if self.first_day and d < self.first_day:
            return []
        if not state.quantities:
            return [TradeIntent(symbol, "buy", weight, score=1.0) for symbol, weight in self.buy.items()]
        if self.exit_symbol in state.quantities:
            return [TradeIntent(self.exit_symbol, "exit", None, score=-1.0)]
        return []


def sells(md, strategy):
    result = run_backtest(strategy, md, md.gbp_prices.index[FIRST_DECISION], rebalance="daily", limits=LIMITS)
    return result, result.trades[result.trades["action"] == "exit"]


def test_an_exit_cut_by_the_daily_limit_sells_only_what_was_ordered():
    md = market(SELL=10, KEEP=10)
    result, sold = sells(md, Scripted({"SELL": 0.5, "KEEP": 0.5}, exit_symbol="SELL"))
    # Half of £100,000 at 5% of the account a day: ten days, not one.
    assert sold["value_gbp"].tolist() == pytest.approx([5000.0] * 10)
    assert sold["adjustments"].str.contains("clipped by sell budget").tolist() == [True] * 9 + [False]
    assert result.equity.iloc[-1] == pytest.approx(100_000)


def test_an_exit_within_the_limit_leaves_nothing_behind_when_the_price_moves_overnight():
    exit_fill = FIRST_DECISION + 2  # bought the day after the first decision, and the exit is decided that day
    md = market(SELL={0: 10, exit_fill: 12}, KEEP=10)
    _, sold = sells(md, Scripted({"SELL": 0.04, "KEEP": 0.9}, exit_symbol="SELL"))
    assert sold["fill_date"].tolist() == [md.gbp_prices.index[exit_fill]]
    assert sold["quantity"].tolist() == pytest.approx([400])


def test_an_exit_cut_by_the_daily_limit_never_sells_more_than_is_held():
    md = market(SELL={0: 10, FIRST_DECISION + 2: 8}, KEEP=10)
    result, sold = sells(md, Scripted({"SELL": 0.055, "KEEP": 0.9}, exit_symbol="SELL"))
    # £5,000 ordered at £10, but the 550 shares held are worth £4,400 after the fall to £8.
    assert sold["quantity"].tolist() == pytest.approx([550])
    assert result.equity.iloc[-1] == pytest.approx(100_000 - 550 * 2)


def leak_check(monkeypatch, md, build):
    monkeypatch.setattr(script, "build_strategy", lambda spec, data, limits: build(data))
    args = SimpleNamespace(start=md.gbp_prices.index[FIRST_DECISION], end=None, initial_cash=1000.0, rebalance="daily")
    script.verify_invariance("scripted", md, args, LIMITS)


def test_the_leak_check_passes_when_nothing_is_traded_in_the_first_half(monkeypatch, capsys):
    md = market(ACME=10)
    late = md.gbp_prices.index[295]
    leak_check(monkeypatch, md, lambda data: Scripted({"ACME": 0.5}, first_day=late))
    assert "invariance OK: 0 trades" in capsys.readouterr().out
    leak_check(monkeypatch, md, lambda data: Scripted({}))
    assert "invariance OK: 0 trades" in capsys.readouterr().out


def test_the_leak_check_reports_trades_that_only_the_full_data_leads_to(monkeypatch):
    md = market(ACME=10)
    with pytest.raises(SystemExit, match="future data is leaking\n  rows: full=1 truncated=0"):
        leak_check(monkeypatch, md, lambda data: Scripted({"ACME": 0.5} if len(data.gbp_prices) == 300 else {}))
