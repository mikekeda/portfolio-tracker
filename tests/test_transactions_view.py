"""Transactions page totals: UK tax-year rules, fees in pounds and hand-added sums."""

import asyncio
from datetime import date, datetime
from types import SimpleNamespace

import pytest

from backend.views import transactions as module
from models import TransactionAction as Action


@pytest.mark.parametrize(
    "today, start",
    [
        (date(2026, 4, 5), date(2025, 4, 6)),  # last day of 2025/26
        (date(2026, 4, 6), date(2026, 4, 6)),  # first day of 2026/27
        (date(2026, 12, 31), date(2026, 4, 6)),
        (date(2027, 1, 1), date(2026, 4, 6)),
        (date(2026, 3, 6), date(2025, 4, 6)),
        (date(2026, 5, 1), date(2026, 4, 6)),
    ],
)
def test_isa_year_runs_from_6_april_to_5_april(today, start):
    assert module._isa_tax_year_start(today) == start


def fee(name, quantity, currency=None):
    return {"name": name, "quantity": quantity} | ({"currency": currency} if currency else {})


@pytest.mark.parametrize("currency", [None, "USD"], ids=["old-record", "with-currency"])
def test_dividend_tax_is_converted_from_the_stocks_currency(currency):
    # Dividend rows store pounds per dollar: $4 withheld at 0.75 cost £3.
    assert module._fees_gbp([fee("WITHHOLDING_TAX", -4.0, currency)], 0.75) == pytest.approx(3.0)


@pytest.mark.parametrize("currency", [None, "GBP"], ids=["old-record", "with-currency"])
@pytest.mark.parametrize("order_rate", [1.33, 100.0], ids=["dollars-per-pound", "pence-per-pound"])
def test_dealing_costs_are_already_in_pounds_whatever_the_order_rate(currency, order_rate):
    # Order rows store the rate the other way round, so applying it would inflate the cost.
    costs = [fee("CURRENCY_CONVERSION_FEE", -0.30, currency), fee("STAMP_DUTY_RESERVE_TAX", -1.20, currency)]
    assert module._fees_gbp(costs, order_rate) == pytest.approx(1.50)


def test_no_fees_cost_nothing():
    assert module._fees_gbp(None, 0.75) == module._fees_gbp([], None) == 0


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="foreign tax stored without a rate is added as if it were pounds"
)
def test_foreign_tax_without_a_rate_is_not_passed_off_as_pounds():
    assert module._fees_gbp([fee("WITHHOLDING_TAX", -4.0, "USD")], None) != 4.0


def transaction(when, action, total, **extra):
    blank = {"id": 0, "ticker": None, "quantity": 0.0, "price": None, "exchange_rate": None}
    blank |= {"result": None, "fees": None, "notes": None}
    return SimpleNamespace(timestamp=datetime.fromisoformat(when), action=action, total=total, **(blank | extra))


def page(monkeypatch, transactions, today=date(2026, 6, 30)):
    names = [SimpleNamespace(yahoo_symbol="ACME", name="Acme Inc", currency="USD")]

    class Today(date):
        @classmethod
        def today(cls):
            return today

    class Session:
        results = [names, SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: transactions))]

        async def execute(self, query):
            return self.results.pop(0)

    monkeypatch.setattr(module, "date", Today)
    return asyncio.run(module.get_transactions(Session()))


def test_totals_add_up_by_hand(monkeypatch):
    tax = [fee("WITHHOLDING_TAX", -4.0, "USD")]
    dealing = [fee("CURRENCY_CONVERSION_FEE", -0.50, "GBP")]
    result = page(
        monkeypatch,
        [
            transaction("2026-06-01T09:00", Action.DIVIDEND, 20.0, ticker="ACME", exchange_rate=0.75, fees=tax),
            transaction("2026-05-20T09:00", Action.LIMIT_SELL, 300.0, ticker="ACME", result=-15.0),
            transaction("2026-05-10T09:00", Action.MARKET_SELL, 500.0, ticker="ACME", result=40.0, fees=dealing),
            transaction("2026-05-10T08:00", Action.MARKET_SELL, 1.0, ticker="ACME", result=None),  # old export
            transaction("2026-05-09T09:00", Action.MARKET_BUY, 460.0, ticker="ACME", exchange_rate=1.33),
            transaction("2026-05-01T09:00", Action.INTEREST, 1.25),
            transaction("2026-04-20T09:00", Action.WITHDRAWAL, -700.0),
            transaction("2026-04-10T09:00", Action.DEPOSIT, 6000.0),
            transaction("2026-03-10T09:00", Action.DEPOSIT, 9000.0),
            transaction("2025-06-15T09:00", Action.DIVIDEND_PROPERTY, 5.0, ticker="REIT.L"),
            transaction("2025-06-01T09:00", Action.DIVIDEND_TAX_EXEMPT, 7.0, ticker="ACME"),
        ],
    )
    assert {name: total for name, total in result["summary"].items() if not name.startswith("isa_")} == {
        "total_dividends": 32.0,
        "total_realized_gains": 25.0,  # +40 and -15
        "total_fees": 3.5,  # $4 at 0.75, and £0.50
        "total_deposited": 15000.0,  # the withdrawal is not a negative deposit
        "total_interest": 1.25,
    }
    assert result["dividends_chart"] == [{"month": "2025-06", "amount": 12.0}, {"month": "2026-06", "amount": 20.0}]
    assert result["top_dividend_payers"] == [
        {"ticker": "ACME", "name": "Acme Inc", "total": 27.0, "count": 2},
        {"ticker": "REIT.L", "name": "REIT.L", "total": 5.0, "count": 1},
    ]
    assert result["years"] == [2026, 2025] and result["total_count"] == 11
    assert result["transactions"][0]["fees"] == 3.0


def isa(monkeypatch, *transactions):
    return {
        name: value for name, value in page(monkeypatch, transactions)["summary"].items() if name.startswith("isa_")
    }


def test_only_this_tax_years_deposits_use_the_allowance(monkeypatch):
    # Times are stored in UTC: 22:30 on 5 April is 23:30 in London, still the old tax year.
    deposits = [("2026-04-06T09:00", 6000.0), ("2026-04-05T22:30", 9000.0), ("2025-06-01T09:00", 500.0)]
    assert isa(monkeypatch, *[transaction(when, Action.DEPOSIT, total) for when, total in deposits]) == {
        "isa_allowance_used": 6000.0,
        "isa_allowance_total": 20000.0,
        "isa_allowance_remaining": 14000.0,
        "isa_tax_year": "2026/27",
    }


def test_nothing_is_left_once_the_allowance_is_spent(monkeypatch):
    assert isa(monkeypatch, transaction("2026-04-10T09:00", Action.DEPOSIT, 20000.0))["isa_allowance_remaining"] == 0


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="the tax year starts at midnight UTC, not in London")
def test_a_deposit_just_after_midnight_in_london_belongs_to_the_new_tax_year(monkeypatch):
    # 23:30 UTC on 5 April is 00:30 British Summer Time on 6 April.
    assert isa(monkeypatch, transaction("2026-04-05T23:30", Action.DEPOSIT, 6000.0))["isa_allowance_used"] == 6000


@pytest.mark.parametrize(
    "paid_in, taken_out, withdrawn_on, used, remaining",
    [
        (10000.0, 3000.0, "2026-06-01", 7000, 13000),  # GOV.UK's example
        (20000.0, 10.0, "2026-06-01", 19990, 10),
        (20000.0, 10.0, "2026-04-06", 19990, 10),  # first day of the tax year
        (20000.0, 10.0, "2026-04-05", 20000, 0),  # taken out in the previous tax year
        (1000.0, 1500.0, "2026-06-01", 0, 20000),  # 500 of it is earlier years' money
    ],
)
def test_money_withdrawn_from_a_flexible_isa_can_be_paid_back_in(
    monkeypatch, paid_in, taken_out, withdrawn_on, used, remaining
):
    deposit = transaction("2026-05-01T09:00", Action.DEPOSIT, paid_in)
    withdrawal = transaction(f"{withdrawn_on}T09:00", Action.WITHDRAWAL, -taken_out)
    result = isa(monkeypatch, withdrawal, deposit)
    assert (result["isa_allowance_used"], result["isa_allowance_remaining"]) == (used, remaining)
