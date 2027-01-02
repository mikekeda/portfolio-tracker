"""Detail, holdings and persisted feature rows must use the same valuation basis."""

import asyncio
from datetime import date, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from backend.utils.dcf import _compute_dcf_full
from backend.views import chart as chart_view
from backend.views import instrument as detail_view
from backend.views import portfolio as holdings_view
from models import (
    EarningsReport,
    FeaturesDaily,
    HoldingDaily,
    Instrument,
    InstrumentYahoo,
    PositionReview,
    SecCompanyFacts,
)
from postgres_helpers import postgres_database
from scripts.update_features import _row_from_holding


def test_shared_valuation_reaches_detail_holdings_and_features(monkeypatch):
    rates = {"USD": .75, "EUR": .9, "BRL": .15, "GBP": 1, "GBX": .01}

    async def dcf(instruments, session, **kwargs):
        return [_compute_dcf_full(i, {}, rates) for i in instruments]

    for view in (detail_view, holdings_view):
        monkeypatch.setattr(view, "get_rates", AsyncMock(return_value=rates))
        monkeypatch.setattr(view, "get_effective_betas", AsyncMock(return_value={}))
        monkeypatch.setattr(view, "get_dcf_analyses", dcf)
    monkeypatch.setattr(holdings_view, "calculate_technical_indicators_for_symbols", AsyncMock(return_value=({}, {})))

    recent = date.today() - timedelta(days=10)

    async def check():
        async with postgres_database() as factory:
            async with factory.begin() as session:
                for id_, symbol, financial_currency in [(1, "ASML", "EUR"), (2, "PBR", "BRL")]:
                    session.add(Instrument(id=id_, t212_code=symbol + "_US_EQ", yahoo_symbol=symbol,
                                           name=symbol, currency="USD",
                                           created_at=datetime(2026, 10, 12), updated_at=datetime(2026, 10, 12)))
                    await session.flush()
                    session.add(InstrumentYahoo(
                        instrument_id=id_,
                        info={"currency": "USD", "financialCurrency": financial_currency,
                              "marketCap": 1000, "currentPrice": 10, "sharesOutstanding": 100,
                              "totalDebt": 200, "totalCash": 50, "ebitda": 100, "totalRevenue": 500,
                              "enterpriseValue": 999999, "enterpriseToEbitda": 999, "priceToBook": 999,
                              "trailingPE": 3 if symbol == "ASML" else 20,
                              "pegRatio": 999, "mostRecentQuarter": 1790726400,
                              # The last results and the next: 28 October and 27 January.
                              "earningsTimestamp": 1793221200, "earningsTimestampStart": 1801083600,
                              "isEarningsDateEstimate": symbol == "ASML",
                              # ASML's sales doubled to 500, with a loss of 2,000: four times as much. PBR's is unknown.
                              "profitMargins": 0.0, "netIncomeToCommon": -2000 if symbol == "ASML" else None,
                              "revenueGrowth": 1.0, "operatingMargins": 0.2 if symbol == "ASML" else 0.0},
                        # The price of 10 is 20 times last year's EPS, and 20% yearly growth makes that a PEG of 1
                        estimates={"earnings_estimate": {
                            "0y": {"yearAgoEps": 0.5, "avg": 0.6, "currency": "USD"},
                            "+1y": {"avg": 0.72, "currency": "USD"},
                        }},
                        pes={
                            recent.isoformat(): {"stock_price": 20.0, "ttm_eps": 0.5, "pe_ratio": 40.0},
                            (recent - timedelta(days=1)).isoformat(): {"stock_price": None, "ttm_eps": None, "pe_ratio": 99.0},
                        },
                        cashflow={"2025-12-31": {"Free Cash Flow": 100}},
                        income_stmt={"2025-12-31": {"Total Revenue": 500, "Net Income": 50, "Operating Income": 100},
                                     "2024-12-31": {"Net Income": 40}},
                        # Over twelve months 15%, below Yahoo's 20%; PBR has only its year, 100 of 500.
                        quarterly_income_stmt=dict.fromkeys(
                            ("2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31") if symbol == "ASML" else (),
                            {"Operating Income": 15, "Total Revenue": 100}),
                        balance_sheet=dict.fromkeys(("2025-12-31", "2024-12-31"), {"Total Assets": 1000, "Current Liabilities": 250}),
                        **{key: {} for key in ("earnings", "recommendations", "analyst_price_targets", "splits")},
                        news=[], updated_at=datetime(2026, 10, 12),
                    ))
                    # 75 after tax on 750 of capital; the filings already have a newer year.
                    session.add(SecCompanyFacts(instrument_id=id_, cik=str(id_), facts={},
                                                roic_as_restated=[{"period_end": "2026-11-01", "roic": 31.4}]))
                    for day in [date(2026, 3, 31)] + [date(2026, 9, 30)] * (symbol == "PBR"):
                        session.add(EarningsReport(instrument_id=id_, date=day, summary="", created_at=datetime(2026, 5, 7),
                                                   updated_at=datetime(2026, 5, 7),
                                                   metrics={"investment_assessment": {"recommendation": "buy"}}))
                    session.add(HoldingDaily(instrument_id=id_, date=date.today(), quantity=1,
                                             avg_price=10, current_price=10, ppl=0, fx_ppl=0,
                                             updated_at=datetime(2026, 10, 12)))
                    for day, action in ((1, "hold"), (2, "add" if symbol == "ASML" else "hold")):
                        session.add(PositionReview(instrument_id=id_, model=f"model {day}", inputs_hash="", summary="",
                                                   created_at=datetime(2026, 10, day), payload={
                                                       "position_action": action, "thesis_status": "intact",
                                                       "signal_strength": "low", "confidence": 0.8,
                                                       "headline": f"Reason {day}"}))

            async with factory() as session:
                holdings = (await holdings_view.build_portfolio(session, show_all=True))["holdings"]
                by_symbol = {h["yahoo_symbol"]: h for h in holdings}
                for id_, symbol, expected_yield in [(1, "ASML", 12), (2, "PBR", 10)]:
                    detail = await detail_view.get_instrument(symbol, session=session)
                    holding = by_symbol[symbol]
                    assert detail["fundamentals"]["fcfYield"] == pytest.approx(expected_yield)
                    assert holding["free_cashflow_yield"] == pytest.approx(expected_yield)
                    assert holding["ps_ratio"] == detail["fundamentals"]["priceToSalesTtm"]
                    assert holding["net_debt_to_ebitda"] == detail["fundamentals"]["netDebtToEbitda"]
                    assert detail["fundamentals"]["pegRatio"] == holding["peg_ratio"] == pytest.approx(1)
                    assert detail["pe_history"] == {recent.isoformat(): 40.0}
                    # Since then the price halved to 10. PBR still earns 0.5 a share; ASML's P/E of 3 means 3.33.
                    assert detail["pe_basis_matches"] is holding["pe_basis_matches"] is (symbol == "PBR")
                    op_margin = 15 if symbol == "ASML" else 20
                    assert detail["fundamentals"]["operatingMargins"] == op_margin / 100
                    assert holding["operating_margin"] == op_margin
                    assert detail["fundamentals"]["roicYear"] == "2025-12-31"
                    assert detail["roic_yahoo_marker"] == {"period_end": "2025-12-31", "roic": 10, "source": "yahoo"}
                    margin, margin_pct, rule_of_40 = (-4, -400, 100 - 400) if symbol == "ASML" else (None, None, None)
                    assert detail["fundamentals"]["profitMargins"] == margin
                    assert (holding["profit_margins"], holding["rule_of_40_score"]) == (margin_pct, rule_of_40)
                    chart = await chart_view.get_chart_fundamentals(symbol, session=session)
                    assert chart["data"][symbol]["profit_margins"] == margin_pct
                    assert chart["data"][symbol]["peg"] == pytest.approx(1)
                    # ASML is scored on March while September's results are out; PBR's have been read.
                    unread = date(2026, 9, 30) if symbol == "ASML" else None
                    assert detail["earnings_newer_quarter"] == holding["earnings_newer_quarter"] == unread
                    # ASML's newest review says add, which nothing has confirmed yet.
                    pending, day = ("add", 1) if symbol == "ASML" else (None, 2)
                    review = detail["position_review"]
                    assert review["position_action"] == holding["review_action"] == "hold"
                    assert review["pending_action"] == holding["review_pending_action"] == pending
                    assert review["pending_at"] == (pending and "2026-10-02")
                    assert review["pending_headline"] == holding["review_pending_headline"] == (pending and "Reason 2")
                    assert review["reviewed_at"] == holding["reviewed_at"] == f"2026-10-0{day}"
                    assert review["model"] == f"model {day}"
                    for row in (detail, holding):
                        # A profit, and a better return on the same assets; the other checks lack data.
                        assert row["f_score"] == 2 and set(row["f_score_details"].values()) == {True, None}
                        assert row["f_score_years"] == ["2025-12-31", "2024-12-31"]
                    assert detail["fundamentals"]["nextEarningsDate"] == 1801083600
                    assert detail["fundamentals"]["nextEarningsDateIsEstimate"] is (symbol == "ASML")
                    assert detail["fundamentals"]["priceToBook"] is None
                    assert detail["fundamentals"]["enterpriseValue"] != 999999
                    if symbol == "PBR":
                        assert detail["dcf_price"] is None and holding["dcf_price"] is None
                        assert "currencies differ" in detail["dcf_unavailable_reason"]
                    session.add(FeaturesDaily(**_row_from_holding(holding, id_)))
                await session.commit()
                rows = (await session.scalars(select(FeaturesDaily).order_by(FeaturesDaily.instrument_id))).all()
                assert rows[0].peg == rows[1].peg == pytest.approx(1)
                assert rows[0].fcf_yield == pytest.approx(12)
                assert rows[1].fcf_yield == pytest.approx(10)
                assert rows[1].dcf_price is None
                assert "currencies differ" in rows[1].extras["dcf_unavailable_reason"]
                assert rows[0].extras["valuation_issues"] == {}
                assert rows[1].extras["valuation_issues"] == {}

    asyncio.run(check())
