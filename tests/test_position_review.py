"""What the AI review is told about a holding."""

from types import SimpleNamespace

from backend.utils.position_review import build_context


def test_the_review_gets_the_pages_margin_and_the_currency_of_insider_trades():
    # Yahoo quotes London stocks in pence but their insiders' trades in pounds.
    yahoo = SimpleNamespace(info={"currency": "GBp", "operatingMargins": 0.508}, pes=None)
    instrument = SimpleNamespace(yahoo=yahoo, yahoo_symbol="BAB.L", name="Babcock", tags=[], earnings_reports=[])
    holding = {"operating_margin": 42.4, "insider_net_value_90d": -5_000, "thesis_rule_eval": {}}
    context = build_context(holding=holding, instrument=instrument, thesis=None, macro=None)
    assert context["fundamentals"]["operating_margin_pct"] == 42.4
    assert context["sentiment"]["insider_net_value_90d"] == -5_000
    assert context["sentiment"]["insider_net_value_currency"] == "GBP"
