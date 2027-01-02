"""What the AI review is told about a holding, when it is asked again, and which answer counts."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.utils import position_review as review
from backend.utils.position_review import build_context, hash_context, macro_regime
from backend.utils.review_history import settled_review

CALM = {"fear_greed": "neutral", "vix_elevated": False}
RULES = {"buy_rules_met": [], "sell_rules_met": [], "allocation_status": "in_band"}
HOLDING = {
    "operating_margin": 42.4,
    "insider_net_value_90d": -5_000,
    "thesis_rule_eval": RULES,
    "roic": 28.5,
    "roic_ttm": 30.1,
    "roic_ttm_trend": 3.1,
    "roic_3y_min": 22.1,
    "gross_margin_trend_4q": -0.4,
    "operating_margin_trend_4q": 1.2,
    "revenue_growth_4q_avg": 15.0,
    "market_value": 900.0,
    "market_cap": 1_000.0,
    "total_revenue": 500.0,
    "free_cashflow_yield": 4.0,
}


def context(regime=CALM, tags=(), **changes):
    # Yahoo quotes London stocks in pence but their insiders' trades in pounds.
    yahoo = SimpleNamespace(info={"currency": "GBp", "operatingMargins": 0.508}, pes=None)
    instrument = SimpleNamespace(
        yahoo=yahoo, yahoo_symbol="BAB.L", name="Babcock", tags=list(tags), earnings_reports=[]
    )
    return build_context(holding=HOLDING | changes, instrument=instrument, thesis=None, macro=None, regime=regime)


def test_the_review_gets_the_pages_margin_and_the_currency_of_insider_trades():
    told = context()
    assert told["fundamentals"]["operating_margin_pct"] == 42.4
    assert told["sentiment"]["insider_net_value_90d"] == -5_000
    assert told["sentiment"]["insider_net_value_currency"] == "GBP"


def test_the_review_gets_the_direction_of_returns_and_margins():
    assert context()["trends"] == {
        "roic_ttm_pct": 30.1,
        "roic_ttm_change_pts": 3.1,
        "roic_3y_min_pct": 22.1,
        "gross_margin_change_pts": -0.4,
        "operating_margin_change_pts": 1.2,
        "revenue_growth_4q_avg_pct": 15.0,
    }


def test_a_price_move_does_not_ask_for_a_new_review():
    # Change every figure the hash leaves out: one of them was once left out under a name the context doesn't use.
    moved = context(free_cashflow_yield=3.1, market_cap=1_300.0, market_value=1_170.0, total_revenue=510.0, rsi=71)
    assert moved["fundamentals"]["free_cashflow_yield_pct"] == 3.1
    assert hash_context(moved) == hash_context(context())


@pytest.mark.parametrize(
    "change",
    [
        {"roic": 21.0},
        {"roic_ttm_trend": -3.1},
        {"operating_margin_trend_4q": -2.0},
        {"thesis_rule_eval": RULES | {"allocation_status": "above_max"}},
        {"tags": ["speculative"]},
        {"regime": {"fear_greed": "fear", "vix_elevated": False}},
    ],
)
def test_a_real_change_asks_for_a_new_review(change):
    assert hash_context(context(**change)) != hash_context(context())


@pytest.mark.parametrize(
    "fear_greed, expected",
    [
        ([40], "fear"),
        ([41], "neutral"),
        ([40, 47, 50], "fear"),
        ([40, 51], "neutral"),
        ([40, 51, 41], "neutral"),
        ([60], "greed"),
        ([60, 50], "greed"),
        ([60, 49], "neutral"),
        ([45, 60, 40], "fear"),
        ([39, None], "fear"),
        ([None], None),
    ],
)
def test_fear_and_greed_end_only_past_the_buffer(fear_greed, expected):
    assert macro_regime((value, None) for value in fear_greed) == {"fear_greed": expected, "vix_elevated": None}


@pytest.mark.parametrize(
    "vix, expected",
    [([24.9], False), ([25], True), ([25, 20], True), ([25, 19.9], False), ([25, 19.9, 24], False), ([26, None], True)],
)
def test_high_volatility_ends_only_past_the_buffer(vix, expected):
    assert macro_regime((None, value) for value in vix)["vix_elevated"] is expected


PAYLOAD = {
    "position_action": "hold",
    "signal_strength": "low",
    "thesis_status": "intact",
    "confidence": 0.8,
    "quality_trajectory": dict.fromkeys(("roic_trend", "margin_trend", "revenue_growth_trend"), "stable")
    | {"notes": ""},
    "valuation_context": {"pe_vs_history": "fair", "dcf_note": "", "notes": ""},
    "time_horizon_alignment": {"fits_horizon": True, "notes": ""},
    "rationale": "Steady.",
    "headline": "Hold",
}


def ask(monkeypatch, *answers, model_version=None):
    client = Mock()
    client.models.generate_content.side_effect = [
        SimpleNamespace(text=text, model_version=model_version) for text in answers
    ]
    monkeypatch.setattr(review, "GEMINI_API_KEY", "test")
    monkeypatch.setattr(review, "_get_genai_client", lambda: client)
    return review.generate_assessment(context(), ticker="BAB.L"), client.models.generate_content.call_args_list


@pytest.mark.parametrize("answered", ["gemini-3.6-flash-001", None])
def test_a_review_names_the_model_that_answered_and_its_prompt(monkeypatch, answered):
    answer, calls = ask(monkeypatch, json.dumps(PAYLOAD), model_version=answered)
    assert answer["model"] == (answered or review.GEMINI_MODEL)
    assert answer["prompt_version"] == review._CONTEXT_VERSION
    assert calls[0].kwargs["model"] == review.GEMINI_MODEL
    assert "temperature" not in calls[0].kwargs["config"]


def test_a_broken_answer_is_asked_for_once_more(monkeypatch):
    answer, calls = ask(monkeypatch, '{"position_action": "ho', json.dumps(PAYLOAD))
    assert answer["position_action"] == "hold" and len(calls) == 2
    answer, calls = ask(monkeypatch, "{", "{")
    assert answer is None and len(calls) == 2


@pytest.mark.parametrize(
    "actions, shown, waiting",  # oldest first
    [
        ("hold", "hold", False),
        ("hold add", "hold", True),
        ("hold add add", "add", False),
        ("hold hold add hold", "hold", False),
        ("hold hold add trim", "hold", True),
        ("add add hold add hold", "add", True),
        ("hold add hold add", "hold", True),  # never two in a row
    ],
)
def test_a_new_action_counts_once_two_reviews_agree(actions, shown, waiting):
    newest_first = [SimpleNamespace(payload={"position_action": action}) for action in reversed(actions.split())]
    review_shown, unconfirmed = settled_review(newest_first)
    # Of the reviews with the confirmed action, the newest one.
    assert review_shown is next(stored for stored in newest_first if stored.payload["position_action"] == shown)
    assert unconfirmed is (newest_first[0] if waiting else None)
