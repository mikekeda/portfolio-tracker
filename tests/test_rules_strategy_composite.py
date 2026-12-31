"""The agent's ranking score: how far each stock is from the average, in standard deviations."""

import pandas as pd
import pytest

from backend.agent.rules_strategy import composite_score


def test_one_enormous_loss_does_not_flatten_the_rule_of_40_of_the_others():
    # Counted as -250, the last two make the average -76 and the standard deviation 159.5.
    features = pd.DataFrame({"rule_of_40": [60, 40, 20, -300, -8000]}, index=list("ABCDE"))
    scores = composite_score(features)
    assert scores["A"] == pytest.approx((60 + 76) / 159.47, abs=0.001)
    assert scores["D"] == scores["E"] == pytest.approx((-250 + 76) / 159.47, abs=0.001)


def test_other_figures_have_no_floor():
    # Average 0, standard deviation 300.
    features = pd.DataFrame({"roic": [300, 0, -300]}, index=list("ABC"))
    assert composite_score(features).tolist() == pytest.approx([1, 0, -1])
