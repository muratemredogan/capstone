import numpy as np
import pytest
from dss.decision import Issue, rank_lexicographic, rank_weighted_sum, safety_inversions, weight_stability, CRITERIA, DEFAULT_WEIGHTS
from dss.ahp import ahp_weights


def ludi_issues():
    return [Issue("I1", "Walkway", True, 0, 3, 5, 5, 2), Issue("I2", "Crusher", False, 2, 4, 4, 2, 3),
            Issue("I3", "Cyanide", False, 30, 3, 4, 2, 2)]


def test_safety_item_first_for_any_weights():
    rng = np.random.default_rng(1)
    for _ in range(500):
        w = dict(zip(CRITERIA, rng.dirichlet(np.ones(5))))
        order = [r["id"] for r in rank_lexicographic(ludi_issues(), w)]
        assert order[0] == "I1" and safety_inversions(order, ludi_issues()) == 0


def test_default_order_matches_case_answer():
    assert [r["id"] for r in rank_lexicographic(ludi_issues(), DEFAULT_WEIGHTS)] == ["I1", "I2", "I3"]


def test_weighted_sum_can_invert_safety():
    issues = [Issue("S", "minor exposure", True, 60, 1, 2, 2, 5), Issue("P", "major production loss", False, 0, 5, 5, 4, 1)]
    order = rank_weighted_sum(issues, DEFAULT_WEIGHTS, safety_weight=0.2)
    assert order[0] == "P" and safety_inversions(order, issues) == 1
    assert [r["id"] for r in rank_lexicographic(issues)][0] == "S"


def test_weight_stability_bounds():
    s = weight_stability(ludi_issues(), DEFAULT_WEIGHTS, n=200)
    assert 0.0 <= s <= 1.0


def test_ahp_consistent_and_inconsistent():
    consistent = [[1, 2, 4], [1/2, 1, 2], [1/4, 1/2, 1]]
    r = ahp_weights(consistent)
    assert r["CR"] == pytest.approx(0, abs=1e-9) and r["weights"] == pytest.approx([4/7, 2/7, 1/7], abs=1e-6)
    bad = [[1, 9, 1/9], [1/9, 1, 9], [9, 1/9, 1]]
    assert ahp_weights(bad)["CR"] > 0.10
    with pytest.raises(ValueError):
        ahp_weights([[1, 2], [2, 1]])
