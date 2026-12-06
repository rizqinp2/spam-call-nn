import numpy as np
import pytest
from spam_call_nn.decision import Decision, ThresholdPolicy


def test_bands_are_ordered_and_inclusive_at_lower_bound():
    policy = ThresholdPolicy(block=0.8, review=0.3)
    assert policy.decide(0.95) is Decision.BLOCK
    assert policy.decide(0.8) is Decision.BLOCK
    assert policy.decide(0.79) is Decision.REVIEW
    assert policy.decide(0.3) is Decision.REVIEW
    assert policy.decide(0.29) is Decision.ALLOW


def test_decide_many_and_counts_cover_every_band():
    policy = ThresholdPolicy(block=0.8, review=0.3)
    probabilities = np.array([0.9, 0.5, 0.05, 0.85, 0.31])
    assert list(policy.decide_many(probabilities)) == [
        "BLOCK",
        "REVIEW",
        "ALLOW",
        "BLOCK",
        "REVIEW",
    ]
    assert policy.counts(probabilities) == {"BLOCK": 2, "REVIEW": 2, "ALLOW": 1}


def test_policy_reads_structured_thresholds_from_card():
    policy = ThresholdPolicy.from_model_card({"thresholds": {"block": 0.7, "review": 0.2}})
    assert (policy.block, policy.review) == (0.7, 0.2)


def test_legacy_card_yields_empty_review_band():
    policy = ThresholdPolicy.from_model_card({"decision_threshold": 0.6})
    assert policy.block == policy.review == 0.6
    assert policy.decide(0.6) is Decision.BLOCK
    assert policy.decide(0.59) is Decision.ALLOW


def test_inverted_thresholds_are_rejected():
    with pytest.raises(ValueError):
        ThresholdPolicy(block=0.3, review=0.8)
