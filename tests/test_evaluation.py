"""Metrics on tiny examples that can be checked by hand."""

import numpy as np
import pytest

from fraudlens.costs import NEVER_FLAG, CostPolicy
from fraudlens.evaluation import evaluate, pr_auc, pr_auc_interval

LABELS = np.array([1, 0, 1, 0, 0])
SCORES = np.array([0.9, 0.8, 0.4, 0.3, 0.1])
AMOUNTS = np.array([100.0, 20.0, 50.0, 30.0, 10.0])
POLICY = CostPolicy(false_alarm=5, missed_fraud_fee=15)


def test_metrics_by_hand() -> None:
    metrics = evaluate(LABELS, SCORES, AMOUNTS, threshold=0.5, policy=POLICY)
    assert (metrics.caught, metrics.missed) == (1, 1)
    assert (metrics.false_alarms, metrics.genuine_passed) == (1, 2)
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.cost == 5 + 50 + 15
    assert metrics.cost_without_model == 150 + 2 * 15


def test_flagging_nothing_does_not_divide_by_zero() -> None:
    metrics = evaluate(LABELS, SCORES, AMOUNTS, NEVER_FLAG, POLICY)
    assert (metrics.precision, metrics.recall) == (0, 0)
    assert metrics.cost == metrics.cost_without_model


def test_pr_auc_of_perfect_and_random_scores() -> None:
    labels = np.array([0] * 990 + [1] * 10)
    assert pr_auc(labels, labels.astype(float)) == 1
    random_scores = np.random.default_rng(1).random(1_000)
    assert pr_auc(labels, random_scores) < 0.05  # about the fraud rate, not 0.5


def test_interval_surrounds_the_value_and_is_repeatable() -> None:
    rng = np.random.default_rng(2)
    labels = (rng.random(2_000) < 0.05).astype(int)
    scores = rng.random(2_000) + labels * 0.4
    low, high = pr_auc_interval(labels, scores)
    assert low < pr_auc(labels, scores) < high
    assert (low, high) == pytest.approx(pr_auc_interval(labels, scores))
