"""The threshold logic is checked against slow, obvious counting."""

import numpy as np
import pytest

from fraudlens.costs import NEVER_FLAG, CostPolicy, threshold_curve

LABELS = np.array([1, 0, 1, 0, 0])
SCORES = np.array([0.9, 0.8, 0.4, 0.4, 0.1])
AMOUNTS = np.array([100.0, 20.0, 50.0, 30.0, 10.0])


def test_curve_by_hand() -> None:
    curve = threshold_curve(LABELS, SCORES, AMOUNTS)
    assert curve.thresholds.tolist() == [NEVER_FLAG, 0.9, 0.8, 0.4, 0.1]
    assert curve.caught.tolist() == [0, 1, 1, 2, 2]
    assert curve.false_alarms.tolist() == [0, 0, 1, 2, 3]
    assert curve.missed_amount.tolist() == [150, 50, 50, 0, 0]


def test_curve_equals_brute_force() -> None:
    rng = np.random.default_rng(5)
    labels = rng.integers(0, 2, 400)
    scores = np.round(rng.random(400), 2)  # rounding makes many equal scores
    amounts = rng.random(400) * 100
    curve = threshold_curve(labels, scores, amounts)
    for index, threshold in enumerate(curve.thresholds):
        flagged = scores >= threshold
        assert curve.caught[index] == np.sum(flagged & (labels == 1))
        assert curve.false_alarms[index] == np.sum(flagged & (labels == 0))
        expected = amounts[~flagged & (labels == 1)].sum()
        assert curve.missed_amount[index] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    ("false_alarm", "expected"),
    [(1, 0.4), (40, 0.9), (1_000, 0.9)],
)
def test_expensive_false_alarms_raise_the_threshold(false_alarm: float, expected: float) -> None:
    curve = threshold_curve(LABELS, SCORES, AMOUNTS)
    assert curve.cheapest_threshold(CostPolicy(false_alarm, missed_fraud_fee=0)) == expected


def test_a_useless_model_flags_nothing() -> None:
    curve = threshold_curve(np.array([0, 0, 1]), np.array([0.9, 0.8, 0.1]), np.array([1.0, 1, 1]))
    policy = CostPolicy(false_alarm=100, missed_fraud_fee=0)
    assert curve.cheapest_threshold(policy) == NEVER_FLAG


@pytest.mark.parametrize(
    ("threshold", "caught"), [(NEVER_FLAG, 0), (0.95, 0), (0.9, 1), (0.5, 1), (0.4, 2), (0, 2)]
)
def test_position_of_any_threshold(threshold: float, caught: int) -> None:
    curve = threshold_curve(LABELS, SCORES, AMOUNTS)
    assert curve.caught[curve.position_of(threshold)] == caught


def test_negative_costs_are_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        CostPolicy(false_alarm=-1)


def test_different_lengths_are_refused() -> None:
    with pytest.raises(ValueError, match="same length"):
        threshold_curve(LABELS, SCORES[:-1], AMOUNTS)


@pytest.mark.parametrize(("false_alarm", "fee"), [(0, 0), (1, 0), (5, 15), (60, 2), (900, 0)])
def test_the_summary_keeps_the_cheapest_point(false_alarm: float, fee: float) -> None:
    rng = np.random.default_rng(8)
    labels = (rng.random(5_000) < 0.02).astype(int)
    scores = rng.random(5_000) + labels * 0.5
    curve = threshold_curve(labels, scores, rng.random(5_000) * 200)
    policy = CostPolicy(false_alarm, fee)
    points = curve.summary(threshold_in_use=0.5)
    costs = [
        point["missed_amount"]
        + (curve.fraud_total - point["caught"]) * fee
        + point["false_alarms"] * false_alarm
        for point in points
    ]
    assert min(costs) == pytest.approx(curve.costs(policy).min(), abs=0.01)
    assert len(points) < 300
    assert points[0]["caught"] == 0
    assert points[-1]["caught"] == curve.fraud_total


def test_the_summary_keeps_the_threshold_in_use() -> None:
    rng = np.random.default_rng(3)
    labels = (rng.random(5_000) < 0.01).astype(int)
    scores = rng.random(5_000)
    curve = threshold_curve(labels, scores, np.ones(5_000))
    for threshold in (0.2, 0.61, 0.987):
        shown = [p for p in curve.summary(threshold) if p["threshold"] >= threshold][-1]
        assert shown["false_alarms"] == np.sum((scores >= threshold) & (labels == 0))
