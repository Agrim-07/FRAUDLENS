"""Measuring a model honestly when only a few payments in a thousand are fraud.

Accuracy is left out on purpose: "never fraud" is about 99.8% accurate and catches nothing.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score

from fraudlens.costs import CostPolicy, ThresholdCurve, threshold_curve

BOOTSTRAP_ROUNDS = 300
BOOTSTRAP_SEED = 7


@dataclass(frozen=True)
class Metrics:
    """The result of one model on one part of the data at one threshold."""

    pr_auc: float
    pr_auc_low: float
    pr_auc_high: float
    precision: float
    recall: float
    caught: int
    missed: int
    false_alarms: int
    genuine_passed: int
    cost: float
    cost_without_model: float


def pr_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the precision-recall curve (average precision)."""
    return float(average_precision_score(labels, scores))


def pr_auc_interval(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval. With few frauds one lucky catch moves the score a lot."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    fraud, genuine = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    results = []
    for _ in range(BOOTSTRAP_ROUNDS):
        # Frauds and genuine rows are drawn apart, so no round ends up without a fraud.
        rows = np.concatenate([rng.choice(fraud, len(fraud)), rng.choice(genuine, len(genuine))])
        results.append(pr_auc(labels[rows], scores[rows]))
    low, high = np.percentile(results, [2.5, 97.5])
    return float(low), float(high)


def evaluate(
    labels: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    policy: CostPolicy,
) -> Metrics:
    """Every number of the report for a threshold that was already chosen elsewhere."""
    curve = threshold_curve(labels, scores, amounts)
    at = curve.position_of(threshold)
    low, high = pr_auc_interval(labels, scores)
    caught, false_alarms = int(curve.caught[at]), int(curve.false_alarms[at])
    costs = curve.costs(policy)
    return Metrics(
        pr_auc=pr_auc(labels, scores),
        pr_auc_low=low,
        pr_auc_high=high,
        precision=_ratio(caught, caught + false_alarms),
        recall=_ratio(caught, curve.fraud_total),
        caught=caught,
        missed=curve.fraud_total - caught,
        false_alarms=false_alarms,
        genuine_passed=_genuine_total(curve) - false_alarms,
        cost=float(costs[at]),
        cost_without_model=float(costs[0]),
    )


def _genuine_total(curve: ThresholdCurve) -> int:
    return curve.row_total - curve.fraud_total


def _ratio(part: int, whole: int) -> float:
    """0 when nothing was flagged, so the report shows a number instead of crashing."""
    return part / whole if whole else 0.0
