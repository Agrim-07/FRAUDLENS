"""The training run: fit every candidate, choose one, judge it once on unseen data.

Each part of the data has one job. Train: fit the models. Validation: choose the model and
the threshold. Test: used a single time at the end, so its result is not flattering.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from fraudlens.candidates import CANDIDATES, Candidate
from fraudlens.costs import CostPolicy, ThresholdCurve, threshold_curve
from fraudlens.evaluation import Metrics, evaluate, pr_auc
from fraudlens.features import build_features
from fraudlens.reference import ReferenceProfile
from fraudlens.schema import AMOUNT, LABEL
from fraudlens.split import TimeSplit


@dataclass(frozen=True)
class TrainingResult:
    name: str
    model: Pipeline
    threshold: float
    policy: CostPolicy
    validation_pr_auc: dict[str, float]  # every candidate, so the choice can be checked
    test_metrics: Metrics
    validation_curve: ThresholdCurve
    test_curve: ThresholdCurve
    reference: ReferenceProfile


@dataclass(frozen=True)
class _Fitted:
    name: str
    model: Pipeline
    validation_scores: np.ndarray
    validation_pr_auc: float


def score(model: Pipeline, transactions: pd.DataFrame) -> np.ndarray:
    """Fraud score between 0 and 1 for each row. It ranks payments; it is not a probability."""
    scores: np.ndarray = model.predict_proba(build_features(transactions))[:, 1]
    return scores


def train(
    split: TimeSplit, policy: CostPolicy, candidates: Sequence[Candidate] = CANDIDATES
) -> TrainingResult:
    fitted = [_fit(candidate, split) for candidate in candidates]
    best = max(fitted, key=lambda entry: entry.validation_pr_auc)
    validation_curve = _curve(split.validation, best.validation_scores)
    threshold = validation_curve.cheapest_threshold(policy)

    test_scores = score(best.model, split.test)
    genuine = split.train[split.train[LABEL] == 0]
    return TrainingResult(
        name=best.name,
        model=best.model,
        threshold=threshold,
        policy=policy,
        validation_pr_auc={entry.name: entry.validation_pr_auc for entry in fitted},
        test_metrics=evaluate(
            split.test[LABEL].to_numpy(),
            test_scores,
            split.test[AMOUNT].to_numpy(),
            threshold,
            policy,
        ),
        validation_curve=validation_curve,
        test_curve=_curve(split.test, test_scores),
        reference=ReferenceProfile.from_genuine(build_features(genuine)),
    )


def _fit(candidate: Candidate, split: TimeSplit) -> _Fitted:
    model = candidate.build()
    model.fit(build_features(split.train), split.train[LABEL])
    scores = score(model, split.validation)
    return _Fitted(
        candidate.name, model, scores, pr_auc(split.validation[LABEL].to_numpy(), scores)
    )


def _curve(part: pd.DataFrame, scores: np.ndarray) -> ThresholdCurve:
    return threshold_curve(part[LABEL].to_numpy(), scores, part[AMOUNT].to_numpy())
