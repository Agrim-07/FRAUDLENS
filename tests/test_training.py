"""The whole training run on small synthetic data."""

import numpy as np
import pandas as pd
import pytest

from fraudlens.candidates import CANDIDATES
from fraudlens.costs import CostPolicy, threshold_curve
from fraudlens.schema import AMOUNT, LABEL
from fraudlens.split import TimeSplit, split_by_time
from fraudlens.training import TrainingResult, score, train


def test_the_best_validation_score_wins(trained: TrainingResult) -> None:
    assert set(trained.validation_pr_auc) == {candidate.name for candidate in CANDIDATES}
    best = max(trained.validation_pr_auc.values())
    assert trained.validation_pr_auc[trained.name] == best


def test_the_model_learned_something(trained: TrainingResult, split: TimeSplit) -> None:
    fraud_rate = split.test[LABEL].mean()
    assert trained.test_metrics.pr_auc > 5 * fraud_rate
    assert trained.test_metrics.cost < trained.test_metrics.cost_without_model


def test_the_threshold_comes_from_validation(trained: TrainingResult, split: TimeSplit) -> None:
    part = split.validation
    curve = threshold_curve(
        part[LABEL].to_numpy(), score(trained.model, part), part[AMOUNT].to_numpy()
    )
    assert trained.threshold == curve.cheapest_threshold(trained.policy)


def test_the_test_part_changes_neither_model_nor_threshold(split: TimeSplit) -> None:
    changed = split.test.assign(**{LABEL: 1 - split.test[LABEL]})
    logistic = CANDIDATES[:1]
    first = train(split, CostPolicy(), logistic)
    second = train(TimeSplit(split.train, split.validation, changed), CostPolicy(), logistic)
    assert first.threshold == second.threshold
    np.testing.assert_array_equal(score(first.model, split.test), score(second.model, split.test))


def test_training_is_repeatable(split: TimeSplit, trained: TrainingResult) -> None:
    again = train(split, CostPolicy())
    assert again.validation_pr_auc == pytest.approx(trained.validation_pr_auc)
    assert again.threshold == pytest.approx(trained.threshold)


def test_scores_stay_between_0_and_1(trained: TrainingResult, transactions: pd.DataFrame) -> None:
    scores = score(trained.model, transactions)
    assert scores.min() >= 0
    assert scores.max() <= 1


def test_split_fixture_matches_the_data(split: TimeSplit, transactions: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(split.test, split_by_time(transactions).test)
