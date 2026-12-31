"""A decision must agree with the model and its threshold."""

from pathlib import Path

import pandas as pd
import pytest

from fraudlens.artifact import load_model, save_model
from fraudlens.data import Dataset
from fraudlens.scorer import FraudScorer
from fraudlens.split import TimeSplit
from fraudlens.training import TrainingResult, score


@pytest.fixture
def scorer(tmp_path: Path, trained: TrainingResult, transactions: pd.DataFrame) -> FraudScorer:
    folder = save_model(trained, Dataset(transactions, "cd" * 32, 0), "synthetic", tmp_path)
    return FraudScorer(load_model(folder))


def test_decisions_equal_the_model(
    scorer: FraudScorer, trained: TrainingResult, split: TimeSplit
) -> None:
    rows = split.test.head(30)
    expected = score(trained.model, rows)
    for position, value in enumerate(expected):
        decision = scorer.decide(rows.iloc[[position]])
        assert decision.score == pytest.approx(value)
        assert decision.flagged == (value >= trained.threshold)
        assert len(decision.reasons) <= 3


def test_a_flag_always_has_a_reason(
    scorer: FraudScorer, trained: TrainingResult, split: TimeSplit
) -> None:
    most_suspicious = int(score(trained.model, split.test).argmax())
    decision = scorer.decide(split.test.iloc[[most_suspicious]])
    assert decision.flagged
    assert decision.reasons


def test_only_one_row_at_a_time(scorer: FraudScorer, transactions: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Exactly one"):
        scorer.decide(transactions.head(2))
