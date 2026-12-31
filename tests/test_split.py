"""The split must never let the future leak into training."""

import pandas as pd
import pytest

from fraudlens.errors import DataError
from fraudlens.schema import LABEL, TIME
from fraudlens.split import SplitRatios, split_by_time


def test_parts_follow_each_other_in_time(transactions: pd.DataFrame) -> None:
    split = split_by_time(transactions)
    assert split.train[TIME].max() < split.validation[TIME].min()
    assert split.validation[TIME].max() < split.test[TIME].min()


def test_every_row_is_used_once(transactions: pd.DataFrame) -> None:
    joined = pd.concat(split_by_time(transactions).parts().values())
    pd.testing.assert_frame_equal(joined, transactions)


def test_sizes_are_close_to_the_ratios(transactions: pd.DataFrame) -> None:
    split = split_by_time(transactions, SplitRatios(train=0.5, validation=0.3))
    assert len(split.train) / len(transactions) == pytest.approx(0.5, abs=0.01)
    assert len(split.validation) / len(transactions) == pytest.approx(0.3, abs=0.01)


def test_payments_of_one_second_stay_together() -> None:
    table = pd.DataFrame({TIME: [0, 1, 2, 2, 2, 2, 2, 3, 4, 5], LABEL: [0, 1] * 5})
    split = split_by_time(table, SplitRatios(train=0.5, validation=0.3))
    assert split.train[TIME].tolist() == [0, 1]
    assert split.validation[TIME].tolist() == [2, 2, 2, 2, 2, 3]


def test_unsorted_rows_are_refused(transactions: pd.DataFrame) -> None:
    with pytest.raises(DataError, match="sorted by time"):
        split_by_time(transactions.iloc[::-1])


def test_a_part_without_fraud_is_refused(transactions: pd.DataFrame) -> None:
    only_early_fraud = transactions.copy()
    only_early_fraud.loc[4_000:, LABEL] = 0
    with pytest.raises(DataError, match="needs both genuine and fraud rows"):
        split_by_time(only_early_fraud)


@pytest.mark.parametrize(("train", "validation"), [(0, 0.2), (0.6, 0), (0.8, 0.2), (0.9, 0.3)])
def test_impossible_ratios(train: float, validation: float) -> None:
    with pytest.raises(ValueError, match="leave room"):
        SplitRatios(train, validation)
