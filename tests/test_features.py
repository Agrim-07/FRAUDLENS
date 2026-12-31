"""The features must be the same in training and in the API."""

import pandas as pd

from fraudlens.features import FEATURES, HOUR, build_features
from fraudlens.schema import LABEL, TIME


def test_columns_and_order(transactions: pd.DataFrame) -> None:
    assert tuple(build_features(transactions).columns) == FEATURES


def test_the_answer_and_raw_time_are_not_features(transactions: pd.DataFrame) -> None:
    assert LABEL not in FEATURES
    assert TIME not in FEATURES
    without_label = build_features(transactions.drop(columns=LABEL))
    pd.testing.assert_frame_equal(without_label, build_features(transactions))


def test_hour_repeats_every_day(transactions: pd.DataFrame) -> None:
    rows = transactions.head(4).assign(**{TIME: [0, 3_599, 3_600, 86_400 + 7_200]})
    assert build_features(rows)[HOUR].tolist() == [0, 0, 1, 2]


def test_input_is_not_changed(transactions: pd.DataFrame) -> None:
    before = transactions.copy()
    build_features(transactions)
    pd.testing.assert_frame_equal(transactions, before)
