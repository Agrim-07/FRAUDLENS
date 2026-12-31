"""Splitting by time: learn from the past, judge on the future.

A random split would let the model train on payments made *after* the ones it is tested on,
which can never happen in real use and makes the result look better than it is.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraudlens.errors import DataError
from fraudlens.schema import LABEL, TIME


@dataclass(frozen=True)
class SplitRatios:
    """Shares of the rows used for training and validation. The rest is the test part."""

    train: float = 0.6
    validation: float = 0.2

    def __post_init__(self) -> None:
        if self.train <= 0 or self.validation <= 0 or self.train + self.validation >= 1:
            raise ValueError("train and validation must be positive and leave room for a test part")


@dataclass(frozen=True)
class TimeSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def parts(self) -> dict[str, pd.DataFrame]:
        return {"train": self.train, "validation": self.validation, "test": self.test}


DEFAULT_RATIOS = SplitRatios()


def split_by_time(transactions: pd.DataFrame, ratios: SplitRatios = DEFAULT_RATIOS) -> TimeSplit:
    """Cut time-sorted transactions into train, validation and test, oldest first."""
    times = transactions[TIME].to_numpy()
    if np.any(np.diff(times) < 0):
        raise DataError("Transactions must be sorted by time before they are split")

    train_end = _cut_between_moments(times, ratios.train)
    validation_end = _cut_between_moments(times, ratios.train + ratios.validation)
    split = TimeSplit(
        train=transactions.iloc[:train_end],
        validation=transactions.iloc[train_end:validation_end],
        test=transactions.iloc[validation_end:],
    )
    for name, part in split.parts().items():
        if part[LABEL].nunique() < 2:
            raise DataError(f"The {name} part needs both genuine and fraud rows; use more data")
    return split


def _cut_between_moments(times: np.ndarray, share: float) -> int:
    """Row number of the cut, moved so that payments of the same second stay together."""
    wanted = min(int(len(times) * share), len(times) - 1)
    return int(np.searchsorted(times, times[wanted], side="left"))
