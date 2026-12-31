"""Shared test data. Small and synthetic, so the whole suite runs in seconds."""

from pathlib import Path

import pandas as pd
import pytest

from fraudlens.costs import CostPolicy
from fraudlens.split import TimeSplit, split_by_time
from fraudlens.synthetic import make_transactions
from fraudlens.training import TrainingResult, train


@pytest.fixture(scope="session")
def transactions() -> pd.DataFrame:
    return make_transactions(rows=6_000, fraud_rate=0.03, seed=11)


@pytest.fixture
def transactions_file(tmp_path: Path, transactions: pd.DataFrame) -> Path:
    path = tmp_path / "transactions.csv"
    transactions.to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def split(transactions: pd.DataFrame) -> TimeSplit:
    return split_by_time(transactions)


@pytest.fixture(scope="session")
def trained(split: TimeSplit) -> TrainingResult:
    return train(split, CostPolicy())
