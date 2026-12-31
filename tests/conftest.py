"""Shared test data. Small and synthetic, so the whole suite runs in seconds."""

from pathlib import Path

import pandas as pd
import pytest

from fraudlens.synthetic import make_transactions


@pytest.fixture(scope="session")
def transactions() -> pd.DataFrame:
    return make_transactions(rows=6_000, fraud_rate=0.03, seed=11)


@pytest.fixture
def transactions_file(tmp_path: Path, transactions: pd.DataFrame) -> Path:
    path = tmp_path / "transactions.csv"
    transactions.to_csv(path, index=False)
    return path
