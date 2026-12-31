"""Loading must refuse every kind of bad file with a clear message."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudlens.data import check_transactions, load_dataset, sha256_of_file
from fraudlens.errors import DataError
from fraudlens.schema import ALL_COLUMNS, AMOUNT, LABEL, TIME


def test_load_keeps_every_clean_row(transactions_file: Path, transactions: pd.DataFrame) -> None:
    dataset = load_dataset(transactions_file)
    assert len(dataset.transactions) == len(transactions)
    assert dataset.fraud_count == transactions[LABEL].sum()
    assert tuple(dataset.transactions.columns) == ALL_COLUMNS


def test_load_removes_exact_copies(tmp_path: Path, transactions: pd.DataFrame) -> None:
    path = tmp_path / "copies.csv"
    pd.concat([transactions, transactions.head(5)]).to_csv(path, index=False)
    dataset = load_dataset(path)
    assert dataset.duplicates_removed == 5
    assert len(dataset.transactions) == len(transactions)


def test_load_sorts_by_time(tmp_path: Path, transactions: pd.DataFrame) -> None:
    path = tmp_path / "shuffled.csv"
    transactions.sample(frac=1, random_state=1).to_csv(path, index=False)
    assert load_dataset(path).transactions[TIME].is_monotonic_increasing


def test_hash_matches_hashlib_and_changes_with_one_byte(tmp_path: Path) -> None:
    path = tmp_path / "file.bin"
    path.write_bytes(b"a" * 3_000_000)
    first = sha256_of_file(path)
    assert first == hashlib.sha256(b"a" * 3_000_000).hexdigest()
    path.write_bytes(b"a" * 2_999_999 + b"b")
    assert sha256_of_file(path) != first


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="File not found"):
        load_dataset(tmp_path / "nothing.csv")


def test_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(DataError, match="not a readable CSV"):
        load_dataset(path)


def test_missing_column_is_named(transactions: pd.DataFrame) -> None:
    with pytest.raises(DataError, match="Missing columns: V14"):
        check_transactions(transactions.drop(columns="V14"))


def test_header_without_rows(transactions: pd.DataFrame) -> None:
    with pytest.raises(DataError, match="no transactions"):
        check_transactions(transactions.head(0))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("V3", np.nan, "Empty or infinite values in: V3"),
        ("V3", np.inf, "Empty or infinite values in: V3"),
        (AMOUNT, -1.0, "Amount must not be negative"),
        (TIME, -1.0, "Time must not be negative"),
        (LABEL, 2, "Class must be 0"),
        (LABEL, 0.5, "Class must be 0"),
    ],
)
def test_bad_value(transactions: pd.DataFrame, column: str, value: float, message: str) -> None:
    broken = transactions.astype(float)
    broken.loc[3, column] = value
    with pytest.raises(DataError, match=message):
        check_transactions(broken)


def test_text_in_a_number_column(transactions: pd.DataFrame) -> None:
    broken = transactions.astype({"V1": object})
    broken.loc[0, "V1"] = "hello"
    with pytest.raises(DataError, match="text instead of numbers"):
        check_transactions(broken)
