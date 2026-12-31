"""Loading and checking the transaction file.

Bad data is refused here, once, so that no later step has to check it again.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fraudlens.errors import DataError
from fraudlens.schema import ALL_COLUMNS, AMOUNT, LABEL, TIME

HASH_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class Dataset:
    """Checked transactions, sorted by time, and the fingerprint of the file they came from."""

    transactions: pd.DataFrame
    sha256: str
    duplicates_removed: int

    @property
    def fraud_count(self) -> int:
        return int(self.transactions[LABEL].sum())


def sha256_of_file(path: Path) -> str:
    """Hash a file piece by piece, so a large file never has to fit in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset(path: Path) -> Dataset:
    """Read, check, de-duplicate and sort a transaction file."""
    if not path.is_file():
        raise DataError(f"File not found: {path}")
    try:
        raw = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise DataError(f"{path} is not a readable CSV file: {error}") from error

    checked = check_transactions(raw)
    # An exact copy in both the training and the test part would let the model
    # "recognise" a row instead of judging it, so copies go before any split.
    unique = checked.drop_duplicates()
    ordered = unique.sort_values(TIME, kind="stable").reset_index(drop=True)
    return Dataset(ordered, sha256_of_file(path), len(checked) - len(unique))


def check_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the known columns as numbers, or raise a DataError that names the problem."""
    missing = [column for column in ALL_COLUMNS if column not in raw.columns]
    if missing:
        raise DataError(f"Missing columns: {', '.join(missing)}")
    if raw.empty:
        raise DataError("The file has no transactions")

    try:
        numbers = raw.loc[:, list(ALL_COLUMNS)].astype(float)
    except (ValueError, TypeError) as error:
        raise DataError(f"A column holds text instead of numbers: {error}") from error

    not_finite = [column for column in ALL_COLUMNS if not np.isfinite(numbers[column]).all()]
    if not_finite:
        raise DataError(f"Empty or infinite values in: {', '.join(not_finite)}")
    for column in (TIME, AMOUNT):
        if (numbers[column] < 0).any():
            raise DataError(f"{column} must not be negative")
    if not numbers[LABEL].isin((0, 1)).all():
        raise DataError(f"{LABEL} must be 0 (genuine) or 1 (fraud)")
    return numbers.astype({LABEL: int})
