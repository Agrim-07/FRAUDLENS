"""The made-up data must look like the real file and be repeatable."""

import pandas as pd
import pytest

from fraudlens.data import check_transactions
from fraudlens.schema import AMOUNT, LABEL, TIME
from fraudlens.synthetic import make_transactions


def test_same_seed_same_table() -> None:
    pd.testing.assert_frame_equal(make_transactions(500, seed=3), make_transactions(500, seed=3))


def test_other_seed_other_table() -> None:
    assert not make_transactions(500, seed=3).equals(make_transactions(500, seed=4))


def test_it_passes_the_real_checks(transactions: pd.DataFrame) -> None:
    check_transactions(transactions)
    assert transactions[TIME].is_monotonic_increasing
    assert transactions[TIME].max() < 2 * 24 * 3600


def test_fraud_rate_is_close_to_the_request() -> None:
    assert make_transactions(50_000, fraud_rate=0.01)[LABEL].mean() == pytest.approx(
        0.01, abs=0.002
    )


def test_fraud_is_visible_but_not_perfectly_separable(transactions: pd.DataFrame) -> None:
    fraud, genuine = (transactions[transactions[LABEL] == label] for label in (1, 0))
    assert fraud["V14"].mean() < genuine["V14"].mean() - 1
    assert fraud["V14"].max() > genuine["V14"].median()
    assert fraud[AMOUNT].median() > genuine[AMOUNT].median()


@pytest.mark.parametrize(("rows", "fraud_rate"), [(10, 0.1), (1_000, 0), (1_000, 0.5)])
def test_impossible_requests(rows: int, fraud_rate: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        make_transactions(rows, fraud_rate)
