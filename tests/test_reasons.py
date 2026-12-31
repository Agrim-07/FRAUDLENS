"""The sentences must be true, short and never claim more than the data shows."""

import numpy as np
import pandas as pd
import pytest

from fraudlens.explain import Explanation
from fraudlens.features import FEATURES, HOUR, build_features
from fraudlens.reasons import top_reasons
from fraudlens.reference import ReferenceProfile
from fraudlens.schema import AMOUNT


@pytest.fixture
def reference() -> ReferenceProfile:
    """Every feature runs evenly from 0 to 1000; all payments happen from 10:00 to 13:59."""
    rows = 1_001
    table = pd.DataFrame({name: np.arange(rows, dtype=float) for name in FEATURES})
    table[HOUR] = np.arange(rows) % 4 + 10
    return ReferenceProfile.from_genuine(table)


def _reasons(
    reference: ReferenceProfile, impacts: dict[str, float], values: dict[str, float]
) -> list[str]:
    row = pd.DataFrame([{name: values.get(name, 0.0) for name in FEATURES}])
    contributions = np.array([impacts.get(name, 0.0) for name in FEATURES])
    return [reason.text for reason in top_reasons(row, Explanation(0.0, contributions), reference)]


def test_strongest_three_in_order(reference: ReferenceProfile) -> None:
    impacts = {"V1": 0.5, "V2": 2.0, "V3": 1.0, "V4": 0.1, "V5": -9.0}
    texts = _reasons(reference, impacts, {})
    assert [text.split()[3] for text in texts] == ["V2", "V3", "V1"]


def test_features_that_lower_the_score_are_not_reasons(reference: ReferenceProfile) -> None:
    assert len(_reasons(reference, {"V1": 0.5, "V2": -2.0}, {})) == 1
    assert _reasons(reference, {"V2": -2.0}, {}) == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (5_000, "The amount 5,000.00 is higher than almost all genuine payments."),
        (955, "The amount 955.00 is higher than about 96% of genuine payments."),
        (20, "The amount 20.00 is lower than about 98% of genuine payments."),
        (500, "The amount 500.00 is not unusual alone, but it raises the score of this payment."),
    ],
)
def test_amount_sentences(reference: ReferenceProfile, value: float, expected: str) -> None:
    assert _reasons(reference, {AMOUNT: 1.0}, {AMOUNT: value}) == [expected]


def test_anonymised_signals_are_called_that(reference: ReferenceProfile) -> None:
    text = _reasons(reference, {"V14": 1.0}, {"V14": -8.2})[0]
    assert text == "The anonymised signal V14 (-8.20) is lower than almost all genuine payments."


def test_hour_sentence(reference: ReferenceProfile) -> None:
    text = _reasons(reference, {HOUR: 1.0}, {HOUR: 3})[0]
    assert text == "It was made in hour 3 of the day cycle, like 0.0% of genuine payments."


def test_profile_survives_saving(transactions: pd.DataFrame) -> None:
    profile = ReferenceProfile.from_genuine(build_features(transactions))
    saved = {"percentiles": profile.percentiles, "hour_shares": profile.hour_shares}
    assert ReferenceProfile.from_dict(saved) == profile
    assert sum(profile.hour_shares) == pytest.approx(1)
