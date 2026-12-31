"""Turning SHAP values into short sentences that a support agent can read."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraudlens.explain import Explanation
from fraudlens.features import FEATURES, HOUR
from fraudlens.reference import ReferenceProfile
from fraudlens.schema import AMOUNT

MAX_REASONS = 3
UNUSUAL_PERCENT = 90  # beyond this share of genuine payments a value is called unusual


@dataclass(frozen=True)
class Reason:
    feature: str
    value: float
    impact: float  # SHAP value in log-odds; larger means a stronger push towards fraud
    text: str


def top_reasons(
    features: pd.DataFrame, explanation: Explanation, reference: ReferenceProfile
) -> list[Reason]:
    """The strongest pushes towards fraud. Fewer than three when fewer features push that way."""
    strongest_first = np.argsort(-explanation.contributions, kind="stable")[:MAX_REASONS]
    reasons = []
    for position in strongest_first:
        impact = float(explanation.contributions[position])
        if impact <= 0:
            break
        name = FEATURES[position]
        value = float(features[name].iloc[0])
        reasons.append(Reason(name, value, impact, _describe(name, value, reference)))
    return reasons


def _describe(name: str, value: float, reference: ReferenceProfile) -> str:
    if name == HOUR:
        return _describe_hour(int(value), reference)
    comparison = _compare(name, value, reference)
    if name == AMOUNT:
        return f"The amount {value:,.2f} is {comparison}."
    # The dataset hides what V1 to V28 mean, so the text must not pretend to know it.
    return f"The anonymised signal {name} ({value:.2f}) is {comparison}."


def _describe_hour(hour: int, reference: ReferenceProfile) -> str:
    """Hours count from the start of the data file, so the text must not claim a clock time."""
    share = reference.hour_shares[hour]
    return f"It was made in hour {hour} of the day cycle, like {share:.1%} of genuine payments."


def _compare(name: str, value: float, reference: ReferenceProfile) -> str:
    below = reference.percent_below(name, value)
    if below >= UNUSUAL_PERCENT:
        return f"higher than {_share(below)} genuine payments"
    if below <= 100 - UNUSUAL_PERCENT:
        return f"lower than {_share(100 - below)} genuine payments"
    return "not unusual alone, but it raises the score of this payment"


def _share(percent: int) -> str:
    """Never claims "all": the profile only knows the training rows."""
    return "almost all" if percent >= 100 else f"about {percent}% of"
