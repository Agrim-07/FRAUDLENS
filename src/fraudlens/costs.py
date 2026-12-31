"""Choosing the threshold by money instead of by habit.

A score is only a number. The threshold turns it into "block" or "allow", and the two
possible mistakes do not cost the same.
"""

from dataclasses import dataclass

import numpy as np

# Higher than any score, so nothing is flagged. It is a real option: a weak model with
# expensive false alarms can cost more than having no model.
NEVER_FLAG = 1.01


@dataclass(frozen=True)
class CostPolicy:
    """What each mistake costs. The defaults are assumptions, not measured business figures."""

    false_alarm: float = 5.0  # support work and annoyance when a good customer is blocked
    missed_fraud_fee: float = 15.0  # chargeback fee, paid on top of the lost amount

    def __post_init__(self) -> None:
        if self.false_alarm < 0 or self.missed_fraud_fee < 0:
            raise ValueError("Costs must not be negative")


@dataclass(frozen=True)
class ThresholdCurve:
    """The result of every useful threshold, from "flag nothing" to "flag everything"."""

    thresholds: np.ndarray
    caught: np.ndarray  # frauds flagged
    false_alarms: np.ndarray  # genuine payments flagged
    missed_amount: np.ndarray  # money lost in the frauds that were not flagged
    fraud_total: int
    row_total: int

    @property
    def missed(self) -> np.ndarray:
        return self.fraud_total - self.caught

    def costs(self, policy: CostPolicy) -> np.ndarray:
        missed_cost = self.missed_amount + self.missed * policy.missed_fraud_fee
        total: np.ndarray = missed_cost + self.false_alarms * policy.false_alarm
        return total

    def cheapest_threshold(self, policy: CostPolicy) -> float:
        """On a tie the first one wins: the highest threshold, which blocks fewest people."""
        return float(self.thresholds[int(np.argmin(self.costs(policy)))])

    def summary(self, threshold_in_use: float, extra_points: int = 120) -> list[dict[str, float]]:
        """A short version for the dashboard that still holds the cheapest point of any policy.

        Lowering the threshold past a genuine payment only adds cost, so a cheapest threshold
        always sits exactly on a fraud (or flags nothing). Those points are all kept, and so is
        the threshold in use, so the page shows the same numbers as the report. A few more
        are spread evenly on a log scale, so that the lines look smooth.
        """
        last = len(self.thresholds) - 1
        on_a_fraud = np.flatnonzero(np.diff(self.caught, prepend=-1) > 0)
        in_use = [self.position_of(threshold_in_use)]
        spread = np.geomspace(1, last, extra_points).astype(int)
        return [
            {
                "threshold": float(self.thresholds[index]),
                "caught": int(self.caught[index]),
                "false_alarms": int(self.false_alarms[index]),
                "missed_amount": round(float(self.missed_amount[index]), 2),
            }
            for index in np.unique(np.concatenate([on_a_fraud, in_use, spread]))
        ]

    def position_of(self, threshold: float) -> int:
        """Index of the point that describes flagging every score >= ``threshold``."""
        return int(np.count_nonzero(self.thresholds >= threshold)) - 1


def threshold_curve(labels: np.ndarray, scores: np.ndarray, amounts: np.ndarray) -> ThresholdCurve:
    """Walk down the sorted scores once instead of re-counting for every threshold."""
    if not len(labels) == len(scores) == len(amounts):
        raise ValueError("labels, scores and amounts must have the same length")

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    is_fraud = labels[order] == 1
    caught = np.cumsum(is_fraud)
    false_alarms = np.cumsum(~is_fraud)
    saved_amount = np.cumsum(np.where(is_fraud, amounts[order], 0.0))

    # Rows with an equal score are flagged together, so only the last of them is a real option.
    last_of_ties = np.flatnonzero(np.append(np.diff(sorted_scores) != 0, True))
    fraud_amount = float(amounts[labels == 1].sum())
    return ThresholdCurve(
        thresholds=np.concatenate([[NEVER_FLAG], sorted_scores[last_of_ties]]),
        caught=np.concatenate([[0], caught[last_of_ties]]),
        false_alarms=np.concatenate([[0], false_alarms[last_of_ties]]),
        missed_amount=np.concatenate([[fraud_amount], fraud_amount - saved_amount[last_of_ties]]),
        fraud_total=int(is_fraud.sum()),
        row_total=len(labels),
    )
