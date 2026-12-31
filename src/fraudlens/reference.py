"""What genuine payments normally look like, so that a reason can say "higher than 97%"."""

from bisect import bisect_left
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraudlens.features import FEATURES, HOUR
from fraudlens.schema import HOURS_PER_DAY

PERCENT_POINTS = 101  # 0%, 1%, ... 100%


@dataclass(frozen=True)
class ReferenceProfile:
    """Percentiles of every feature and the busy hours, taken from genuine training rows."""

    percentiles: dict[str, list[float]]
    hour_shares: list[float]

    @classmethod
    def from_genuine(cls, features: pd.DataFrame) -> "ReferenceProfile":
        points = np.linspace(0, 100, PERCENT_POINTS)
        hours = np.bincount(features[HOUR].astype(int), minlength=HOURS_PER_DAY)
        return cls(
            percentiles={
                name: [float(value) for value in np.percentile(features[name], points)]
                for name in FEATURES
            },
            hour_shares=[float(share) for share in hours / hours.sum()],
        )

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> "ReferenceProfile":
        return cls(saved["percentiles"], saved["hour_shares"])

    def percent_below(self, feature: str, value: float) -> int:
        """Share of genuine payments with a smaller value, in whole percent (0 to 100)."""
        smaller = bisect_left(self.percentiles[feature], value)
        return min(smaller, PERCENT_POINTS - 1)
