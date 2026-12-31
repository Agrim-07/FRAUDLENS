"""Turning transactions into the numbers that the models see.

Training and the API both use this one function, so they can never disagree.
"""

import pandas as pd

from fraudlens.schema import AMOUNT, HOURS_PER_DAY, PCA_COLUMNS, SECONDS_PER_HOUR, TIME

HOUR = "Hour"
FEATURES: tuple[str, ...] = (*PCA_COLUMNS, AMOUNT, HOUR)


def build_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Keep V1 to V28 and Amount, and replace Time by the hour of the day.

    Raw ``Time`` counts up for ever: a later payment always has a value that was never seen
    in training. The hour repeats every day, so what is learned about it stays useful.
    """
    features = transactions.loc[:, [*PCA_COLUMNS, AMOUNT]].astype(float)
    features[HOUR] = (transactions[TIME] // SECONDS_PER_HOUR) % HOURS_PER_DAY
    return features
