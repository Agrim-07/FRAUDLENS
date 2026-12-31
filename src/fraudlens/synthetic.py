"""Made-up transactions with the same columns as the real dataset.

They let every step run and be tested without the real file. Results on this data say
nothing about real fraud, because the fraud pattern was written by hand below.
"""

import numpy as np
import pandas as pd

from fraudlens.schema import AMOUNT, HOURS_PER_DAY, LABEL, PCA_COLUMNS, SECONDS_PER_HOUR, TIME

DAYS = 2
MIN_ROWS = 100

# How far a fraud moves away from normal, counted in standard deviations of that column.
FRAUD_SHIFT = {"V4": 1.6, "V10": -1.8, "V11": 1.3, "V12": -1.7, "V14": -2.4, "V17": -1.6}
SUBTLE_SHARE = 0.35  # of the frauds hide well
SUBTLE_STRENGTH = 0.25  # and show only this much of the shift

# Relative number of payments in each hour of the day: few at night, many in the evening.
HOURLY_ACTIVITY = np.array(
    [3, 2, 1, 1, 1, 2, 3, 5, 7, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 10, 8, 5],
    dtype=float,
)


def make_transactions(rows: int, fraud_rate: float = 0.002, seed: int = 7) -> pd.DataFrame:
    """Create ``rows`` transactions. The same seed always gives the same table."""
    if rows < MIN_ROWS:
        raise ValueError(f"rows must be at least {MIN_ROWS}")
    if not 0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be between 0 and 0.5")

    rng = np.random.default_rng(seed)
    is_fraud = rng.random(rows) < fraud_rate
    table = pd.DataFrame({TIME: _payment_times(rng, rows, is_fraud)})
    strength = np.where(rng.random(rows) < SUBTLE_SHARE, SUBTLE_STRENGTH, 1.0) * is_fraud

    # In the real file the first PCA columns vary most; the spread here shrinks the same way.
    for column, spread in zip(PCA_COLUMNS, np.linspace(1.9, 0.3, len(PCA_COLUMNS)), strict=True):
        shift = FRAUD_SHIFT.get(column, 0.0) * strength
        table[column] = (rng.standard_normal(rows) + shift) * spread

    typical_log_amount = np.where(is_fraud, 3.9, 3.1)
    table[AMOUNT] = np.round(rng.lognormal(typical_log_amount, 1.4), 2)
    table[LABEL] = is_fraud.astype(int)
    return table.sort_values(TIME, kind="stable").reset_index(drop=True)


def _payment_times(rng: np.random.Generator, rows: int, is_fraud: np.ndarray) -> np.ndarray:
    """Seconds since the start. Genuine payments follow the day; frauds come at any hour."""
    by_activity = rng.choice(HOURS_PER_DAY, size=rows, p=HOURLY_ACTIVITY / HOURLY_ACTIVITY.sum())
    hours = np.where(is_fraud, rng.integers(0, HOURS_PER_DAY, rows), by_activity)
    days = rng.integers(0, DAYS, rows)
    seconds = rng.integers(0, SECONDS_PER_HOUR, rows)
    times: np.ndarray = (days * HOURS_PER_DAY + hours) * SECONDS_PER_HOUR + seconds
    return times.astype(float)
