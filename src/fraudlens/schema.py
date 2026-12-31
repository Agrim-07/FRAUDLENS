"""Names and rules of the transaction table, in one place.

The layout is the one of the public "Credit Card Fraud Detection" dataset (ULB, on Kaggle):
``Time`` (seconds since the first row), ``V1`` to ``V28`` (anonymised numbers made by PCA),
``Amount`` and ``Class`` (1 = fraud, 0 = genuine).
"""

TIME = "Time"
AMOUNT = "Amount"
LABEL = "Class"
PCA_COLUMNS: tuple[str, ...] = tuple(f"V{number}" for number in range(1, 29))

INPUT_COLUMNS: tuple[str, ...] = (TIME, *PCA_COLUMNS, AMOUNT)
ALL_COLUMNS: tuple[str, ...] = (*INPUT_COLUMNS, LABEL)

SECONDS_PER_HOUR = 3600
HOURS_PER_DAY = 24
