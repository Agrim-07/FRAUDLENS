"""What the API accepts and returns. Pydantic refuses everything that does not fit."""

from typing import Annotated, Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, create_model

from fraudlens.schema import AMOUNT, PCA_COLUMNS, TIME

MAX_AMOUNT = 1_000_000_000

# allow_inf_nan=False: JSON readers in Python accept NaN, and a model would give it a score.
Signal = Annotated[float, Field(allow_inf_nan=False)]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Money = Annotated[float, Field(ge=0, le=MAX_AMOUNT, allow_inf_nan=False)]


class _StrictInput(BaseModel):
    """``extra="forbid"`` turns a misspelled field into an error instead of ignoring it."""

    model_config = ConfigDict(extra="forbid", strict=True)

    def as_table(self) -> pd.DataFrame:
        return pd.DataFrame([self.model_dump()]).astype(float)


_FIELDS: dict[str, Any] = {
    TIME: (Seconds, ...),
    **{name: (Signal, ...) for name in PCA_COLUMNS},
    AMOUNT: (Money, ...),
}
# 30 fields follow the dataset's own names, so they are created from the one list in schema.py.
TransactionInput = create_model("TransactionInput", __base__=_StrictInput, **_FIELDS)


class ReasonOutput(BaseModel):
    feature: str
    value: float
    impact: float
    text: str


class DecisionOutput(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    model_version: str
    score: float
    threshold: float
    flagged: bool
    reasons: list[ReasonOutput]
