"""One payment in, one decision with reasons out. Used by the command line and the API."""

from dataclasses import dataclass

import pandas as pd

from fraudlens.artifact import LoadedModel
from fraudlens.explain import explainer_for
from fraudlens.features import build_features
from fraudlens.reasons import Reason, top_reasons


@dataclass(frozen=True)
class Decision:
    score: float
    threshold: float
    flagged: bool
    reasons: list[Reason]


class FraudScorer:
    """Holds a loaded model and its explainer, so both are prepared once and not per payment."""

    def __init__(self, loaded: LoadedModel) -> None:
        self._model = loaded.model
        self._threshold = loaded.threshold
        self._reference = loaded.reference
        self._explainer = explainer_for(loaded.model)

    def decide(self, transaction: pd.DataFrame) -> Decision:
        """``transaction`` is a table with one row and the input columns of the dataset."""
        if len(transaction) != 1:
            raise ValueError("Exactly one transaction is needed")
        features = build_features(transaction)
        score = float(self._model.predict_proba(features)[0, 1])
        return Decision(
            score=score,
            threshold=self._threshold,
            flagged=score >= self._threshold,
            reasons=top_reasons(features, self._explainer.explain(features), self._reference),
        )
