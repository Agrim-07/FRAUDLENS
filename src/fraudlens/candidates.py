"""The models that compete in training.

To add a model, add one line to ``CANDIDATES``. Training only needs ``fit`` and
``predict_proba``, so nothing else has to change.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from fraudlens.schema import AMOUNT

RANDOM_STATE = 7


@dataclass(frozen=True)
class Candidate:
    name: str
    build: Callable[[], Pipeline]


def shrink_amount(features: pd.DataFrame) -> pd.DataFrame:
    """Use log(1 + amount), so that one huge payment cannot dominate a linear model."""
    return features.assign(**{AMOUNT: np.log1p(features[AMOUNT])})


def _logistic(class_weight: str | None) -> Pipeline:
    return make_pipeline(
        FunctionTransformer(shrink_amount),
        StandardScaler(),
        LogisticRegression(class_weight=class_weight, max_iter=1_000),
    )


def _boosted_trees(class_weight: str | None) -> Pipeline:
    # Early stopping stays off: it would hold back *random* rows, which breaks the time order.
    return make_pipeline(
        HistGradientBoostingClassifier(
            class_weight=class_weight,
            learning_rate=0.05,
            max_iter=150,
            max_depth=5,
            max_leaf_nodes=16,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=RANDOM_STATE,
        )
    )


# "balanced" makes each rare fraud count as much as hundreds of genuine payments.
CANDIDATES: tuple[Candidate, ...] = (
    Candidate("logistic", lambda: _logistic(None)),
    Candidate("logistic-balanced", lambda: _logistic("balanced")),
    Candidate("boosted-trees", lambda: _boosted_trees(None)),
    Candidate("boosted-trees-balanced", lambda: _boosted_trees("balanced")),
)
