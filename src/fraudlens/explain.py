"""SHAP values: how much each feature pushed one score up or down.

SHAP shares out the difference between a payment's score and the average score fairly between
the features (Shapley values from game theory). Two promises are tested: the shares always add
up to the exact score, and they equal the slow textbook definition.

All numbers here are log-odds, the scale on which both kinds of model add things up. A positive
share pushes towards fraud.

This file is written by hand instead of using the ``shap`` package: it is short, has no extra
dependency and shows how the method works.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import factorial
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraudlens.errors import ArtifactError


@dataclass(frozen=True)
class Explanation:
    """``base + sum(contributions)`` is exactly the model's score in log-odds."""

    base: float
    contributions: np.ndarray  # one number per feature, in the order of FEATURES

    @property
    def log_odds(self) -> float:
        return self.base + float(self.contributions.sum())


class Explainer(Protocol):
    def explain(self, features: pd.DataFrame) -> Explanation:
        """Explain a table with exactly one row."""


def explainer_for(model: Pipeline) -> Explainer:
    """Pick the explainer that fits the last step of the trained pipeline."""
    estimator = model[-1]
    for kind, build in _EXPLAINERS.items():
        if isinstance(estimator, kind):
            return build(model)
    raise ArtifactError(f"No explainer for {type(estimator).__name__}")


class LinearExplainer:
    """A linear model is already a sum, so each share is weight x distance from the average.

    The scaler moved every average to 0, so "distance from the average" is the scaled value.
    """

    def __init__(self, model: Pipeline) -> None:
        self._prepare = model[:-1]
        self._weights: np.ndarray = model[-1].coef_[0]
        self._base = float(model[-1].intercept_[0])

    def explain(self, features: pd.DataFrame) -> Explanation:
        return Explanation(self._base, self._weights * self._prepare.transform(features)[0])


@dataclass(frozen=True)
class _Condition:
    """Everything one path asks of one feature: low < value <= high."""

    feature: int
    low: float
    high: float
    share: float  # part of the training rows that fulfil it, used when the value is "unknown"


@dataclass(frozen=True)
class _Leaf:
    value: float
    conditions: tuple[_Condition, ...]


class TreeExplainer:
    """Exact SHAP values for boosted trees, one leaf at a time.

    A leaf gives its value only if every condition on its path holds. For a feature that is
    treated as unknown, the condition counts as its share of the training rows. That turns the
    huge sum over all feature subsets into a small product per leaf.
    """

    def __init__(self, model: Pipeline) -> None:
        estimator = model[-1]
        # scikit-learn has no public way to read these trees. The version is pinned, and a test
        # compares the result with the model's own score, so a changed layout cannot go unseen.
        trees = [stage[0].nodes for stage in estimator._predictors]
        self._leaves = [leaf for nodes in trees for leaf in _leaves_of(nodes)]
        self._feature_count = int(estimator.n_features_in_)
        start = float(np.ravel(estimator._baseline_prediction)[0])
        self._base = start + sum(_average_value(leaf) for leaf in self._leaves)

    def explain(self, features: pd.DataFrame) -> Explanation:
        row = features.to_numpy(dtype=float)[0]
        contributions = np.zeros(self._feature_count)
        for leaf in self._leaves:
            _add_leaf(leaf, row, contributions)
        return Explanation(self._base, contributions)


def _leaves_of(nodes: np.ndarray) -> list[_Leaf]:
    """Walk one tree and note, for every leaf, the merged conditions on the way to it."""
    leaves: list[_Leaf] = []
    waiting: list[tuple[int, dict[int, _Condition]]] = [(0, {})]
    while waiting:
        index, path = waiting.pop()
        node = nodes[index]
        if node["is_leaf"]:
            leaves.append(_Leaf(float(node["value"]), tuple(path.values())))
            continue
        feature, limit = int(node["feature_idx"]), float(node["num_threshold"])
        known = path.get(feature, _Condition(feature, -np.inf, np.inf, 1.0))
        for child, low, high in (
            (int(node["left"]), known.low, min(known.high, limit)),
            (int(node["right"]), max(known.low, limit), known.high),
        ):
            share = known.share * float(nodes[child]["count"]) / float(node["count"])
            waiting.append((child, path | {feature: _Condition(feature, low, high, share)}))
    return leaves


def _average_value(leaf: _Leaf) -> float:
    return leaf.value * float(np.prod([condition.share for condition in leaf.conditions]))


def _add_leaf(leaf: _Leaf, row: np.ndarray, contributions: np.ndarray) -> None:
    holds = [float(c.low < row[c.feature] <= c.high) for c in leaf.conditions]
    shares = [condition.share for condition in leaf.conditions]
    for position, condition in enumerate(leaf.conditions):
        others = [pair for i, pair in enumerate(zip(holds, shares, strict=True)) if i != position]
        change = holds[position] - shares[position]
        contributions[condition.feature] += leaf.value * change * _weighted_subsets(others)


def _weighted_subsets(others: list[tuple[float, float]]) -> float:
    """Shapley-weighted sum over all subsets of the other features on the path.

    ``by_size[k]`` collects all subsets with k known features. Adding one feature either keeps
    the size (unknown, x share) or raises it by one (known, x holds), like multiplying out
    (share + holds * t) for every feature.
    """
    by_size = [1.0]
    for holds, share in others:
        unknown = [value * share for value in by_size] + [0.0]
        known = [0.0] + [value * holds for value in by_size]
        by_size = [a + b for a, b in zip(unknown, known, strict=True)]
    count = len(others) + 1
    return sum(
        factorial(size) * factorial(count - size - 1) / factorial(count) * value
        for size, value in enumerate(by_size)
    )


_EXPLAINERS: dict[type, Callable[[Pipeline], Explainer]] = {
    LogisticRegression: LinearExplainer,
    HistGradientBoostingClassifier: TreeExplainer,
}
