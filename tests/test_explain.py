"""SHAP values are compared with the model's own score and with the textbook definition."""

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline, make_pipeline

from fraudlens.candidates import CANDIDATES, Candidate
from fraudlens.errors import ArtifactError
from fraudlens.explain import explainer_for
from fraudlens.features import build_features
from fraudlens.schema import LABEL
from fraudlens.split import TimeSplit


@pytest.fixture(scope="module", params=CANDIDATES, ids=lambda candidate: candidate.name)
def fitted(request: pytest.FixtureRequest, split: TimeSplit) -> Pipeline:
    candidate: Candidate = request.param
    return candidate.build().fit(build_features(split.train), split.train[LABEL])


def test_contributions_add_up_to_the_score(fitted: Pipeline, split: TimeSplit) -> None:
    explainer = explainer_for(fitted)
    rows = build_features(split.test).head(25)
    for position in range(len(rows)):
        row = rows.iloc[[position]]
        expected = fitted.decision_function(row)[0]
        assert explainer.explain(row).log_odds == pytest.approx(expected, abs=1e-8)


def _known_value(nodes: np.ndarray, row: np.ndarray, known: set[int], index: int = 0) -> float:
    """Average output of one tree when only the ``known`` features may be looked at."""
    node = nodes[index]
    if node["is_leaf"]:
        return float(node["value"])
    left, right = int(node["left"]), int(node["right"])
    if int(node["feature_idx"]) in known:
        goes_left = row[node["feature_idx"]] <= node["num_threshold"]
        return _known_value(nodes, row, known, left if goes_left else right)
    share = nodes[left]["count"] / node["count"]
    return float(
        share * _known_value(nodes, row, known, left)
        + (1 - share) * _known_value(nodes, row, known, right)
    )


def test_trees_match_the_textbook_formula() -> None:
    rng = np.random.default_rng(9)
    table = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd"))
    target = (table["a"] * table["b"] + table["c"] > 0.3).astype(int)
    booster = HistGradientBoostingClassifier(max_iter=6, max_depth=4, early_stopping=False)
    model = make_pipeline(booster).fit(table, target)
    trees = [stage[0].nodes for stage in model[-1]._predictors]

    for position in range(5):
        row = table.iloc[[position]]
        values = row.to_numpy()[0]
        for feature in range(4):
            others = [other for other in range(4) if other != feature]
            expected = 0.0
            for size in range(4):
                weight = factorial(size) * factorial(3 - size) / factorial(4)
                for subset in combinations(others, size):
                    for nodes in trees:
                        with_it = _known_value(nodes, values, {*subset, feature})
                        expected += weight * (with_it - _known_value(nodes, values, set(subset)))
            actual = explainer_for(model).explain(row).contributions[feature]
            assert actual == pytest.approx(expected, abs=1e-10)


def test_an_unknown_kind_of_model_is_refused() -> None:
    with pytest.raises(ArtifactError, match="No explainer for DummyClassifier"):
        explainer_for(make_pipeline(DummyClassifier()))
