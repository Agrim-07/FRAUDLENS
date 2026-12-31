"""A saved model must come back identical, or not at all."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudlens.artifact import METADATA_FILE, MODEL_FILE, load_model, save_model
from fraudlens.data import Dataset
from fraudlens.errors import ArtifactError
from fraudlens.training import TrainingResult, score


@pytest.fixture
def model_folder(tmp_path: Path, trained: TrainingResult, transactions: pd.DataFrame) -> Path:
    return save_model(trained, Dataset(transactions, "ab" * 32, 0), "synthetic", tmp_path)


def _change_metadata(folder: Path, **changes: object) -> None:
    path = folder / METADATA_FILE
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def test_round_trip(
    model_folder: Path, trained: TrainingResult, transactions: pd.DataFrame
) -> None:
    loaded = load_model(model_folder)
    assert loaded.threshold == trained.threshold
    np.testing.assert_array_equal(
        score(loaded.model, transactions), score(trained.model, transactions)
    )


def test_version_and_metadata_name_the_data(model_folder: Path, trained: TrainingResult) -> None:
    metadata = load_model(model_folder).metadata
    assert model_folder.name == f"{trained.name}-abababababab"
    assert metadata["data_sha256"] == "ab" * 32
    assert metadata["data_source"] == "synthetic"


def test_a_swapped_model_file_is_refused(model_folder: Path) -> None:
    with (model_folder / MODEL_FILE).open("ab") as file:
        file.write(b"x")
    with pytest.raises(ArtifactError, match="does not match"):
        load_model(model_folder)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sklearn_version": "0.1"}, "made with scikit-learn 0.1"),
        ({"features": ["V1"]}, "other features"),
    ],
)
def test_an_unsuitable_model_is_refused(
    model_folder: Path, changes: dict[str, object], message: str
) -> None:
    _change_metadata(model_folder, **changes)
    with pytest.raises(ArtifactError, match=message):
        load_model(model_folder)


@pytest.mark.parametrize(
    ("text", "message"), [("{", "damaged"), ("{}", "incomplete"), ("[]", "incomplete")]
)
def test_broken_metadata(model_folder: Path, text: str, message: str) -> None:
    (model_folder / METADATA_FILE).write_text(text)
    with pytest.raises(ArtifactError, match=message):
        load_model(model_folder)


def test_missing_files(model_folder: Path, tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="Not a model folder"):
        load_model(tmp_path / "nothing")
    (model_folder / MODEL_FILE).unlink()
    with pytest.raises(ArtifactError, match="Model file not found"):
        load_model(model_folder)
