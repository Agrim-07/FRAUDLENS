"""Saving a trained model together with everything needed to trust it later.

One folder per model: ``model.joblib`` and ``metadata.json``. The folder name holds the start
of the data hash, so a model can always be traced to the exact file it was trained on.
"""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import sklearn
from sklearn.pipeline import Pipeline

from fraudlens.costs import ThresholdCurve
from fraudlens.data import Dataset, sha256_of_file
from fraudlens.errors import ArtifactError
from fraudlens.features import FEATURES
from fraudlens.reference import ReferenceProfile
from fraudlens.training import TrainingResult

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
SHORT_HASH_LENGTH = 12


@dataclass(frozen=True)
class LoadedModel:
    model: Pipeline
    metadata: dict[str, Any]

    @property
    def threshold(self) -> float:
        return float(self.metadata["threshold"])

    @property
    def reference(self) -> ReferenceProfile:
        return ReferenceProfile.from_dict(self.metadata["reference"])


def save_model(result: TrainingResult, dataset: Dataset, source: str, folder: Path) -> Path:
    """Write the model and its metadata, and return the new model folder."""
    version = f"{result.name}-{dataset.sha256[:SHORT_HASH_LENGTH]}"
    target = folder / version
    target.mkdir(parents=True, exist_ok=True)
    model_path = target / MODEL_FILE
    joblib.dump(result.model, model_path)
    metadata = {
        "version": version,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_source": source,
        "data_sha256": dataset.sha256,
        "data_rows": len(dataset.transactions),
        "data_frauds": dataset.fraud_count,
        "model_sha256": sha256_of_file(model_path),
        "sklearn_version": sklearn.__version__,
        "features": list(FEATURES),
        "threshold": result.threshold,
        "cost_policy": asdict(result.policy),
        "validation_pr_auc": result.validation_pr_auc,
        "test_metrics": asdict(result.test_metrics),
        "curves": {
            "validation": _curve_summary(result.validation_curve, result.threshold),
            "test": _curve_summary(result.test_curve, result.threshold),
        },
        "reference": asdict(result.reference),
    }
    (target / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return target


def _curve_summary(curve: ThresholdCurve, threshold: float) -> dict[str, Any]:
    return {
        "rows": curve.row_total,
        "frauds": curve.fraud_total,
        "points": curve.summary(threshold),
    }


def load_model(folder: Path) -> LoadedModel:
    """Load a model folder, but only when the file is the one that the metadata describes.

    A joblib file can run code while it loads. The hash check catches a damaged or swapped
    file, not an attacker who changes both files: load only models you trained yourself.
    """
    metadata = _read_metadata(folder / METADATA_FILE)
    model_path = folder / MODEL_FILE
    if not model_path.is_file():
        raise ArtifactError(f"Model file not found: {model_path}")
    if sha256_of_file(model_path) != metadata["model_sha256"]:
        raise ArtifactError("The model file does not match its metadata; train it again")
    if metadata["sklearn_version"] != sklearn.__version__:
        raise ArtifactError(
            f"The model was made with scikit-learn {metadata['sklearn_version']}, "
            f"but {sklearn.__version__} is installed; train it again"
        )
    if metadata["features"] != list(FEATURES):
        raise ArtifactError("The model expects other features; train it again")
    return LoadedModel(_read_model(model_path), metadata)


def _read_model(path: Path) -> Pipeline:
    try:
        return joblib.load(path)
    except Exception as error:  # a file from another NumPy or Python can fail in many ways
        raise ArtifactError(f"{path} cannot be read here; train the model again") from error


def _read_metadata(path: Path) -> dict[str, Any]:
    required = {"model_sha256", "sklearn_version", "features", "threshold", "reference", "curves"}
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ArtifactError(f"Not a model folder: {path.parent}") from error
    except json.JSONDecodeError as error:
        raise ArtifactError(f"{path} is damaged; train the model again") from error
    if not isinstance(metadata, dict) or not required <= metadata.keys():
        raise ArtifactError(f"{path} is incomplete; train the model again")
    return metadata
