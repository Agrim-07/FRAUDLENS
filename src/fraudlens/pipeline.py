"""From a transaction file to a saved model in one call. Used by ``train`` and ``start``."""

from pathlib import Path

from fraudlens.artifact import save_model
from fraudlens.costs import CostPolicy
from fraudlens.data import load_dataset
from fraudlens.split import split_by_time
from fraudlens.training import TrainingResult, train


def train_from_file(
    data: Path, source: str, policy: CostPolicy, models: Path
) -> tuple[TrainingResult, Path]:
    """Return the result and the folder of the new model."""
    dataset = load_dataset(data)
    result = train(split_by_time(dataset.transactions), policy)
    return result, save_model(result, dataset, source, models)
