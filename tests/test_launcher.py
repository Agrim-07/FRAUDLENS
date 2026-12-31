"""One click must work in a full folder, an empty folder and beside another program."""

import json
import socket
from pathlib import Path

import pandas as pd
import pytest

from fraudlens import launcher
from fraudlens.artifact import METADATA_FILE, MODEL_FILE, load_model, save_model
from fraudlens.data import Dataset
from fraudlens.errors import FraudLensError
from fraudlens.launcher import (
    HOST,
    best_saved_model,
    free_port,
    open_browser_when_ready,
    ready_model,
)
from fraudlens.training import TrainingResult


@pytest.fixture
def save(tmp_path: Path, trained: TrainingResult, transactions: pd.DataFrame):
    def _save(mark: str, source: str, created_at: str) -> Path:
        dataset = Dataset(transactions, mark * 32, 0)
        folder = save_model(trained, dataset, source, tmp_path / "models")
        path = folder / METADATA_FILE
        path.write_text(json.dumps(json.loads(path.read_text()) | {"created_at": created_at}))
        return folder

    return _save


def test_real_beats_synthetic_and_newer_beats_older(save, tmp_path: Path) -> None:
    save("aa", "real", "2026-01-01")
    newest_real = save("bb", "real", "2026-02-01")
    save("cc", "synthetic", "2026-03-01")
    assert best_saved_model(tmp_path / "models") == newest_real


def test_a_broken_model_is_skipped(save, tmp_path: Path) -> None:
    good = save("aa", "real", "2026-01-01")
    (save("bb", "real", "2026-02-01") / MODEL_FILE).write_bytes(b"damaged")
    (tmp_path / "models" / "empty").mkdir()
    assert best_saved_model(tmp_path / "models") == good


def test_no_models_folder(tmp_path: Path) -> None:
    assert best_saved_model(tmp_path / "nothing") is None


def test_trains_on_the_real_file_when_there_is_no_model(
    tmp_path: Path, transactions: pd.DataFrame
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    transactions.to_csv(data / "creditcard.csv", index=False)
    folder = ready_model(tmp_path / "models", data)
    assert load_model(folder).metadata["data_source"] == "real"
    assert ready_model(tmp_path / "models", tmp_path / "gone") == folder  # used again


def test_an_empty_folder_gets_a_synthetic_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launcher, "SYNTHETIC_ROWS", 20_000)
    folder = ready_model(tmp_path / "models", tmp_path / "data")
    assert load_model(folder).metadata["data_source"] == "synthetic"


def test_a_used_port_is_skipped() -> None:
    with socket.socket() as other:
        other.bind((HOST, 0))
        other.listen()
        used = other.getsockname()[1]
        assert used < free_port(used) < used + 20


def test_no_free_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launcher, "PORTS_TO_TRY", 0)
    with pytest.raises(FraudLensError, match="No free port"):
        free_port()


def test_the_browser_opens_once_the_server_listens() -> None:
    opened: list[str] = []
    with socket.socket() as server:
        server.bind((HOST, 0))
        port = server.getsockname()[1]
        waiting = open_browser_when_ready(port, opened.append)
        assert opened == []
        server.listen()
        waiting.join(timeout=5)
    assert opened == [f"http://{HOST}:{port}"]
