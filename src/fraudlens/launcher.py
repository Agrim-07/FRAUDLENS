"""Everything ``fraudlens start`` needs: a model, a free port and an open browser.

It works in a fresh folder too: without a usable model it trains one, and without the real
dataset it trains on synthetic data, which the dashboard then says clearly.
"""

import socket
import threading
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path

from fraudlens.artifact import load_model
from fraudlens.costs import CostPolicy
from fraudlens.errors import ArtifactError, FraudLensError
from fraudlens.pipeline import train_from_file
from fraudlens.synthetic import make_transactions

HOST = "127.0.0.1"
FIRST_PORT = 8000
PORTS_TO_TRY = 20
SYNTHETIC_ROWS = 100_000
START_TIMEOUT_SECONDS = 60
PAUSE_SECONDS = 0.2


def ready_model(models: Path, data: Path) -> Path:
    """The folder of the best saved model, or of a new one when no saved model is usable."""
    saved = best_saved_model(models)
    if saved is not None:
        return saved
    real_file = data / "creditcard.csv"
    if real_file.is_file():
        print(f"No usable model found. Training on {real_file}, this takes about a minute...")
        return train_from_file(real_file, "real", CostPolicy(), models)[1]
    print(f"No model and no {real_file}. Training on SYNTHETIC data instead...")
    synthetic_file = data / "synthetic.csv"
    data.mkdir(parents=True, exist_ok=True)
    make_transactions(SYNTHETIC_ROWS).to_csv(synthetic_file, index=False)
    return train_from_file(synthetic_file, "synthetic", CostPolicy(), models)[1]


def best_saved_model(models: Path) -> Path | None:
    """Real data beats synthetic data, then the newest model wins. Broken models are skipped."""
    usable: list[tuple[bool, str, Path]] = []
    for folder in sorted(path for path in models.glob("*") if path.is_dir()):
        try:
            metadata = load_model(folder).metadata
        except ArtifactError as error:
            print(f"Skipping {folder.name}: {error}")
            continue
        usable.append((metadata["data_source"] == "real", metadata["created_at"], folder))
    return max(usable)[2] if usable else None


def free_port(first: int = FIRST_PORT) -> int:
    """The first port that no other program uses, so a second start does not fail."""
    for port in range(first, first + PORTS_TO_TRY):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((HOST, port))
            except OSError:
                continue
            return port
    raise FraudLensError(f"No free port between {first} and {first + PORTS_TO_TRY - 1}")


def open_browser_when_ready(
    port: int, open_page: Callable[[str], object] = webbrowser.open
) -> threading.Thread:
    """Wait in the background until the server answers, then open the dashboard once."""

    def wait_and_open() -> None:
        deadline = time.monotonic() + START_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            try:
                socket.create_connection((HOST, port), timeout=1).close()
            except OSError:
                time.sleep(PAUSE_SECONDS)
                continue
            open_page(f"http://{HOST}:{port}")
            return

    thread = threading.Thread(target=wait_and_open, daemon=True)
    thread.start()
    return thread
