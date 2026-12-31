"""The commands, run the way a user runs them."""

from pathlib import Path

import pytest

from fraudlens.cli import main


def test_make_synthetic_then_describe(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "new_folder" / "made_up.csv"
    assert (
        main(["make-synthetic", "--rows", "5000", "--fraud-rate", "0.02", "--out", str(target)])
        == 0
    )
    assert main(["describe", str(target)]) == 0
    output = capsys.readouterr().out
    assert "Wrote 5,000 synthetic transactions" in output
    assert "File hash (SHA-256):" in output
    assert "validation" in output


def test_expected_errors_are_one_clear_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["describe", str(tmp_path / "nothing.csv")]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("Error: File not found")
    assert "Traceback" not in captured.err


def test_train_reports_and_saves(
    tmp_path: Path, transactions_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = tmp_path / "models"
    command = ["train", str(transactions_file), "--source", "synthetic", "--models", str(models)]
    assert main(command) == 0
    output = capsys.readouterr().out
    assert "<- chosen" in output
    assert "Test part (synthetic data)" in output
    assert len(list(models.iterdir())) == 1


def test_train_needs_the_kind_of_data(transactions_file: Path) -> None:
    with pytest.raises(SystemExit):
        main(["train", str(transactions_file)])


def test_explain_shows_reasons(
    tmp_path: Path, transactions_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = tmp_path / "models"
    main(["train", str(transactions_file), "--source", "synthetic", "--models", str(models)])
    capsys.readouterr()
    folder = next(models.iterdir())
    assert main(["explain", str(folder), str(transactions_file), "--top", "2"]) == 0
    output = capsys.readouterr().out
    assert output.count("it really was") == 2
    assert "of genuine payments" in output
    assert main(["explain", str(folder), str(transactions_file), "--top", "0"]) == 1
