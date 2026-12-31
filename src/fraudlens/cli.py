"""Command line: ``fraudlens make-synthetic`` and ``fraudlens describe``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from fraudlens.data import load_dataset
from fraudlens.errors import FraudLensError
from fraudlens.schema import AMOUNT, LABEL
from fraudlens.split import split_by_time
from fraudlens.synthetic import make_transactions

DEFAULT_SYNTHETIC = Path("data/synthetic.csv")


def main(arguments: Sequence[str] | None = None) -> int:
    """Run one command and return the exit code: 0 for success, 1 for an expected error."""
    options = _build_parser().parse_args(arguments)
    try:
        options.run(options)
    except (FraudLensError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fraudlens", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    synthetic = commands.add_parser("make-synthetic", help="write made-up transactions")
    synthetic.add_argument("--rows", type=int, default=100_000)
    synthetic.add_argument("--fraud-rate", type=float, default=0.002)
    synthetic.add_argument("--seed", type=int, default=7)
    synthetic.add_argument("--out", type=Path, default=DEFAULT_SYNTHETIC)
    synthetic.set_defaults(run=_make_synthetic)

    describe = commands.add_parser("describe", help="check a file and show its time split")
    describe.add_argument("data", type=Path)
    describe.set_defaults(run=_describe)
    return parser


def _make_synthetic(options: argparse.Namespace) -> None:
    table = make_transactions(options.rows, options.fraud_rate, options.seed)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(options.out, index=False)
    print(f"Wrote {len(table):,} synthetic transactions to {options.out}")


def _describe(options: argparse.Namespace) -> None:
    dataset = load_dataset(options.data)
    print(f"File hash (SHA-256): {dataset.sha256}")
    print(f"Exact copies removed: {dataset.duplicates_removed:,}")
    print(f"{'part':<12}{'rows':>10}{'frauds':>9}{'fraud %':>10}{'fraud amount':>15}")
    parts = {"all": dataset.transactions, **split_by_time(dataset.transactions).parts()}
    for name, part in parts.items():
        frauds = part[part[LABEL] == 1]
        print(
            f"{name:<12}{len(part):>10,}{len(frauds):>9,}"
            f"{len(frauds) / len(part):>10.3%}{frauds[AMOUNT].sum():>15,.2f}"
        )
