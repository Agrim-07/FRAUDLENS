"""Command line of FraudLens: make or check data, train, explain flags, start the API."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from fraudlens.api import create_app
from fraudlens.artifact import load_model
from fraudlens.costs import CostPolicy
from fraudlens.data import load_dataset
from fraudlens.errors import FraudLensError
from fraudlens.launcher import HOST, free_port, open_browser_when_ready, ready_model
from fraudlens.pipeline import train_from_file
from fraudlens.schema import AMOUNT, LABEL
from fraudlens.scorer import FraudScorer
from fraudlens.split import split_by_time
from fraudlens.synthetic import make_transactions
from fraudlens.training import TrainingResult, score

DEFAULT_DATA = Path("data")
DEFAULT_SYNTHETIC = DEFAULT_DATA / "synthetic.csv"
DEFAULT_MODELS = Path("models")
DATA_SOURCES = ("real", "synthetic")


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

    training = commands.add_parser("train", help="train, compare, choose and save a model")
    training.add_argument("data", type=Path)
    # No default: a result must never be shown without saying what kind of data made it.
    training.add_argument("--source", choices=DATA_SOURCES, required=True)
    training.add_argument("--false-alarm-cost", type=float, default=CostPolicy.false_alarm)
    training.add_argument("--missed-fraud-fee", type=float, default=CostPolicy.missed_fraud_fee)
    training.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    training.set_defaults(run=_train)

    explain = commands.add_parser("explain", help="show the most suspicious payments and why")
    explain.add_argument("model", type=Path, help="a model folder, as printed by train")
    explain.add_argument("data", type=Path)
    explain.add_argument("--top", type=int, default=5)
    explain.set_defaults(run=_explain)

    serve = commands.add_parser("serve", help="start the scoring API")
    serve.add_argument("model", type=Path, help="a model folder, as printed by train")
    serve.add_argument("--host", default=HOST)
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(run=_serve)

    start = commands.add_parser("start", help="do everything: model, server, browser")
    start.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    start.add_argument("--data", type=Path, default=DEFAULT_DATA, help="folder of creditcard.csv")
    start.add_argument("--no-browser", action="store_true")
    start.set_defaults(run=_start)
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


def _train(options: argparse.Namespace) -> None:
    policy = CostPolicy(options.false_alarm_cost, options.missed_fraud_fee)
    result, folder = train_from_file(options.data, options.source, policy, options.models)
    _print_result(result, options.source)
    print(f"Saved to {folder}")


def _print_result(result: TrainingResult, source: str) -> None:
    print("PR-AUC on the validation part:")
    for name, value in sorted(result.validation_pr_auc.items(), key=lambda item: -item[1]):
        print(f"  {name:<24}{value:.3f}{'  <- chosen' if name == result.name else ''}")
    metrics = result.test_metrics
    print(f"Test part ({source} data), threshold {result.threshold:.4f}:")
    interval = f"{metrics.pr_auc_low:.3f}-{metrics.pr_auc_high:.3f}"
    print(f"  PR-AUC     {metrics.pr_auc:.3f} (95% {interval})")
    print(f"  Precision  {metrics.precision:.1%} ({metrics.false_alarms} good payments blocked)")
    print(f"  Recall     {metrics.recall:.1%} ({metrics.caught} caught, {metrics.missed} missed)")
    print(f"  Cost       {metrics.cost:,.2f} (without a model: {metrics.cost_without_model:,.2f})")


def _explain(options: argparse.Namespace) -> None:
    if options.top < 1:
        raise ValueError("--top must be at least 1")
    loaded = load_model(options.model)
    scorer = FraudScorer(loaded)
    newest = split_by_time(load_dataset(options.data).transactions).test
    order = (-score(loaded.model, newest)).argsort(kind="stable")[: options.top]
    print("Most suspicious payments of the test part:")
    for position in order:
        row = newest.iloc[[position]]
        decision = scorer.decide(row)
        action = "FLAG" if decision.flagged else "allow"
        truth = "fraud" if row[LABEL].iloc[0] else "genuine"
        print(f"\n{action}  score {decision.score:.3f}  (it really was: {truth})")
        for reason in decision.reasons:
            print(f"  - {reason.text}")


def _serve(options: argparse.Namespace) -> None:
    uvicorn.run(create_app(options.model), host=options.host, port=options.port)


def _start(options: argparse.Namespace) -> None:
    folder = ready_model(options.models, options.data)
    port = free_port()
    print(f"Model: {folder.name}")
    print(f"Dashboard: http://{HOST}:{port}   (stop with Ctrl+C or close this window)")
    if not options.no_browser:
        open_browser_when_ready(port)
    uvicorn.run(create_app(folder), host=HOST, port=port, log_level="warning")
