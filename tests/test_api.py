"""The API is tested through real HTTP requests to the app, without a network."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from starlette.testclient import TestClient

from fraudlens.api import MAX_BODY_BYTES, create_app
from fraudlens.artifact import MODEL_FILE, save_model
from fraudlens.data import Dataset
from fraudlens.errors import ArtifactError
from fraudlens.schema import INPUT_COLUMNS
from fraudlens.split import TimeSplit
from fraudlens.training import TrainingResult, score


@pytest.fixture(scope="module")
def model_folder(
    tmp_path_factory: pytest.TempPathFactory, trained: TrainingResult, transactions: pd.DataFrame
) -> Path:
    dataset = Dataset(transactions, "ef" * 32, 0)
    return save_model(trained, dataset, "synthetic", tmp_path_factory.mktemp("models"))


@pytest.fixture(scope="module")
def client(model_folder: Path) -> Iterator[TestClient]:
    with TestClient(create_app(model_folder)) as test_client:
        yield test_client


@pytest.fixture
def payment(split: TimeSplit) -> dict[str, Any]:
    return dict(split.test.iloc[0][list(INPUT_COLUMNS)])


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_score_equals_the_model(
    client: TestClient, trained: TrainingResult, split: TimeSplit
) -> None:
    rows = split.test.head(20)
    for position, expected in enumerate(score(trained.model, rows)):
        body = dict(rows.iloc[position][list(INPUT_COLUMNS)])
        answer = client.post("/v1/score", json=body).json()
        assert answer["score"] == pytest.approx(expected)
        assert answer["flagged"] == (expected >= trained.threshold)


def test_a_flagged_payment_has_reasons(
    client: TestClient, trained: TrainingResult, split: TimeSplit
) -> None:
    worst = split.test.iloc[int(score(trained.model, split.test).argmax())]
    answer = client.post("/v1/score", json=dict(worst[list(INPUT_COLUMNS)])).json()
    assert answer["flagged"] is True
    assert 1 <= len(answer["reasons"]) <= 3
    impacts = [reason["impact"] for reason in answer["reasons"]]
    assert impacts == sorted(impacts, reverse=True)
    assert answer["model_version"].endswith("efefefefefef")


@pytest.mark.parametrize(
    ("field", "value"),
    [("Amount", -1), ("Amount", 1e12), ("Time", -5), ("V1", "hello"), ("V1", None), ("V1", True)],
)
def test_wrong_values_are_named(
    client: TestClient, payment: dict[str, Any], field: str, value: object
) -> None:
    response = client.post("/v1/score", json=payment | {field: value})
    assert response.status_code == 422
    assert [detail["field"] for detail in response.json()["details"]] == [field]


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_numbers_that_are_not_finite(
    client: TestClient, payment: dict[str, Any], value: str
) -> None:
    text = json.dumps(payment | {"V1": 12345}).replace("12345", value)
    assert client.post("/v1/score", content=text).status_code == 422


def test_missing_and_unknown_fields(client: TestClient, payment: dict[str, Any]) -> None:
    without_v3 = {name: value for name, value in payment.items() if name != "V3"}
    response = client.post("/v1/score", json=without_v3 | {"v3": 1.0})
    assert response.status_code == 422
    assert {detail["field"] for detail in response.json()["details"]} == {"V3", "v3"}


@pytest.mark.parametrize("body", ["", "{", "[]", "null", '"text"'])
def test_a_body_that_is_not_a_transaction(client: TestClient, body: str) -> None:
    response = client.post("/v1/score", content=body)
    assert response.status_code == 422
    assert response.json()["details"][0]["field"] == "body"


def test_received_values_are_not_sent_back(client: TestClient, payment: dict[str, Any]) -> None:
    response = client.post("/v1/score", json=payment | {"V1": "<script>secret</script>"})
    assert "secret" not in response.text


def test_a_huge_body_is_refused(client: TestClient) -> None:
    assert client.post("/v1/score", content=b"x" * (MAX_BODY_BYTES + 1)).status_code == 413


def test_wrong_method_and_path_answer_in_json(client: TestClient) -> None:
    assert client.get("/v1/score").status_code == 405
    assert client.get("/nothing").json() == {"error": "Not Found"}


def test_model_information_names_the_data(client: TestClient) -> None:
    information = client.get("/v1/model").json()
    assert information["data_source"] == "synthetic"
    assert information["test_metrics"]["pr_auc"] > 0
    assert "reference" not in information


def test_a_damaged_model_stops_the_start(
    tmp_path: Path, trained: TrainingResult, transactions: pd.DataFrame
) -> None:
    folder = save_model(trained, Dataset(transactions, "12" * 32, 0), "synthetic", tmp_path)
    (folder / MODEL_FILE).write_bytes(b"damaged")
    with pytest.raises(ArtifactError, match="does not match"):
        create_app(folder)


def test_the_example_in_the_readme_is_valid(client: TestClient) -> None:
    example = Path(__file__).parents[1] / "examples" / "payment.json"
    assert client.post("/v1/score", content=example.read_bytes()).status_code == 200


def test_dashboard_page_and_its_files(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "default-src 'self'" in page.headers["Content-Security-Policy"]
    for name in ("style.css", "dashboard.js", "chart.js", "calculations.js"):
        assert client.get(f"/static/{name}").status_code == 200


def test_files_outside_the_static_folder_stay_private(client: TestClient) -> None:
    assert client.get("/static/..%2fapi.py").status_code == 404
    assert client.get("/static/../api.py").status_code == 404


def test_threshold_curves_match_the_test_result(client: TestClient) -> None:
    curves = client.get("/v1/thresholds").json()
    information = client.get("/v1/model").json()
    test_part = curves["test"]
    in_use = [p for p in test_part["points"] if p["threshold"] >= information["threshold"]][-1]
    assert set(curves) == {"validation", "test"}
    assert test_part["frauds"] == (
        information["test_metrics"]["caught"] + information["test_metrics"]["missed"]
    )
    assert in_use["caught"] == information["test_metrics"]["caught"]
    assert in_use["false_alarms"] == information["test_metrics"]["false_alarms"]
