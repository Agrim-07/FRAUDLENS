"""The scoring API: ``POST /v1/score`` returns score, decision and the top 3 reasons.

It has no login, so it listens only on this computer by default (see the README).
"""

from dataclasses import asdict
from pathlib import Path

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from fraudlens.api_models import DecisionOutput, TransactionInput
from fraudlens.artifact import load_model
from fraudlens.scorer import FraudScorer

MAX_BODY_BYTES = 16 * 1024  # a payment needs about 1 KB
PUBLIC_METADATA = (
    "version",
    "created_at",
    "data_source",
    "data_sha256",
    "data_rows",
    "data_frauds",
    "threshold",
    "cost_policy",
    "validation_pr_auc",
    "test_metrics",
)


def create_app(model_folder: Path) -> Starlette:
    """Load the model once, at the start. A broken model stops the server instead of a request."""
    loaded = load_model(model_folder)
    app = Starlette(
        routes=[
            Route("/health", health),
            Route("/v1/model", model_information),
            Route("/v1/score", score_transaction, methods=["POST"]),
        ],
        exception_handlers={HTTPException: _http_error, ValidationError: _invalid_input},
    )
    app.state.metadata = loaded.metadata
    app.state.scorer = FraudScorer(loaded)
    return app


async def health(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok"})


async def model_information(request: Request) -> JSONResponse:
    metadata = request.app.state.metadata
    return JSONResponse({name: metadata[name] for name in PUBLIC_METADATA})


async def score_transaction(request: Request) -> JSONResponse:
    transaction = TransactionInput.model_validate_json(await _read_limited(request))
    scorer: FraudScorer = request.app.state.scorer
    # Scoring is pure calculation. In a thread it does not block other requests meanwhile.
    decision = await run_in_threadpool(scorer.decide, transaction.as_table())
    output = DecisionOutput(model_version=request.app.state.metadata["version"], **asdict(decision))
    return JSONResponse(output.model_dump())


async def _read_limited(request: Request) -> bytes:
    """Stop reading as soon as the body is too large, whatever Content-Length claims."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(413, f"The body must be smaller than {MAX_BODY_BYTES} bytes")
    return bytes(body)


async def _http_error(_request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, HTTPException)
    return JSONResponse({"error": error.detail}, error.status_code, headers=error.headers)


async def _invalid_input(_request: Request, error: Exception) -> JSONResponse:
    """Name each wrong field, without sending the received values back."""
    assert isinstance(error, ValidationError)
    details = [
        {"field": ".".join(map(str, item["loc"])) or "body", "message": item["msg"]}
        for item in error.errors(include_url=False, include_input=False, include_context=False)
    ]
    return JSONResponse({"error": "The transaction is not valid", "details": details}, 422)
