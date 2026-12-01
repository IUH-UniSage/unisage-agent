"""The reference a failed request shows the user is its `X-Request-ID`: the same id the
gateway, backend-java and every agent log line of the request carry."""

import logging
from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from redis.exceptions import RedisError

from app.api.errors import register_exception_handlers
from app.core.errors.error_codes import ErrorCode
from app.core.errors.exceptions import UniSageException
from app.core.observability.logging_config import TraceIdFilter
from app.core.observability.request_id import REQUEST_ID_HEADER, RequestIdMiddleware

_ID = "gw-req-0123456789"


def _app(*, with_middleware: bool = True) -> FastAPI:
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("something nobody handles")

    @app.get("/server-error")
    async def server_error() -> None:
        raise UniSageException(ErrorCode.INTERNAL_ERROR, errors={"step": "index"})

    @app.get("/client-error")
    async def client_error() -> None:
        raise UniSageException(ErrorCode.INVALID_QUERY)

    @app.get("/api/v1/chat/redis-down")
    async def chat_redis_down() -> None:
        raise RedisError("connection refused")

    if with_middleware:
        app.add_middleware(RequestIdMiddleware)
    return app


class _Records(logging.Handler):
    """Collects records the way the real handler sees them (with `TraceIdFilter`)."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []
        self.addFilter(TraceIdFilter())

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def records() -> Iterator[_Records]:
    handler = _Records()
    logger = logging.getLogger("app.api.errors")
    logger.addHandler(handler)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)


def test_unhandled_exception_uses_the_request_id_as_reference(records: _Records) -> None:
    with TestClient(_app(), raise_server_exceptions=False) as client:
        response = client.get("/boom", headers={REQUEST_ID_HEADER: _ID})

    assert response.status_code == 500
    body = response.json()
    assert body["code"] == ErrorCode.INTERNAL_ERROR.code
    assert body["message"] == f"{ErrorCode.INTERNAL_ERROR.message} (Mã tham chiếu: {_ID})"
    assert body["errors"] == {"reference": _ID}
    # Sent by the handler itself: it runs outside RequestIdMiddleware.
    assert response.headers[REQUEST_ID_HEADER] == _ID
    [record] = [r for r in records.records if r.getMessage().startswith("Unhandled exception")]
    assert record.getMessage() == f"Unhandled exception (ref={_ID})"
    assert record.trace_id == _ID  # type: ignore[attr-defined]


def test_unhandled_exception_reference_is_the_generated_id_when_none_was_sent() -> None:
    with TestClient(_app(), raise_server_exceptions=False) as client:
        response = client.get("/boom")

    request_id = response.headers[REQUEST_ID_HEADER]
    assert response.json()["errors"] == {"reference": request_id}


def test_unhandled_exception_without_a_request_id_falls_back_to_a_short_reference() -> None:
    with TestClient(_app(with_middleware=False), raise_server_exceptions=False) as client:
        response = client.get("/boom")

    reference = response.json()["errors"]["reference"]
    assert len(reference) == 8
    assert response.json()["message"].endswith(f"(Mã tham chiếu: {reference})")
    assert REQUEST_ID_HEADER not in response.headers


def test_a_5xx_application_exception_carries_the_request_id(records: _Records) -> None:
    with TestClient(_app()) as client:
        response = client.get("/server-error", headers={REQUEST_ID_HEADER: _ID})

    assert response.status_code == 500
    body = response.json()
    assert body["message"] == f"{ErrorCode.INTERNAL_ERROR.message} (Mã tham chiếu: {_ID})"
    assert body["errors"] == {"step": "index", "reference": _ID}
    assert response.headers[REQUEST_ID_HEADER] == _ID
    assert any(
        f"ref={_ID}" in r.getMessage() and r.trace_id == _ID  # type: ignore[attr-defined]
        for r in records.records
    )


def test_a_4xx_application_exception_is_unchanged() -> None:
    with TestClient(_app()) as client:
        response = client.get("/client-error", headers={REQUEST_ID_HEADER: _ID})

    assert response.status_code == ErrorCode.INVALID_QUERY.http_status
    assert response.json() == {
        "code": ErrorCode.INVALID_QUERY.code,
        "message": ErrorCode.INVALID_QUERY.message,
    }
    assert response.headers[REQUEST_ID_HEADER] == _ID


def test_an_infrastructure_failure_on_a_chat_route_shows_the_request_id() -> None:
    with TestClient(_app()) as client:
        response = client.get("/api/v1/chat/redis-down", headers={REQUEST_ID_HEADER: _ID})

    assert response.status_code == ErrorCode.TASK_QUEUE_UNAVAILABLE.http_status
    body = response.json()
    assert body["errors"] == {"reference": _ID}
    assert body["message"].endswith(f"(Mã tham chiếu: {_ID})")
