"""`RequestIdMiddleware` and the `X-Request-ID` contract shared with the gateway and
backend-java: keep a valid incoming id, replace anything else with a UUID v4, bind it for
logging for the whole request (streamed body included) and echo it on the response."""

import asyncio
import uuid
from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from starlette.types import Message, Receive, Scope, Send

from app.core.errors.public_errors import short_reference
from app.core.observability.logging_config import current_trace_id
from app.core.observability.request_id import (
    REQUEST_ID_HEADER,
    RequestIdMiddleware,
    current_request_id,
    is_valid_request_id,
    resolve_request_id,
)


def _is_uuid4(value: str) -> bool:
    try:
        return uuid.UUID(value).version == 4 and str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _app() -> FastAPI:
    app = FastAPI()

    @app.get("/id")
    async def read_id() -> dict[str, str | None]:
        return {"bound": current_trace_id()}

    @app.get("/stream")
    async def stream() -> StreamingResponse:
        async def chunks() -> AsyncIterator[str]:
            for index in range(3):
                await asyncio.sleep(0)
                # Read while the body is being sent, after the handler returned.
                yield f"data: {index} {current_trace_id()}\n\n"

        return StreamingResponse(chunks(), media_type="text/event-stream")

    @app.get("/task")
    async def background_task() -> dict[str, str | None]:
        # A task started by the request (like the chat turn) copies its context.
        return {"bound": await asyncio.create_task(_read_trace_id())}

    app.add_middleware(RequestIdMiddleware)
    return app


async def _read_trace_id() -> str | None:
    return current_trace_id()


@pytest.mark.parametrize(
    "value",
    ["abcd1234", "a" * 64, "0f8fad5b-d9cb-469f-a165-70867728950e", "req_1.2-3_abc"],
)
def test_a_valid_id_is_kept(value: str) -> None:
    assert is_valid_request_id(value)
    assert resolve_request_id(value) == value


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "short",
        "a" * 65,
        "has space1",
        "abcd1234\n",
        "abcd1234\r\nX-Evil: 1",
        "abcd1234]: forged",
        "ümlaut1234",
    ],
)
def test_an_invalid_or_missing_id_is_replaced_by_a_uuid4(value: str | None) -> None:
    resolved = resolve_request_id(value)

    assert resolved != value
    assert _is_uuid4(resolved)


def test_middleware_keeps_a_valid_header_binds_it_and_echoes_it() -> None:
    with TestClient(_app()) as client:
        response = client.get("/id", headers={REQUEST_ID_HEADER: "gw-0123456789"})

    assert response.json() == {"bound": "gw-0123456789"}
    assert response.headers[REQUEST_ID_HEADER] == "gw-0123456789"


def test_middleware_replaces_an_invalid_header() -> None:
    with TestClient(_app()) as client:
        response = client.get("/id", headers={REQUEST_ID_HEADER: "bad id\twith tab"})

    request_id = response.headers[REQUEST_ID_HEADER]
    assert _is_uuid4(request_id)
    assert response.json() == {"bound": request_id}


def test_middleware_generates_an_id_when_none_is_sent() -> None:
    with TestClient(_app()) as client:
        first = client.get("/id").headers[REQUEST_ID_HEADER]
        second = client.get("/id").headers[REQUEST_ID_HEADER]

    assert _is_uuid4(first)
    assert _is_uuid4(second)
    assert first != second


def test_middleware_keeps_streaming_and_binds_the_id_for_the_whole_body() -> None:
    with (
        TestClient(_app()) as client,
        client.stream("GET", "/stream", headers={REQUEST_ID_HEADER: "stream-req-1"}) as response,
    ):
        assert response.headers[REQUEST_ID_HEADER] == "stream-req-1"
        assert response.headers["content-type"].startswith("text/event-stream")
        events = [line for line in response.iter_lines() if line]

    assert events == [f"data: {index} stream-req-1" for index in range(3)]


def test_a_task_started_by_the_request_inherits_the_id() -> None:
    with TestClient(_app()) as client:
        response = client.get("/task", headers={REQUEST_ID_HEADER: "task-req-01"})

    assert response.json() == {"bound": "task-req-01"}


@pytest.mark.asyncio
async def test_the_binding_ends_with_the_request_even_when_it_fails() -> None:
    seen: list[str | None] = []

    async def failing_app(scope: Scope, receive: Receive, send: Send) -> None:
        seen.append(current_request_id())
        raise RuntimeError("boom")

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Message) -> None:
        del message

    scope: Scope = {"type": "http", "headers": [(b"x-request-id", b"gone-after-1")]}
    with pytest.raises(RuntimeError):
        await RequestIdMiddleware(failing_app)(scope, receive, send)

    assert seen == ["gone-after-1"]
    assert scope["state"]["request_id"] == "gone-after-1"
    assert current_request_id() is None


@pytest.mark.asyncio
async def test_each_streamed_chunk_is_forwarded_as_it_is_sent_not_buffered() -> None:
    sent: list[Message] = []
    forwarded_before_next_chunk: list[int] = []

    async def sse_app(scope: Scope, receive: Receive, send: Send) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        for index in range(3):
            await send(
                {
                    "type": "http.response.body",
                    "body": f"data: {index}\n\n".encode(),
                    "more_body": True,
                }
            )
            forwarded_before_next_chunk.append(len(sent))
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Message) -> None:
        sent.append(message)

    scope: Scope = {"type": "http", "headers": [(b"x-request-id", b"sse-req-0001")]}
    await RequestIdMiddleware(sse_app)(scope, receive, send)

    # Start + chunk 1 were already out when chunk 2 was produced, and so on.
    assert forwarded_before_next_chunk == [2, 3, 4]
    assert (b"x-request-id", b"sse-req-0001") in sent[0]["headers"]
    assert (b"content-type", b"text/event-stream") in sent[0]["headers"]
    assert [message["body"] for message in sent[1:4]] == [
        b"data: 0\n\n",
        b"data: 1\n\n",
        b"data: 2\n\n",
    ]


@pytest.mark.asyncio
async def test_a_non_http_scope_is_passed_through_untouched() -> None:
    seen: list[Scope] = []

    async def inner(scope: Scope, receive: Receive, send: Send) -> None:
        seen.append(scope)

    scope: Scope = {"type": "lifespan"}
    await RequestIdMiddleware(inner)(scope, None, None)  # type: ignore[arg-type]

    assert seen == [{"type": "lifespan"}]


def test_the_real_app_echoes_the_request_id(client: TestClient) -> None:
    response = client.get("/", headers={REQUEST_ID_HEADER: "real-app-req-1"})

    assert response.status_code == 200
    assert response.headers[REQUEST_ID_HEADER] == "real-app-req-1"


def test_short_reference_is_a_literal_prefix_of_the_id() -> None:
    assert short_reference("0f8fad5b-d9cb-469f-a165-70867728950e") == "0f8fad5b"
    assert short_reference("ab-cd-ef-gh-ij") == "ab-cd-ef"
    assert short_reference(uuid.UUID(int=0).hex) == "00000000"
