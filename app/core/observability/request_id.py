"""One request id per HTTP request, shared with the API Gateway and backend-java.

Contract (same in the gateway and backend-java): the `X-Request-ID` header carries the id.
An incoming value is kept only if it matches `[A-Za-z0-9._-]{8,64}` (anything else could
inject into a log line), otherwise a UUID v4 is generated. `RequestIdMiddleware` binds the
id as the log `trace_id` for the whole request (every log line of it carries the id),
stores it on `request.state.request_id` and echoes it on the response. Grep one id to get
the request's lines in all three services.

Pure ASGI on purpose, not `BaseHTTPMiddleware`: the chat endpoint streams SSE, and this
middleware only touches the `http.response.start` message, never the body.
"""

from __future__ import annotations

import re
import uuid

from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.observability.logging_config import bind_trace_id, current_trace_id, unbind_trace_id

REQUEST_ID_HEADER = "X-Request-ID"
_HEADER_KEY = REQUEST_ID_HEADER.lower().encode("latin-1")
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{8,64}")


def is_valid_request_id(value: str | None) -> bool:
    # fullmatch, not `^...$`: `$` also matches before a trailing newline.
    return value is not None and _VALID_REQUEST_ID.fullmatch(value) is not None


def resolve_request_id(incoming: str | None) -> str:
    """The incoming id when it is safe to log as-is, else a fresh UUID v4."""

    return incoming if incoming is not None and is_valid_request_id(incoming) else str(uuid.uuid4())


def current_request_id() -> str | None:
    """The id bound for this request/task (HTTP request, chat turn or Celery task), or
    None outside of one. Only ever a valid id, so it is safe to forward as a header."""

    trace_id = current_trace_id()
    return trace_id if is_valid_request_id(trace_id) else None


def request_id_of(request: Request) -> str | None:
    """The id `RequestIdMiddleware` gave this request. Read from the scope rather than the
    contextvar because the catch-all `Exception` handler runs in Starlette's
    `ServerErrorMiddleware`, outside every user middleware, after the binding is gone."""

    request_id = getattr(request.state, "request_id", None)
    if isinstance(request_id, str) and is_valid_request_id(request_id):
        return request_id
    return current_request_id()


def _incoming_request_id(scope: Scope) -> str | None:
    for key, value in scope.get("headers", ()):
        if key.lower() == _HEADER_KEY:
            decoded: str = value.decode("latin-1")
            return decoded
    return None


class RequestIdMiddleware:
    """Resolves the request id, binds it for logging during the whole request (including
    the streamed body and the background tasks it starts, which copy the context), and
    sets `X-Request-ID` on the response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = resolve_request_id(_incoming_request_id(scope))
        # Same dict `Request(scope).state` reads, including the one the catch-all
        # exception handler builds outside this middleware.
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = list(message.get("headers", ()))
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        token = bind_trace_id(request_id)
        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            unbind_trace_id(token)
