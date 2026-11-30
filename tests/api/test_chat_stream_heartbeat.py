"""SSE heartbeat (`CHAT_STREAM_HEARTBEAT_SECONDS`): a `: ping` comment is sent while the
stream is silent, and the real events pass through unchanged and in order."""

import asyncio
from collections.abc import AsyncGenerator, Generator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_backend_java_client, get_graph_models
from app.core.config import settings
from app.main import app
from app.services import chat_stream_service
from app.services.chat_stream_service import SSE_HEARTBEAT, with_heartbeat

_TOKEN = 'event: token\ndata: "Xin "\n\n'
_STATUS = 'event: status\ndata: {"stage": "generating"}\n\n'
_DONE = "event: done\ndata: {}\n\n"

# Tiny interval so a gap of a few intervals is a few tens of milliseconds of real time.
_INTERVAL = 0.01


async def _scripted(steps: list[str | float]) -> AsyncGenerator[str, None]:
    """Yields each str; sleeps for each float (a silent gap in the stream)."""

    for step in steps:
        if isinstance(step, float):
            await asyncio.sleep(step)
        else:
            yield step


async def _collect(stream: AsyncGenerator[str, None]) -> list[str]:
    return [chunk async for chunk in stream]


def _without_pings(chunks: list[str]) -> list[str]:
    return [c for c in chunks if c != SSE_HEARTBEAT]


@pytest.mark.asyncio
async def test_silent_gap_gets_pings_and_real_events_are_unchanged() -> None:
    chunks = await _collect(
        with_heartbeat(_scripted([_STATUS, _INTERVAL * 6, _TOKEN, _DONE]), _INTERVAL)
    )

    assert _without_pings(chunks) == [_STATUS, _TOKEN, _DONE]
    pings_at = [i for i, c in enumerate(chunks) if c == SSE_HEARTBEAT]
    assert pings_at, "a gap of several intervals must send at least one ping"
    # Every ping sits inside the gap: after the status event, before the token.
    assert all(chunks.index(_STATUS) < i < chunks.index(_TOKEN) for i in pings_at)


@pytest.mark.asyncio
async def test_ping_is_an_sse_comment() -> None:
    assert SSE_HEARTBEAT == ": ping\n\n"


@pytest.mark.asyncio
async def test_silence_before_the_first_event_is_covered() -> None:
    chunks = await _collect(with_heartbeat(_scripted([_INTERVAL * 6, _DONE]), _INTERVAL))

    assert chunks[0] == SSE_HEARTBEAT
    assert chunks[-1] == _DONE


@pytest.mark.asyncio
async def test_a_stream_that_never_goes_silent_gets_no_ping() -> None:
    chunks = await _collect(with_heartbeat(_scripted([_STATUS, _TOKEN, _DONE]), 10.0))

    assert chunks == [_STATUS, _TOKEN, _DONE]


@pytest.mark.asyncio
async def test_zero_interval_disables_the_heartbeat() -> None:
    chunks = await _collect(with_heartbeat(_scripted([_STATUS, 0.05, _TOKEN, _DONE]), 0))

    assert chunks == [_STATUS, _TOKEN, _DONE]


@pytest.mark.asyncio
async def test_inner_stream_is_not_cancelled_by_a_ping() -> None:
    """The pending read is waited on across pings, never cancelled - cancelling it would
    throw into the inner generator (a queue.get() in production) and end the turn's stream."""

    queue: asyncio.Queue[str | None] = asyncio.Queue()
    cancelled = False

    async def _queue_reader() -> AsyncGenerator[str, None]:
        nonlocal cancelled
        try:
            while (item := await queue.get()) is not None:
                yield item
        except asyncio.CancelledError:
            cancelled = True
            raise

    async def _producer() -> None:
        await asyncio.sleep(_INTERVAL * 5)
        await queue.put(_TOKEN)
        await asyncio.sleep(_INTERVAL * 5)
        await queue.put(_DONE)
        await queue.put(None)

    producer = asyncio.create_task(_producer())
    chunks = await _collect(with_heartbeat(_queue_reader(), _INTERVAL))
    await producer

    assert not cancelled
    assert _without_pings(chunks) == [_TOKEN, _DONE]
    assert chunks.count(SSE_HEARTBEAT) >= 2


@pytest.mark.asyncio
async def test_closing_the_wrapper_closes_the_inner_stream() -> None:
    """Client disconnect: Starlette stops iterating the response body; the inner
    generator must not be left suspended forever."""

    closed = asyncio.Event()

    async def _never_ending() -> AsyncGenerator[str, None]:
        try:
            yield _STATUS
            await asyncio.Event().wait()
            yield _TOKEN  # pragma: no cover - never reached
        finally:
            closed.set()

    stream = with_heartbeat(_never_ending(), _INTERVAL)
    assert await anext(stream) == _STATUS
    assert await anext(stream) == SSE_HEARTBEAT
    await stream.aclose()

    assert closed.is_set()


@pytest.fixture
def _stubbed_endpoint_deps() -> Generator[None, None, None]:
    app.dependency_overrides[get_backend_java_client] = lambda: object()
    app.dependency_overrides[get_graph_models] = lambda: object()
    yield
    app.dependency_overrides.pop(get_backend_java_client, None)
    app.dependency_overrides.pop(get_graph_models, None)


def test_chat_stream_endpoint_sends_pings_during_a_silent_turn(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, _stubbed_endpoint_deps: None
) -> None:
    monkeypatch.setattr(settings, "CHAT_STREAM_HEARTBEAT_SECONDS", _INTERVAL)

    async def _slow_turn(*_args: Any, **_kwargs: Any) -> AsyncGenerator[str, None]:
        return _scripted([_STATUS, _INTERVAL * 6, _TOKEN, _DONE])

    monkeypatch.setattr(chat_stream_service.ChatStreamService, "open_stream", _slow_turn)

    with client.stream(
        "POST", "/api/v1/chat/stream", json={"conversation_id": "conv-1", "message": "hi"}
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())

    assert SSE_HEARTBEAT in body
    assert body.replace(SSE_HEARTBEAT, "") == _STATUS + _TOKEN + _DONE
