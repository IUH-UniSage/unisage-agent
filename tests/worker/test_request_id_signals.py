"""The request id travels from the HTTP request that queues a Celery task to the worker
that runs it (`app.worker.request_id`)."""

import logging
from typing import Any

import pytest
from celery.app.task import Context

from app.core.observability.logging_config import (
    SecretRedactionFilter,
    TraceIdFilter,
    bind_trace_id,
    current_trace_id,
    unbind_trace_id,
)
from app.worker import request_id as signals
from app.worker.celery_app import celery_app


class _Task:
    def __init__(self, headers: dict[str, Any]) -> None:
        self.request = Context(headers)


def test_publishing_inside_a_request_adds_its_id_to_the_message_headers() -> None:
    headers: dict[str, Any] = {"task": "embed_chunks"}

    token = bind_trace_id("gw-req-0123456789")
    try:
        signals._add_request_id_header(headers=headers)
    finally:
        unbind_trace_id(token)

    assert headers[signals.REQUEST_ID_TASK_HEADER] == "gw-req-0123456789"


def test_publishing_outside_a_request_adds_nothing() -> None:
    headers: dict[str, Any] = {"task": "drain_usage_outbox"}

    signals._add_request_id_header(headers=headers)

    assert signals.REQUEST_ID_TASK_HEADER not in headers


def test_the_worker_binds_the_header_for_the_task_and_unbinds_after() -> None:
    task = _Task({signals.REQUEST_ID_TASK_HEADER: "gw-req-0123456789"})

    signals._bind_task_request_id(task_id="task-1", task=task)
    during = current_trace_id()
    signals._unbind_task_request_id(task_id="task-1")

    assert during == "gw-req-0123456789"
    assert current_trace_id() is None


def test_a_task_without_or_with_an_invalid_header_binds_nothing() -> None:
    for headers in ({}, {signals.REQUEST_ID_TASK_HEADER: "bad id\nforged"}):
        signals._bind_task_request_id(task_id="task-2", task=_Task(headers))
        assert current_trace_id() is None
        signals._unbind_task_request_id(task_id="task-2")


def test_the_worker_keeps_the_app_log_format_and_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a `setup_logging` receiver Celery would replace the root handlers with its
    own: no `trace_id` in the format and no secret redaction."""

    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    saved_setup = celery_app.log.already_setup
    # setup_logging_subsystem exports these for forked children.
    for name in ("_MP_FORK_LOGLEVEL_", "_MP_FORK_LOGFILE_", "_MP_FORK_LOGFORMAT_"):
        monkeypatch.delenv(name, raising=False)
    try:
        celery_app.log.already_setup = False
        celery_app.log.setup_logging_subsystem(loglevel=logging.INFO)

        assert root.handlers
        for handler in root.handlers:
            filters = {type(f) for f in handler.filters}
            assert {SecretRedactionFilter, TraceIdFilter} <= filters
    finally:
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
        celery_app.log.already_setup = saved_setup
