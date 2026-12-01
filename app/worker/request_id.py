"""Carries the request id (`app.core.observability.request_id`) from the HTTP request that
queues a Celery task into the worker that runs it, so e.g. an `embed_chunks` run logs under
the id of the `POST /ingestion/embedding` that queued it.

- Publisher (API process): `before_task_publish` copies the bound id into the message
  headers. Nothing is added when no id is bound (a Beat-scheduled task).
- Worker: `task_prerun` binds the header's id as the log `trace_id`, `task_postrun` unbinds
  it. A task without the header logs `-`, as before.
- `setup_logging`: connecting any receiver stops Celery from replacing the root handlers
  with its own (format without `trace_id`, and without the redaction filter), so the worker
  and Beat log through `configure_logging()` like the API process does.

Imported by `app.worker.celery_app`, which both the API process and the worker load.
"""

from __future__ import annotations

import contextlib
import logging
from contextvars import Token
from typing import Any

from celery.signals import before_task_publish, setup_logging, task_postrun, task_prerun

from app.core.observability.logging_config import bind_trace_id, configure_logging, unbind_trace_id
from app.core.observability.request_id import current_request_id, is_valid_request_id

# Message header holding the id. Celery copies custom headers onto `task.request`.
REQUEST_ID_TASK_HEADER = "x_request_id"

# task id -> the token `task_prerun` bound, for `task_postrun` to reset.
_bound: dict[str, Token[str]] = {}


@setup_logging.connect
def _use_app_logging(loglevel: int | str | None = None, **kwargs: Any) -> None:
    del kwargs
    configure_logging()
    if loglevel:
        logging.getLogger().setLevel(loglevel)


@before_task_publish.connect
def _add_request_id_header(headers: dict[str, Any] | None = None, **kwargs: Any) -> None:
    del kwargs
    request_id = current_request_id()
    if headers is not None and request_id is not None:
        headers.setdefault(REQUEST_ID_TASK_HEADER, request_id)


@task_prerun.connect
def _bind_task_request_id(task_id: str | None = None, task: Any = None, **kwargs: Any) -> None:
    del kwargs
    if task_id is None or task is None:
        return
    request_id = task.request.get(REQUEST_ID_TASK_HEADER)
    if isinstance(request_id, str) and is_valid_request_id(request_id):
        _bound[task_id] = bind_trace_id(request_id)


@task_postrun.connect
def _unbind_task_request_id(task_id: str | None = None, **kwargs: Any) -> None:
    del kwargs
    token = _bound.pop(task_id, None) if task_id is not None else None
    if token is not None:
        # A token made in another context (never expected here) cannot reset this one.
        with contextlib.suppress(ValueError):
            unbind_trace_id(token)
