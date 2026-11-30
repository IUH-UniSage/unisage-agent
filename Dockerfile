# Two images from one Dockerfile:
#
# - `runtime` (`docker build --target runtime`): the deployable image (k3s). No dev
#   extra, no tests, non-root, port 8402. One image, four roles - only the command
#   differs:
#     API:       (default CMD) gunicorn + uvicorn workers on ${APP_PORT:-8402}
#     worker:    celery -A app.worker.celery_app worker --loglevel=info
#     beat:      celery -A app.worker.celery_app beat --loglevel=info -s /tmp/celerybeat-schedule
#     migration: alembic upgrade head   (reads DB_URL through Settings, migrations/env.py)
#
# - `base` (the LAST stage, so the default target): the integration-harness image built
#   by tests/e2e/docker-compose.integration.yml without a `target:`. Same four roles plus
#   a test-runner, so it carries the `dev` extra and the tests. Keep it last - moving it
#   changes what that compose file builds.

# --- runtime: dependencies + source, built once, copied into the final stage ---
FROM python:3.12-slim AS runtime-build

WORKDIR /app

# uv installs fast from the lockfile - see https://docs.astral.sh/uv/guides/integration/docker/
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /uvx /usr/local/bin/

# Copy, not hardlink (the cache mount is another filesystem); compile .pyc now, since the
# non-root runtime user cannot write __pycache__ next to the source.
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

COPY pyproject.toml uv.lock ./
# Third-party dependencies only, in their own layer, so a source change does not reinstall them.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Bake the cl100k_base BPE file in at build time: app/rag/chunking/semantic.py loads it
# at import time, so without it every role would reach openaipublic.blob.core.windows.net
# on startup (and fail with no egress).
ENV TIKTOKEN_CACHE_DIR=/app/.tiktoken_cache
RUN /app/.venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY app ./app
COPY configs ./configs
COPY alembic.ini ./alembic.ini
COPY migrations ./migrations
# Installs the project itself (editable, pointing at /app): app/core/configs.py reads
# configs/ relative to the source tree, so the code must run from /app, not site-packages.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev \
    && /app/.venv/bin/python -m compileall -q app migrations

# --- runtime: the deployable image ---
FROM python:3.12-slim AS runtime

# No home directory, no shell login, fixed UID so a k8s securityContext can pin it.
RUN groupadd --system --gid 10001 unisage \
    && useradd --system --uid 10001 --gid unisage --no-create-home --shell /usr/sbin/nologin unisage

WORKDIR /app

# Owned by root, read-only to the app user: nothing in the image is written at runtime.
# Beat's schedule file goes to /tmp (`-s /tmp/celerybeat-schedule`).
COPY --from=runtime-build /app /app

# HOME=/tmp: the user has no home directory, and some libraries (onnxruntime telemetry)
# write a dotfile there; /tmp is the one writable path (an emptyDir under a read-only root).
ENV PATH="/app/.venv/bin:$PATH" \
    TIKTOKEN_CACHE_DIR=/app/.tiktoken_cache \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    WEB_CONCURRENCY=1 \
    APP_PORT=8402

USER 10001:10001

EXPOSE 8402

# exec: gunicorn is PID 1 and gets SIGTERM directly.
# --no-control-socket: gunicorn's admin socket wants a writable $XDG_RUNTIME_DIR/home; unused.
# --graceful-timeout 150: a pod being stopped lets an answer that is still streaming finish
#   (k8s terminationGracePeriodSeconds must be larger, e.g. 165).
# --timeout 180: with uvicorn workers this is only the worker heartbeat (the arbiter kills
#   a worker whose event loop is blocked that long), not a per-request limit - a long SSE
#   answer is never cut by it.
# --keep-alive 95: longer than the idle timeout of the proxy in front (cloudflared and
#   Traefik both reuse idle upstream connections for 90 s); a shorter origin keep-alive
#   closes connections the proxy is about to reuse, which surfaces as random 502s.
CMD ["sh", "-c", "exec gunicorn app.main:app -k uvicorn.workers.UvicornWorker -w \"${WEB_CONCURRENCY:-1}\" -b \"0.0.0.0:${APP_PORT:-8402}\" --graceful-timeout 150 --timeout 180 --keep-alive 95 --no-control-socket"]

# --- base: integration-harness image (default target, see the top of this file) ---
FROM python:3.12-slim AS base

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /uvx /usr/local/bin/

COPY pyproject.toml uv.lock ./
# Includes the `dev` extra (pytest, dnslib, cryptography, ...) - the
# test-runner service needs it and re-deriving a slimmer image just for the
# other three roles isn't worth the duplication for a test-only image.
RUN uv sync --frozen --extra dev

# Bakes the cl100k_base BPE file into the image at build time (this stage has
# normal internet access) so nothing at container runtime needs to reach
# openaipublic.blob.core.windows.net - the integration harness's network is
# intentionally DNS/egress-restricted (SSRF guard, rebinding-dns resolver),
# and app/rag/chunking/semantic.py loads this encoding at import time, which
# would otherwise fail every role built from this image (gunicorn, celery
# worker/beat, test-runner) before it ever got to serve a request.
ENV TIKTOKEN_CACHE_DIR=/app/.tiktoken_cache
RUN /app/.venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY app ./app
COPY configs ./configs
COPY tests ./tests
COPY alembic.ini ./alembic.ini
COPY migrations ./migrations

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

CMD ["gunicorn", "-w", "2", "-k", "uvicorn.workers.UvicornWorker", "-b", "0.0.0.0:8000", "app.main:app"]
