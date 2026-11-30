import asyncio

import pytest
from fastapi.testclient import TestClient

from app.api.v1 import health as health_module


def _all_dependencies_up(monkeypatch) -> None:
    async def _fake_check_database() -> dict[str, object]:
        return {"status": "up", "response_time_ms": 1}

    def _fake_sync_check() -> dict[str, object]:
        return {"status": "up", "response_time_ms": 1}

    monkeypatch.setattr(health_module, "_check_database", _fake_check_database)
    monkeypatch.setattr(health_module, "_check_redis_sync", _fake_sync_check)
    monkeypatch.setattr(health_module, "_check_qdrant_sync", _fake_sync_check)


def test_health_check_endpoint(client: TestClient, monkeypatch) -> None:
    """Test /api/v1/health returns healthy status when every dependency is up."""
    _all_dependencies_up(monkeypatch)
    monkeypatch.setattr(health_module, "outbox_health", lambda: {"pending": 0, "dead": 0})

    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 1000
    data = body["data"]
    assert data["status"] == "healthy"
    assert "service" in data
    assert data["usageOutbox"] == {"pending": 0, "dead": 0}


def test_health_reports_degraded_when_dead_letter_queue_is_non_empty(
    client: TestClient, monkeypatch
) -> None:
    _all_dependencies_up(monkeypatch)
    monkeypatch.setattr(health_module, "outbox_health", lambda: {"pending": 2, "dead": 3})

    response = client.get("/api/v1/health")

    data = response.json()["data"]
    assert data["status"] == "degraded"
    assert data["usageOutbox"] == {"pending": 2, "dead": 3}


def test_liveness_is_200_without_touching_any_dependency(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _must_not_run(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise AssertionError("liveness must not check dependencies")

    async def _must_not_run_async() -> dict[str, object]:
        raise AssertionError("liveness must not check dependencies")

    monkeypatch.setattr(health_module, "_check_database", _must_not_run_async)
    monkeypatch.setattr(health_module, "_check_redis_sync", _must_not_run)
    monkeypatch.setattr(health_module, "_check_qdrant_sync", _must_not_run)
    monkeypatch.setattr(health_module, "outbox_health", _must_not_run)

    response = client.get("/api/v1/health/live", headers={"X-Internal-Secret": ""})

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readiness_is_200_when_every_dependency_is_up(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _all_dependencies_up(monkeypatch)

    response = client.get("/api/v1/health/ready", headers={"X-Internal-Secret": ""})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert set(body["components"]) == {"database", "qdrant", "redis"}


@pytest.mark.parametrize("failing", ["database", "redis", "qdrant"])
def test_readiness_is_503_with_details_when_a_dependency_is_down(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    _all_dependencies_up(monkeypatch)
    down: dict[str, object] = {"status": "down", "error": f"{failing} refused"}
    if failing == "database":

        async def _down_database() -> dict[str, object]:
            return down

        monkeypatch.setattr(health_module, "_check_database", _down_database)
    else:
        monkeypatch.setattr(health_module, f"_check_{failing}_sync", lambda: down)

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["components"][failing] == down
    assert all(
        body["components"][name]["status"] == "up"
        for name in ("database", "redis", "qdrant")
        if name != failing
    )


def test_readiness_is_503_when_a_check_hangs(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _all_dependencies_up(monkeypatch)
    monkeypatch.setattr(health_module, "_CHECK_TIMEOUT_SECONDS", 0)

    async def _hanging_database() -> dict[str, object]:
        await asyncio.sleep(5)
        return {"status": "up"}

    monkeypatch.setattr(health_module, "_check_database", _hanging_database)

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json()["components"]["database"] == {"status": "down", "error": "timed out"}


def test_health_stays_200_when_a_dependency_is_down(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _all_dependencies_up(monkeypatch)
    monkeypatch.setattr(
        health_module, "_check_redis_sync", lambda: {"status": "down", "error": "refused"}
    )
    monkeypatch.setattr(health_module, "outbox_health", lambda: {"pending": 0, "dead": 0})

    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["data"]["status"] == "unhealthy"
