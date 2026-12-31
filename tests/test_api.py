"""FastAPI endpoint & SSE streaming smoke tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.db import init_db, reset_db_state
from backend.main import app
from backend.seed_data import seed_database


@pytest.fixture()
def client():
    reset_db_state()
    db = init_db(force_mock=True)
    seed_database(db, force=True)
    with TestClient(app) as c:
        yield c
    reset_db_state()


def test_health_and_frontend_served(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["db"]["connected"] is True

    idx = client.get("/")
    assert idx.status_code == 200
    assert "AntiEngine" in idx.text


def test_data_explorer_endpoints(client):
    ov = client.get("/api/data/overview/stats")
    assert ov.status_code == 200
    assert ov.json()["sku_count"] == 14

    inv = client.get("/api/data/inventory?search=NovaBuds")
    assert inv.status_code == 200
    assert inv.json()["total"] == 1
    assert inv.json()["items"][0]["sku"] == "EL-101"

    bad = client.get("/api/data/unknown_collection")
    assert bad.status_code == 400


def test_workflow_run_stream_history_delete(client):
    # Synchronous run
    r = client.post("/api/workflows/run", json={"query": "Analyze stockout risk and reorder plan"})
    assert r.status_code == 200
    wf = r.json()
    wf_id = wf["workflow_id"]
    assert wf["status"] == "completed"

    # History listing
    hist = client.get("/api/workflows")
    assert hist.status_code == 200
    assert any(i["workflow_id"] == wf_id for i in hist.json()["items"])

    # SSE stream endpoint
    with client.stream(
        "POST",
        "/api/workflows/stream",
        json={"query": "Compare regional sales performance vs warehouse utilization"},
    ) as stream_res:
        assert stream_res.status_code == 200
        raw = "".join(stream_res.iter_text())
        assert "event: workflow_started" in raw
        assert "event: node_start" in raw
        assert "event: tool_call" in raw
        assert "event: checkpoint" in raw
        assert "event: workflow_completed" in raw

    # Delete workflow
    deleted = client.delete(f"/api/workflows/{wf_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert client.get(f"/api/workflows/{wf_id}").status_code == 404
