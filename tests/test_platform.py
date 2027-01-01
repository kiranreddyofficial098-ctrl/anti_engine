"""Tests for the generic multi-workspace, CSV/JSON upload, and domain registry platform."""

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


def test_registry_and_default_workspace(client):
    reg = client.get("/api/registry")
    assert reg.status_code == 200
    domain_ids = {d["domain_id"] for d in reg.json()["domains"]}
    assert {"retail_demo", "custom_dataset"}.issubset(domain_ids)

    ws = client.get("/api/workspaces")
    assert ws.status_code == 200
    assert any(w["workspace_id"] == "retail-demo" for w in ws.json()["items"])


def test_custom_workspace_csv_upload_and_generic_queries(client):
    # 1. Create a non-retail workspace (SaaS accounts)
    create_res = client.post(
        "/api/workspaces",
        json={"name": "Acme SaaS", "currency_symbol": "$", "currency_code": "USD"},
    )
    assert create_res.status_code == 200
    ws_id = create_res.json()["workspace_id"]

    # 2. Upload arbitrary CSV
    csv_data = (
        "account_name,plan,mrr,signup_date\n"
        "Alpha Corp,Enterprise,12000,2026-01-10\n"
        "Beta LLC,Pro,4500,2026-01-15\n"
        "Gamma Inc,Starter,1200,2026-02-01\n"
        "Delta Co,Enterprise,18000,2026-02-20\n"
        "Epsilon Ltd,Starter,800,2026-03-05\n"
        "Zeta Group,Enterprise,95000,2026-03-18\n"
    ).encode("utf-8")

    up_res = client.post(
        f"/api/workspaces/{ws_id}/datasets/upload",
        files={"file": ("accounts.csv", csv_data, "text/csv")},
        data={"name": "SaaS Accounts"},
    )
    assert up_res.status_code == 200
    ds = up_res.json()["dataset"]
    assert ds["row_count"] == 6
    assert "mrr" in ds["numeric_columns"]
    assert ds["primary_metric_column"] == "mrr"

    # 3. Browse uploaded rows
    rows_res = client.get(f"/api/workspaces/{ws_id}/datasets/{ds['dataset_id']}/rows?limit=3")
    assert rows_res.status_code == 200
    assert rows_res.json()["total"] == 6
    assert len(rows_res.json()["items"]) == 3

    # 4. Run dual best & worst query on custom dataset
    run_both = client.post(
        "/api/workflows/run",
        json={"workspace_id": ws_id, "query": "find the top 2 best and worst accounts by mrr"},
    )
    assert run_both.status_code == 200
    resp_both = run_both.json()["state_snapshot"]["final_response"]
    assert resp_both["presentation_mode"] == "generic_blocks"
    dual = next(b for b in resp_both["blocks"] if b["type"] == "dual_leaderboard")
    assert [i["label"] for i in dual["left_items"]] == ["Zeta Group", "Delta Co"]
    assert [i["label"] for i in dual["right_items"]] == ["Epsilon Ltd", "Gamma Inc"]

    # 5. Run outlier query
    run_out = client.post(
        "/api/workflows/run",
        json={"workspace_id": ws_id, "query": "detect outliers in mrr"},
    )
    assert run_out.status_code == 200
    assert run_out.json()["state_snapshot"]["plan"]["intent"] == "anomaly_detection"

    # 6. Ask about missing concept (stock/inventory) -> honest missing-data answer
    run_missing = client.post(
        "/api/workflows/run",
        json={"workspace_id": ws_id, "query": "which accounts are low on stock?"},
    )
    assert run_missing.status_code == 200
    st_miss = run_missing.json()["state_snapshot"]
    assert st_miss["plan"]["intent"] == "missing_data"
    assert "No stock / inventory data found" in st_miss["final_response"]["headline"]
    assert "mrr" in st_miss["final_response"]["executive_summary"]

    # 6b. Lowest performers + recommendation -> returns decisions and NO KPI strip
    run_rec = client.post(
        "/api/workflows/run",
        json={"workspace_id": ws_id, "query": "can you identify our lowest performers and give recommendation on what to do"},
    )
    assert run_rec.status_code == 200
    resp_rec = run_rec.json()["state_snapshot"]["final_response"]
    assert resp_rec["show_decisions"] is True
    assert len(resp_rec["decisions"]) >= 2
    assert resp_rec["kpis"] == []

    # 6c. Explicit summary request -> shows KPI strip
    run_sum = client.post(
        "/api/workflows/run",
        json={"workspace_id": ws_id, "query": "give me a summary of this dataset and key KPIs"},
    )
    assert run_sum.status_code == 200
    resp_sum = run_sum.json()["state_snapshot"]["final_response"]
    assert len(resp_sum["kpis"]) >= 1

    # 6d. Workspace long-term memory CRUD + rich thread memory recall
    mem_add = client.post(
        f"/api/workspaces/{ws_id}/memory",
        json={"content": "Focus on Enterprise plan retention", "category": "rule"},
    )
    assert mem_add.status_code == 200
    mem_id = mem_add.json()["memory_id"]

    mem_list = client.get(f"/api/workspaces/{ws_id}/memory")
    assert mem_list.status_code == 200
    assert any(m["memory_id"] == mem_id for m in mem_list.json()["items"])

    th_id = run_rec.json()["thread_id"]
    th_mem = client.get(f"/api/threads/{th_id}/memory")
    assert th_mem.status_code == 200
    assert th_mem.json()["count"] == 1
    assert "sample_rows" in th_mem.json()["turns"][0]

    assert client.delete(f"/api/workspaces/{ws_id}/memory/{mem_id}").status_code == 200

    # 7. Verify workspace isolation in workflow history
    ws_hist = client.get(f"/api/workflows?workspace_id={ws_id}")
    assert ws_hist.status_code == 200
    assert ws_hist.json()["count"] == 5
    demo_hist = client.get("/api/workflows?workspace_id=retail-demo")
    assert demo_hist.json()["count"] == 0

    # 8. Delete custom workspace cleanly
    del_res = client.delete(f"/api/workspaces/{ws_id}")
    assert del_res.status_code == 200
    assert client.get(f"/api/workspaces/{ws_id}").status_code == 404
