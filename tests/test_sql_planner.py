"""Tests for the schema-driven LLM SQL query planner and read-only SQLite sandbox."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from backend.data_connectors import ingest_dataset_bytes
from backend.db import init_db, reset_db_state
from backend.tools.sql_planner import (
    SQLQueryPlan,
    build_workspace_sqlite_conn,
    execute_read_only_sql,
    plan_and_execute_sql,
    validate_read_only_sql,
)
from backend.workspaces import create_workspace


@pytest.fixture()
def mock_db():
    reset_db_state()
    db = init_db(force_mock=True)
    yield db
    reset_db_state()


def test_validate_read_only_sql_safety():
    # Allowed
    assert validate_read_only_sql("SELECT * FROM sales")[0] is True
    assert validate_read_only_sql("WITH x AS (SELECT 1 AS a) SELECT * FROM x;")[0] is True
    assert validate_read_only_sql("SELECT * FROM notes WHERE status != 'delete'")[0] is True

    # Blocked
    for bad in [
        "",
        "DELETE FROM sales",
        "DROP TABLE sales",
        "UPDATE sales SET revenue = 0",
        "INSERT INTO sales VALUES (1)",
        "PRAGMA table_info(sales)",
        "ATTACH DATABASE 'foo.db' AS foo",
        "SELECT 1; DROP TABLE sales",
    ]:
        ok, msg = validate_read_only_sql(bad)
        assert ok is False, f"Expected blocked SQL: {bad}"
        assert msg


def test_cross_dataset_join_filters_and_ratios(mock_db):
    ws = create_workspace(name="Ops Multi-Table", currency_symbol="$", currency_code="USD")
    ws_id = ws["workspace_id"]

    orders_csv = (
        "order_id,sku,region,units,revenue,profit\n"
        "O1,A1,North,10,1000,400\n"
        "O2,A1,South,5,500,150\n"
        "O3,B2,North,20,400,120\n"
        "O4,C3,East,2,800,320\n"
    ).encode("utf-8")
    stock_csv = (
        "sku,product_name,on_hand\n"
        "A1,Widget Pro,12\n"
        "B2,Cable Pack,100\n"
        "C3,Sensor X,3\n"
    ).encode("utf-8")

    ingest_dataset_bytes(workspace_id=ws_id, raw_bytes=orders_csv, filename="orders.csv", dataset_name="orders")
    ingest_dataset_bytes(workspace_id=ws_id, raw_bytes=stock_csv, filename="inventory.csv", dataset_name="inventory")

    from backend.workspaces import get_workspace
    ws_full = get_workspace(ws_id)
    conn, catalog = build_workspace_sqlite_conn(ws_id, ws_full["datasets"])
    try:
        assert {t["table_name"] for t in catalog} == {"orders", "inventory"}

        # Multi-filter + derived ratio + cross-dataset JOIN
        sql = (
            "SELECT o.sku, i.product_name, i.on_hand, o.revenue, "
            "ROUND(o.profit * 1.0 / NULLIF(o.units, 0), 2) AS profit_per_unit "
            "FROM orders o JOIN inventory i ON o.sku = i.sku "
            "WHERE o.region = 'North' "
            "ORDER BY o.revenue DESC"
        )
        res = execute_read_only_sql(conn, sql)
        assert res["row_count"] == 2
        assert res["rows"][0]["product_name"] == "Widget Pro"
        assert res["rows"][0]["profit_per_unit"] == 40.0
        assert res["rows"][0]["on_hand"] == 12
        assert res["rows"][1]["sku"] == "B2"
    finally:
        conn.close()


def test_sql_planner_retry_on_bad_sql_and_missing_data(mock_db):
    ws = create_workspace(name="Retry Test", currency_symbol="$", currency_code="USD")
    ws_id = ws["workspace_id"]
    csv_data = b"product,revenue\nAlpha,100\nBeta,300\n"
    ingest_dataset_bytes(workspace_id=ws_id, raw_bytes=csv_data, filename="sales.csv", dataset_name="sales")

    from backend.workspaces import get_workspace
    ws_full = get_workspace(ws_id)
    conn, catalog = build_workspace_sqlite_conn(ws_id, ws_full["datasets"])

    class FakeStructured:
        def __init__(self, responses):
            self.responses = list(responses)
            self.calls = 0

        def invoke(self, _prompt):
            item = self.responses[min(self.calls, len(self.responses) - 1)]
            self.calls += 1
            return item

    class FakeLLM:
        def __init__(self, responses):
            self.structured = FakeStructured(responses)

        def with_structured_output(self, _schema):
            return self.structured

    try:
        # First SQL has invalid column -> auto-retry fixes it
        fake = FakeLLM([
            SQLQueryPlan(
                can_answer=True,
                intent="ranking",
                headline="Top Product",
                sql="SELECT nonexistent_col FROM sales",
            ),
            SQLQueryPlan(
                can_answer=True,
                intent="ranking",
                headline="Top Product",
                sql="SELECT product, revenue FROM sales ORDER BY revenue DESC LIMIT 1",
                chart_type="bar",
                label_column="product",
                value_column="revenue",
            ),
        ])
        with patch("backend.tools.sql_planner.get_llm_candidates", return_value=[(fake, "fake:test")]):
            plan, res, label = plan_and_execute_sql(user_query="top product", conn=conn, catalog=catalog)
        assert label == "fake:test"
        assert fake.structured.calls == 2
        assert res is not None
        assert res["rows"][0]["product"] == "Beta"

        # Missing data returns can_answer=False cleanly without running SQL
        fake_missing = FakeLLM([
            SQLQueryPlan(
                can_answer=False,
                missing_reason="No churn column exists. Available: product, revenue.",
                headline="No churn data available",
            )
        ])
        with patch("backend.tools.sql_planner.get_llm_candidates", return_value=[(fake_missing, "fake:test")]):
            plan_m, res_m, _ = plan_and_execute_sql(user_query="what is churn rate?", conn=conn, catalog=catalog)
        assert plan_m.can_answer is False
        assert res_m is None

        # Primary provider raises error -> automatically falls back to secondary provider
        class FailingStructured:
            def invoke(self, _prompt):
                raise RuntimeError("primary API timeout")

        class FailingLLM:
            def with_structured_output(self, _schema):
                return FailingStructured()

        fake_backup = FakeLLM([
            SQLQueryPlan(
                can_answer=True,
                intent="ranking",
                headline="Top Product",
                sql="SELECT product, revenue FROM sales ORDER BY revenue DESC LIMIT 1",
            )
        ])
        with patch(
            "backend.tools.sql_planner.get_llm_candidates",
            return_value=[(FailingLLM(), "gemini:primary"), (fake_backup, "grok:backup")],
        ):
            _plan_f, res_f, label_f = plan_and_execute_sql(user_query="top product", conn=conn, catalog=catalog)
        assert label_f == "grok:backup"
        assert res_f is not None
        assert res_f["rows"][0]["product"] == "Beta"
    finally:
        conn.close()
