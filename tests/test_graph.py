"""Unit & integration tests for the LangGraph orchestration engine and MongoDB checkpointing."""

from __future__ import annotations

import pytest

from backend.agents.planner import validate_plan_node
from backend.checkpoint_saver import MongoDBCheckpointSaver
from backend.db import init_db, reset_db_state
from backend.graph import execute_workflow, route_after_validation
from backend.memory import get_workflow_detail, list_workflows, recall_thread_memory
from backend.seed_data import seed_database


@pytest.fixture()
def mock_db():
    reset_db_state()
    db = init_db(force_mock=True)
    seed_database(db, force=True)
    yield db
    reset_db_state()


def test_seed_data_populates_all_collections(mock_db):
    assert mock_db.warehouses.count_documents({}) == 4
    assert mock_db.suppliers.count_documents({}) == 4
    assert mock_db.inventory.count_documents({}) == 14
    assert mock_db.sales_transactions.count_documents({}) > 1500


def test_full_parallel_workflow_and_checkpoints(mock_db):
    record = execute_workflow("Which products are at critical stockout risk and how much should we reorder?")
    assert record["status"] == "completed"
    assert record["decision_count"] >= 2
    assert record["evidence_count"] >= 5
    assert record["tool_call_count"] >= 10

    state = record["state_snapshot"]
    assert "sales_research" in state["active_agents"]
    assert "inventory_research" in state["active_agents"]
    assert state["plan_validation"]["is_valid"] is True
    assert state["analysis_results"]["portfolio_kpis"]["critical_stockout_count"] >= 2
    assert state["final_response"]["kpis"]

    # Check MongoDB persistent checkpoints
    saver = MongoDBCheckpointSaver(mock_db)
    ckpts = saver.inspect_thread_checkpoints(record["workflow_id"])
    assert len(ckpts) >= 6

    # Verify workflow detail & listing
    items = list_workflows()
    assert len(items) == 1
    assert items[0]["checkpoint_count"] == len(ckpts)
    detail = get_workflow_detail(record["workflow_id"])
    assert detail is not None
    assert len(detail["checkpoints"]) == len(ckpts)


def test_sales_only_conditional_routing(mock_db):
    record = execute_workflow("Show me only revenue performance by category and top-selling SKUs over the last 90 days.")
    state = record["state_snapshot"]
    assert "sales_research" in state["active_agents"]
    assert "inventory_research" in state["skipped_agents"]
    assert state["sales_data"]["summary"]["transaction_count"] > 0
    assert not state.get("inventory_data")


def test_multi_turn_thread_memory_recall(mock_db):
    first = execute_workflow("Identify overstock items tying up working capital.")
    th_id = first["thread_id"]

    second = execute_workflow("Now audit supplier lead times for critical stockouts.", thread_id=th_id)
    assert second["thread_id"] == th_id
    assert len(second["state_snapshot"]["prior_memory"]) == 1
    assert second["state_snapshot"]["prior_memory"][0]["workflow_id"] == first["workflow_id"]
    # Ensure tool calls did NOT bleed across turns
    assert len(second["state_snapshot"]["tool_calls"]) < 20

    recalled = recall_thread_memory(th_id)
    assert len(recalled) == 2


def test_validator_rejects_invalid_plan_and_triggers_retry():
    bad_state = {
        "user_query": "Analyze stockout risk and revenue trends",
        "plan_attempts": 1,
        "max_plan_retries": 2,
        "plan": {
            "goal": "Bad plan",
            "time_window_days": 500,  # out of bounds
            "require_sales_agent": False,  # missing sales!
            "require_inventory_agent": True,
            "tasks": [
                {"task_id": "T1", "agent": "inventory_research", "title": "bad", "description": "", "tools": ["hack_db_tool"]}
            ],
        },
    }
    res = validate_plan_node(bad_state)
    assert res["plan_validation"]["is_valid"] is False
    assert res["plan_validation"]["score"] < 1.0
    assert len(res["plan_validation"]["issues"]) >= 3

    next_node = route_after_validation({**bad_state, **res})
    assert next_node == "planner"


def test_top_2_lowest_selling_products_intent(mock_db):
    record = execute_workflow("top 2 lowest selling products")
    state = record["state_snapshot"]
    plan = state["plan"]
    resp = state["final_response"]

    assert plan["sort_direction"] == "asc"
    assert plan["result_limit"] == 2
    assert resp["presentation_mode"] == "top_products"
    assert resp["sort_direction"] == "asc"
    assert resp["ranking_label"] == "Lowest"
    assert "Lowest 2" in resp["headline"]
    assert resp["show_decisions"] is False

    all_by_rev = sorted(state["sales_data"]["by_sku"], key=lambda x: x["revenue_usd"])
    expected_skus = [all_by_rev[0]["sku"], all_by_rev[1]["sku"]]
    actual_skus = [item["sku"] for item in resp["top_overall_rev"]]
    assert actual_skus == expected_skus
    assert all(0 <= item["bar_pct"] <= 100 for item in resp["top_overall_rev"])

    # Chart must also reflect lowest SKUs, not highest SKUs
    chart_skus = [c["label"] for c in resp["selected_charts"][0]["data"]]
    assert chart_skus[:2] == expected_skus


def test_top_2_highest_selling_products_intent(mock_db):
    record = execute_workflow("top 2 highest selling products")
    state = record["state_snapshot"]
    resp = state["final_response"]

    assert state["plan"]["sort_direction"] == "desc"
    assert resp["ranking_label"] == "Top"
    all_by_rev = sorted(state["sales_data"]["by_sku"], key=lambda x: x["revenue_usd"], reverse=True)
    assert [item["sku"] for item in resp["top_overall_rev"]] == [all_by_rev[0]["sku"], all_by_rev[1]["sku"]]


def test_bottom_2_by_category_and_units_intent(mock_db):
    rec_cat = execute_workflow("bottom 2 products in each category")
    resp_cat = rec_cat["state_snapshot"]["final_response"]
    assert resp_cat["presentation_mode"] == "top_by_category"
    assert resp_cat["sort_direction"] == "asc"
    assert "Lowest 2" in resp_cat["headline"]
    for cat in resp_cat["top_by_category"]:
        revs = [p["revenue_usd"] for p in cat["products"]]
        assert revs == sorted(revs)

    rec_units = execute_workflow("3 least sold products by units")
    plan_u = rec_units["state_snapshot"]["plan"]
    resp_u = rec_units["state_snapshot"]["final_response"]
    assert plan_u["sort_direction"] == "asc"
    assert plan_u["ranking_metric"] == "units"
    assert plan_u["result_limit"] == 3
    all_by_units = sorted(rec_units["state_snapshot"]["sales_data"]["by_sku"], key=lambda x: x["units_sold"])
    assert [i["sku"] for i in resp_u["top_overall_units"]] == [x["sku"] for x in all_by_units[:3]]


def test_cross_domain_stock_check_for_top_10_products(mock_db):
    record = execute_workflow("can you check if we have enough stock for the top 10 selling products")
    state = record["state_snapshot"]
    plan = state["plan"]
    resp = state["final_response"]

    assert plan["intent"] == "stockout_risk"
    assert plan["require_sales_agent"] is True
    assert plan["require_inventory_agent"] is True
    assert plan["result_limit"] == 10
    assert resp["presentation_mode"] == "inventory_action"
    assert resp["show_decisions"] is True
    assert len(resp["decisions"]) >= 1
    assert resp["headline"].startswith("No —")
    assert "top 10 selling products" in resp["headline"]

    items = resp["stock_check_items"]
    assert len(items) == 10
    all_by_rev = sorted(state["sales_data"]["by_sku"], key=lambda x: x["revenue_usd"], reverse=True)[:10]
    assert [i["sku"] for i in items] == [s["sku"] for s in all_by_rev]
    assert sum(1 for i in items if i["stock_status"] == "CRITICAL_STOCKOUT") >= 1

    dos_chart = next(c for c in resp["selected_charts"] if c["key"] == "days_of_supply")
    assert len(dos_chart["data"]) == 10


def test_running_low_on_best_sellers_and_top_10_headline(mock_db):
    rec_inv = execute_workflow("are our best selling items running low on stock?")
    st_inv = rec_inv["state_snapshot"]
    assert st_inv["plan"]["intent"] == "stockout_risk"
    assert st_inv["final_response"]["presentation_mode"] == "inventory_action"
    assert st_inv["final_response"]["show_decisions"] is True

    rec_top = execute_workflow("top 10 selling products")
    resp_top = rec_top["state_snapshot"]["final_response"]
    assert resp_top["presentation_mode"] == "top_products"
    assert resp_top["show_decisions"] is False
    assert "&" not in resp_top["headline"]
    assert "Top 10 Selling Products" in resp_top["headline"]
    assert len(resp_top["selected_charts"][0]["data"]) == 10


def test_overstock_clearance_returns_only_overstock_not_stockout(mock_db):
    record = execute_workflow("recommend some ways to clear overstocked products and also mention the products")
    state = record["state_snapshot"]
    plan = state["plan"]
    resp = state["final_response"]

    assert plan["intent"] == "overstock_clearance"
    assert resp["presentation_mode"] == "inventory_action"
    assert "Overstock" in resp["headline"]
    assert "Stockout" not in resp["headline"]

    # Every listed item in the breakdown must be OVERSTOCK
    over_skus = {o["sku"] for o in state["analysis_results"]["overstock_items"]}
    assert len(resp["stock_check_items"]) == len(over_skus)
    assert {i["sku"] for i in resp["stock_check_items"]} == over_skus

    # Summary mentions the actual overstocked products
    for o in state["analysis_results"]["overstock_items"]:
        assert o["sku"] in resp["executive_summary"] or o["name"] in resp["executive_summary"]

    # Decisions focus on clearance, not stockout replenishment POs
    assert resp["show_decisions"] is True
    assert len(resp["decisions"]) >= 2
    assert all(d["category"] != "Replenishment" for d in resp["decisions"])


def test_supplier_lead_time_intent_focus(mock_db):
    record = execute_workflow("audit supplier lead times for our vendors")
    state = record["state_snapshot"]
    assert state["plan"]["intent"] == "supplier_lead_time"
    assert "Lead Time" in state["final_response"]["headline"]
    assert "Stockout" not in state["final_response"]["headline"]


def test_top_and_worst_both_directions_intent(mock_db):
    record = execute_workflow("fidn the top 5 best and worst selling products")
    state = record["state_snapshot"]
    plan = state["plan"]
    resp = state["final_response"]

    assert plan["sort_direction"] == "both"
    assert plan["result_limit"] == 5
    assert resp["presentation_mode"] == "top_products"
    assert resp["sort_direction"] == "both"
    assert resp["show_decisions"] is False
    assert "Best & Worst" in resp["headline"]

    all_desc = sorted(state["sales_data"]["by_sku"], key=lambda x: x["revenue_usd"], reverse=True)
    all_asc = sorted(state["sales_data"]["by_sku"], key=lambda x: x["revenue_usd"])
    assert [i["sku"] for i in resp["top_overall_rev"]] == [x["sku"] for x in all_desc[:5]]
    assert [i["sku"] for i in resp["bottom_overall_rev"]] == [x["sku"] for x in all_asc[:5]]
    assert len(resp["selected_charts"]) == 2

    rec_u = execute_workflow("highest and lowest 3 products by units")
    st_u = rec_u["state_snapshot"]
    assert st_u["plan"]["sort_direction"] == "both"
    assert st_u["plan"]["ranking_metric"] == "units"
    assert st_u["plan"]["result_limit"] == 3
    u_desc = sorted(st_u["sales_data"]["by_sku"], key=lambda x: x["units_sold"], reverse=True)
    u_asc = sorted(st_u["sales_data"]["by_sku"], key=lambda x: x["units_sold"])
    assert [i["sku"] for i in st_u["final_response"]["top_overall_units"]] == [x["sku"] for x in u_desc[:3]]
    assert [i["sku"] for i in st_u["final_response"]["bottom_overall_units"]] == [x["sku"] for x in u_asc[:3]]
