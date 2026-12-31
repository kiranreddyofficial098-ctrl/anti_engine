"""LangGraph StateGraph assembly with validation loop, parallel fan-out, and MongoDB checkpointing."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from backend.agents.analyst import analysis_node
from backend.agents.decision import decision_node
from backend.agents.inventory_research import inventory_research_node
from backend.agents.planner import planning_node, validate_plan_node
from backend.agents.responder import responder_node
from backend.agents.sales_research import sales_research_node
from backend.checkpoint_saver import MongoDBCheckpointSaver
from backend.config import get_settings
from backend.db import get_db
from backend.events import WorkflowEventBus, set_current_bus, utc_now_iso
from backend.llm import get_llm_status
from backend.memory import (
    create_workflow_record,
    finalize_workflow_record,
    recall_thread_memory,
)
from backend.state import OrchestrationState

logger = logging.getLogger(__name__)


def route_after_validation(state: OrchestrationState) -> str | list[str]:
    """Conditional edge after Plan Validator:
    - If invalid and retries remain -> loop back to `planner`
    - Otherwise fan out in parallel to enabled research agent(s)!
    """
    validation = state.get("plan_validation") or {}
    attempts = int(state.get("plan_attempts", 1))
    max_retries = int(state.get("max_plan_retries", 2))

    if not validation.get("is_valid", False) and attempts <= max_retries:
        return "planner"

    plan = state.get("plan") or {}
    targets: list[str] = []
    if plan.get("require_sales_agent", True):
        targets.append("sales_research")
    if plan.get("require_inventory_agent", True):
        targets.append("inventory_research")
    if not targets:
        targets = ["sales_research", "inventory_research"]
    return targets


def build_orchestration_graph(checkpointer: MongoDBCheckpointSaver | None = None):
    """Compile the full multi-agent LangGraph DAG with MongoDB persistence."""
    builder = StateGraph(OrchestrationState)

    builder.add_node("planner", planning_node)
    builder.add_node("validator", validate_plan_node)
    builder.add_node("sales_research", sales_research_node)
    builder.add_node("inventory_research", inventory_research_node)
    builder.add_node("analysis", analysis_node)
    builder.add_node("decision", decision_node)
    builder.add_node("response", responder_node)

    # Entry -> Planning -> Validation
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "validator")

    # Conditional retry loop OR parallel fan-out to Sales / Inventory research agents
    builder.add_conditional_edges(
        "validator",
        route_after_validation,
        {
            "planner": "planner",
            "sales_research": "sales_research",
            "inventory_research": "inventory_research",
        },
    )

    # Fan-in from research agents -> Analysis -> Decision -> Response -> END
    builder.add_edge("sales_research", "analysis")
    builder.add_edge("inventory_research", "analysis")
    builder.add_edge("analysis", "decision")
    builder.add_edge("decision", "response")
    builder.add_edge("response", END)

    return builder.compile(checkpointer=checkpointer)


def execute_workflow(
    user_query: str,
    *,
    thread_id: str | None = None,
    workflow_id: str | None = None,
    workspace_id: str = "retail-demo",
    bus: WorkflowEventBus | None = None,
) -> dict[str, Any]:
    """Run the complete orchestration workflow end-to-end with live streaming & MongoDB persistence.

    Routes `retail_demo` workspaces through the compiled retail LangGraph DAG and
    `custom_dataset` workspaces through the generic schema-driven engine.
    """
    from backend.workspaces import DEFAULT_WORKSPACE_ID, get_workspace

    ws = get_workspace(workspace_id or DEFAULT_WORKSPACE_ID)
    if ws and ws.get("domain") == "custom_dataset":
        from backend.tools.generic_tools import execute_generic_workflow

        return execute_generic_workflow(
            workspace=ws,
            user_query=user_query.strip(),
            thread_id=thread_id,
            workflow_id=workflow_id,
            bus=bus,
        )

    settings = get_settings()
    db = get_db()
    checkpointer = MongoDBCheckpointSaver(db)
    graph = build_orchestration_graph(checkpointer=checkpointer)

    wf_id = workflow_id or f"wf-{uuid.uuid4().hex[:10]}"
    th_id = thread_id or f"th-{uuid.uuid4().hex[:8]}"
    llm_info = get_llm_status()
    effective_ws = ws["workspace_id"] if ws else DEFAULT_WORKSPACE_ID

    create_workflow_record(wf_id, th_id, user_query, llm_info["label"], workspace_id=effective_ws)
    prior_memory = recall_thread_memory(th_id, limit=5, workspace_id=effective_ws)

    initial_state: OrchestrationState = {
        "workflow_id": wf_id,
        "thread_id": th_id,
        "user_query": user_query.strip(),
        "llm_mode": llm_info["label"],
        "started_at": utc_now_iso(),
        "prior_memory": prior_memory,
        "plan_attempts": 0,
        "max_plan_retries": settings.max_plan_retries,
        "sales_data": {},
        "inventory_data": {},
        "analysis_results": {},
        "decisions": [],
        "agent_outputs": {},
        "tool_calls": [],
        "evidence": [],
        "trace": [],
        "errors": [],
        "status": "running",
    }

    config = {"configurable": {"thread_id": wf_id}}
    t0 = time.perf_counter()
    set_current_bus(bus)

    if bus:
        bus.emit(
            "workflow_started",
            node="system",
            status="running",
            message=f"Started workflow {wf_id} (thread {th_id}, {len(prior_memory)} prior turn(s) in MongoDB).",
            data={"workflow_id": wf_id, "thread_id": th_id, "llm_mode": llm_info["label"], "prior_memory_count": len(prior_memory)},
        )

    try:
        # Stream checkpoint updates step-by-step so frontend sees MongoDB saves in real time!
        step_num = 0
        for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
            step_num += 1
            nodes_updated = list(chunk.keys())
            if bus:
                bus.emit(
                    "checkpoint",
                    node=nodes_updated[0] if nodes_updated else "system",
                    status="saved",
                    message=f"Saved LangGraph checkpoint #{step_num} to MongoDB ({', '.join(nodes_updated)})",
                    data={"step": step_num, "nodes": nodes_updated, "thread_id": wf_id},
                )

        # Fetch canonical final merged state directly from the MongoDB checkpoint
        snapshot = graph.get_state(config)
        final_state = dict(snapshot.values) if snapshot and snapshot.values else dict(initial_state)
        duration_ms = (time.perf_counter() - t0) * 1000

        record = finalize_workflow_record(
            wf_id,
            th_id,
            user_query,
            final_state,
            duration_ms=duration_ms,
            status="completed",
        )
        checkpoints = checkpointer.inspect_thread_checkpoints(wf_id)

        if bus:
            bus.emit(
                "workflow_completed",
                node="system",
                status="completed",
                message=f"Workflow completed in {duration_ms:.0f}ms ({len(checkpoints)} checkpoint(s) persisted).",
                duration_ms=duration_ms,
                data={
                    "workflow_id": wf_id,
                    "thread_id": th_id,
                    "checkpoint_count": len(checkpoints),
                    "state_snapshot": record.get("state_snapshot", {}),
                    "checkpoints": checkpoints,
                },
            )
        return record
    except Exception as exc:
        duration_ms = (time.perf_counter() - t0) * 1000
        logger.exception("Workflow %s failed", wf_id)
        finalize_workflow_record(
            wf_id,
            th_id,
            user_query,
            {"workflow_id": wf_id, "thread_id": th_id, "user_query": user_query, "errors": [str(exc)]},
            duration_ms=duration_ms,
            status="failed",
            error=str(exc),
        )
        if bus:
            bus.emit(
                "workflow_failed",
                node="system",
                status="failed",
                message=f"Workflow failed: {exc}",
                duration_ms=duration_ms,
                data={"error": str(exc)},
            )
        raise
    finally:
        set_current_bus(None)
        if bus:
            bus.close()
