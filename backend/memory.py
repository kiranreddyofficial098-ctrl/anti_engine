"""Persistent workflow metadata, execution logs, and multi-turn thread memory in MongoDB."""

from __future__ import annotations

import uuid
from typing import Any

from pymongo import DESCENDING

from backend.checkpoint_saver import MongoDBCheckpointSaver
from backend.db import get_db
from backend.events import _json_safe, utc_now_iso


def create_workflow_record(
    workflow_id: str,
    thread_id: str,
    user_query: str,
    llm_mode: str,
    workspace_id: str = "retail-demo",
) -> dict[str, Any]:
    db = get_db()
    now = utc_now_iso()
    doc = {
        "workflow_id": workflow_id,
        "thread_id": thread_id,
        "workspace_id": workspace_id,
        "user_query": user_query,
        "llm_mode": llm_mode,
        "status": "running",
        "created_at": now,
        "updated_at": now,
        "completed_at": None,
        "duration_ms": None,
        "active_agents": [],
        "skipped_agents": [],
        "plan": None,
        "plan_validation": None,
        "decision_count": 0,
        "evidence_count": 0,
        "tool_call_count": 0,
        "headline": "",
        "state_snapshot": {},
    }
    db.workflows.insert_one(dict(doc))
    return doc


def finalize_workflow_record(
    workflow_id: str,
    thread_id: str,
    user_query: str,
    final_state: dict[str, Any],
    duration_ms: float,
    status: str = "completed",
    error: str | None = None,
    workspace_id: str = "retail-demo",
) -> dict[str, Any]:
    db = get_db()
    now = utc_now_iso()
    final_resp = final_state.get("final_response") or {}
    decisions = final_state.get("decisions") or []
    evidence = final_state.get("evidence") or []
    tool_calls = final_state.get("tool_calls") or []
    headline = final_resp.get("headline") or (error or "Workflow completed")

    safe_state = _json_safe(
        {
            "workflow_id": final_state.get("workflow_id"),
            "thread_id": final_state.get("thread_id"),
            "user_query": final_state.get("user_query"),
            "llm_mode": final_state.get("llm_mode"),
            "prior_memory": final_state.get("prior_memory", []),
            "plan": final_state.get("plan"),
            "plan_attempts": final_state.get("plan_attempts", 1),
            "plan_validation": final_state.get("plan_validation"),
            "sales_data": final_state.get("sales_data"),
            "inventory_data": final_state.get("inventory_data"),
            "analysis_results": final_state.get("analysis_results"),
            "decisions": decisions,
            "decision_summary": final_state.get("decision_summary", ""),
            "final_response": final_resp,
            "agent_outputs": final_state.get("agent_outputs", {}),
            "tool_calls": tool_calls,
            "evidence": evidence,
            "trace": final_state.get("trace", []),
            "active_agents": final_state.get("active_agents", []),
            "skipped_agents": final_state.get("skipped_agents", []),
            "errors": final_state.get("errors", []),
            "status": status,
        }
    )

    update = {
        "status": status,
        "updated_at": now,
        "completed_at": now,
        "duration_ms": round(duration_ms, 1),
        "active_agents": final_state.get("active_agents", []),
        "skipped_agents": final_state.get("skipped_agents", []),
        "plan": _json_safe(final_state.get("plan")),
        "plan_validation": _json_safe(final_state.get("plan_validation")),
        "decision_count": len(decisions),
        "evidence_count": len(evidence),
        "tool_call_count": len(tool_calls),
        "headline": headline,
        "error": error,
        "state_snapshot": safe_state,
    }
    db.workflows.update_one({"workflow_id": workflow_id}, {"$set": update})

    # Append condensed turn memory for multi-turn follow-up queries in the same thread
    if status == "completed":
        analysis = final_state.get("analysis_results") or {}
        sample_rows: list[dict[str, Any]] = []
        if isinstance(analysis.get("rows"), list) and analysis["rows"]:
            sample_rows = analysis["rows"][:5]
        elif isinstance(analysis.get("top_rows"), list) and analysis["top_rows"]:
            sample_rows = analysis["top_rows"][:5]
        elif isinstance(final_resp.get("stock_check_items"), list) and final_resp["stock_check_items"]:
            sample_rows = final_resp["stock_check_items"][:5]

        memory_doc = _json_safe(
            {
                "thread_id": thread_id,
                "workspace_id": workspace_id,
                "workflow_id": workflow_id,
                "user_query": user_query,
                "intent": (final_state.get("plan") or {}).get("intent", "general"),
                "headline": headline,
                "summary": final_resp.get("executive_summary", ""),
                "sql": analysis.get("sql", ""),
                "sample_rows": sample_rows,
                "top_decisions": [d.get("title", "") for d in decisions[:3]],
                "kpis": final_resp.get("kpis", [])[:4],
                "timestamp": now,
            }
        )
        db.conversation_memory.insert_one(memory_doc)

    return _json_safe(db.workflows.find_one({"workflow_id": workflow_id}, {"_id": 0}) or {})


def recall_thread_memory(
    thread_id: str,
    limit: int = 5,
    workspace_id: str | None = None,
) -> list[dict[str, Any]]:
    db = get_db()
    query: dict[str, Any] = {"thread_id": thread_id}
    if workspace_id:
        query["workspace_id"] = workspace_id
    docs = list(
        db.conversation_memory.find(query, {"_id": 0})
        .sort("timestamp", DESCENDING)
        .limit(limit)
    )
    return _json_safe(list(reversed(docs)))


def add_workspace_memory(workspace_id: str, content: str, category: str = "note") -> dict[str, Any]:
    """Persist a long-term fact, preference, or rule for a workspace across all threads."""
    db = get_db()
    doc = {
        "memory_id": f"mem-{uuid.uuid4().hex[:8]}",
        "workspace_id": workspace_id,
        "content": content.strip(),
        "category": category.strip() or "note",
        "created_at": utc_now_iso(),
    }
    db.workspace_memory.insert_one(dict(doc))
    return _json_safe(doc)


def list_workspace_memory(workspace_id: str, limit: int = 20) -> list[dict[str, Any]]:
    db = get_db()
    docs = list(
        db.workspace_memory.find({"workspace_id": workspace_id}, {"_id": 0})
        .sort("created_at", DESCENDING)
        .limit(limit)
    )
    return _json_safe(docs)


def delete_workspace_memory(workspace_id: str, memory_id: str) -> bool:
    db = get_db()
    res = db.workspace_memory.delete_one({"workspace_id": workspace_id, "memory_id": memory_id})
    return res.deleted_count > 0


def list_workflows(
    limit: int = 50,
    thread_id: str | None = None,
    workspace_id: str | None = None,
) -> list[dict[str, Any]]:
    db = get_db()
    query: dict[str, Any] = {}
    if thread_id:
        query["thread_id"] = thread_id
    if workspace_id:
        query["workspace_id"] = workspace_id
    docs = list(
        db.workflows.find(query, {"_id": 0, "state_snapshot": 0})
        .sort("created_at", DESCENDING)
        .limit(limit)
    )
    saver = MongoDBCheckpointSaver(db)
    for d in docs:
        d["checkpoint_count"] = saver.checkpoints_col.count_documents({"thread_id": d["workflow_id"]})
    return _json_safe(docs)


def get_workflow_detail(workflow_id: str) -> dict[str, Any] | None:
    db = get_db()
    doc = db.workflows.find_one({"workflow_id": workflow_id}, {"_id": 0})
    if not doc:
        return None
    events = list(
        db.workflow_events.find({"workflow_id": workflow_id}, {"_id": 0}).sort("seq", 1)
    )
    saver = MongoDBCheckpointSaver(db)
    checkpoints = saver.inspect_thread_checkpoints(doc["workflow_id"])
    doc["events"] = _json_safe(events)
    doc["checkpoints"] = _json_safe(checkpoints)
    return _json_safe(doc)


def delete_workflow(workflow_id: str) -> bool:
    db = get_db()
    doc = db.workflows.find_one({"workflow_id": workflow_id})
    if not doc:
        return False
    thread_id = doc["thread_id"]
    db.workflows.delete_one({"workflow_id": workflow_id})
    db.workflow_events.delete_many({"workflow_id": workflow_id})
    db.conversation_memory.delete_many({"workflow_id": workflow_id})
    MongoDBCheckpointSaver(db).delete_thread(workflow_id)
    if db.workflows.count_documents({"thread_id": thread_id}) == 0:
        db.conversation_memory.delete_many({"thread_id": thread_id})
    return True
