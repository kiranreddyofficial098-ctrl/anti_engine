"""FastAPI backend serving the AntiEngine multi-agent orchestration API, SSE stream, and SPA."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import get_settings
from backend.data_connectors import browse_dataset_rows, ingest_dataset_bytes
from backend.db import get_db, get_db_status, init_db
from backend.domains import get_registry_overview
from backend.events import WorkflowEventBus, _json_safe
from backend.graph import execute_workflow
from backend.llm import get_llm_status
from backend.memory import (
    add_workspace_memory,
    delete_workflow,
    delete_workspace_memory,
    get_workflow_detail,
    list_workflows,
    list_workspace_memory,
    recall_thread_memory,
)
from backend.seed_data import seed_database
from backend.workspaces import (
    DEFAULT_WORKSPACE_ID,
    create_workspace,
    delete_workspace,
    ensure_default_workspace,
    get_workspace,
    list_workspaces,
    remove_dataset_from_workspace,
    update_workspace,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

GRAPH_SCHEMA = {
    "nodes": [
        {"id": "input", "label": "User Input", "role": "Query & Thread", "group": "io"},
        {"id": "planner", "label": "Planning Agent", "role": "Task Decomposition", "group": "plan"},
        {"id": "validator", "label": "Plan Validator", "role": "6-Gate Audit", "group": "plan"},
        {"id": "sales_research", "label": "Sales Research", "role": "MongoDB Sales Tools", "group": "research"},
        {"id": "inventory_research", "label": "Inventory Research", "role": "MongoDB Stock Tools", "group": "research"},
        {"id": "analysis", "label": "Analysis Agent", "role": "Pandas KPI Models", "group": "compute"},
        {"id": "decision", "label": "Decision Agent", "role": "Strategy & ROI", "group": "decide"},
        {"id": "response", "label": "Response Agent", "role": "Answer & Evidence", "group": "io"},
    ],
    "edges": [
        {"from": "input", "to": "planner", "type": "solid"},
        {"from": "planner", "to": "validator", "type": "solid"},
        {"from": "validator", "to": "planner", "type": "retry", "label": "retry"},
        {"from": "validator", "to": "sales_research", "type": "conditional"},
        {"from": "validator", "to": "inventory_research", "type": "conditional"},
        {"from": "sales_research", "to": "analysis", "type": "solid"},
        {"from": "inventory_research", "to": "analysis", "type": "solid"},
        {"from": "analysis", "to": "decision", "type": "solid"},
        {"from": "decision", "to": "response", "type": "solid"},
    ],
}

ALLOWED_COLLECTIONS = {"inventory", "sales_transactions", "suppliers", "warehouses"}


class WorkflowRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    thread_id: str | None = Field(default=None, max_length=120)
    workspace_id: str = Field(default=DEFAULT_WORKSPACE_ID, max_length=80)


class WorkspaceCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    description: str = Field(default="", max_length=300)
    currency_symbol: str = Field(default="$", max_length=6)
    currency_code: str = Field(default="USD", max_length=8)
    locale: str = Field(default="en-US", max_length=16)
    mcp_servers: list[dict[str, Any]] = Field(default_factory=list)


class WorkspaceUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=80)
    description: str | None = Field(default=None, max_length=300)
    currency_symbol: str | None = Field(default=None, max_length=6)
    currency_code: str | None = Field(default=None, max_length=8)
    locale: str | None = Field(default=None, max_length=16)
    prompt_chips: list[dict[str, str]] | None = None
    mcp_servers: list[dict[str, Any]] | None = None


class WorkspaceMemoryRequest(BaseModel):
    content: str = Field(..., min_length=2, max_length=500)
    category: str = Field(default="note", max_length=40)


class SeedRequest(BaseModel):
    force: bool = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    db = init_db()
    ensure_default_workspace()
    if settings.auto_seed_on_startup:
        summary = seed_database(db, force=False)
        logger.info("Startup DB check: %s", summary)
    yield


app = FastAPI(
    title="AntiEngine — Multi-Agent Orchestration Engine",
    version="1.0.0",
    description="LangChain + LangGraph + FastAPI + MongoDB agent orchestration platform with live SSE streaming and persistent memory.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "db": get_db_status(),
        "llm": get_llm_status(),
        "framework": {"orchestrator": "langgraph", "tools": "langchain", "api": "fastapi"},
    }


@app.get("/api/graph/schema")
def graph_schema() -> dict[str, Any]:
    return GRAPH_SCHEMA


@app.get("/api/registry")
def api_registry() -> dict[str, Any]:
    return get_registry_overview()


@app.get("/api/workspaces")
def api_list_workspaces() -> dict[str, Any]:
    items = list_workspaces()
    return {"items": items, "count": len(items), "default_workspace_id": DEFAULT_WORKSPACE_ID}


@app.post("/api/workspaces")
def api_create_workspace(payload: WorkspaceCreateRequest) -> dict[str, Any]:
    ws = create_workspace(
        name=payload.name,
        description=payload.description,
        currency_symbol=payload.currency_symbol,
        currency_code=payload.currency_code,
        locale=payload.locale,
        mcp_servers=payload.mcp_servers,
    )
    return ws


@app.get("/api/workspaces/{workspace_id}")
def api_get_workspace(workspace_id: str) -> dict[str, Any]:
    ws = get_workspace(workspace_id)
    if not ws:
        raise HTTPException(status_code=404, detail=f"Workspace '{workspace_id}' not found")
    return ws


@app.patch("/api/workspaces/{workspace_id}")
def api_update_workspace(workspace_id: str, payload: WorkspaceUpdateRequest) -> dict[str, Any]:
    ws = update_workspace(workspace_id, payload.model_dump(exclude_none=True))
    if not ws:
        raise HTTPException(status_code=404, detail=f"Workspace '{workspace_id}' not found")
    return ws


@app.delete("/api/workspaces/{workspace_id}")
def api_delete_workspace(workspace_id: str) -> dict[str, Any]:
    if workspace_id == DEFAULT_WORKSPACE_ID:
        raise HTTPException(status_code=400, detail="Cannot delete the built-in retail-demo workspace.")
    ok = delete_workspace(workspace_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Workspace '{workspace_id}' not found")
    return {"deleted": True, "workspace_id": workspace_id}


@app.post("/api/workspaces/{workspace_id}/datasets/upload")
async def api_upload_dataset(
    workspace_id: str,
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds 20 MB limit.")
    try:
        return ingest_dataset_bytes(
            workspace_id=workspace_id,
            raw_bytes=raw,
            filename=file.filename or "dataset.csv",
            dataset_name=name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {exc}") from exc


@app.get("/api/workspaces/{workspace_id}/datasets/{dataset_id}/rows")
def api_browse_dataset_rows(
    workspace_id: str,
    dataset_id: str,
    search: str = Query(default=""),
    limit: int = Query(default=25, ge=1, le=200),
    skip: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    return browse_dataset_rows(workspace_id, dataset_id, search=search, limit=limit, skip=skip)


@app.delete("/api/workspaces/{workspace_id}/datasets/{dataset_id}")
def api_delete_dataset(workspace_id: str, dataset_id: str) -> dict[str, Any]:
    ok = remove_dataset_from_workspace(workspace_id, dataset_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Workspace or dataset not found")
    return {"deleted": True, "workspace_id": workspace_id, "dataset_id": dataset_id}


@app.post("/api/workflows/run")
def run_workflow_sync(payload: WorkflowRequest) -> dict[str, Any]:
    record = execute_workflow(
        payload.query,
        thread_id=payload.thread_id,
        workspace_id=payload.workspace_id,
    )
    return record


@app.post("/api/workflows/stream")
async def stream_workflow(payload: WorkflowRequest) -> StreamingResponse:
    loop = asyncio.get_running_loop()
    wf_id = f"wf-{uuid.uuid4().hex[:10]}"
    th_id = payload.thread_id or f"th-{uuid.uuid4().hex[:8]}"
    bus = WorkflowEventBus(workflow_id=wf_id, thread_id=th_id, loop=loop)

    def _worker() -> None:
        try:
            execute_workflow(
                payload.query,
                thread_id=th_id,
                workflow_id=wf_id,
                workspace_id=payload.workspace_id,
                bus=bus,
            )
        except Exception:
            # Already emitted workflow_failed inside execute_workflow
            pass

    thread = threading.Thread(target=_worker, daemon=True, name=f"orchestrator-{wf_id}")
    thread.start()

    async def event_generator():
        # Small initial comment to flush headers immediately
        yield ": connected\n\n"
        async for event in bus.stream():
            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/workflows")
def api_list_workflows(
    limit: int = Query(default=50, ge=1, le=200),
    thread_id: str | None = Query(default=None),
    workspace_id: str | None = Query(default=None),
) -> dict[str, Any]:
    items = list_workflows(limit=limit, thread_id=thread_id, workspace_id=workspace_id)
    return {"items": items, "count": len(items)}


@app.get("/api/workflows/{workflow_id}")
def api_get_workflow(workflow_id: str) -> dict[str, Any]:
    detail = get_workflow_detail(workflow_id)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Workflow '{workflow_id}' not found")
    return detail


@app.delete("/api/workflows/{workflow_id}")
def api_delete_workflow(workflow_id: str) -> dict[str, Any]:
    removed = delete_workflow(workflow_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Workflow '{workflow_id}' not found")
    return {"deleted": True, "workflow_id": workflow_id}


@app.get("/api/threads/{thread_id}/memory")
def api_thread_memory(thread_id: str, limit: int = Query(default=10, ge=1, le=50)) -> dict[str, Any]:
    turns = recall_thread_memory(thread_id, limit=limit)
    return {"thread_id": thread_id, "turns": turns, "count": len(turns)}


@app.get("/api/workspaces/{workspace_id}/memory")
def api_list_workspace_memory(workspace_id: str) -> dict[str, Any]:
    items = list_workspace_memory(workspace_id)
    return {"workspace_id": workspace_id, "items": items, "count": len(items)}


@app.post("/api/workspaces/{workspace_id}/memory")
def api_add_workspace_memory(workspace_id: str, payload: WorkspaceMemoryRequest) -> dict[str, Any]:
    ws = get_workspace(workspace_id)
    if not ws:
        raise HTTPException(status_code=404, detail=f"Workspace '{workspace_id}' not found")
    return add_workspace_memory(workspace_id, payload.content, payload.category)


@app.delete("/api/workspaces/{workspace_id}/memory/{memory_id}")
def api_delete_workspace_memory(workspace_id: str, memory_id: str) -> dict[str, Any]:
    ok = delete_workspace_memory(workspace_id, memory_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Memory note not found")
    return {"deleted": True, "memory_id": memory_id}


@app.get("/api/data/overview/stats")
def api_data_overview() -> dict[str, Any]:
    db = get_db()
    inv = list(db.inventory.find({}, {"_id": 0}))
    sales = list(db.sales_transactions.find({}, {"_id": 0, "revenue_usd": 1, "gross_profit_usd": 1, "units_sold": 1, "date": 1}))
    return {
        "company": "NovaGrid Retail India Pvt. Ltd.",
        "sku_count": len(inv),
        "total_inventory_value_usd": round(sum(i["inventory_value_usd"] for i in inv), 2),
        "total_on_hand_units": sum(i["on_hand_qty"] for i in inv),
        "low_stock_count": sum(1 for i in inv if i["available_qty"] <= i["reorder_point"]),
        "sales_transaction_count": len(sales),
        "total_6m_revenue_usd": round(sum(s["revenue_usd"] for s in sales), 2),
        "total_6m_profit_usd": round(sum(s["gross_profit_usd"] for s in sales), 2),
        "warehouse_count": db.warehouses.count_documents({}),
        "supplier_count": db.suppliers.count_documents({}),
        "db_status": get_db_status(),
    }


@app.get("/api/data/{collection}")
def api_browse_collection(
    collection: str,
    search: str = Query(default=""),
    limit: int = Query(default=50, ge=1, le=200),
    skip: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    if collection not in ALLOWED_COLLECTIONS:
        raise HTTPException(status_code=400, detail=f"Collection must be one of {sorted(ALLOWED_COLLECTIONS)}")
    db = get_db()
    query: dict[str, Any] = {}
    if search.strip():
        rx = re.compile(re.escape(search.strip()), re.IGNORECASE)
        if collection == "inventory":
            query = {"$or": [{"sku": rx}, {"name": rx}, {"category": rx}, {"warehouse_id": rx}]}
        elif collection == "sales_transactions":
            query = {"$or": [{"sku": rx}, {"product_name": rx}, {"category": rx}, {"region": rx}, {"transaction_id": rx}]}
        elif collection == "suppliers":
            query = {"$or": [{"supplier_id": rx}, {"name": rx}, {"country": rx}]}
        elif collection == "warehouses":
            query = {"$or": [{"warehouse_id": rx}, {"name": rx}, {"region": rx}]}

    sort_spec = [("date", -1)] if collection == "sales_transactions" else None
    total = db[collection].count_documents(query)
    cursor = db[collection].find(query, {"_id": 0})
    if sort_spec:
        cursor = cursor.sort(sort_spec)
    docs = list(cursor.skip(skip).limit(limit))
    return {
        "collection": collection,
        "total": total,
        "limit": limit,
        "skip": skip,
        "items": _json_safe(docs),
    }


@app.post("/api/seed")
def api_seed(payload: SeedRequest | None = None) -> dict[str, Any]:
    force = payload.force if payload is not None else True
    db = get_db()
    summary = seed_database(db, force=force)
    return {"status": "ok", "summary": summary, "db": get_db_status()}


# Mount frontend static assets
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return {"message": "AntiEngine API is running. Frontend index.html not found yet."}
    return FileResponse(str(index_file))
