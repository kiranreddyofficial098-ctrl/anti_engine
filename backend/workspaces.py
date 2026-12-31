"""Workspace & multi-tenant configuration registry backed by MongoDB.

Decouples the orchestration engine from any single company or industry:
- `retail-demo` ships as the built-in NovaGrid Retail India Pvt. Ltd. sample workspace.
- Users can create custom workspaces, upload CSV/JSON datasets, configure currency,
  prompt chips, and external MCP/REST tool endpoints.
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.db import get_db
from backend.events import _json_safe, utc_now_iso

DEFAULT_WORKSPACE_ID = "retail-demo"

RETAIL_DEMO_CHIPS = [
    {"label": "Stockout Risk", "prompt": "Which products are at critical stockout risk and how much should we reorder right now?"},
    {"label": "Overstock Clearance", "prompt": "Recommend some ways to clear overstocked products and also mention the products."},
    {"label": "Best & Worst 5", "prompt": "Find the top 5 best and worst selling products."},
    {"label": "Top 10 Stock Check", "prompt": "Can you check if we have enough stock for the top 10 selling products?"},
    {"label": "Supplier Audit", "prompt": "Audit supplier lead times and reliability for our vendors."},
    {"label": "6-Month Trends", "prompt": "Analyze 6-month revenue trends, margins, and inventory turnover across all categories."},
]


class DatasetSchema(BaseModel):
    dataset_id: str
    name: str
    filename: str
    file_type: Literal["csv", "json"] = "csv"
    row_count: int = 0
    columns: list[dict[str, Any]] = Field(default_factory=list)
    numeric_columns: list[str] = Field(default_factory=list)
    date_columns: list[str] = Field(default_factory=list)
    category_columns: list[str] = Field(default_factory=list)
    label_column: str = ""
    primary_metric_column: str = ""
    uploaded_at: str = ""


class WorkspaceConfig(BaseModel):
    workspace_id: str
    name: str
    domain: Literal["retail_demo", "custom_dataset"] = "custom_dataset"
    description: str = ""
    currency_symbol: str = "$"
    currency_code: str = "USD"
    locale: str = "en-US"
    prompt_chips: list[dict[str, str]] = Field(default_factory=list)
    datasets: list[DatasetSchema] = Field(default_factory=list)
    active_agents: list[str] = Field(default_factory=list)
    mcp_servers: list[dict[str, Any]] = Field(default_factory=list)
    is_builtin: bool = False
    created_at: str = ""
    updated_at: str = ""


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug[:36] or f"ws-{uuid.uuid4().hex[:6]}"


def default_retail_workspace() -> dict[str, Any]:
    now = utc_now_iso()
    return WorkspaceConfig(
        workspace_id=DEFAULT_WORKSPACE_ID,
        name="NovaGrid Retail India (Demo)",
        domain="retail_demo",
        description="Built-in retail sales, inventory, warehouse & supplier orchestration demo.",
        currency_symbol="₹",
        currency_code="INR",
        locale="en-IN",
        prompt_chips=RETAIL_DEMO_CHIPS,
        datasets=[],
        active_agents=["planner", "validator", "sales_research", "inventory_research", "analysis", "decision", "response"],
        mcp_servers=[],
        is_builtin=True,
        created_at=now,
        updated_at=now,
    ).model_dump()


def ensure_default_workspace() -> dict[str, Any]:
    db = get_db()
    existing = db.workspaces.find_one({"workspace_id": DEFAULT_WORKSPACE_ID}, {"_id": 0})
    if existing:
        return _json_safe(existing)
    doc = default_retail_workspace()
    db.workspaces.insert_one(dict(doc))
    return _json_safe(doc)


def list_workspaces() -> list[dict[str, Any]]:
    ensure_default_workspace()
    db = get_db()
    docs = list(db.workspaces.find({}, {"_id": 0}).sort([("is_builtin", -1), ("created_at", -1)]))
    return _json_safe(docs)


def get_workspace(workspace_id: str | None) -> dict[str, Any] | None:
    wid = (workspace_id or DEFAULT_WORKSPACE_ID).strip() or DEFAULT_WORKSPACE_ID
    if wid == DEFAULT_WORKSPACE_ID:
        return ensure_default_workspace()
    db = get_db()
    doc = db.workspaces.find_one({"workspace_id": wid}, {"_id": 0})
    return _json_safe(doc) if doc else None


def create_workspace(
    *,
    name: str,
    description: str = "",
    currency_symbol: str = "$",
    currency_code: str = "USD",
    locale: str = "en-US",
    domain: Literal["retail_demo", "custom_dataset"] = "custom_dataset",
    mcp_servers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    db = get_db()
    base_id = _slugify(name)
    wid = base_id
    if db.workspaces.find_one({"workspace_id": wid}):
        wid = f"{base_id}-{uuid.uuid4().hex[:4]}"

    now = utc_now_iso()
    cfg = WorkspaceConfig(
        workspace_id=wid,
        name=name.strip(),
        domain=domain,
        description=description.strip() or "Custom workspace powered by generic schema-driven agents.",
        currency_symbol=currency_symbol.strip() or "$",
        currency_code=currency_code.strip().upper() or "USD",
        locale=locale.strip() or "en-US",
        prompt_chips=[
            {"label": "Dataset Summary", "prompt": "Give me a summary of this dataset and key KPIs."},
            {"label": "Top 5 vs Bottom 5", "prompt": "Find the top 5 best and worst performing items."},
            {"label": "Find Outliers", "prompt": "Detect anomalies and outliers in the data."},
        ],
        datasets=[],
        active_agents=["planner", "validator", "data_research", "analysis", "decision", "response"],
        mcp_servers=mcp_servers or [],
        is_builtin=False,
        created_at=now,
        updated_at=now,
    ).model_dump()
    db.workspaces.insert_one(dict(cfg))
    return _json_safe(cfg)


def update_workspace(workspace_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
    db = get_db()
    existing = get_workspace(workspace_id)
    if not existing:
        return None
    allowed = {"name", "description", "currency_symbol", "currency_code", "locale", "prompt_chips", "mcp_servers"}
    patch = {k: v for k, v in updates.items() if k in allowed and v is not None}
    patch["updated_at"] = utc_now_iso()
    db.workspaces.update_one({"workspace_id": workspace_id}, {"$set": patch})
    return get_workspace(workspace_id)


def attach_dataset_to_workspace(workspace_id: str, dataset_meta: dict[str, Any], suggested_chips: list[dict[str, str]] | None = None) -> dict[str, Any] | None:
    db = get_db()
    ws = get_workspace(workspace_id)
    if not ws:
        return None
    datasets = [d for d in (ws.get("datasets") or []) if d.get("dataset_id") != dataset_meta.get("dataset_id")]
    datasets.append(dataset_meta)
    patch: dict[str, Any] = {"datasets": datasets, "updated_at": utc_now_iso()}
    if suggested_chips:
        patch["prompt_chips"] = suggested_chips
    db.workspaces.update_one({"workspace_id": workspace_id}, {"$set": patch})
    return get_workspace(workspace_id)


def remove_dataset_from_workspace(workspace_id: str, dataset_id: str) -> bool:
    db = get_db()
    ws = get_workspace(workspace_id)
    if not ws:
        return False
    db.custom_records.delete_many({"workspace_id": workspace_id, "dataset_id": dataset_id})
    remaining = [d for d in (ws.get("datasets") or []) if d.get("dataset_id") != dataset_id]
    db.workspaces.update_one(
        {"workspace_id": workspace_id},
        {"$set": {"datasets": remaining, "updated_at": utc_now_iso()}},
    )
    return True


def delete_workspace(workspace_id: str) -> bool:
    if workspace_id == DEFAULT_WORKSPACE_ID:
        return False
    db = get_db()
    existing = db.workspaces.find_one({"workspace_id": workspace_id})
    if not existing:
        return False
    db.workspaces.delete_one({"workspace_id": workspace_id})
    db.custom_records.delete_many({"workspace_id": workspace_id})
    db.workflows.delete_many({"workspace_id": workspace_id})
    db.conversation_memory.delete_many({"workspace_id": workspace_id})
    return True


def fmt_currency(value: float | int | None, symbol: str = "$", locale: str = "en-US", decimals: int = 0) -> str:
    """Format a numeric amount using the workspace's currency symbol and locale."""
    num = float(value or 0)
    if locale == "en-IN":
        abs_n = abs(num)
        if abs_n >= 10_000_000:
            return f"{symbol}{num / 10_000_000:.2f} Cr"
        if abs_n >= 100_000:
            return f"{symbol}{num / 100_000:.1f} L"
        return f"{symbol}{num:,.{decimals}f}"
    abs_n = abs(num)
    if abs_n >= 1_000_000_000:
        return f"{symbol}{num / 1_000_000_000:.2f}B"
    if abs_n >= 1_000_000:
        return f"{symbol}{num / 1_000_000:.2f}M"
    if abs_n >= 100_000:
        return f"{symbol}{num / 1_000:.1f}K"
    return f"{symbol}{num:,.{decimals}f}"
