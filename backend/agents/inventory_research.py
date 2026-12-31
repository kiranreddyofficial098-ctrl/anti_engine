"""Inventory Research Agent — invokes MongoDB LangChain tools for stock, warehouses & suppliers."""

from __future__ import annotations

import time
from typing import Any

from backend.events import fmt_inr, get_current_bus, utc_now_iso
from backend.state import OrchestrationState
from backend.tools.inventory_tools import (
    get_inventory_snapshot,
    get_low_stock_items,
    get_overstock_candidates,
    get_suppliers_summary,
    get_warehouse_utilization,
)


def _run_tool(tool_obj: Any, args: dict[str, Any], node: str) -> tuple[Any, dict[str, Any]]:
    bus = get_current_bus()
    t0 = time.perf_counter()
    if bus:
        bus.emit(
            "tool_call",
            node=node,
            status="running",
            message=f"Calling {tool_obj.name}({args})",
            data={"tool": tool_obj.name, "args": args},
        )
    result = tool_obj.invoke(args)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    count = len(result) if isinstance(result, list) else 1
    record = {
        "agent": node,
        "tool": tool_obj.name,
        "args": args,
        "record_count": count,
        "duration_ms": ms,
        "timestamp": utc_now_iso(),
    }
    if bus:
        bus.emit(
            "tool_result",
            node=node,
            status="completed",
            message=f"{tool_obj.name} returned {count} record(s) in {ms}ms",
            duration_ms=ms,
            data={"tool": tool_obj.name, "record_count": count},
        )
    return result, record


def inventory_research_node(state: OrchestrationState) -> dict[str, Any]:
    t0 = time.perf_counter()
    bus = get_current_bus()
    plan = state.get("plan") or {}
    cats = plan.get("focus_categories") or None
    regs = plan.get("focus_regions") or None
    skus = plan.get("focus_skus") or None

    if bus:
        bus.emit(
            "node_start",
            node="inventory_research",
            status="running",
            message="Inventory Research Agent querying MongoDB stock, warehouses & suppliers...",
            data={"categories": cats, "regions": regs, "skus": skus},
        )

    tool_calls: list[dict[str, Any]] = []

    snapshot, tc = _run_tool(
        get_inventory_snapshot,
        {"categories": cats, "regions": regs, "skus": skus},
        "inventory_research",
    )
    tool_calls.append(tc)

    low_stock, tc = _run_tool(
        get_low_stock_items,
        {"categories": cats},
        "inventory_research",
    )
    tool_calls.append(tc)

    overstock, tc = _run_tool(
        get_overstock_candidates,
        {"min_days_since_restock": 90, "categories": cats},
        "inventory_research",
    )
    tool_calls.append(tc)

    warehouses, tc = _run_tool(get_warehouse_utilization, {}, "inventory_research")
    tool_calls.append(tc)

    suppliers, tc = _run_tool(get_suppliers_summary, {}, "inventory_research")
    tool_calls.append(tc)

    total_value = round(sum(i["inventory_value_usd"] for i in snapshot), 2)
    total_units = sum(i["on_hand_qty"] for i in snapshot)

    inventory_data = {
        "items": snapshot,
        "low_stock_items": low_stock,
        "overstock_candidates": overstock,
        "warehouses": warehouses,
        "suppliers": suppliers,
        "summary": {
            "sku_count": len(snapshot),
            "total_on_hand_units": total_units,
            "total_inventory_value_usd": total_value,
            "low_stock_count": len(low_stock),
            "overstock_candidate_count": len(overstock),
            "warehouse_count": len(warehouses),
            "supplier_count": len(suppliers),
        },
    }

    evidence = [
        {
            "id": "EV-INV-01",
            "agent": "inventory_research",
            "source": "mongodb.inventory + mongodb.warehouses",
            "tool": "get_inventory_snapshot",
            "title": f"Inventory Snapshot ({len(snapshot)} SKUs, {total_units:,} units)",
            "summary": (
                f"Total stock valuation {fmt_inr(total_value, 2)}. "
                f"{len(low_stock)} SKU(s) at or below reorder point; "
                f"{len(overstock)} SKU(s) flagged as aging/overstock candidates."
            ),
            "metrics": inventory_data["summary"],
        },
        {
            "id": "EV-INV-02",
            "agent": "inventory_research",
            "source": "mongodb.suppliers",
            "tool": "get_low_stock_items + get_suppliers_summary",
            "title": "Reorder Triggers & Supplier Lead Times",
            "summary": (
                f"Urgent SKUs below ROP: {', '.join(i['sku'] for i in low_stock[:5]) or 'None'}. "
                f"Longest lead time: {max((s['lead_time_days'] for s in suppliers), default=0)} days."
            ),
            "metrics": {
                "low_stock_skus": [i["sku"] for i in low_stock],
                "suppliers": suppliers,
            },
        },
    ]

    duration_ms = (time.perf_counter() - t0) * 1000
    if bus:
        bus.emit(
            "node_end",
            node="inventory_research",
            status="completed",
            message=f"Audited {len(snapshot)} SKUs ({fmt_inr(total_value)} value, {len(low_stock)} below ROP, {len(overstock)} aging).",
            duration_ms=duration_ms,
            data={"sku_count": len(snapshot), "low_stock_count": len(low_stock)},
        )

    return {
        "inventory_data": inventory_data,
        "agent_outputs": {"inventory_research": inventory_data["summary"]},
        "tool_calls": tool_calls,
        "evidence": evidence,
        "trace": [
            {
                "node": "inventory_research",
                "status": "completed",
                "timestamp": utc_now_iso(),
                "duration_ms": round(duration_ms, 1),
                "summary": f"Audited {len(snapshot)} SKUs across {len(warehouses)} warehouses",
            }
        ],
    }
