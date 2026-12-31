"""LangChain tools used by the Inventory Research Agent to query MongoDB stock, suppliers, and warehouses."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from backend.db import get_db


@tool
def get_inventory_snapshot(
    categories: list[str] | None = None,
    regions: list[str] | None = None,
    skus: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch current SKU inventory levels enriched with supplier and warehouse metadata from MongoDB."""
    db = get_db()
    warehouses = {w["warehouse_id"]: w for w in db.warehouses.find({}, {"_id": 0})}
    suppliers = {s["supplier_id"]: s for s in db.suppliers.find({}, {"_id": 0})}

    query: dict[str, Any] = {}
    if categories:
        query["category"] = {"$in": categories}
    if skus:
        query["sku"] = {"$in": skus}
    if regions:
        matching_wh = [wid for wid, w in warehouses.items() if w["region"] in regions]
        if matching_wh:
            query["warehouse_id"] = {"$in": matching_wh}

    items = list(db.inventory.find(query, {"_id": 0}).sort("sku", 1))
    enriched: list[dict[str, Any]] = []
    for item in items:
        wh = warehouses.get(item["warehouse_id"], {})
        sup = suppliers.get(item["supplier_id"], {})
        row = dict(item)
        row["warehouse_name"] = wh.get("name", item["warehouse_id"])
        row["warehouse_region"] = wh.get("region", "Unknown")
        row["supplier_name"] = sup.get("name", item["supplier_id"])
        row["supplier_country"] = sup.get("country", "Unknown")
        row["supplier_reliability"] = sup.get("reliability_score", 0.9)
        row["min_order_qty"] = sup.get("min_order_qty", 50)
        row["payment_terms"] = sup.get("payment_terms", "Net 30")
        row["below_reorder_point"] = item["available_qty"] <= item["reorder_point"]
        row["below_safety_stock"] = item["available_qty"] <= item["safety_stock"]
        enriched.append(row)
    return enriched


@tool
def get_low_stock_items(
    categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return SKUs whose available inventory is at or below their reorder point."""
    items = get_inventory_snapshot.invoke({"categories": categories})
    low = [i for i in items if i["available_qty"] <= i["reorder_point"]]
    low.sort(key=lambda x: x["available_qty"] - x["reorder_point"])
    return low


@tool
def get_overstock_candidates(
    min_days_since_restock: int = 90,
    categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return aging or excess stock SKUs that have not been restocked recently or hold >2.5x reorder point."""
    items = get_inventory_snapshot.invoke({"categories": categories})
    candidates = [
        i
        for i in items
        if i["days_since_last_restock"] >= min_days_since_restock or i["on_hand_qty"] >= i["reorder_point"] * 2.5
    ]
    candidates.sort(key=lambda x: x["inventory_value_usd"], reverse=True)
    return candidates


@tool
def get_warehouse_utilization() -> list[dict[str, Any]]:
    """Calculate current unit capacity utilization and inventory value per warehouse."""
    db = get_db()
    warehouses = list(db.warehouses.find({}, {"_id": 0}))
    items = list(db.inventory.find({}, {"_id": 0}))

    agg: dict[str, dict[str, Any]] = {}
    for item in items:
        wid = item["warehouse_id"]
        b = agg.setdefault(wid, {"units": 0, "value_usd": 0.0, "sku_count": 0, "low_stock_count": 0})
        b["units"] += item["on_hand_qty"]
        b["value_usd"] += item["inventory_value_usd"]
        b["sku_count"] += 1
        if item["available_qty"] <= item["reorder_point"]:
            b["low_stock_count"] += 1

    out: list[dict[str, Any]] = []
    for w in warehouses:
        stats = agg.get(w["warehouse_id"], {"units": 0, "value_usd": 0.0, "sku_count": 0, "low_stock_count": 0})
        out.append(
            {
                "warehouse_id": w["warehouse_id"],
                "name": w["name"],
                "region": w["region"],
                "capacity_units": w["capacity_units"],
                "on_hand_units": stats["units"],
                "utilization_pct": round((stats["units"] / w["capacity_units"]) * 100, 1)
                if w["capacity_units"]
                else 0.0,
                "inventory_value_usd": round(stats["value_usd"], 2),
                "sku_count": stats["sku_count"],
                "low_stock_count": stats["low_stock_count"],
                "monthly_overhead_usd": w["monthly_overhead_usd"],
            }
        )
    return out


@tool
def get_suppliers_summary() -> list[dict[str, Any]]:
    """Return all supplier records including lead times, reliability scores, MOQ, and SKU counts."""
    db = get_db()
    suppliers = list(db.suppliers.find({}, {"_id": 0}))
    items = list(db.inventory.find({}, {"_id": 0}))

    by_sup: dict[str, dict[str, Any]] = {}
    for item in items:
        sid = item["supplier_id"]
        b = by_sup.setdefault(sid, {"sku_count": 0, "inventory_value_usd": 0.0, "below_rop": 0})
        b["sku_count"] += 1
        b["inventory_value_usd"] += item["inventory_value_usd"]
        if item["available_qty"] <= item["reorder_point"]:
            b["below_rop"] += 1

    out = []
    for s in suppliers:
        st = by_sup.get(s["supplier_id"], {"sku_count": 0, "inventory_value_usd": 0.0, "below_rop": 0})
        row = dict(s)
        row["sku_count"] = st["sku_count"]
        row["inventory_value_usd"] = round(st["inventory_value_usd"], 2)
        row["skus_below_rop"] = st["below_rop"]
        out.append(row)
    return out


INVENTORY_TOOLS = [
    get_inventory_snapshot,
    get_low_stock_items,
    get_overstock_candidates,
    get_warehouse_utilization,
    get_suppliers_summary,
]
