"""LangChain tools used by the Sales Research Agent to query MongoDB sales data."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.tools import tool

from backend.db import get_db


def _cutoff_date(days: int) -> str:
    now = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    return (now - timedelta(days=days)).strftime("%Y-%m-%d")


def _build_match(
    days: int = 90,
    categories: list[str] | None = None,
    regions: list[str] | None = None,
    skus: list[str] | None = None,
) -> dict[str, Any]:
    match: dict[str, Any] = {"date": {"$gte": _cutoff_date(days)}}
    if categories:
        match["category"] = {"$in": categories}
    if regions:
        match["region"] = {"$in": regions}
    if skus:
        match["sku"] = {"$in": skus}
    return match


@tool
def get_sales_summary(
    days: int = 90,
    categories: list[str] | None = None,
    regions: list[str] | None = None,
    skus: list[str] | None = None,
) -> dict[str, Any]:
    """Retrieve aggregate sales KPIs (revenue, units, profit, margin, returns, discounts) from MongoDB."""
    db = get_db()
    match = _build_match(days, categories, regions, skus)
    rows = list(db.sales_transactions.find(match, {"_id": 0}))

    total_rev = sum(r["revenue_usd"] for r in rows)
    total_cogs = sum(r["cogs_usd"] for r in rows)
    total_profit = sum(r["gross_profit_usd"] for r in rows)
    total_units = sum(r["units_sold"] for r in rows)
    total_returns = sum(r.get("returned_units", 0) for r in rows)
    avg_discount = (sum(r.get("discount_pct", 0.0) for r in rows) / len(rows)) if rows else 0.0

    return {
        "time_window_days": days,
        "transaction_count": len(rows),
        "total_revenue_usd": round(total_rev, 2),
        "total_cogs_usd": round(total_cogs, 2),
        "total_gross_profit_usd": round(total_profit, 2),
        "gross_margin_pct": round((total_profit / total_rev) * 100, 2) if total_rev else 0.0,
        "total_units_sold": total_units,
        "total_returned_units": total_returns,
        "return_rate_pct": round((total_returns / total_units) * 100, 2) if total_units else 0.0,
        "avg_discount_pct": round(avg_discount * 100, 2),
        "avg_daily_revenue_usd": round(total_rev / max(days, 1), 2),
        "filters": {"categories": categories or [], "regions": regions or [], "skus": skus or []},
    }


@tool
def get_sales_by_sku(
    days: int = 90,
    categories: list[str] | None = None,
    regions: list[str] | None = None,
    skus: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate sales performance per SKU including recent-30d vs prior-30d velocity and growth rate."""
    db = get_db()
    match = _build_match(days, categories, regions, skus)
    rows = list(db.sales_transactions.find(match, {"_id": 0}))

    cutoff_recent = _cutoff_date(30)
    cutoff_prior = _cutoff_date(60)

    buckets: dict[str, dict[str, Any]] = {}
    for r in rows:
        sku = r["sku"]
        b = buckets.setdefault(
            sku,
            {
                "sku": sku,
                "product_name": r["product_name"],
                "category": r["category"],
                "units_sold": 0,
                "returned_units": 0,
                "revenue_usd": 0.0,
                "cogs_usd": 0.0,
                "gross_profit_usd": 0.0,
                "discount_sum": 0.0,
                "tx_count": 0,
                "recent_30d_units": 0,
                "prior_30d_units": 0,
            },
        )
        b["units_sold"] += r["units_sold"]
        b["returned_units"] += r.get("returned_units", 0)
        b["revenue_usd"] += r["revenue_usd"]
        b["cogs_usd"] += r["cogs_usd"]
        b["gross_profit_usd"] += r["gross_profit_usd"]
        b["discount_sum"] += r.get("discount_pct", 0.0)
        b["tx_count"] += 1
        if r["date"] >= cutoff_recent:
            b["recent_30d_units"] += r["units_sold"]
        elif r["date"] >= cutoff_prior:
            b["prior_30d_units"] += r["units_sold"]

    results: list[dict[str, Any]] = []
    for b in buckets.values():
        rev = b["revenue_usd"]
        profit = b["gross_profit_usd"]
        recent_v = b["recent_30d_units"] / 30.0
        prior_v = b["prior_30d_units"] / 30.0
        growth = ((recent_v - prior_v) / prior_v * 100) if prior_v > 0 else 0.0
        results.append(
            {
                "sku": b["sku"],
                "product_name": b["product_name"],
                "category": b["category"],
                "units_sold": b["units_sold"],
                "returned_units": b["returned_units"],
                "return_rate_pct": round((b["returned_units"] / b["units_sold"]) * 100, 2) if b["units_sold"] else 0.0,
                "revenue_usd": round(rev, 2),
                "cogs_usd": round(b["cogs_usd"], 2),
                "gross_profit_usd": round(profit, 2),
                "gross_margin_pct": round((profit / rev) * 100, 2) if rev else 0.0,
                "avg_discount_pct": round((b["discount_sum"] / max(b["tx_count"], 1)) * 100, 2),
                "avg_daily_units": round(b["units_sold"] / max(days, 1), 2),
                "recent_30d_daily_units": round(recent_v, 2),
                "prior_30d_daily_units": round(prior_v, 2),
                "momentum_pct": round(growth, 1),
            }
        )

    results.sort(key=lambda x: x["revenue_usd"], reverse=True)
    return results


@tool
def get_sales_by_region(
    days: int = 90,
    categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate sales revenue, profit, units, and channels broken down by region."""
    db = get_db()
    match = _build_match(days, categories=categories)
    rows = list(db.sales_transactions.find(match, {"_id": 0}))

    buckets: dict[str, dict[str, Any]] = {}
    total_rev = 0.0
    for r in rows:
        reg = r["region"]
        b = buckets.setdefault(
            reg,
            {"region": reg, "revenue_usd": 0.0, "gross_profit_usd": 0.0, "units_sold": 0, "orders": 0},
        )
        b["revenue_usd"] += r["revenue_usd"]
        b["gross_profit_usd"] += r["gross_profit_usd"]
        b["units_sold"] += r["units_sold"]
        b["orders"] += 1
        total_rev += r["revenue_usd"]

    out = []
    for b in buckets.values():
        rev = b["revenue_usd"]
        out.append(
            {
                "region": b["region"],
                "revenue_usd": round(rev, 2),
                "revenue_share_pct": round((rev / total_rev) * 100, 1) if total_rev else 0.0,
                "gross_profit_usd": round(b["gross_profit_usd"], 2),
                "gross_margin_pct": round((b["gross_profit_usd"] / rev) * 100, 2) if rev else 0.0,
                "units_sold": b["units_sold"],
                "orders": b["orders"],
            }
        )
    out.sort(key=lambda x: x["revenue_usd"], reverse=True)
    return out


@tool
def get_monthly_sales_trend(
    days: int = 180,
    categories: list[str] | None = None,
    regions: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return monthly sales revenue, units, and gross profit time series from MongoDB."""
    db = get_db()
    match = _build_match(days, categories=categories, regions=regions)
    rows = list(db.sales_transactions.find(match, {"_id": 0}))

    buckets: dict[str, dict[str, Any]] = {}
    for r in rows:
        m = r["month"]
        b = buckets.setdefault(
            m, {"month": m, "revenue_usd": 0.0, "gross_profit_usd": 0.0, "units_sold": 0}
        )
        b["revenue_usd"] += r["revenue_usd"]
        b["gross_profit_usd"] += r["gross_profit_usd"]
        b["units_sold"] += r["units_sold"]

    series = [
        {
            "month": k,
            "revenue_usd": round(v["revenue_usd"], 2),
            "gross_profit_usd": round(v["gross_profit_usd"], 2),
            "units_sold": v["units_sold"],
            "gross_margin_pct": round((v["gross_profit_usd"] / v["revenue_usd"]) * 100, 1)
            if v["revenue_usd"]
            else 0.0,
        }
        for k, v in sorted(buckets.items())
    ]
    return series


@tool
def get_sales_by_category(
    days: int = 90,
    regions: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate sales performance grouped by product category."""
    db = get_db()
    match = _build_match(days, regions=regions)
    rows = list(db.sales_transactions.find(match, {"_id": 0}))

    buckets: dict[str, dict[str, Any]] = {}
    for r in rows:
        cat = r["category"]
        b = buckets.setdefault(
            cat, {"category": cat, "revenue_usd": 0.0, "gross_profit_usd": 0.0, "units_sold": 0}
        )
        b["revenue_usd"] += r["revenue_usd"]
        b["gross_profit_usd"] += r["gross_profit_usd"]
        b["units_sold"] += r["units_sold"]

    out = [
        {
            "category": v["category"],
            "revenue_usd": round(v["revenue_usd"], 2),
            "gross_profit_usd": round(v["gross_profit_usd"], 2),
            "gross_margin_pct": round((v["gross_profit_usd"] / v["revenue_usd"]) * 100, 1)
            if v["revenue_usd"]
            else 0.0,
            "units_sold": v["units_sold"],
        }
        for v in buckets.values()
    ]
    out.sort(key=lambda x: x["revenue_usd"], reverse=True)
    return out


SALES_TOOLS = [
    get_sales_summary,
    get_sales_by_sku,
    get_sales_by_region,
    get_monthly_sales_trend,
    get_sales_by_category,
]
