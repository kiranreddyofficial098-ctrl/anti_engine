"""Sales Research Agent — invokes MongoDB LangChain tools and writes findings to shared state."""

from __future__ import annotations

import time
from typing import Any

from backend.events import fmt_inr, get_current_bus, utc_now_iso
from backend.state import OrchestrationState
from backend.tools.sales_tools import (
    get_monthly_sales_trend,
    get_sales_by_category,
    get_sales_by_region,
    get_sales_by_sku,
    get_sales_summary,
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
    count = len(result) if isinstance(result, list) else (result.get("transaction_count", 1) if isinstance(result, dict) else 1)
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


def sales_research_node(state: OrchestrationState) -> dict[str, Any]:
    t0 = time.perf_counter()
    bus = get_current_bus()
    plan = state.get("plan") or {}
    days = int(plan.get("time_window_days", 90) or 90)
    cats = plan.get("focus_categories") or None
    regs = plan.get("focus_regions") or None
    skus = plan.get("focus_skus") or None

    if bus:
        bus.emit(
            "node_start",
            node="sales_research",
            status="running",
            message=f"Sales Research Agent querying MongoDB ({days}d window)...",
            data={"categories": cats, "regions": regs, "skus": skus},
        )

    tool_calls: list[dict[str, Any]] = []

    summary, tc = _run_tool(
        get_sales_summary,
        {"days": days, "categories": cats, "regions": regs, "skus": skus},
        "sales_research",
    )
    tool_calls.append(tc)

    by_sku, tc = _run_tool(
        get_sales_by_sku,
        {"days": days, "categories": cats, "regions": regs, "skus": skus},
        "sales_research",
    )
    tool_calls.append(tc)

    by_category, tc = _run_tool(
        get_sales_by_category,
        {"days": days, "regions": regs},
        "sales_research",
    )
    tool_calls.append(tc)

    by_region, tc = _run_tool(
        get_sales_by_region,
        {"days": days, "categories": cats},
        "sales_research",
    )
    tool_calls.append(tc)

    monthly_trend, tc = _run_tool(
        get_monthly_sales_trend,
        {"days": max(days, 180), "categories": cats, "regions": regs},
        "sales_research",
    )
    tool_calls.append(tc)

    sales_data = {
        "summary": summary,
        "by_sku": by_sku,
        "by_category": by_category,
        "by_region": by_region,
        "monthly_trend": monthly_trend,
    }

    top_sku = by_sku[0] if by_sku else None
    top_reg = by_region[0] if by_region else None
    evidence = [
        {
            "id": "EV-SALES-01",
            "agent": "sales_research",
            "source": "mongodb.sales_transactions",
            "tool": "get_sales_summary",
            "title": f"{days}-Day Sales Aggregate ({summary['transaction_count']} orders)",
            "summary": (
                f"Total revenue {fmt_inr(summary['total_revenue_usd'], 2)}, gross profit "
                f"{fmt_inr(summary['total_gross_profit_usd'], 2)} ({summary['gross_margin_pct']}% margin), "
                f"{summary['total_units_sold']:,} units sold, {summary['return_rate_pct']}% return rate."
            ),
            "metrics": summary,
        },
        {
            "id": "EV-SALES-02",
            "agent": "sales_research",
            "source": "mongodb.sales_transactions",
            "tool": "get_sales_by_sku + get_sales_by_region",
            "title": "Top Revenue SKU & Region Leaders",
            "summary": (
                f"Top SKU: {top_sku['product_name']} ({fmt_inr(top_sku['revenue_usd'])}, momentum {top_sku['momentum_pct']:+.1f}%). "
                f"Top Region: {top_reg['region']} ({top_reg['revenue_share_pct']}% share, {fmt_inr(top_reg['revenue_usd'])})."
                if top_sku and top_reg
                else "No matching sales rows for applied filters."
            ),
            "metrics": {"top_sku": top_sku, "top_region": top_reg},
        },
    ]

    duration_ms = (time.perf_counter() - t0) * 1000
    if bus:
        bus.emit(
            "node_end",
            node="sales_research",
            status="completed",
            message=f"Retrieved {summary['transaction_count']} sales txns ({fmt_inr(summary['total_revenue_usd'])} rev, {len(by_sku)} SKUs).",
            duration_ms=duration_ms,
            data={"total_revenue_usd": summary["total_revenue_usd"], "sku_count": len(by_sku)},
        )

    return {
        "sales_data": sales_data,
        "agent_outputs": {
            "sales_research": {
                "transaction_count": summary["transaction_count"],
                "total_revenue_usd": summary["total_revenue_usd"],
                "gross_margin_pct": summary["gross_margin_pct"],
                "sku_count": len(by_sku),
                "top_region": top_reg["region"] if top_reg else None,
            }
        },
        "tool_calls": tool_calls,
        "evidence": evidence,
        "trace": [
            {
                "node": "sales_research",
                "status": "completed",
                "timestamp": utc_now_iso(),
                "duration_ms": round(duration_ms, 1),
                "summary": f"Queried {summary['transaction_count']} transactions across {len(by_sku)} SKUs",
            }
        ],
    }
