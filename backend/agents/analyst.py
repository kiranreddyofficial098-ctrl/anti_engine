"""Analysis Agent — performs quantitative pandas/numpy calculations across sales & inventory data."""

from __future__ import annotations

import time
from typing import Any

from backend.events import fmt_inr, get_current_bus, utc_now_iso
from backend.state import OrchestrationState
from backend.tools.analysis_tools import compute_cross_domain_metrics


def analysis_node(state: OrchestrationState) -> dict[str, Any]:
    t0 = time.perf_counter()
    bus = get_current_bus()
    plan = state.get("plan") or {}
    days = int(plan.get("time_window_days", 90) or 90)

    sales_data = state.get("sales_data") or {}
    inventory_data = state.get("inventory_data") or {}
    sales_by_sku = sales_data.get("by_sku") or []
    inv_items = inventory_data.get("items") or []

    if bus:
        bus.emit(
            "node_start",
            node="analysis",
            status="running",
            message="Analysis Agent running quantitative KPI, stockout, turnover & ABC calculations...",
            data={"sales_rows": len(sales_by_sku), "inventory_rows": len(inv_items)},
        )

    calc_start = time.perf_counter()
    if bus:
        bus.emit(
            "tool_call",
            node="analysis",
            status="running",
            message=f"Calling compute_cross_domain_metrics(sales={len(sales_by_sku)}, inventory={len(inv_items)}, window={days}d)",
            data={"tool": "compute_cross_domain_metrics"},
        )

    metrics = compute_cross_domain_metrics(
        sales_by_sku=sales_by_sku,
        inventory_items=inv_items,
        time_window_days=days,
    )
    calc_ms = round((time.perf_counter() - calc_start) * 1000, 1)

    if bus:
        bus.emit(
            "tool_result",
            node="analysis",
            status="completed",
            message=f"Computed metrics for {len(metrics['sku_metrics'])} SKU(s) & {len(metrics['anomalies'])} anomaly flag(s) in {calc_ms}ms",
            duration_ms=calc_ms,
            data={"tool": "compute_cross_domain_metrics", "anomalies": len(metrics["anomalies"])},
        )

    kpis = metrics["portfolio_kpis"]
    stockouts = metrics["stockout_risks"]
    overstock = metrics["overstock_items"]
    anomalies = metrics["anomalies"]

    # Build chart-ready datasets directly from computed outputs
    charts = {
        "revenue_by_sku": [
            {
                "label": m.get("sku", ""),
                "name": m.get("name", m.get("product_name", "")),
                "value": round(float(m.get("revenue_usd", 0)), 2),
                "margin": round(float(m.get("gross_margin_pct", 0)), 1),
                "status": m.get("stock_status", "HEALTHY"),
            }
            for m in sorted(metrics["sku_metrics"], key=lambda x: x.get("revenue_usd", 0), reverse=True)[:8]
        ],
        "days_of_supply": [
            {
                "label": m.get("sku", ""),
                "name": m.get("name", ""),
                "dos": min(round(float(m.get("days_of_supply", 0)), 1), 220),
                "lead_time": int(m.get("lead_time_days", 0)),
                "status": m.get("stock_status", "HEALTHY"),
            }
            for m in sorted(
                [x for x in metrics["sku_metrics"] if "days_of_supply" in x],
                key=lambda x: x.get("days_of_supply", 999),
            )[:10]
        ],
        "monthly_trend": sales_data.get("monthly_trend") or [],
        "category_breakdown": sales_data.get("by_category") or [],
        "region_breakdown": sales_data.get("by_region") or [],
    }

    formulas = [
        "Effective Daily Demand = 0.65 × Recent_30d_Velocity + 0.35 × Window_Avg_Velocity",
        "Days of Supply (DOS) = Available_Qty / Effective_Daily_Demand",
        "Lead-Time Gap = DOS − Supplier_Lead_Time_Days (< 0 indicates guaranteed stockout before delivery)",
        "Recommended Order Qty = ceil((Daily_Demand × (Lead_Time + 45d) + Safety_Stock − Available_Qty), MOQ)",
        "Annualized Turnover = (COGS × 365 / Window_Days) / Current_Inventory_Value",
        "Excess Capital = max(0, On_Hand_Qty − Daily_Demand × 90d) × Unit_Cost",
    ]

    analysis_results = {
        "portfolio_kpis": kpis,
        "sku_metrics": metrics["sku_metrics"],
        "stockout_risks": stockouts,
        "overstock_items": overstock,
        "anomalies": anomalies,
        "charts": charts,
        "formulas": formulas,
    }

    evidence = [
        {
            "id": "EV-ANL-01",
            "agent": "analysis",
            "source": "pandas.quantitative_engine",
            "tool": "compute_cross_domain_metrics",
            "title": "Stockout & Capital Efficiency Analysis",
            "summary": (
                f"Identified {kpis.get('critical_stockout_count', 0)} critical stockout risk(s) "
                f"putting {fmt_inr(kpis.get('total_at_risk_revenue_usd', 0))} of revenue at risk, "
                f"{kpis.get('overstock_count', 0)} overstock SKU(s) tying up "
                f"{fmt_inr(kpis.get('total_excess_capital_usd', 0))} in excess working capital, "
                f"and blended annualized turnover of {kpis.get('blended_turnover_ratio', 0):.2f}x."
            ),
            "metrics": kpis,
        }
    ]
    if anomalies:
        evidence.append(
            {
                "id": "EV-ANL-02",
                "agent": "analysis",
                "source": "pandas.anomaly_detector",
                "tool": "compute_cross_domain_metrics",
                "title": f"{len(anomalies)} Statistical Anomaly Flag(s)",
                "summary": "; ".join(f"{a['sku']} ({a['type']}: {a['metric']})" for a in anomalies[:4]),
                "metrics": {"anomalies": anomalies},
            }
        )

    duration_ms = (time.perf_counter() - t0) * 1000
    if bus:
        bus.emit(
            "node_end",
            node="analysis",
            status="completed",
            message=(
                f"Analysis complete: {kpis.get('critical_stockout_count', 0)} critical stockouts, "
                f"{kpis.get('overstock_count', 0)} overstock SKUs, {len(anomalies)} anomalies."
            ),
            duration_ms=duration_ms,
            data={"kpis": kpis},
        )

    return {
        "analysis_results": analysis_results,
        "agent_outputs": {"analysis": kpis},
        "tool_calls": [
            {
                "agent": "analysis",
                "tool": "compute_cross_domain_metrics",
                "args": {"sales_rows": len(sales_by_sku), "inventory_rows": len(inv_items), "time_window_days": days},
                "record_count": len(metrics["sku_metrics"]),
                "duration_ms": calc_ms,
                "timestamp": utc_now_iso(),
            }
        ],
        "evidence": evidence,
        "trace": [
            {
                "node": "analysis",
                "status": "completed",
                "timestamp": utc_now_iso(),
                "duration_ms": round(duration_ms, 1),
                "summary": f"Computed KPIs across {len(metrics['sku_metrics'])} SKUs ({len(anomalies)} anomalies)",
            }
        ],
    }
