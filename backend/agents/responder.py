"""Response Agent — delivers concise, legible, query-specific answers with targeted visuals only."""

from __future__ import annotations

import time
from typing import Any

from backend.agents.planner import (
    extract_ranking_intent,
    has_inventory_check_intent,
    wants_recommendations,
    wants_summary_kpis,
)
from backend.events import fmt_inr, get_current_bus, utc_now_iso
from backend.llm import get_llm
from backend.state import OrchestrationState

_METRIC_SORT_KEYS = {
    "revenue": "revenue_usd",
    "units": "units_sold",
    "margin": "gross_margin_pct",
    "return_rate": "return_rate_pct",
}

_METRIC_LABELS = {
    "revenue": "revenue",
    "units": "units sold",
    "margin": "gross margin",
    "return_rate": "return rate",
}


def _extract_ai_text(content: Any) -> str:
    """Normalize LangChain AIMessage.content (str or list of content blocks) into plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p).strip()
    return str(content or "").strip()


def _extract_top_n(query: str, default: int = 3) -> int:
    _, _, limit, _ = extract_ranking_intent(query)
    return limit if limit is not None else default


def _detect_presentation_mode(query: str, intent: str, decisions: list[dict[str, Any]]) -> str:
    q = query.lower()
    sort_dir, _, result_limit, group_by = extract_ranking_intent(query)
    is_per_cat = group_by == "category"
    ranking_kw = (
        "top ", "best sell", "top sell", "highest", "selling product", "popular",
        "bottom ", "lowest", "worst", "least ", "slowest", "weakest", "fewest",
        "underperform", "lagging", "trailing", "most sold", "rank ", "ranking",
    )
    is_ranking = any(p in q for p in ranking_kw) or result_limit is not None or sort_dir == "asc"
    is_inv_action = (
        intent in ("stockout_risk", "overstock_clearance", "supplier_lead_time", "inventory_audit")
        or has_inventory_check_intent(query)
    )

    if is_inv_action:
        return "inventory_action"
    if is_per_cat and is_ranking:
        return "top_by_category"
    if is_ranking:
        return "top_products"
    if intent == "revenue_performance" and not decisions:
        return "sales_overview"
    if intent == "revenue_performance" or intent == "regional_comparison":
        return "sales_overview"
    return "inventory_action"


def _compute_top_by_category(
    by_sku: list[dict[str, Any]],
    top_n: int,
    metric: str = "revenue",
    sort_direction: str = "desc",
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in by_sku:
        cat = row.get("category") or "Other"
        grouped.setdefault(cat, []).append(row)

    sort_key = _METRIC_SORT_KEYS.get(metric, "revenue_usd")
    reverse = sort_direction != "asc"
    result: list[dict[str, Any]] = []
    for cat in sorted(grouped.keys()):
        items = sorted(grouped[cat], key=lambda x: float(x.get(sort_key, 0) or 0), reverse=reverse)
        cat_rev = sum(float(i.get("revenue_usd", 0)) for i in items)
        cat_units = sum(int(i.get("units_sold", 0)) for i in items)
        top_items = [
            {
                "rank": idx + 1,
                "sku": i.get("sku", ""),
                "name": i.get("product_name") or i.get("name") or "",
                "revenue_usd": round(float(i.get("revenue_usd", 0)), 2),
                "units_sold": int(i.get("units_sold", 0)),
                "gross_margin_pct": round(float(i.get("gross_margin_pct", 0)), 1),
                "return_rate_pct": round(float(i.get("return_rate_pct", 0)), 1),
                "share_of_category_pct": round((float(i.get("revenue_usd", 0)) / cat_rev) * 100, 1) if cat_rev > 0 else 0.0,
            }
            for idx, i in enumerate(items[:top_n])
        ]
        result.append(
            {
                "category": cat,
                "category_revenue_usd": round(cat_rev, 2),
                "category_units_sold": cat_units,
                "total_skus": len(items),
                "products": top_items,
            }
        )
    result.sort(key=lambda c: c["category_revenue_usd"], reverse=True)
    return result


def _compute_top_overall(
    by_sku: list[dict[str, Any]],
    top_n: int,
    metric: str = "revenue",
    sort_direction: str = "desc",
) -> list[dict[str, Any]]:
    sort_key = _METRIC_SORT_KEYS.get(metric, "revenue_usd")
    reverse = sort_direction != "asc"
    items = sorted(by_sku, key=lambda x: float(x.get(sort_key, 0) or 0), reverse=reverse)
    selected = items[:top_n]
    max_val = max((float(i.get(sort_key, 0) or 0) for i in selected), default=1.0)
    if max_val <= 0:
        max_val = 1.0
    return [
        {
            "rank": idx + 1,
            "sku": i.get("sku", ""),
            "name": i.get("product_name") or i.get("name") or "",
            "category": i.get("category", ""),
            "revenue_usd": round(float(i.get("revenue_usd", 0)), 2),
            "units_sold": int(i.get("units_sold", 0)),
            "gross_margin_pct": round(float(i.get("gross_margin_pct", 0)), 1),
            "return_rate_pct": round(float(i.get("return_rate_pct", 0)), 1),
            "bar_pct": round((float(i.get(sort_key, 0) or 0) / max_val) * 100, 1),
        }
        for idx, i in enumerate(selected)
    ]


def responder_node(state: OrchestrationState) -> dict[str, Any]:
    t0 = time.perf_counter()
    bus = get_current_bus()

    if bus:
        bus.emit(
            "node_start",
            node="response",
            status="running",
            message="Response Agent formatting concise answer & relevant visuals...",
        )

    plan = state.get("plan") or {}
    intent = plan.get("intent", "comprehensive_review")
    query = state.get("user_query", "")
    days = int(plan.get("time_window_days", 90) or 90)
    q_low = query.lower()

    analysis = state.get("analysis_results") or {}
    kpis_raw = analysis.get("portfolio_kpis") or {}
    sales_data = state.get("sales_data") or {}
    sales_sum = sales_data.get("summary") or {}
    by_sku = sales_data.get("by_sku") or analysis.get("sku_metrics") or []
    decisions = state.get("decisions") or []
    stockouts = analysis.get("stockout_risks") or []
    overstock = analysis.get("overstock_items") or []

    mode = _detect_presentation_mode(query, intent, decisions)
    det_dir, det_metric, det_limit, _ = extract_ranking_intent(query)
    sort_direction = plan.get("sort_direction") or det_dir
    if det_dir == "both":
        sort_direction = "both"
    elif det_dir == "asc" and sort_direction != "both":
        sort_direction = "asc"
    ranking_metric = plan.get("ranking_metric") or det_metric
    if det_metric != "revenue" and ranking_metric == "revenue":
        ranking_metric = det_metric
    raw_limit = plan.get("result_limit") or det_limit
    top_n = int(raw_limit) if raw_limit else (2 if mode in ("top_by_category", "top_products") else 5)
    top_n = max(1, min(14, top_n))

    ranking_label = (
        "Top & Bottom"
        if sort_direction == "both"
        else ("Lowest" if sort_direction == "asc" else "Top")
    )
    direction_phrase = (
        "highest and lowest"
        if sort_direction == "both"
        else ("lowest first" if sort_direction == "asc" else "highest first")
    )

    cat_sort_dir = "desc" if sort_direction == "both" else sort_direction
    top_by_category = (
        _compute_top_by_category(by_sku, top_n, metric=ranking_metric, sort_direction=cat_sort_dir)
        if by_sku
        else []
    )
    if sort_direction == "both":
        top_overall_rev = _compute_top_overall(by_sku, top_n, metric="revenue", sort_direction="desc") if by_sku else []
        top_overall_units = _compute_top_overall(by_sku, top_n, metric="units", sort_direction="desc") if by_sku else []
        bottom_overall_rev = _compute_top_overall(by_sku, top_n, metric="revenue", sort_direction="asc") if by_sku else []
        bottom_overall_units = _compute_top_overall(by_sku, top_n, metric="units", sort_direction="asc") if by_sku else []
    else:
        top_overall_rev = (
            _compute_top_overall(by_sku, top_n, metric="revenue", sort_direction=sort_direction)
            if by_sku
            else []
        )
        top_overall_units = (
            _compute_top_overall(by_sku, top_n, metric="units", sort_direction=sort_direction)
            if by_sku
            else []
        )
        bottom_overall_rev = []
        bottom_overall_units = []

    metric_label = _METRIC_LABELS.get(ranking_metric, "revenue")
    rev = kpis_raw.get("total_revenue_usd") or sales_sum.get("total_revenue_usd", 0)
    margin = kpis_raw.get("blended_margin_pct") or sales_sum.get("gross_margin_pct", 0)
    crit_n = kpis_raw.get("critical_stockout_count", 0)
    over_n = kpis_raw.get("overstock_count", 0)
    at_risk = kpis_raw.get("total_at_risk_revenue_usd", 0)
    excess = kpis_raw.get("total_excess_capital_usd", 0)

    # Choose focused headline, summary, KPIs, and ONLY the charts that match the question
    all_charts = analysis.get("charts") or {}
    selected_charts: list[dict[str, Any]] = []
    kpi_cards: list[dict[str, Any]] = []
    key_findings: list[str] = []
    stock_check_items: list[dict[str, Any]] = []
    show_decisions = len(decisions) > 0 and (mode == "inventory_action" or wants_recommendations(query))
    show_kpis = wants_summary_kpis(query)
    show_details_expanded = mode == "inventory_action"

    if mode == "top_by_category":
        headline = f"{ranking_label} {top_n} Products in Each Category"
        narrative = (
            f"Ranked by {metric_label} ({direction_phrase}) over the past {days} days across "
            f"{len(top_by_category)} categories ({fmt_inr(rev)} total revenue)."
        )
        selected_charts = [
            {"key": "category_breakdown", "title": "Total Revenue by Category", "type": "category", "data": all_charts.get("category_breakdown") or sales_data.get("by_category") or []}
        ]
    elif mode == "top_products":
        chart_limit = min(max(top_n, 6), 14)
        chart_sort_key = _METRIC_SORT_KEYS.get(ranking_metric, "revenue_usd")
        if sort_direction == "both":
            best_list = top_overall_units if ranking_metric == "units" else top_overall_rev
            worst_list = bottom_overall_units if ranking_metric == "units" else bottom_overall_rev
            headline = f"Top {top_n} Best & Worst Selling Products (by {metric_label})"
            if best_list and worst_list:
                narrative = (
                    f"Over the past {days} days, the top seller is {best_list[0]['name']} and "
                    f"the lowest seller is {worst_list[0]['name']}."
                )
            else:
                narrative = f"Best and worst {top_n} selling products over the past {days} days."
            top_chart_rows = sorted(by_sku, key=lambda x: float(x.get(chart_sort_key, 0) or 0), reverse=True)[:chart_limit]
            bot_chart_rows = sorted(by_sku, key=lambda x: float(x.get(chart_sort_key, 0) or 0), reverse=False)[:chart_limit]
            selected_charts = [
                {
                    "key": "revenue_by_sku_top",
                    "title": f"Revenue Comparison (Top {len(top_chart_rows)} Best SKUs)",
                    "type": "revenue_bars",
                    "data": [
                        {
                            "label": m.get("sku", ""),
                            "name": m.get("product_name") or m.get("name") or "",
                            "value": round(float(m.get("revenue_usd", 0)), 2),
                            "margin": round(float(m.get("gross_margin_pct", 0)), 1),
                            "status": m.get("stock_status", "HEALTHY"),
                        }
                        for m in top_chart_rows
                    ],
                },
                {
                    "key": "revenue_by_sku_bottom",
                    "title": f"Revenue Comparison (Lowest {len(bot_chart_rows)} Worst SKUs)",
                    "type": "revenue_bars",
                    "data": [
                        {
                            "label": m.get("sku", ""),
                            "name": m.get("product_name") or m.get("name") or "",
                            "value": round(float(m.get("revenue_usd", 0)), 2),
                            "margin": round(float(m.get("gross_margin_pct", 0)), 1),
                            "status": m.get("stock_status", "HEALTHY"),
                        }
                        for m in bot_chart_rows
                    ],
                },
            ]
        else:
            primary_list = top_overall_units if ranking_metric == "units" else top_overall_rev
            if top_n <= 3:
                leader_names = " & ".join(p["name"] for p in primary_list[:top_n])
                headline = f"{ranking_label} {top_n} Selling Products: {leader_names}"
            else:
                headline = f"{ranking_label} {top_n} Selling Products (by {metric_label})"
            narrative = (
                f"Based on the last {days} days of sales data across all categories, sorted {direction_phrase}. "
                f"Both revenue and unit-volume rankings are shown below."
            )
            chart_rows = sorted(
                by_sku,
                key=lambda x: float(x.get(chart_sort_key, 0) or 0),
                reverse=(sort_direction != "asc"),
            )[:chart_limit]
            chart_data = [
                {
                    "label": m.get("sku", ""),
                    "name": m.get("product_name") or m.get("name") or "",
                    "value": round(float(m.get("revenue_usd", 0)), 2),
                    "margin": round(float(m.get("gross_margin_pct", 0)), 1),
                    "status": m.get("stock_status", "HEALTHY"),
                }
                for m in chart_rows
            ]
            chart_title = (
                f"Revenue Comparison (Lowest {len(chart_data)} SKUs)"
                if sort_direction == "asc"
                else f"Revenue Comparison (Top {len(chart_data)} SKUs)"
            )
            selected_charts = [
                {"key": "revenue_by_sku", "title": chart_title, "type": "revenue_bars", "data": chart_data}
            ]
    elif mode == "sales_overview":
        headline = f"{fmt_inr(rev)} Revenue · {margin:.1f}% Gross Margin ({days}d)"
        narrative = (
            f"Over the past {days} days, NovaGrid Retail India Pvt. Ltd. generated {fmt_inr(rev)} in sales "
            f"at a {margin:.1f}% blended margin."
        )
        kpi_cards = [
            {"label": "Period Revenue", "value": fmt_inr(rev), "sub": f"{days}-day window", "tone": "blue"},
            {"label": "Gross Margin", "value": f"{margin:.1f}%", "sub": f"{sales_sum.get('total_units_sold', 0):,} units sold", "tone": "green"},
            {"label": "Return Rate", "value": f"{sales_sum.get('return_rate_pct', 0):.1f}%", "sub": f"Avg discount {sales_sum.get('avg_discount_pct', 0):.1f}%", "tone": "indigo"},
        ]
        selected_charts = [
            {"key": "monthly_trend", "title": "Monthly Revenue vs Gross Profit", "type": "trend", "data": all_charts.get("monthly_trend") or []},
            {"key": "region_breakdown", "title": "Revenue by Region", "type": "region", "data": all_charts.get("region_breakdown") or sales_data.get("by_region") or []},
        ]
    else:
        sku_metrics = analysis.get("sku_metrics") or []
        is_ranked_stock_check = (raw_limit is not None) or any(
            k in q_low for k in ["top ", "best sell", "top sell", "bottom ", "lowest", "highest", "worst", "least "]
        )

        if is_ranked_stock_check and sku_metrics and "days_of_supply" in sku_metrics[0]:
            subset_limit = int(raw_limit) if raw_limit else min(10, len(sku_metrics))
            sort_key = _METRIC_SORT_KEYS.get(ranking_metric, "revenue_usd")
            ordered = sorted(
                sku_metrics,
                key=lambda x: float(x.get(sort_key, 0) or 0),
                reverse=(sort_direction != "asc"),
            )[:subset_limit]

            stock_check_items = [
                {
                    "rank": idx + 1,
                    "sku": m.get("sku", ""),
                    "name": m.get("name", m.get("product_name", "")),
                    "category": m.get("category", ""),
                    "revenue_usd": round(float(m.get("revenue_usd", 0)), 2),
                    "units_sold": int(m.get("units_sold", 0)),
                    "available_qty": int(m.get("available_qty", 0)),
                    "lead_time_days": int(m.get("lead_time_days", 0)),
                    "days_of_supply": round(float(m.get("days_of_supply", 0)), 1),
                    "stock_status": m.get("stock_status", "HEALTHY"),
                    "recommended_order_qty": int(m.get("recommended_order_qty", 0)),
                    "at_risk_revenue_usd": round(float(m.get("at_risk_revenue_usd", 0)), 2),
                }
                for idx, m in enumerate(ordered)
            ]

            sub_crit = [m for m in stock_check_items if m["stock_status"] == "CRITICAL_STOCKOUT"]
            sub_low = [m for m in stock_check_items if m["stock_status"] == "LOW_STOCK"]
            sub_over = [m for m in stock_check_items if m["stock_status"] == "OVERSTOCK"]
            sub_healthy = [m for m in stock_check_items if m["stock_status"] == "HEALTHY"]
            sub_at_risk = sum(m["at_risk_revenue_usd"] for m in stock_check_items)
            scope_phrase = f"{ranking_label.lower()} {len(stock_check_items)} selling products"

            if sub_crit:
                headline = f"No — {len(sub_crit)} of your {scope_phrase} are at critical stockout risk"
                narrative = (
                    f"{len(sub_crit)} SKU(s) will run out before supplier delivery "
                    f"({fmt_inr(sub_at_risk)} revenue at risk), {len(sub_low)} low stock, "
                    f"{len(sub_healthy)} healthy, and {len(sub_over)} overstocked."
                )
            elif sub_low:
                headline = f"Partial — {len(sub_low)} of your {scope_phrase} are running low on stock"
                narrative = (
                    f"No immediate stockouts before supplier lead time, but {len(sub_low)} SKU(s) are below "
                    f"reorder threshold while {len(sub_healthy)} are healthy."
                )
            else:
                headline = f"Yes — all {len(stock_check_items)} of your {scope_phrase} have sufficient stock"
                narrative = (
                    f"Every SKU in the {scope_phrase} has days of supply exceeding its supplier lead time "
                    f"({len(sub_healthy)} healthy, {len(sub_over)} overstocked)."
                )

            kpi_cards = [
                {"label": "Critical Stockouts", "value": f"{len(sub_crit)} / {len(stock_check_items)}", "sub": "DOS below lead time", "tone": "red" if sub_crit else "green"},
                {"label": "Healthy Stock", "value": f"{len(sub_healthy)} / {len(stock_check_items)}", "sub": f"{len(sub_low)} low · {len(sub_over)} overstock", "tone": "green" if len(sub_healthy) >= len(sub_crit) else "amber"},
                {"label": "Revenue at Risk", "value": fmt_inr(sub_at_risk), "sub": f"{ranking_label} {len(stock_check_items)} scope", "tone": "red" if sub_at_risk > 0 else "green"},
                {"label": "Period Revenue", "value": fmt_inr(sum(m["revenue_usd"] for m in stock_check_items)), "sub": f"{days}-day window", "tone": "blue"},
            ]

            for m in (sub_crit + sub_low)[:3]:
                key_findings.append(
                    f"{m['name']} ({m['sku']}): {m['days_of_supply']:.1f}d supply vs {m['lead_time_days']}d lead time "
                    f"({m['available_qty']} avail, reorder {m['recommended_order_qty']} units)."
                )

            selected_charts = [
                {
                    "key": "days_of_supply",
                    "title": f"Days of Supply vs Lead Time ({ranking_label} {len(stock_check_items)} SKUs)",
                    "type": "dos",
                    "data": [
                        {
                            "label": m["sku"],
                            "name": m["name"],
                            "dos": min(m["days_of_supply"], 220),
                            "lead_time": m["lead_time_days"],
                            "status": m["stock_status"],
                        }
                        for m in stock_check_items
                    ],
                },
                {
                    "key": "revenue_by_sku",
                    "title": f"Revenue Comparison ({ranking_label} {len(stock_check_items)} SKUs)",
                    "type": "revenue_bars",
                    "data": [
                        {
                            "label": m["sku"],
                            "name": m["name"],
                            "value": m["revenue_usd"],
                            "margin": 0,
                            "status": m["stock_status"],
                        }
                        for m in stock_check_items
                    ],
                },
            ]
        elif intent == "overstock_clearance":
            over_names = ", ".join(f"{o['name']} ({o['sku']})" for o in overstock[:6])
            avg_dos = (
                round(sum(float(o.get("days_of_supply", 0)) for o in overstock) / len(overstock), 0)
                if overstock
                else 0
            )
            est_unlock = round(excess * 0.72, 2)
            if overstock:
                headline = f"{len(overstock)} Overstock SKU(s) Tying Up {fmt_inr(excess)}"
                narrative = (
                    f"Overstocked products: {over_names}. "
                    f"Targeted markdowns, bundling, reorder freezes, and B2B liquidation can unlock ~{fmt_inr(est_unlock)} in cash."
                )
            else:
                headline = "No Overstock SKUs Found"
                narrative = "All products in the selected window are within healthy days-of-supply thresholds."

            kpi_cards = [
                {"label": "Overstock SKUs", "value": f"{len(overstock)}", "sub": "Above 150d / aging", "tone": "amber" if overstock else "green"},
                {"label": "Excess Capital", "value": fmt_inr(excess), "sub": "Tied up above 90d", "tone": "amber" if excess > 0 else "green"},
                {"label": "Est. Cash Unlocked", "value": fmt_inr(est_unlock), "sub": "At ~72% recovery", "tone": "green"},
                {"label": "Avg Days of Supply", "value": f"{avg_dos:.0f}d", "sub": "Across overstock SKUs", "tone": "indigo"},
            ]

            for o in overstock:
                key_findings.append(
                    f"{o['name']} ({o['sku']}): {o['days_of_supply']:.0f}d supply, "
                    f"{fmt_inr(o['excess_capital_usd'])} excess capital, {o['on_hand_qty']} units on hand."
                )

            stock_check_items = [
                {
                    "rank": idx + 1,
                    "sku": o.get("sku", ""),
                    "name": o.get("name", ""),
                    "category": o.get("category", ""),
                    "revenue_usd": round(float(o.get("revenue_usd", 0)), 2),
                    "units_sold": int(o.get("units_sold", 0)),
                    "available_qty": int(o.get("available_qty", 0)),
                    "lead_time_days": int(o.get("lead_time_days", 0)),
                    "days_of_supply": round(float(o.get("days_of_supply", 0)), 1),
                    "stock_status": o.get("stock_status", "OVERSTOCK"),
                    "recommended_order_qty": 0,
                    "at_risk_revenue_usd": 0.0,
                }
                for idx, o in enumerate(overstock)
            ]

            selected_charts = [
                {
                    "key": "excess_capital",
                    "title": "Excess Capital Tied Up (Overstock SKUs)",
                    "type": "revenue_bars",
                    "data": [
                        {
                            "label": o["sku"],
                            "name": o["name"],
                            "value": round(float(o.get("excess_capital_usd", 0)), 2),
                            "margin": round(float(o.get("gross_margin_pct", 0)), 1),
                            "status": "OVERSTOCK",
                        }
                        for o in overstock
                    ],
                },
                {
                    "key": "days_of_supply",
                    "title": "Days of Supply vs Lead Time (Overstock SKUs)",
                    "type": "dos",
                    "data": [
                        {
                            "label": o["sku"],
                            "name": o["name"],
                            "dos": min(round(float(o.get("days_of_supply", 0)), 1), 600),
                            "lead_time": int(o.get("lead_time_days", 0)),
                            "status": "OVERSTOCK",
                        }
                        for o in overstock
                    ],
                },
            ]
        elif intent == "supplier_lead_time":
            suppliers = (state.get("inventory_data") or {}).get("suppliers") or []
            longest_sup = max(suppliers, key=lambda s: s.get("lead_time_days", 0)) if suppliers else None
            headline = (
                f"Longest Lead Time: {longest_sup['name']} ({longest_sup['lead_time_days']}d)"
                if longest_sup
                else "Supplier Lead-Time Review"
            )
            narrative = (
                f"Reviewed {len(suppliers)} supplier(s) across the portfolio; "
                f"{crit_n} SKU(s) currently have fewer days of supply than their supplier lead time."
            )
            kpi_cards = [
                {"label": "Suppliers", "value": f"{len(suppliers)}", "sub": "Active vendors", "tone": "indigo"},
                {"label": "Longest Lead Time", "value": f"{longest_sup['lead_time_days']}d" if longest_sup else "—", "sub": longest_sup["name"] if longest_sup else "", "tone": "amber"},
                {"label": "Below Lead Time", "value": f"{crit_n}", "sub": "SKUs exposed", "tone": "red" if crit_n else "green"},
                {"label": "Revenue at Risk", "value": fmt_inr(at_risk), "sub": "During lead-time gap", "tone": "red" if at_risk > 0 else "green"},
            ]
            for s in sorted(suppliers, key=lambda x: x.get("lead_time_days", 0), reverse=True):
                key_findings.append(f"{s['name']}: {s['lead_time_days']}d lead time (reliability {round(float(s.get('reliability', 0)) * 100)}%).")
            selected_charts = [
                {"key": "days_of_supply", "title": "Days of Supply vs Lead Time", "type": "dos", "data": all_charts.get("days_of_supply") or []},
            ]
        else:
            if crit_n > 0 and over_n > 0 and intent == "comprehensive_review":
                headline = f"{crit_n} Stockout Risk(s) & {over_n} Overstock SKU(s)"
            elif crit_n > 0:
                headline = f"{crit_n} Critical Stockout Risk(s) ({fmt_inr(at_risk)} at risk)"
            elif over_n > 0:
                headline = f"{over_n} Overstock SKU(s) Tying Up {fmt_inr(excess)}"
            else:
                headline = f"Portfolio Review — {fmt_inr(rev)} Revenue ({days}d)"

            narrative = (
                f"{crit_n} SKU(s) will run out before supplier delivery ({fmt_inr(at_risk)} revenue at risk), "
                f"and {over_n} SKU(s) hold excess stock ({fmt_inr(excess)} tied up)."
            )
            if rev:
                kpi_cards.append({"label": "Period Revenue", "value": fmt_inr(rev), "sub": f"{margin:.1f}% gross margin", "tone": "blue"})
            if "total_inventory_value_usd" in kpis_raw:
                kpi_cards.append({"label": "Inventory Value", "value": fmt_inr(kpis_raw["total_inventory_value_usd"]), "sub": f"{kpis_raw.get('blended_turnover_ratio', 0):.2f}x turn", "tone": "indigo"})
            if "critical_stockout_count" in kpis_raw:
                kpi_cards.append({"label": "Revenue at Risk", "value": fmt_inr(at_risk), "sub": f"{crit_n} critical", "tone": "red" if crit_n > 0 else "green"})
            if "total_excess_capital_usd" in kpis_raw:
                kpi_cards.append({"label": "Excess Capital", "value": fmt_inr(excess), "sub": f"{over_n} overstock", "tone": "amber" if over_n > 0 else "green"})

            if stockouts:
                s = stockouts[0]
                key_findings.append(f"Most urgent: {s['name']} ({s['sku']}) has {s['days_of_supply']:.1f}d supply vs {s['lead_time_days']}d lead time.")
            if overstock:
                o = overstock[0]
                key_findings.append(f"Largest overstock: {o['name']} ({o['sku']}) holds {o['days_of_supply']:.0f}d supply ({fmt_inr(o['excess_capital_usd'])} excess).")

            selected_charts = [
                {"key": "days_of_supply", "title": "Days of Supply vs Lead Time", "type": "dos", "data": all_charts.get("days_of_supply") or []},
                {"key": "revenue_by_sku", "title": "Top SKUs by Revenue", "type": "revenue_bars", "data": (all_charts.get("revenue_by_sku") or [])[:8]},
            ]

    # Only invoke LLM polish for richer overview/action modes (direct rankings are instant & exact!)
    llm_label = "local-analytical"
    if mode in ("sales_overview", "inventory_action"):
        llm, llm_label = get_llm(temperature=0.1)
        if llm is not None:
            try:
                prompt = (
                    "Summarize this answer in 2 concise, crisp sentences for a business executive. "
                    "Use INR ₹ format (no markdown headings, no bullet lists, never invent numbers).\n"
                    f"Question: {query}\n"
                    f"Data: {narrative}\n"
                    f"KPIs: {kpis_raw}\n"
                    f"Top Decisions: {[d['title'] for d in decisions[:3]]}"
                )
                text = _extract_ai_text(getattr(llm.invoke(prompt), "content", ""))
                if 25 < len(text) < 550:
                    narrative = text
            except Exception:
                pass

    follow_ups = {
        "top_by_category": [
            f"Show me {ranking_label.lower()} 3 products overall by units sold",
            "Which of these products are overstocked or aging?",
        ],
        "top_products": (
            [
                f"Show me lowest {top_n} products in each category",
                "Which slow-moving products have excess capital tied up?",
            ]
            if sort_direction == "asc"
            else [
                "Show me top 2 products in each category",
                "Are our top-selling products running low on stock?",
            ]
        ),
        "sales_overview": [
            "Show me top 2 products in each category",
            "Show me top 2 lowest selling products",
        ],
        "inventory_action": (
            [
                "Show me the top 10 selling products and their stock status",
                "Which slow-moving SKUs have the lowest unit volume?",
            ]
            if intent == "overstock_clearance"
            else [
                "Audit supplier lead times and MOQ budget for critical SKUs",
                "Recommend ways to clear overstocked products",
            ]
        ),
    }.get(mode, [])

    final_response: dict[str, Any] = {
        "presentation_mode": mode,
        "metric_basis": ranking_metric,
        "sort_direction": sort_direction,
        "ranking_label": ranking_label,
        "top_n": top_n,
        "time_window_days": days,
        "headline": headline,
        "executive_summary": narrative,
        "key_findings": key_findings,
        "kpis": kpi_cards if show_kpis else [],
        "top_by_category": top_by_category if mode == "top_by_category" else [],
        "top_overall_rev": top_overall_rev if mode == "top_products" else [],
        "top_overall_units": top_overall_units if mode == "top_products" else [],
        "bottom_overall_rev": bottom_overall_rev if mode == "top_products" else [],
        "bottom_overall_units": bottom_overall_units if mode == "top_products" else [],
        "stock_check_items": stock_check_items,
        "selected_charts": [c for c in selected_charts if c.get("data")],
        "show_decisions": show_decisions,
        "show_details_expanded": show_details_expanded,
        "decisions": decisions if show_decisions else [],
        "decision_summary": state.get("decision_summary", "") if show_decisions else "",
        "charts": all_charts,
        "sku_metrics": analysis.get("sku_metrics") or [],
        "anomalies": analysis.get("anomalies") or [],
        "formulas": analysis.get("formulas") or [],
        "evidence": state.get("evidence") or [],
        "tool_calls": state.get("tool_calls") or [],
        "follow_up_suggestions": follow_ups,
        "llm_mode": llm_label,
        "generated_at": utc_now_iso(),
    }

    duration_ms = (time.perf_counter() - t0) * 1000
    if bus:
        bus.emit(
            "node_end",
            node="response",
            status="completed",
            message=f"Rendered focused '{mode}' response.",
            duration_ms=duration_ms,
            data={"headline": headline, "mode": mode},
        )

    return {
        "final_response": final_response,
        "status": "completed",
        "agent_outputs": {"response": {"headline": headline, "mode": mode}},
        "trace": [
            {
                "node": "response",
                "status": "completed",
                "timestamp": utc_now_iso(),
                "duration_ms": round(duration_ms, 1),
                "summary": f"Delivered '{mode}' answer ({len(selected_charts)} visual(s))",
            }
        ],
    }
