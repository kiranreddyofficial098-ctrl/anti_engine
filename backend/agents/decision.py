"""Decision Agent — synthesizes retrieved data and quantitative analysis into prioritized decisions."""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.agents.planner import has_inventory_check_intent, wants_recommendations
from backend.events import fmt_inr, get_current_bus, utc_now_iso
from backend.llm import get_llm_candidates
from backend.state import DecisionItem, OrchestrationState
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class DecisionBundle(BaseModel):
    summary: str
    decisions: list[DecisionItem] = Field(default_factory=list)


def _build_deterministic_decisions(state: OrchestrationState) -> DecisionBundle:
    analysis = state.get("analysis_results") or {}
    kpis = analysis.get("portfolio_kpis") or {}
    stockouts = analysis.get("stockout_risks") or []
    overstock = analysis.get("overstock_items") or []
    sku_metrics = analysis.get("sku_metrics") or []
    sales_data = state.get("sales_data") or {}
    regions = sales_data.get("by_region") or []
    suppliers = (state.get("inventory_data") or {}).get("suppliers") or []
    intent = (state.get("plan") or {}).get("intent", "comprehensive_review")

    decisions: list[DecisionItem] = []

    # Intent-focused decision bundle: don't flood overstock/clearance questions with stockout POs!
    if intent == "overstock_clearance":
        if overstock:
            excess_cap = sum(o.get("excess_capital_usd", 0) for o in overstock)
            top_over_names = ", ".join(
                f"{o['name']} ({o['sku']}, {o['days_of_supply']:.0f}d supply, {fmt_inr(o['excess_capital_usd'])} excess)"
                for o in overstock
            )
            decisions.append(
                DecisionItem(
                    decision_id="DEC-01",
                    priority="HIGH",
                    category="Markdown & Clearance",
                    title=f"Run Tiered 20–35% Markdown Campaign on {len(overstock)} Overstock SKU(s)",
                    recommendation=(
                        f"Apply tiered discounts starting at 20% for 150–300d supply and 30–35% for 300d+ aging stock across: "
                        f"{top_over_names}. Stop discounts once supply drops below 90 days."
                    ),
                    rationale=(
                        f"{fmt_inr(excess_cap)} in working capital is locked above 90 days of supply across these slow-moving SKUs."
                    ),
                    estimated_impact_usd=round(excess_cap * 0.72, 2),
                    impact_label=f"{fmt_inr(excess_cap * 0.72)} cash unlocked (est.)",
                    confidence=0.88,
                    owner="Merchandising & Pricing",
                    timeline="Within 7 days",
                    supporting_skus=[o["sku"] for o in overstock],
                    risks=["Short-term gross margin compression on cleared units"],
                )
            )
            decisions.append(
                DecisionItem(
                    decision_id="DEC-02",
                    priority="HIGH",
                    category="Purchase Freeze",
                    title="Immediately Freeze Reorders on All Overstocked SKUs",
                    recommendation=(
                        f"Pause open and scheduled POs for {', '.join(o['sku'] for o in overstock)} until "
                        "days of supply falls below 90 days, preventing further capital lockup."
                    ),
                    rationale="Continuing standard replenishment on 280–550+ day stock worsens warehouse congestion and holding costs.",
                    estimated_impact_usd=round(excess_cap * 0.18, 2),
                    impact_label="Halts added capital lockup",
                    confidence=0.94,
                    owner="Procurement & Inventory Planning",
                    timeline="Immediate (24 hours)",
                    supporting_skus=[o["sku"] for o in overstock],
                    risks=["Verify supplier cancellation fees for any POs already in transit"],
                )
            )
            class_a = [m["sku"] for m in sku_metrics if m.get("abc_class") == "A"][:2]
            bundle_note = f" (e.g., {', '.join(class_a)})" if class_a else ""
            decisions.append(
                DecisionItem(
                    decision_id="DEC-03",
                    priority="MEDIUM",
                    category="Bundling & Cross-Sell",
                    title="Bundle Slow Movers With Top-Selling Class-A Products",
                    recommendation=(
                        f"Offer value bundles pairing {', '.join(o['name'] for o in overstock[:4])} "
                        f"with high-velocity flagship items{bundle_note} to lift sell-through without heavy standalone discounting."
                    ),
                    rationale="Bundling protects brand perception and unit margin better than deep sitewide clearance sales.",
                    estimated_impact_usd=round(excess_cap * 0.25, 2),
                    impact_label=f"~{fmt_inr(excess_cap * 0.25)} sell-through lift",
                    confidence=0.81,
                    owner="Growth & Marketing",
                    timeline="Within 14 days",
                    supporting_skus=[o["sku"] for o in overstock],
                    risks=["Ensure flagship SKUs have sufficient stock before launching bundle promos"],
                )
            )
            decisions.append(
                DecisionItem(
                    decision_id="DEC-04",
                    priority="MEDIUM",
                    category="Channel Liquidation",
                    title="Offload Deep-Aging Units via B2B / Marketplace Flash Sales",
                    recommendation=(
                        f"Allocate remaining excess units of {', '.join(o['sku'] for o in overstock if o.get('days_of_supply', 0) >= 300)} "
                        "to corporate gifting, B2B bulk buyers, or flash-sale channels to recover cash and free warehouse space."
                    ),
                    rationale="Items above 300 days of supply rarely clear through organic retail traffic alone.",
                    estimated_impact_usd=round(excess_cap * 0.20, 2),
                    impact_label="Frees warehouse capacity",
                    confidence=0.78,
                    owner="Sales & Channels",
                    timeline="Within 30 days",
                    supporting_skus=[o["sku"] for o in overstock if o.get("days_of_supply", 0) >= 300],
                    risks=["Lower per-unit recovery vs retail bundles"],
                )
            )
        total_est = sum(d.estimated_impact_usd for d in decisions)
        summary = (
            f"Formulated {len(decisions)} overstock clearance action(s) targeting {len(overstock)} slow-moving SKU(s) "
            f"with {fmt_inr(kpis.get('total_excess_capital_usd', 0))} tied up."
        )
        return DecisionBundle(summary=summary, decisions=decisions)

    # 1. Critical stockout reorder decision
    critical = [s for s in stockouts if s.get("stock_status") == "CRITICAL_STOCKOUT"]
    if critical:
        po_budget = sum(s.get("recommended_order_cost_usd", 0) for s in critical)
        at_risk = sum(s.get("at_risk_revenue_usd", 0) for s in critical)
        sku_lines = ", ".join(
            f"{s['sku']} ({s['recommended_order_qty']} units, {s['days_of_supply']:.1f}d supply vs {s['lead_time_days']}d lead)"
            for s in critical[:4]
        )
        decisions.append(
            DecisionItem(
                decision_id="DEC-01",
                priority="CRITICAL",
                category="Replenishment",
                title=f"Issue Expedited Purchase Orders for {len(critical)} Critical Stockout SKU(s)",
                recommendation=f"Immediately release POs totaling {fmt_inr(po_budget)} for: {sku_lines}. Request split air-freight bridge shipments for the highest-momentum SKUs to cover the lead-time shortfall.",
                rationale=(
                    f"These SKUs have fewer days of available supply than their supplier lead times, "
                    f"exposing {fmt_inr(at_risk)} in projected lost revenue during the stockout gap."
                ),
                estimated_impact_usd=round(at_risk, 2),
                impact_label=f"{fmt_inr(at_risk)} revenue protected",
                confidence=0.93,
                owner="Supply Chain & Procurement",
                timeline="Within 48 hours",
                supporting_skus=[s["sku"] for s in critical],
                risks=["Expedited freight reduces unit margin by 4–8%", "Supplier MOQ minimums may increase short-term cash outlay"],
            )
        )

    # 2. Preventive low-stock replenishment
    low_only = [s for s in stockouts if s.get("stock_status") == "LOW_STOCK"]
    if low_only:
        low_budget = sum(s.get("recommended_order_cost_usd", 0) for s in low_only)
        decisions.append(
            DecisionItem(
                decision_id=f"DEC-{len(decisions)+1:02d}",
                priority="HIGH",
                category="Replenishment",
                title=f"Schedule Standard Replenishment for {len(low_only)} Approaching-ROP SKU(s)",
                recommendation=f"Queue planned POs worth {fmt_inr(low_budget)} for {', '.join(s['sku'] for s in low_only[:5])} during the next weekly purchasing cycle to stay above safety stock.",
                rationale="Available units are below or approaching reorder points, though lead-time buffers still permit standard surface/rail freight.",
                estimated_impact_usd=round(sum(s.get("revenue_usd", 0) * 0.12 for s in low_only), 2),
                impact_label="Prevents next-cycle stockout",
                confidence=0.88,
                owner="Inventory Planning",
                timeline="Within 7 days",
                supporting_skus=[s["sku"] for s in low_only],
                risks=["Demand surge above recent 30d run rate would pull forward stockout dates"],
            )
        )

    # 3. Overstock clearance & capital release
    if overstock:
        excess_cap = sum(o.get("excess_capital_usd", 0) for o in overstock)
        recoverable = round(excess_cap * 0.72, 2)
        top_over = ", ".join(
            f"{o['sku']} ({o['days_of_supply']:.0f}d supply, {fmt_inr(o['excess_capital_usd'])} excess)"
            for o in overstock[:4]
        )
        decisions.append(
            DecisionItem(
                decision_id=f"DEC-{len(decisions)+1:02d}",
                priority="HIGH" if intent == "overstock_clearance" or excess_cap > 3500000 else "MEDIUM",
                category="Working Capital",
                title=f"Launch Tiered Clearance & Freeze Reorders on {len(overstock)} Overstock SKU(s)",
                recommendation=f"Freeze replenishment and run a 20–30% promotional bundle / markdown campaign on: {top_over}. Pair slow movers with Class-A high-velocity products to lift sell-through without eroding flagship pricing.",
                rationale=(
                    f"{fmt_inr(excess_cap)} in working capital is locked above 90 days of supply across aging SKUs "
                    f"with declining sales velocity."
                ),
                estimated_impact_usd=recoverable,
                impact_label=f"{fmt_inr(recoverable)} cash unlocked (est.)",
                confidence=0.85,
                owner="Merchandising & Growth",
                timeline="Within 14 days",
                supporting_skus=[o["sku"] for o in overstock],
                risks=["Deeper discounts compress short-term gross margin", "Brand perception impact if advertised too broadly"],
            )
        )

    # 4. Regional demand allocation / warehouse balance
    if len(regions) >= 2:
        top_reg = regions[0]
        lag_reg = regions[-1]
        gap = round(top_reg["revenue_usd"] - lag_reg["revenue_usd"], 2)
        decisions.append(
            DecisionItem(
                decision_id=f"DEC-{len(decisions)+1:02d}",
                priority="MEDIUM",
                category="Regional Strategy",
                title=f"Rebalance Stock Allocation Toward {top_reg['region']} Demand Leader",
                recommendation=(
                    f"Increase safety-stock allocation by 15% for the {top_reg['region']} region "
                    f"({top_reg['revenue_share_pct']}% of sales, {fmt_inr(top_reg['revenue_usd'])}) and test targeted "
                    f"promotional acquisition in {lag_reg['region']} ({fmt_inr(lag_reg['revenue_usd'])})."
                ),
                rationale=f"There is a {fmt_inr(gap)} revenue spread between the leading and trailing regions over the analyzed window.",
                estimated_impact_usd=round(lag_reg["revenue_usd"] * 0.10, 2),
                impact_label=f"+{fmt_inr(lag_reg['revenue_usd'] * 0.10)} regional uplift potential",
                confidence=0.79,
                owner="Regional Operations",
                timeline="Within 30 days",
                supporting_skus=[],
                risks=["Inter-warehouse transfer costs must stay below incremental margin gain"],
            )
        )

    # 5. Supplier lead-time & reliability mitigation
    long_lead = [s for s in suppliers if s.get("lead_time_days", 0) >= 25]
    if long_lead:
        sup_names = ", ".join(f"{s['name']} ({s['lead_time_days']}d)" for s in long_lead)
        decisions.append(
            DecisionItem(
                decision_id=f"DEC-{len(decisions)+1:02d}",
                priority="MEDIUM",
                category="Supplier Risk",
                title=f"Qualify Secondary Regional Suppliers for Long-Lead Vendors",
                recommendation=f"Begin dual-sourcing negotiations for SKUs dependent on {sup_names}. Target a regional backup supplier with ≤14-day lead times for Class-A items.",
                rationale="Long lead times amplify stockout risk during demand surges and force higher safety-stock holding costs.",
                estimated_impact_usd=round(kpis.get("total_at_risk_revenue_usd", 0) * 0.35, 2),
                impact_label="Cuts lead-time risk ~35%",
                confidence=0.77,
                owner="Strategic Sourcing",
                timeline="Next 60 days",
                supporting_skus=[
                    m["sku"] for m in sku_metrics if m.get("lead_time_days", 0) >= 25 and m.get("abc_class") == "A"
                ],
                risks=["Regional backup units may carry 6–10% higher unit cost"],
            )
        )

    # Ensure there's always at least one strategic decision even on sales-only queries
    if not decisions and sku_metrics:
        q_low = (state.get("user_query") or "").lower()
        wants_low = any(k in q_low for k in ("lowest", "worst", "bottom", "weakest", "underperform", "slowest", "poor", "least"))
        if wants_low:
            low_items = sorted(sku_metrics, key=lambda m: float(m.get("revenue_usd", 0) or 0))[:4]
            low_names = ", ".join(f"{m.get('name', m.get('sku', ''))} ({m.get('sku', '')})" for m in low_items)
            low_rev = sum(float(m.get("revenue_usd", 0) or 0) for m in low_items)
            decisions.append(
                DecisionItem(
                    decision_id="DEC-01",
                    priority="HIGH",
                    category="Promotions & Recovery",
                    title=f"Run Targeted Promo / Bundle Test for {len(low_items)} Lowest Performers",
                    recommendation=f"Pair slow-moving items ({low_names}) with top-selling flagship products or run a limited 15–25% promotional campaign to test demand elasticity.",
                    rationale="Lowest-revenue SKUs often suffer from low visibility or price resistance rather than pure lack of demand.",
                    estimated_impact_usd=round(low_rev * 0.25, 2),
                    impact_label=f"~{fmt_inr(low_rev * 0.25)} upside est.",
                    confidence=0.80,
                    owner="Merchandising & Growth",
                    timeline="Within 14 days",
                    supporting_skus=[m.get("sku", "") for m in low_items],
                    risks=["Discounting can temporarily compress gross margin"],
                )
            )
            decisions.append(
                DecisionItem(
                    decision_id="DEC-02",
                    priority="MEDIUM",
                    category="Pricing & Positioning",
                    title="Audit Pricing, Placement & Return Rates on Weakest SKUs",
                    recommendation="Compare unit price vs competitors, improve product page placement/creatives, and inspect customer feedback or return reasons before committing to deeper markdowns.",
                    rationale="Fixing conversion friction preserves margin better than indefinite clearance discounting.",
                    estimated_impact_usd=round(low_rev * 0.15, 2),
                    impact_label="Margin-safe recovery",
                    confidence=0.76,
                    owner="Product & Marketing",
                    timeline="Within 21 days",
                    supporting_skus=[m.get("sku", "") for m in low_items],
                    risks=["Requires clean conversion & return-reason tracking"],
                )
            )
            decisions.append(
                DecisionItem(
                    decision_id="DEC-03",
                    priority="MEDIUM",
                    category="Catalog Rationalization",
                    title="Evaluate Phase-Out or Cost Renegotiation for Persistent Laggards",
                    recommendation="If sell-through does not improve after a 30-day test, halt reorders, liquidate remaining stock via B2B/flash channels, and reallocate shelf/ad budget to high-margin leaders.",
                    rationale="Retiring chronically underperforming SKUs frees working capital and operational focus.",
                    estimated_impact_usd=round(low_rev * 0.10, 2),
                    impact_label="Frees budget & focus",
                    confidence=0.74,
                    owner="Category Management",
                    timeline="Next 30–60 days",
                    supporting_skus=[m.get("sku", "") for m in low_items],
                    risks=["Check for niche repeat buyers before discontinuing"],
                )
            )
        else:
            top_m = sku_metrics[0]
            decisions.append(
                DecisionItem(
                    decision_id="DEC-01",
                    priority="HIGH",
                    category="Revenue Growth",
                    title=f"Scale Winning Portfolio Around {top_m.get('sku', 'Top SKU')}",
                    recommendation=f"Increase marketing allocation and inventory buffer behind top revenue driver {top_m.get('name', top_m.get('product_name', ''))} ({fmt_inr(top_m.get('revenue_usd', 0))} revenue, {top_m.get('gross_margin_pct', 0)}% margin).",
                    rationale="Concentrating growth spend on high-margin, high-velocity SKUs maximizes ROI.",
                    estimated_impact_usd=round(float(top_m.get("revenue_usd", 0)) * 0.12, 2),
                    impact_label=f"+{fmt_inr(float(top_m.get('revenue_usd', 0)) * 0.12)} revenue upside",
                    confidence=0.82,
                    owner="Commercial Team",
                    timeline="Within 14 days",
                    supporting_skus=[top_m.get("sku", "")],
                    risks=["Monitor supply coverage before scaling paid acquisition"],
                )
            )

    # Prioritize ordering slightly based on intent
    if intent == "overstock_clearance":
        decisions.sort(key=lambda d: (0 if d.category == "Working Capital" else 1, d.decision_id))

    total_est = sum(d.estimated_impact_usd for d in decisions)
    summary = (
        f"Formulated {len(decisions)} prioritized decision(s) addressing {fmt_inr(total_est)} in combined "
        f"protected revenue, unlocked working capital, and growth upside."
    )
    return DecisionBundle(summary=summary, decisions=decisions)


def _is_simple_lookup_query(query: str) -> bool:
    q = query.lower()
    if has_inventory_check_intent(query) or wants_recommendations(query):
        return False
    action_words = [
        "recommend", "suggest", "should", "plan", "action", "strategy", "fix",
        "stockout", "reorder", "restock", "overstock", "clearance", "optimize",
        "audit", "risk", "rebalance", "improve", "reduce", "why", "forecast",
    ]
    if any(w in q for w in action_words):
        return False
    lookup_words = [
        "top ", "bottom ", "lowest", "highest", "best sell", "worst", "least ",
        "slowest", "weakest", "fewest", "underperform", "lagging", "trailing",
        "rank ", "ranking", "show me", "list ", "which product", "what are",
        "find out", "give me", "each category", "per category", "by category",
    ]
    return any(w in q for w in lookup_words)


def decision_node(state: OrchestrationState) -> dict[str, Any]:
    t0 = time.perf_counter()
    bus = get_current_bus()

    if bus:
        bus.emit(
            "node_start",
            node="decision",
            status="running",
            message="Decision Agent evaluating whether strategic recommendations are needed...",
        )

    # For direct factual lookups (e.g. "top 2 products in each category"), don't inject unrequested advice
    if _is_simple_lookup_query(state.get("user_query", "")):
        duration_ms = (time.perf_counter() - t0) * 1000
        msg = "Direct data lookup detected — skipped unrequested operational recommendations to keep the answer focused."
        if bus:
            bus.emit(
                "node_end",
                node="decision",
                status="completed",
                message=msg,
                duration_ms=duration_ms,
                data={"decision_count": 0, "skipped_reason": "direct_lookup"},
            )
        return {
            "decisions": [],
            "decision_summary": msg,
            "agent_outputs": {"decision": {"count": 0, "summary": msg, "mode": "direct_lookup"}},
            "trace": [
                {
                    "node": "decision",
                    "status": "completed",
                    "timestamp": utc_now_iso(),
                    "duration_ms": round(duration_ms, 1),
                    "summary": "Skipped unrequested advice (direct lookup query)",
                }
            ],
        }

    bundle: DecisionBundle | None = None
    candidates = get_llm_candidates(temperature=0.15)
    llm_label = "policy_impact_ranker"
    used_llm = False
    analysis = state.get("analysis_results") or {}

    if candidates:
        intent = (state.get("plan") or {}).get("intent", "comprehensive_review")
        focus_rule = (
            "Focus EXCLUSIVELY on clearing the overstock SKUs listed below (markdowns, bundling, reorder freeze, B2B/flash channels). "
            "Do NOT recommend stockout purchase orders unless the user asked about stockouts."
            if intent == "overstock_clearance"
            else "Directly address the user's specific request using only the relevant data below."
        )
        prompt = (
            "You are the Decision Agent for NovaGrid Retail India Pvt. Ltd. (currency: INR ₹). "
            f"{focus_rule}\n"
            "Produce 3 to 5 prioritized, concrete, financially grounded business decisions.\n"
            f"User Request: {state['user_query']}\n"
            f"Detected Intent: {intent}\n"
            f"Portfolio KPIs: {analysis.get('portfolio_kpis')}\n"
            f"Overstock Items: {analysis.get('overstock_items', [])[:8]}\n"
            + (
                ""
                if intent == "overstock_clearance"
                else f"Top Stockout Risks: {analysis.get('stockout_risks', [])[:5]}\n"
            )
            + f"Anomalies: {analysis.get('anomalies', [])[:5]}"
        )
        for cand_llm, cand_label in candidates:
            try:
                structured_llm = cand_llm.with_structured_output(DecisionBundle)
                result = structured_llm.invoke(prompt)
                if result and result.decisions:
                    bundle = result
                    llm_label = cand_label
                    used_llm = True
                    break
            except Exception as exc:
                logger.warning(
                    "Decision LLM call failed on %s (%s): %s — trying next provider if available.",
                    cand_label,
                    type(exc).__name__,
                    exc,
                )

    if bundle is None or not bundle.decisions:
        bundle = _build_deterministic_decisions(state)

    decisions_dicts = [d.model_dump() for d in bundle.decisions]
    duration_ms = (time.perf_counter() - t0) * 1000

    evidence = [
        {
            "id": "EV-DEC-01",
            "agent": "decision",
            "source": "decision_engine",
            "tool": f"llm:{llm_label}" if used_llm else "policy_impact_ranker",
            "title": f"{len(decisions_dicts)} Prioritized Business Decisions",
            "summary": bundle.summary,
            "metrics": {
                "critical_count": sum(1 for d in decisions_dicts if d["priority"] == "CRITICAL"),
                "high_count": sum(1 for d in decisions_dicts if d["priority"] == "HIGH"),
                "total_estimated_impact_usd": round(sum(d["estimated_impact_usd"] for d in decisions_dicts), 2),
            },
        }
    ]

    if bus:
        bus.emit(
            "node_end",
            node="decision",
            status="completed",
            message=f"Generated {len(decisions_dicts)} prioritized decisions ({sum(1 for d in decisions_dicts if d['priority']=='CRITICAL')} critical).",
            duration_ms=duration_ms,
            data={"decision_count": len(decisions_dicts), "llm": llm_label},
        )

    return {
        "decisions": decisions_dicts,
        "decision_summary": bundle.summary,
        "agent_outputs": {
            "decision": {
                "count": len(decisions_dicts),
                "summary": bundle.summary,
                "priorities": [d["priority"] for d in decisions_dicts],
            }
        },
        "evidence": evidence,
        "trace": [
            {
                "node": "decision",
                "status": "completed",
                "timestamp": utc_now_iso(),
                "duration_ms": round(duration_ms, 1),
                "summary": f"Generated {len(decisions_dicts)} ranked recommendations",
            }
        ],
    }
