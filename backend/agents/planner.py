"""Planning Agent + Plan Validator nodes.

1. `planning_node`: Creates a structured ExecutionPlan tailored to the user's request,
   using the configured LangChain LLM when available (structured output) or a deterministic
   intent/entity parser in local-analytical mode.
2. `validate_plan_node`: Validates plan completeness, tool existence, routing consistency,
   time window bounds, and alignment with the user's request. If invalid and retries remain,
   routes back to `planning_node` with concrete feedback so the graph visibly self-corrects.
"""

from __future__ import annotations

import re
import time
from typing import Any

from backend.events import get_current_bus, utc_now_iso
from backend.llm import get_llm
from backend.state import ExecutionPlan, OrchestrationState, PlanTask, PlanValidation, ValidationCheck

KNOWN_CATEGORIES = ["Electronics", "Office", "Home", "Apparel"]
KNOWN_REGIONS = ["North", "South", "East", "West"]
KNOWN_SKUS = [
    "EL-101", "EL-102", "EL-103", "EL-104", "EL-105",
    "OF-201", "OF-202", "OF-203",
    "HM-301", "HM-302", "HM-303",
    "AP-401", "AP-402", "AP-403",
]
ALLOWED_SALES_TOOLS = {
    "get_sales_summary",
    "get_sales_by_sku",
    "get_sales_by_region",
    "get_monthly_sales_trend",
    "get_sales_by_category",
}
ALLOWED_INVENTORY_TOOLS = {
    "get_inventory_snapshot",
    "get_low_stock_items",
    "get_overstock_candidates",
    "get_warehouse_utilization",
    "get_suppliers_summary",
}

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

_ASCENDING_KEYWORDS = (
    "lowest", "bottom", "worst", "least", "slowest", "weakest",
    "underperform", "poorly", "fewest", "minimum", "smallest",
    "lagging", "trailing", "slow-moving", "slow moving",
)

_DESCENDING_SPECIFIC_KEYWORDS = (
    "highest", "best", "most sold", "fastest", "strongest", "largest", "leading",
)


def extract_ranking_intent(query: str) -> tuple[str, str, int | None, str]:
    """Extract (sort_direction, ranking_metric, result_limit, group_by) from a user query.

    - Combined qualifiers like 'top 2 lowest selling products' -> 'asc' with limit 2.
    - Dual qualifiers like 'top 5 best and worst selling products' or
      'highest and lowest 3 products' -> 'both' with limit N.
    """
    q_low = query.lower()

    # 1. Sort direction: detect dual ('both') first, then ascending ('asc'), else 'desc'.
    is_asc = any(k in q_low for k in _ASCENDING_KEYWORDS)
    has_desc_specific = any(k in q_low for k in _DESCENDING_SPECIFIC_KEYWORDS)
    has_top_and_bottom = bool(
        re.search(r"\btop\b.{0,24}\b(?:and|vs\.?|versus|&|/)\b.{0,24}\b(?:bottom|worst|lowest|least|slowest|weakest)\b", q_low)
        or re.search(r"\b(?:bottom|worst|lowest|least|slowest|weakest)\b.{0,24}\b(?:and|vs\.?|versus|&|/)\b.{0,24}\btop\b", q_low)
    )
    if is_asc and (has_desc_specific or has_top_and_bottom):
        sort_direction = "both"
    elif is_asc:
        sort_direction = "asc"
    else:
        sort_direction = "desc"

    # 2. Ranking metric
    if any(k in q_low for k in ["return rate", "most returned", "highest return", "lowest return", "returns", "refund"]):
        ranking_metric = "return_rate"
    elif any(k in q_low for k in ["margin", "profit", "profitable", "profitability"]):
        ranking_metric = "margin"
    elif any(k in q_low for k in ["unit", "volume", "quantity", "qty", "most sold", "least sold", "fewest sold", "items sold"]):
        ranking_metric = "units"
    else:
        ranking_metric = "revenue"

    # 3. Result limit N (digits or number words before/after ranking adjectives)
    limit: int | None = None
    rank_words = r"(?:top|best|bottom|worst|lowest|highest|least|slowest|weakest|fewest|smallest|largest|first|last|underperforming)"
    num_pat = r"(\d{1,2}|" + "|".join(_NUMBER_WORDS.keys()) + r")"

    m = re.search(rf"\b{rank_words}\s+{num_pat}\b", q_low)
    if not m:
        m = re.search(rf"\b{num_pat}\s+(?:(?:top|best|bottom|worst|lowest|highest|least|slowest|weakest|fewest|smallest|largest|underperforming|lagging|trailing)\b)", q_low)
    if m:
        raw = m.group(1)
        n = int(raw) if raw.isdigit() else _NUMBER_WORDS.get(raw, 0)
        if 1 <= n <= 14:
            limit = n

    # 4. Grouping level
    if any(p in q_low for p in ["each category", "per category", "by category", "every category", "in every cat", "in each cat"]):
        group_by = "category"
    elif any(p in q_low for p in ["each region", "per region", "by region", "every region"]):
        group_by = "region"
    else:
        group_by = "overall"

    return sort_direction, ranking_metric, limit, group_by


def _extract_filters(query: str) -> tuple[list[str], list[str], list[str], int]:
    q_low = query.lower()
    cats = [c for c in KNOWN_CATEGORIES if c.lower() in q_low]
    if "tech" in q_low or "gadget" in q_low or "audio" in q_low:
        if "Electronics" not in cats:
            cats.append("Electronics")
    if "chair" in q_low or "desk" in q_low or "furniture" in q_low:
        if "Office" not in cats:
            cats.append("Office")
    if "cloth" in q_low or "jacket" in q_low or "shoe" in q_low:
        if "Apparel" not in cats:
            cats.append("Apparel")

    regs = [r for r in KNOWN_REGIONS if re.search(rf"\b{r.lower()}\b", q_low)]
    skus = [s for s in KNOWN_SKUS if s.lower() in q_low]

    days = 90
    if any(k in q_low for k in ["6 month", "six month", "180 day", "half year", "h2", "h1"]):
        days = 180
    elif any(k in q_low for k in ["30 day", "last month", "past month", "this month"]):
        days = 30
    elif any(k in q_low for k in ["60 day", "two month"]):
        days = 60
    elif any(k in q_low for k in ["quarter", "90 day", "q4", "q3", "trend"]):
        days = 90
    return cats, regs, skus, days


_INVENTORY_CHECK_KEYWORDS = (
    "inventory", "stock", "stockout", "reorder", "replenish", "restock",
    "overstock", "warehouse", "supplier", "lead time", "safety stock",
    "clearance", "aging", "excess", "capital", "available", "availability",
    "run out", "running low", "shortage", "days of supply", "enough stock",
    "in stock", "sufficient stock", "low stock",
)


def has_inventory_check_intent(query: str) -> bool:
    """Return True when the user asks about stock sufficiency, availability, risk, or inventory."""
    q_low = query.lower()
    return any(k in q_low for k in _INVENTORY_CHECK_KEYWORDS)


_SUMMARY_KPI_KEYWORDS = (
    "summary", "summarize", "summarise", "overview", "kpi", "kpis",
    "snapshot", "dashboard", "key metric", "key metrics", "overall performance",
    "health check", "executive brief", "high level", "high-level", "recap",
)

_RECOMMENDATION_KEYWORDS = (
    "recommend", "recommendation", "recommendations", "suggest", "suggestion",
    "suggestions", "what to do", "what should we do", "what should i do", "ideas", "idea",
    "advice", "action plan", "actionable", "next step", "next steps",
    "how to improve", "how to increase", "how to boost", "how to reduce", "how to fix",
    "how can we", "how can i", "how should we", "how do i", "ways to",
    "should we", "turn around", "turnaround", "boost", "optimize", "strategy", "strategies", "fix",
)


def wants_summary_kpis(query: str) -> bool:
    """Return True only when the user explicitly asks for a summary, overview, or KPIs."""
    q_low = query.lower()
    return any(re.search(rf"\b{re.escape(k)}\b", q_low) for k in _SUMMARY_KPI_KEYWORDS)


def wants_recommendations(query: str) -> bool:
    """Return True when the user explicitly asks for recommendations, ideas, or next actions."""
    q_low = query.lower()
    return any(re.search(rf"\b{re.escape(k)}\b", q_low) for k in _RECOMMENDATION_KEYWORDS)


def _detect_intent_and_agents(query: str) -> tuple[str, bool, bool]:
    q_low = query.lower()
    sales_kw = [
        "revenue", "sales", "selling", "sold", "trend", "margin", "profit", "growth",
        "region", "channel", "return", "discount", "best sell", "top sell", "top product",
        "popular", "highest", "lowest", "bottom", "worst", "least", "slowest", "weakest",
        "underperform", "fewest", "lagging", "trailing", "ranking", "rank", "sku",
        "each category", "per category", "by category", "every category", "category",
    ]

    _, _, result_limit, _ = extract_ranking_intent(query)
    has_sales = any(k in q_low for k in sales_kw) or result_limit is not None
    has_inv = has_inventory_check_intent(query)

    if any(k in q_low for k in [
        "overstock", "overstocked", "excess", "slow moving", "slow-moving",
        "aging", "clearance", "clear out", "clear ", "dead stock", "tied up",
        "surplus", "bloated", "stagnant", "unsold",
    ]):
        return "overstock_clearance", True, True
    if any(k in q_low for k in [
        "stockout", "reorder", "replenish", "restock", "run out", "running low",
        "low stock", "enough stock", "sufficient stock", "in stock", "stock level",
        "stock status", "out of stock", "shortage", "availability", "available",
        "days of supply",
    ]):
        return "stockout_risk", True, True
    if any(k in q_low for k in ["margin", "profit", "discount", "pricing"]):
        return "margin_optimization", True, True
    if any(k in q_low for k in ["region", "warehouse", "geographic", "territory"]):
        return "regional_comparison", True, True
    if any(k in q_low for k in ["supplier", "lead time", "vendor", "moq"]):
        return "supplier_lead_time", True, True
    if has_sales and not has_inv:
        return "revenue_performance", True, False
    if has_inv and not has_sales:
        return "inventory_audit", False, True
    return "comprehensive_review", True, True


def _build_deterministic_plan(
    query: str,
    attempt: int,
    feedback: str,
    prior_memory: list[dict[str, Any]],
) -> ExecutionPlan:
    cats, regs, skus, days = _extract_filters(query)
    intent, req_sales, req_inv = _detect_intent_and_agents(query)
    sort_dir, rank_metric, result_limit, group_by = extract_ranking_intent(query)

    # Always include inventory + sales if a retry specifically asked to restore coverage
    if attempt > 1 and feedback:
        if "sales" in feedback.lower():
            req_sales = True
        if "inventory" in feedback.lower():
            req_inv = True

    tasks: list[PlanTask] = []
    params = {"days": days, "categories": cats, "regions": regs, "skus": skus}

    if req_sales:
        sales_tools = ["get_sales_summary", "get_sales_by_sku", "get_sales_by_category", "get_monthly_sales_trend"]
        if intent in ("regional_comparison", "comprehensive_review", "revenue_performance"):
            sales_tools.append("get_sales_by_region")
        tasks.append(
            PlanTask(
                task_id="T1-SALES",
                agent="sales_research",
                title="Query MongoDB Sales Intelligence",
                description=f"Retrieve {days}-day revenue, unit velocity, margins, momentum, and return rates.",
                tools=sales_tools,
                parameters=params,
            )
        )

    if req_inv:
        inv_tools = ["get_inventory_snapshot", "get_warehouse_utilization", "get_suppliers_summary"]
        if intent in ("stockout_risk", "comprehensive_review", "supplier_lead_time", "inventory_audit"):
            inv_tools.append("get_low_stock_items")
        if intent in ("overstock_clearance", "comprehensive_review", "inventory_audit"):
            inv_tools.append("get_overstock_candidates")
        tasks.append(
            PlanTask(
                task_id="T2-INV",
                agent="inventory_research",
                title="Query MongoDB Inventory & Supplier Data",
                description="Fetch on-hand/available stock, reorder points, safety stock, warehouse load, and supplier lead times.",
                tools=inv_tools,
                parameters={"categories": cats, "regions": regs, "skus": skus},
            )
        )

    tasks.append(
        PlanTask(
            task_id="T3-ANALYSIS",
            agent="analysis",
            title="Compute Quantitative KPIs & Risk Models",
            description="Run pandas calculations: days of supply, lead-time gap, turnover ratio, reorder quantities, excess capital, ABC class, and anomaly detection.",
            tools=["compute_cross_domain_metrics"],
            parameters={"time_window_days": days, "intent": intent},
        )
    )
    tasks.append(
        PlanTask(
            task_id="T4-DECISION",
            agent="decision",
            title="Generate Prioritized Strategic Decisions",
            description="Form ranked recommendations with financial impact, urgency, owners, timelines, risks, and confidence scores.",
            tools=[],
            parameters={"intent": intent},
        )
    )
    tasks.append(
        PlanTask(
            task_id="T5-RESPONSE",
            agent="response",
            title="Synthesize Executive Answer & Evidence Package",
            description="Assemble narrative summary, KPI cards, chart data, cited MongoDB evidence, and follow-up suggestions.",
            tools=[],
            parameters={"include_charts": True, "include_citations": True},
        )
    )

    memory_note = (
        f" Incorporates {len(prior_memory)} prior turn(s) from MongoDB thread memory."
        if prior_memory
        else ""
    )
    sort_desc = (
        "both highest and lowest"
        if sort_dir == "both"
        else ("lowest first" if sort_dir == "asc" else "highest first")
    )
    sort_note = (
        f" Ranking {group_by} by {rank_metric} ({sort_desc}"
        + (f", limit {result_limit}" if result_limit else "")
        + ")."
        if (result_limit is not None or sort_dir in ("asc", "both") or group_by != "overall")
        else ""
    )
    rationale = (
        f"Detected intent '{intent}' over a {days}-day window. "
        f"Routing to {'Sales + Inventory in parallel' if (req_sales and req_inv) else ('Sales only' if req_sales else 'Inventory only')} "
        f"before quantitative analysis, decision synthesis, and evidence packaging.{sort_note}{memory_note}"
    )

    return ExecutionPlan(
        goal=query.strip(),
        intent=intent,
        time_window_days=days,
        focus_categories=cats,
        focus_regions=regs,
        focus_skus=skus,
        sort_direction=sort_dir,
        ranking_metric=rank_metric,
        result_limit=result_limit,
        group_by=group_by,
        require_sales_agent=req_sales,
        require_inventory_agent=req_inv,
        tasks=tasks,
        rationale=rationale,
        success_criteria=[
            "Every data claim is grounded in MongoDB query outputs",
            "Calculations expose exact quantitative metrics (margins, turnover, days of supply, or reorder quantities)",
            "Recommendations are prioritized with estimated INR impact and owners",
            "Final response cites contributing agents and tool evidence",
        ],
    )


def planning_node(state: OrchestrationState) -> dict[str, Any]:
    t0 = time.perf_counter()
    bus = get_current_bus()
    attempt = int(state.get("plan_attempts", 0)) + 1
    query = state["user_query"]
    prior_memory = state.get("prior_memory") or []
    prev_val = state.get("plan_validation") or {}
    feedback = prev_val.get("feedback", "")

    if bus:
        bus.emit(
            "node_start",
            node="planner",
            status="running",
            message=f"Planning Agent drafting execution plan (attempt {attempt})...",
            data={"attempt": attempt, "has_feedback": bool(feedback)},
        )

    plan: ExecutionPlan | None = None
    llm, llm_label = get_llm(temperature=0.0)

    if llm is not None:
        try:
            structured_llm = llm.with_structured_output(ExecutionPlan)
            mem_ctx = ""
            if prior_memory:
                mem_ctx = "\nPrior thread memory:\n" + "\n".join(
                    f"- Q: {m.get('user_query')} | Headline: {m.get('headline')}" for m in prior_memory[-3:]
                )
            fb_ctx = f"\nValidator feedback to fix: {feedback}" if feedback else ""
            prompt = (
                "You are the Planning Agent in a retail sales & inventory multi-agent orchestration engine "
                "for NovaGrid Retail India Pvt. Ltd. (all currency in INR ₹). Build a precise ExecutionPlan using ONLY these sales tools: "
                f"{sorted(ALLOWED_SALES_TOOLS)} and inventory tools: {sorted(ALLOWED_INVENTORY_TOOLS)}.\n"
                f"Available categories: {KNOWN_CATEGORIES}. Regions: {KNOWN_REGIONS}. SKUs: {KNOWN_SKUS}.\n"
                "CRITICAL: Carefully extract ranking intent:\n"
                "- sort_direction: 'both' when user asks for both best and worst / highest and lowest / top and bottom; "
                "'asc' for lowest/bottom/worst/least/slowest/weakest/underperforming "
                "(INCLUDING 'top 2 lowest selling products' -> 'asc'!); 'desc' for top/highest/best/most.\n"
                "- ranking_metric: 'units', 'margin', 'return_rate', or 'revenue'.\n"
                "- result_limit: integer N if user specifies a count (e.g., 2), else null.\n"
                "- group_by: 'category' for per/each/by category, 'region' for per/each/by region, else 'overall'.\n"
                f"User Request: {query}{mem_ctx}{fb_ctx}"
            )
            plan = structured_llm.invoke(prompt)
            if plan is not None:
                # Guard against LLM flipping obvious dual/ascending/limit/grouping cues
                det_dir, det_metric, det_limit, det_group = extract_ranking_intent(query)
                if det_dir == "both" and plan.sort_direction != "both":
                    plan.sort_direction = "both"
                elif det_dir == "asc" and plan.sort_direction != "asc":
                    plan.sort_direction = "asc"
                if det_limit is not None and plan.result_limit is None:
                    plan.result_limit = det_limit
                if det_group != "overall" and plan.group_by == "overall":
                    plan.group_by = det_group
                if det_metric != "revenue" and plan.ranking_metric == "revenue":
                    plan.ranking_metric = det_metric
        except Exception as exc:
            if bus:
                bus.emit(
                    "info",
                    node="planner",
                    status="running",
                    message=f"LLM planning fallback triggered ({type(exc).__name__}); using deterministic planner.",
                )
            plan = None

    if plan is None:
        plan = _build_deterministic_plan(query, attempt, feedback, prior_memory)

    plan_dict = plan.model_dump()
    duration_ms = (time.perf_counter() - t0) * 1000

    if bus:
        bus.emit(
            "node_end",
            node="planner",
            status="completed",
            message=f"Drafted {len(plan.tasks)}-task plan for intent '{plan.intent}' ({plan.time_window_days}d window).",
            duration_ms=duration_ms,
            data={"plan": plan_dict, "attempt": attempt, "llm": llm_label},
        )

    return {
        "plan": plan_dict,
        "plan_attempts": attempt,
        "agent_outputs": {"planner": {"attempt": attempt, "intent": plan.intent, "task_count": len(plan.tasks)}},
        "trace": [
            {
                "node": "planner",
                "status": "completed",
                "timestamp": utc_now_iso(),
                "duration_ms": round(duration_ms, 1),
                "summary": f"Attempt {attempt}: drafted {len(plan.tasks)} tasks for '{plan.intent}'",
            }
        ],
    }


def validate_plan_node(state: OrchestrationState) -> dict[str, Any]:
    t0 = time.perf_counter()
    bus = get_current_bus()
    plan_dict = state.get("plan") or {}
    attempt = int(state.get("plan_attempts", 1))
    query = state.get("user_query", "").lower()

    if bus:
        bus.emit(
            "node_start",
            node="validator",
            status="running",
            message=f"Plan Validator auditing plan (attempt {attempt})...",
        )

    checks: list[ValidationCheck] = []
    issues: list[str] = []

    # 1. Schema & goal completeness
    has_goal = bool(plan_dict.get("goal")) and len(plan_dict.get("tasks", [])) >= 3
    checks.append(
        ValidationCheck(
            check_name="Task Structure Completeness",
            passed=has_goal,
            detail=f"{len(plan_dict.get('tasks', []))} tasks defined with goal & success criteria.",
        )
    )
    if not has_goal:
        issues.append("Plan must define a goal and at least 3 tasks covering research, analysis, and response.")

    # 2. At least one research agent enabled
    req_sales = bool(plan_dict.get("require_sales_agent"))
    req_inv = bool(plan_dict.get("require_inventory_agent"))
    has_research = req_sales or req_inv
    checks.append(
        ValidationCheck(
            check_name="Research Agent Routing",
            passed=has_research,
            detail=f"Sales={req_sales}, Inventory={req_inv}.",
        )
    )
    if not has_research:
        issues.append("Plan must enable at least one research agent (sales_research or inventory_research).")

    # 3. Domain alignment with query
    needs_inv_hint = any(k in query for k in ["stock", "inventory", "reorder", "overstock", "warehouse", "supplier"])
    needs_sales_hint = any(k in query for k in ["sales", "revenue", "trend", "margin", "profit", "region"])
    alignment_ok = (not needs_inv_hint or req_inv) and (not needs_sales_hint or req_sales)
    checks.append(
        ValidationCheck(
            check_name="Query-to-Agent Alignment",
            passed=alignment_ok,
            detail="All requested business domains are covered by assigned research agents."
            if alignment_ok
            else "Query references a domain not assigned to any research agent.",
        )
    )
    if not alignment_ok:
        if needs_sales_hint and not req_sales:
            issues.append("User query asks about sales/revenue; enable sales_research agent.")
        if needs_inv_hint and not req_inv:
            issues.append("User query asks about inventory/stock; enable inventory_research agent.")

    # 4. Tool allowlist validation
    invalid_tools: list[str] = []
    for task in plan_dict.get("tasks", []):
        if task.get("agent") == "sales_research":
            invalid_tools.extend(t for t in task.get("tools", []) if t not in ALLOWED_SALES_TOOLS)
        elif task.get("agent") == "inventory_research":
            invalid_tools.extend(t for t in task.get("tools", []) if t not in ALLOWED_INVENTORY_TOOLS)
    tools_ok = len(invalid_tools) == 0
    checks.append(
        ValidationCheck(
            check_name="Registered Tool Allowlist",
            passed=tools_ok,
            detail="All assigned tools exist in the MongoDB tool registry."
            if tools_ok
            else f"Unknown tools detected: {invalid_tools}",
        )
    )
    if not tools_ok:
        issues.append(f"Remove unknown tools: {', '.join(invalid_tools)}")

    # 5. Time window sanity check
    days = int(plan_dict.get("time_window_days", 90) or 90)
    window_ok = 7 <= days <= 180
    checks.append(
        ValidationCheck(
            check_name="Time Window Bounds",
            passed=window_ok,
            detail=f"Analysis window is {days} days (allowed: 7–180 days).",
        )
    )
    if not window_ok:
        issues.append("Time window must be between 7 and 180 days.")

    # 6. Downstream pipeline coverage (analysis, decision, response tasks present)
    agents_in_tasks = {t.get("agent") for t in plan_dict.get("tasks", [])}
    pipeline_ok = {"analysis", "decision", "response"}.issubset(agents_in_tasks)
    checks.append(
        ValidationCheck(
            check_name="Downstream Pipeline Integrity",
            passed=pipeline_ok,
            detail="Analysis -> Decision -> Response stages verified."
            if pipeline_ok
            else f"Missing stage(s): {sorted({'analysis', 'decision', 'response'} - agents_in_tasks)}",
        )
    )
    if not pipeline_ok:
        issues.append("Plan must include analysis, decision, and response tasks.")

    passed_count = sum(1 for c in checks if c.passed)
    score = round(passed_count / len(checks), 2)
    is_valid = len(issues) == 0

    active_agents = ["planner", "validator"]
    skipped_agents: list[str] = []
    if req_sales:
        active_agents.append("sales_research")
    else:
        skipped_agents.append("sales_research")
    if req_inv:
        active_agents.append("inventory_research")
    else:
        skipped_agents.append("inventory_research")
    active_agents.extend(["analysis", "decision", "response"])

    validation = PlanValidation(
        is_valid=is_valid,
        score=score,
        checks=checks,
        issues=issues,
        feedback="; ".join(issues) if issues else "All 6 validation gates passed. Proceeding to research execution.",
    ).model_dump()

    duration_ms = (time.perf_counter() - t0) * 1000
    if bus:
        bus.emit(
            "node_end",
            node="validator",
            status="completed" if is_valid else "retrying",
            message=f"Plan validation {'PASSED' if is_valid else 'FAILED'} ({passed_count}/{len(checks)} checks, score {score:.0%}).",
            duration_ms=duration_ms,
            data={"validation": validation, "active_agents": active_agents, "skipped_agents": skipped_agents},
        )

    return {
        "plan_validation": validation,
        "active_agents": active_agents,
        "skipped_agents": skipped_agents,
        "agent_outputs": {"validator": validation},
        "trace": [
            {
                "node": "validator",
                "status": "passed" if is_valid else "retry",
                "timestamp": utc_now_iso(),
                "duration_ms": round(duration_ms, 1),
                "summary": f"{passed_count}/{len(checks)} checks passed (valid={is_valid})",
            }
        ],
    }
