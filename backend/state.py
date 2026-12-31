"""Shared LangGraph orchestration state and typed reducer functions.

Every agent node reads from and writes to `OrchestrationState`, creating a unified
shared state persisted in MongoDB after every node via `MongoDBCheckpointSaver`.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field


def merge_dicts(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    """Shallow-merge dictionaries so parallel research agents don't overwrite each other."""
    merged = dict(left or {})
    if right:
        merged.update(right)
    return merged


class PlanTask(BaseModel):
    task_id: str
    agent: Literal["sales_research", "inventory_research", "analysis", "decision", "response"]
    title: str
    description: str
    tools: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)


class ExecutionPlan(BaseModel):
    goal: str
    intent: str = Field(
        description="Primary analytical intent: stockout_risk | overstock_clearance | revenue_performance | "
        "regional_comparison | margin_optimization | supplier_lead_time | comprehensive_review"
    )
    time_window_days: int = Field(default=90, ge=7, le=180)
    focus_categories: list[str] = Field(default_factory=list)
    focus_regions: list[str] = Field(default_factory=list)
    focus_skus: list[str] = Field(default_factory=list)
    sort_direction: Literal["desc", "asc", "both"] = Field(
        default="desc",
        description="Ranking direction: 'asc' for lowest/bottom/least/worst/slowest, 'desc' for top/highest/best/most, 'both' when user asks for both best and worst / highest and lowest / top and bottom.",
    )
    ranking_metric: Literal["revenue", "units", "margin", "return_rate"] = Field(
        default="revenue",
        description="Primary metric to rank/sort products by.",
    )
    result_limit: int | None = Field(
        default=None,
        ge=1,
        le=14,
        description="Explicit N requested by the user (e.g., 2 for 'top 2 lowest selling products').",
    )
    group_by: Literal["overall", "category", "region"] = Field(
        default="overall",
        description="Grouping level for rankings: 'overall', 'category', or 'region'.",
    )
    require_sales_agent: bool = True
    require_inventory_agent: bool = True
    tasks: list[PlanTask] = Field(default_factory=list)
    rationale: str = ""
    success_criteria: list[str] = Field(default_factory=list)


class ValidationCheck(BaseModel):
    check_name: str
    passed: bool
    detail: str


class PlanValidation(BaseModel):
    is_valid: bool
    score: float = Field(ge=0.0, le=1.0)
    checks: list[ValidationCheck] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    feedback: str = ""


class DecisionItem(BaseModel):
    decision_id: str
    priority: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    category: str
    title: str
    recommendation: str
    rationale: str
    estimated_impact_usd: float = 0.0
    impact_label: str = ""
    confidence: float = Field(ge=0.0, le=1.0, default=0.85)
    owner: str = "Operations Team"
    timeline: str = "Within 7 days"
    supporting_skus: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)


class OrchestrationState(TypedDict, total=False):
    # Identifiers & Input
    workflow_id: str
    thread_id: str
    user_query: str
    llm_mode: str
    started_at: str

    # Conversational memory recalled from MongoDB for multi-turn threads
    prior_memory: list[dict[str, Any]]

    # Planning & Validation Loop
    plan: dict[str, Any]
    plan_attempts: int
    max_plan_retries: int
    plan_validation: dict[str, Any]

    # Parallel Research Outputs (shared merged map + dedicated slices)
    sales_data: dict[str, Any]
    inventory_data: dict[str, Any]

    # Analysis Output
    analysis_results: dict[str, Any]

    # Decision Output
    decisions: list[dict[str, Any]]
    decision_summary: str

    # Final Response & Evidence Package
    final_response: dict[str, Any]

    # Shared cross-agent artifacts (additive reducers for safe parallel fan-out)
    agent_outputs: Annotated[dict[str, Any], merge_dicts]
    tool_calls: Annotated[list[dict[str, Any]], operator.add]
    evidence: Annotated[list[dict[str, Any]], operator.add]
    trace: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]

    # Execution Metadata
    active_agents: list[str]
    skipped_agents: list[str]
    status: str
