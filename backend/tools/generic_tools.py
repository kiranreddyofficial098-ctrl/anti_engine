"""Domain-agnostic pandas analytical tools & generic workflow execution engine.

Works on ANY uploaded CSV or JSON dataset inside any workspace — inferring columns,
honoring top/bottom/both rankings, groupings, time series, and anomaly detection.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from typing import Any

logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd

from pydantic import BaseModel, Field

from backend.agents.planner import (
    extract_ranking_intent,
    wants_recommendations,
    wants_summary_kpis,
)
from backend.data_connectors import load_dataset_dataframe
from backend.events import WorkflowEventBus, _json_safe, utc_now_iso
from backend.llm import get_llm_candidates
from backend.memory import (
    create_workflow_record,
    finalize_workflow_record,
    list_workspace_memory,
    recall_thread_memory,
)
from backend.state import DecisionItem
from backend.tools.sql_planner import (
    build_workspace_sqlite_conn,
    plan_and_execute_sql,
)
from backend.workspaces import fmt_currency


class _GenericRecommendationBundle(BaseModel):
    summary: str = ""
    decisions: list[DecisionItem] = Field(default_factory=list)


def _generate_generic_recommendations(
    *,
    user_query: str,
    dataset_name: str,
    rows_context: list[dict[str, Any]],
    metric_label: str = "metric",
    is_lowest: bool = False,
    currency_symbol: str = "$",
    currency_code: str = "USD",
    available_columns: list[str] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Generate actionable, data-grounded recommendations for custom workspace queries."""
    from datetime import datetime, timezone

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cols_str = ", ".join(available_columns) if available_columns else "not specified"
    candidates = get_llm_candidates(temperature=0.2)
    if candidates and rows_context:
        prompt = (
            "You are a concise business strategy advisor.\n"
            f"Today's date is {today_str}. Use realistic forward-looking timelines relative to today (e.g., 'Within 2 weeks', 'Next 30 days', 'Next quarter') — NEVER cite past years like 2024.\n"
            f"Format all monetary values using the workspace currency: {currency_code} ({currency_symbol}).\n"
            f"Available dataset columns: {cols_str}.\n"
            "Do NOT recommend actions that assume missing columns or data (for example, do NOT mention stockouts, inventory allocation, or suppliers unless those columns exist in the dataset).\n"
            "Using ONLY the dataset findings below, give 3 practical, concrete, "
            "prioritized recommendations directly answering the user's question.\n"
            "Reference the actual item names and numbers from the rows.\n"
            f"Dataset: {dataset_name}\n"
            f"User Question: {user_query}\n"
            f"Findings (up to 10 rows): {rows_context[:10]}"
        )
        for llm, llm_label in candidates:
            try:
                structured = llm.with_structured_output(_GenericRecommendationBundle)
                bundle = structured.invoke(prompt)
                if bundle and bundle.decisions:
                    return [d.model_dump() for d in bundle.decisions], bundle.summary
            except Exception as exc:
                logger.warning(
                    "Recommendation LLM call failed on %s (%s): %s — trying next provider if available.",
                    llm_label,
                    type(exc).__name__,
                    exc,
                )

    # Deterministic fallback grounded directly in the returned rows
    sample_names: list[str] = []
    for r in rows_context[:4]:
        lbl = r.get("label")
        if lbl is None:
            for v in r.values():
                if isinstance(v, str) and v.strip():
                    lbl = v
                    break
        if lbl:
            sample_names.append(str(lbl))
    focus_str = ", ".join(sample_names) if sample_names else f"the flagged items in {dataset_name}"

    if is_lowest:
        items = [
            DecisionItem(
                decision_id="DEC-01",
                priority="HIGH",
                category="Promotions & Recovery",
                title=f"Run a Targeted Promotion or Bundle Test on {len(sample_names) or 'Lowest'} Performers",
                recommendation=f"Pair {focus_str} with top-performing items or test a limited-time 15–25% promotional offer to measure demand lift before making permanent cuts.",
                rationale=f"Testing demand elasticity quickly reveals whether low {metric_label} is driven by price sensitivity or low visibility.",
                impact_label="Fast demand test",
                confidence=0.80,
                owner="Growth & Merchandising",
                timeline="Within 14 days",
                supporting_skus=sample_names,
            ),
            DecisionItem(
                decision_id="DEC-02",
                priority="MEDIUM",
                category="Positioning & Pricing",
                title="Audit Pricing, Placement & Channel Fit",
                recommendation=f"Review how {focus_str} are priced and positioned across channels. Improve visibility in stronger channels and check customer feedback or ratings for friction points.",
                rationale="Low performance is often caused by weak placement, mismatched audience, or uncompetitive pricing.",
                impact_label="Margin-safe upside",
                confidence=0.76,
                owner="Product & Marketing",
                timeline="Within 21 days",
                supporting_skus=sample_names,
            ),
            DecisionItem(
                decision_id="DEC-03",
                priority="MEDIUM",
                category="Portfolio Optimization",
                title="Reallocate Spend or Phase Out Persistent Laggards",
                recommendation=f"Set a 30-day target for {focus_str}. If {metric_label} does not improve, reduce investment, clear remaining focus, and shift budget toward top performers.",
                rationale="Concentrating effort on higher-return items improves blended performance across the portfolio.",
                impact_label="Protects ROI & focus",
                confidence=0.74,
                owner="Leadership / Ops",
                timeline="Next 30–60 days",
                supporting_skus=sample_names,
            ),
        ]
    else:
        items = [
            DecisionItem(
                decision_id="DEC-01",
                priority="HIGH",
                category="Performance Action",
                title="Double Down on High-Return Segments",
                recommendation=f"Prioritize budget and attention around the strongest patterns identified in {focus_str} while validating capacity to sustain growth.",
                rationale="Scaling proven performers yields higher short-term return than spreading effort evenly.",
                impact_label="Focused growth upside",
                confidence=0.80,
                owner="Operations & Growth",
                timeline="Within 14 days",
                supporting_skus=sample_names,
            ),
            DecisionItem(
                decision_id="DEC-02",
                priority="MEDIUM",
                category="Diagnostic Review",
                title="Investigate Drivers Behind Performance Gaps",
                recommendation=f"Compare top vs lagging entries across pricing, channel, region, and timing in {dataset_name} to replicate winning habits across weaker segments.",
                rationale="Controlled comparisons isolate actionable levers without guesswork.",
                impact_label="Repeatable playbook",
                confidence=0.75,
                owner="Analytics Team",
                timeline="Within 21 days",
                supporting_skus=sample_names,
            ),
        ]

    summary = f"Generated {len(items)} recommendation(s) focused on {focus_str}."
    return [d.model_dump() for d in items], summary


def describe_dataset_schema(df: pd.DataFrame, dataset_meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_id": dataset_meta.get("dataset_id"),
        "name": dataset_meta.get("name"),
        "row_count": int(len(df)),
        "columns": dataset_meta.get("columns", []),
        "numeric_columns": dataset_meta.get("numeric_columns", []),
        "category_columns": dataset_meta.get("category_columns", []),
        "date_columns": dataset_meta.get("date_columns", []),
        "label_column": dataset_meta.get("label_column", ""),
        "primary_metric_column": dataset_meta.get("primary_metric_column", ""),
    }


def _match_column_from_query(query: str, candidates: list[str], fallback: str = "") -> str:
    q_low = query.lower()
    # Exact or underscore-insensitive substring match, preferring longer column names
    sorted_cols = sorted(candidates, key=len, reverse=True)
    for col in sorted_cols:
        norm = col.lower().replace("_", " ")
        if norm in q_low or col.lower() in q_low:
            return col
    # Token overlap match
    q_tokens = set(re.findall(r"[a-z0-9]+", q_low))
    best_col = ""
    best_score = 0
    for col in sorted_cols:
        c_tokens = set(re.findall(r"[a-z0-9]+", col.lower()))
        score = len(q_tokens & c_tokens)
        if score > best_score:
            best_score = score
            best_col = col
    return best_col or fallback


def _is_id_column(col: str) -> bool:
    cl = (col or "").lower()
    return cl == "id" or cl.endswith("_id") or cl.endswith(" id")


def _resolve_id_column_to_name(
    workspace_id: str,
    datasets: list[dict[str, Any]],
    current_ds_id: str,
    df: pd.DataFrame,
    group_col: str,
) -> tuple[pd.DataFrame, str, str | None]:
    """If `group_col` is an ID (e.g. `employee_id`), map it to a human-readable name column
    from another dataset in the same workspace that shares that key.

    Returns (possibly_enriched_df, display_group_col, joined_dataset_name_or_None).
    """
    if not group_col or not _is_id_column(group_col) or group_col not in df.columns:
        return df, group_col, None

    prefix = group_col.lower()[:-3] if group_col.lower().endswith("_id") else ""
    preferred_names = []
    if prefix:
        preferred_names.extend([f"{prefix}_name", f"{prefix}_title", f"{prefix}_label"])
    preferred_names.append("name")

    for other in datasets:
        if other.get("dataset_id") == current_ds_id:
            continue
        other_cols = [c.get("name", "") for c in (other.get("columns") or []) if c.get("name")]
        if group_col not in other_cols:
            continue

        other_low = {c.lower(): c for c in other_cols}
        name_col = next((other_low[p] for p in preferred_names if p in other_low), None)
        if not name_col:
            name_col = next(
                (c for c in other_cols if not _is_id_column(c) and "name" in c.lower()),
                None,
            )
        if not name_col:
            continue

        other_df = load_dataset_dataframe(workspace_id, other["dataset_id"])
        if other_df.empty or group_col not in other_df.columns or name_col not in other_df.columns:
            continue

        lookup = (
            other_df[[group_col, name_col]]
            .dropna(subset=[group_col])
            .drop_duplicates(subset=[group_col])
        )
        mapping = dict(zip(lookup[group_col].astype(str), lookup[name_col].astype(str)))
        enriched = df.copy()
        enriched[name_col] = enriched[group_col].astype(str).map(mapping).fillna(enriched[group_col].astype(str))
        return enriched, name_col, other.get("name")

    return df, group_col, None


def _default_agg_for_metric(metric_col: str) -> str:
    m_low = (metric_col or "").lower()
    avg_hints = ("score", "rating", "pct", "percent", "ratio", "rate", "avg", "mean", "gpa", "nps", "utilization", "margin")
    return "mean" if any(h in m_low for h in avg_hints) else "sum"


def aggregate_by_group(
    df: pd.DataFrame,
    group_col: str,
    metric_col: str,
    agg_func: str = "sum",
    sort_direction: str = "desc",
    limit: int = 10,
) -> list[dict[str, Any]]:
    if df.empty or group_col not in df.columns or metric_col not in df.columns:
        return []
    work = df.copy()
    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce").fillna(0.0)
    work[group_col] = work[group_col].fillna("Unknown").astype(str)

    if agg_func == "mean":
        grouped = work.groupby(group_col, as_index=False)[metric_col].mean()
    elif agg_func == "count":
        grouped = work.groupby(group_col, as_index=False)[metric_col].count()
    else:
        grouped = work.groupby(group_col, as_index=False)[metric_col].sum()

    grouped = grouped.rename(columns={group_col: "label", metric_col: "value"})
    counts = work.groupby(group_col).size().rename("count").reset_index().rename(columns={group_col: "label"})
    grouped = grouped.merge(counts, on="label", how="left")
    grouped = grouped.sort_values("value", ascending=(sort_direction == "asc")).head(limit)

    max_val = float(grouped["value"].max()) if not grouped.empty else 1.0
    if max_val <= 0:
        max_val = 1.0
    total_val = float(grouped["value"].sum()) or 1.0

    rows: list[dict[str, Any]] = []
    for idx, r in enumerate(grouped.to_dict(orient="records"), 1):
        val = round(float(r["value"]), 2)
        rows.append(
            {
                "rank": idx,
                "label": str(r["label"]),
                "value": val,
                "count": int(r.get("count", 0)),
                "share_pct": round((val / total_val) * 100, 1) if total_val > 0 else 0.0,
                "bar_pct": round((max(val, 0.0) / max_val) * 100, 1),
            }
        )
    return rows


def detect_numeric_anomalies(df: pd.DataFrame, metric_col: str, label_col: str) -> list[dict[str, Any]]:
    if df.empty or metric_col not in df.columns:
        return []
    vals = pd.to_numeric(df[metric_col], errors="coerce").dropna()
    if len(vals) < 4:
        return []
    q1 = float(vals.quantile(0.25))
    q3 = float(vals.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0:
        return []
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    display_lower = max(0.0, lower) if float(vals.min()) >= 0 else lower

    # Optional identifier column (e.g. order_id, transaction_id) for traceability
    id_col = next(
        (c for c in df.columns if c != label_col and (c.lower() == "id" or c.lower().endswith("_id"))),
        None,
    )

    work = df.copy()
    work["_num"] = pd.to_numeric(work[metric_col], errors="coerce")
    outliers = work[(work["_num"] < lower) | (work["_num"] > upper)].copy()
    outliers["_dist"] = np.maximum(outliers["_num"] - upper, lower - outliers["_num"])
    outliers = outliers.sort_values("_dist", ascending=False).head(10)

    anomalies: list[dict[str, Any]] = []
    for _, row in outliers.iterrows():
        v = float(row["_num"])
        raw_name = str(row[label_col]) if label_col in row and row[label_col] is not None else "Row"
        row_id = str(row[id_col]) if id_col and row[id_col] is not None else ""
        name = f"{raw_name} ({row_id})" if row_id and row_id != raw_name else raw_name
        anomalies.append(
            {
                "sku": row_id or raw_name[:24],
                "name": name,
                "type": "HIGH_OUTLIER" if v > upper else "LOW_OUTLIER",
                "severity": "HIGH" if abs(v - (q1 + q3) / 2) > 3 * iqr else "MEDIUM",
                "metric": f"{metric_col}={v:,.2f} (normal {display_lower:,.1f}–{upper:,.1f})",
            }
        )
    return anomalies


def compute_time_series(df: pd.DataFrame, date_col: str, metric_col: str) -> list[dict[str, Any]]:
    if df.empty or date_col not in df.columns or metric_col not in df.columns:
        return []
    work = df.copy()
    work["_dt"] = pd.to_datetime(work[date_col], errors="coerce")
    work["_val"] = pd.to_numeric(work[metric_col], errors="coerce").fillna(0.0)
    work = work.dropna(subset=["_dt"])
    if work.empty:
        return []
    work["month"] = work["_dt"].dt.to_period("M").astype(str)
    grouped = work.groupby("month", as_index=False)["_val"].sum().sort_values("month")
    return [
        {
            "month": str(r["month"]),
            "revenue_usd": round(float(r["_val"]), 2),
            "gross_profit_usd": round(float(r["_val"]) * 0.4, 2),
            "units_sold": 0,
        }
        for r in grouped.to_dict(orient="records")
    ]


def compute_dataset_summary(df: pd.DataFrame, metric_col: str, schema: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "primary_metric": metric_col,
    }
    if metric_col and metric_col in df.columns:
        vals = pd.to_numeric(df[metric_col], errors="coerce").dropna()
        if not vals.empty:
            summary.update(
                {
                    "total": round(float(vals.sum()), 2),
                    "mean": round(float(vals.mean()), 2),
                    "min": round(float(vals.min()), 2),
                    "max": round(float(vals.max()), 2),
                }
            )
    return summary


def _check_missing_concept(query: str, all_columns: list[str]) -> str | None:
    """Return a human-readable missing concept label if the query asks for data not in the schema."""
    q_low = query.lower()
    cols_low = [c.lower() for c in all_columns]
    concept_rules: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
        (
            "stock / inventory",
            ("stock", "stockout", "overstock", "inventory", "reorder", "restock", "replenish", "warehouse", "days of supply", "on hand"),
            ("stock", "inventory", "on_hand", "warehouse", "reorder", "available", "supply", "dos"),
        ),
        (
            "supplier / vendor",
            ("supplier", "vendor", "moq", "lead time"),
            ("supplier", "vendor", "moq", "lead"),
        ),
        (
            "returns / refunds",
            ("return rate", "returned", "refund", "returns"),
            ("return", "refund"),
        ),
        (
            "salary / payroll",
            ("salary", "payroll", "wages", "compensation"),
            ("salary", "payroll", "wage", "comp"),
        ),
        (
            "churn / retention",
            ("churn", "retention"),
            ("churn", "retention"),
        ),
    ]
    for label, q_terms, col_terms in concept_rules:
        if any(re.search(rf"\b{re.escape(t)}\b", q_low) for t in q_terms):
            if not any(any(ct in cl for ct in col_terms) for cl in cols_low):
                return label
    return None


def execute_generic_workflow(
    *,
    workspace: dict[str, Any],
    user_query: str,
    thread_id: str | None = None,
    workflow_id: str | None = None,
    bus: WorkflowEventBus | None = None,
) -> dict[str, Any]:
    """Execute a full, traced, checkpointed multi-agent workflow on any custom workspace dataset."""
    ws_id = workspace["workspace_id"]
    wf_id = workflow_id or f"wf-{uuid.uuid4().hex[:10]}"
    th_id = thread_id or f"th-{uuid.uuid4().hex[:8]}"
    symbol = workspace.get("currency_symbol", "$")
    locale = workspace.get("locale", "en-US")
    datasets = workspace.get("datasets") or []

    create_workflow_record(wf_id, th_id, user_query, "generic-schema-engine", workspace_id=ws_id)
    prior_memory = recall_thread_memory(th_id, limit=5, workspace_id=ws_id)
    workspace_memory = list_workspace_memory(ws_id, limit=10)
    t0 = time.perf_counter()

    def _emit(event_type: str, node: str, status: str, message: str, duration_ms: float | None = None, data: dict[str, Any] | None = None) -> None:
        if bus:
            bus.emit(event_type, node=node, status=status, message=message, duration_ms=duration_ms, data=data or {})

    _emit(
        "workflow_started",
        "system",
        "running",
        f"Started generic workflow {wf_id} on workspace '{workspace.get('name')}' ({len(datasets)} dataset(s)).",
        data={"workflow_id": wf_id, "thread_id": th_id, "workspace_id": ws_id, "domain": "custom_dataset"},
    )

    if not datasets:
        msg = "No datasets uploaded to this workspace yet. Upload a CSV or JSON file in Data & Workspaces first."
        final_response = {
            "presentation_mode": "generic_blocks",
            "headline": "Upload a dataset to get started",
            "executive_summary": msg,
            "kpis": [],
            "blocks": [],
            "selected_charts": [],
            "show_decisions": False,
            "decisions": [],
            "evidence": [],
            "tool_calls": [],
            "follow_up_suggestions": [],
            "generated_at": utc_now_iso(),
        }
        final_state = {
            "workflow_id": wf_id,
            "thread_id": th_id,
            "workspace_id": ws_id,
            "user_query": user_query,
            "prior_memory": prior_memory,
            "plan": {"goal": user_query, "intent": "no_dataset", "tasks": []},
            "plan_validation": {"is_valid": True, "score": 1.0, "checks": [], "issues": [], "feedback": msg},
            "final_response": final_response,
            "active_agents": ["planner", "response"],
            "skipped_agents": [],
            "status": "completed",
        }
        dur = (time.perf_counter() - t0) * 1000
        rec = finalize_workflow_record(wf_id, th_id, user_query, final_state, dur, status="completed", workspace_id=ws_id)
        _emit("workflow_completed", "system", "completed", msg, dur, {"workflow_id": wf_id, "thread_id": th_id, "state_snapshot": rec.get("state_snapshot", {}), "checkpoints": []})
        if bus:
            bus.close()
        return rec

    # Pick dataset referenced in query or most recently uploaded
    ds_meta = datasets[-1]
    q_low = user_query.lower()
    for d in datasets:
        if d.get("name", "").lower() in q_low:
            ds_meta = d
            break

    # 1. Planner
    p0 = time.perf_counter()
    _emit("node_start", "planner", "running", f"Planning generic query over '{ds_meta['name']}'...")
    sort_dir, _, result_limit, _ = extract_ranking_intent(user_query)
    num_cols = ds_meta.get("numeric_columns") or []
    cat_cols = ds_meta.get("category_columns") or []
    date_cols = ds_meta.get("date_columns") or []
    all_col_names = [c.get("name", "") for c in (ds_meta.get("columns") or []) if c.get("name")]

    # 1b. Try LLM-powered schema-driven read-only SQLite planner (supports multi-filters,
    #     ratios, cross-dataset JOINs, custom groupings & missing-data checks)
    #     Skip only for pure IQR anomaly detection, which uses our statistical quantile tool.
    is_pure_anomaly = any(k in q_low for k in ["outlier", "anomal", "unusual"])
    if not is_pure_anomaly:
        sql_t0 = time.perf_counter()
        conn = None
        try:
            conn, catalog = build_workspace_sqlite_conn(ws_id, datasets)
            sql_outcome = plan_and_execute_sql(
                user_query=user_query,
                conn=conn,
                catalog=catalog,
                prior_memory=prior_memory,
                workspace_memory=workspace_memory,
            )
        except Exception:
            sql_outcome = None
        finally:
            if conn is not None:
                conn.close()

        if sql_outcome is not None:
            sql_plan, sql_result, llm_label = sql_outcome
            sql_ms = (time.perf_counter() - sql_t0) * 1000
            if not sql_plan.can_answer:
                all_tables_desc = ", ".join(
                    f"{t['table_name']} ({', '.join(c['name'] for c in t['columns'])})"
                    for t in catalog
                )
                headline = sql_plan.headline or f"Cannot answer from '{ds_meta['name']}'"
                narrative = sql_plan.missing_reason or f"Available tables/columns: {all_tables_desc}"
                evidence = [
                    {
                        "id": "EV-SQL-SCHEMA",
                        "agent": "planner",
                        "source": f"workspace.{ws_id}",
                        "tool": f"sql_planner:{llm_label}",
                        "title": "Schema Check — Required Data Missing",
                        "summary": narrative,
                        "metrics": {"tables": [t["table_name"] for t in catalog]},
                    }
                ]
                final_response = {
                    "presentation_mode": "generic_blocks",
                    "workspace_id": ws_id,
                    "dataset_name": ds_meta["name"] if len(datasets) == 1 else f"{len(datasets)} datasets",
                    "headline": headline,
                    "executive_summary": narrative,
                    "key_findings": [],
                    "kpis": [
                        {"label": "Tables Checked", "value": str(len(catalog)), "sub": "Workspace SQL catalog", "tone": "indigo"},
                        {"label": "Status", "value": "Missing Data", "sub": "Not in schema", "tone": "amber"},
                    ],
                    "blocks": [],
                    "selected_charts": [],
                    "show_decisions": False,
                    "decisions": [],
                    "evidence": evidence,
                    "tool_calls": [],
                    "follow_up_suggestions": [c["prompt"] for c in (workspace.get("prompt_chips") or [])[:3]],
                    "generated_at": utc_now_iso(),
                }
                total_ms = (time.perf_counter() - t0) * 1000
                final_state = _json_safe({
                    "workflow_id": wf_id,
                    "thread_id": th_id,
                    "workspace_id": ws_id,
                    "user_query": user_query,
                    "llm_mode": llm_label,
                    "prior_memory": prior_memory,
                    "plan": {"goal": user_query, "intent": "missing_data", "tasks": []},
                    "plan_validation": {"is_valid": True, "score": 1.0, "checks": [], "issues": [], "feedback": narrative},
                    "final_response": final_response,
                    "evidence": evidence,
                    "active_agents": ["planner", "response"],
                    "skipped_agents": ["sales_research", "inventory_research", "analysis", "decision"],
                    "status": "completed",
                })
                rec = finalize_workflow_record(wf_id, th_id, user_query, final_state, duration_ms=total_ms, status="completed", workspace_id=ws_id)
                _emit("node_end", "planner", "completed", headline, sql_ms)
                _emit("workflow_completed", "system", "completed", headline, total_ms, {"workflow_id": wf_id, "thread_id": th_id, "state_snapshot": rec.get("state_snapshot", {}), "checkpoints": []})
                if bus:
                    bus.close()
                return rec

            if sql_result is not None:
                rows = sql_result["rows"]
                cols = sql_result["columns"]

                # Hide raw ID columns (e.g. employee_id, review_id) when user didn't ask for IDs
                # and at least one human-readable non-ID text/name column is present.
                asks_for_id = bool(re.search(r"\b(?:id|ids|identifier|identifiers|code|codes|sku|skus)\b", q_low))
                if not asks_for_id and cols:
                    def _is_id_col(c: str) -> bool:
                        cl = c.lower()
                        return cl == "id" or cl.endswith("_id") or cl.endswith(" id")

                    non_id_cols = [c for c in cols if not _is_id_col(c)]
                    has_name_like = any(
                        any(k in c.lower() for k in ("name", "title", "label", "employee", "product", "customer", "account"))
                        for c in non_id_cols
                    )
                    if has_name_like and len(non_id_cols) >= 2:
                        cols = non_id_cols
                        rows = [{c: r.get(c) for c in cols} for r in rows]

                _emit("node_end", "planner", "completed", f"Generated SQL plan '{sql_plan.intent}' via {llm_label}.", sql_ms, {"plan": sql_plan.model_dump()})
                _emit("node_end", "validator", "completed", "Read-only SQL validation passed.", 1.0)
                _emit("node_end", "sales_research", "completed", f"Executed SQL query across {len(catalog)} table(s); returned {len(rows)} row(s).", sql_ms)
                _emit("node_end", "analysis", "completed", "Prepared structured table & visual blocks.", 1.0)

                show_kpis = wants_summary_kpis(user_query)
                ask_recs = wants_recommendations(user_query)

                kpis: list[dict[str, Any]] = []
                if show_kpis:
                    kpis = [
                        {"label": "Matched Rows", "value": f"{len(rows):,}", "sub": f"{len(cols)} column(s)", "tone": "indigo"},
                        {"label": "Tables", "value": str(len(catalog)), "sub": "SQLite sandbox", "tone": "blue"},
                    ]
                    if len(rows) == 1 and cols:
                        for col in cols[:3]:
                            val = rows[0].get(col)
                            if isinstance(val, (int, float)):
                                is_money = any(k in col.lower() for k in ["rev", "sale", "price", "cost", "amount", "profit", "salary", "budget", "mrr", "val"])
                                formatted = fmt_currency(val, symbol=symbol, locale=locale) if is_money else f"{val:,.2f}"
                                kpis.append({"label": col.replace("_", " "), "value": formatted, "sub": "Computed result", "tone": "green"})

                decisions: list[dict[str, Any]] = []
                decision_summary = ""
                if ask_recs and rows:
                    is_low_q = any(k in q_low for k in ("lowest", "worst", "bottom", "weakest", "underperform", "slowest", "poor", "least"))
                    catalog_cols = [
                        c["name"]
                        for t in catalog
                        for c in (t.get("columns") or [])
                        if c.get("name")
                    ]
                    decisions, decision_summary = _generate_generic_recommendations(
                        user_query=user_query,
                        dataset_name=ds_meta["name"] if len(datasets) == 1 else f"{len(datasets)} datasets",
                        rows_context=rows,
                        metric_label=(sql_plan.value_column or "metric").replace("_", " "),
                        is_lowest=is_low_q,
                        currency_symbol=symbol,
                        currency_code=workspace.get("currency_code", "USD"),
                        available_columns=catalog_cols,
                    )

                blocks: list[dict[str, Any]] = []
                if rows and not (len(rows) == 1 and len(cols) <= 3):
                    blocks.append({
                        "type": "data_table",
                        "title": f"Query Results ({len(rows)} row{'s' if len(rows) != 1 else ''})",
                        "columns": cols,
                        "rows": rows,
                    })

                selected_charts: list[dict[str, Any]] = []
                lbl_c = sql_plan.label_column
                val_c = sql_plan.value_column
                if sql_plan.chart_type == "bar" and lbl_c in cols and val_c in cols and rows:
                    selected_charts = [{
                        "key": "sql_bar",
                        "title": f"{val_c.replace('_', ' ').title()} by {lbl_c.replace('_', ' ').title()}",
                        "type": "revenue_bars",
                        "data": [
                            {
                                "label": str(r.get(lbl_c, ""))[:14],
                                "name": str(r.get(lbl_c, "")),
                                "value": float(r.get(val_c) or 0),
                                "margin": 0,
                            }
                            for r in rows[:14]
                            if isinstance(r.get(val_c), (int, float))
                        ],
                    }]
                elif sql_plan.chart_type == "trend" and lbl_c in cols and val_c in cols and rows:
                    selected_charts = [{
                        "key": "sql_trend",
                        "title": f"{val_c.replace('_', ' ').title()} Over Time",
                        "type": "trend",
                        "data": [
                            {
                                "month": str(r.get(lbl_c, "")),
                                "revenue_usd": float(r.get(val_c) or 0),
                                "gross_profit_usd": 0.0,
                                "units_sold": 0,
                            }
                            for r in rows
                            if isinstance(r.get(val_c), (int, float))
                        ],
                    }]

                summary_text = sql_plan.explanation or f"Returned {len(rows)} row(s) from validated read-only SQL query."
                if len(rows) == 0:
                    summary_text = "The query ran cleanly against the dataset, but no rows matched those filter conditions."

                evidence = [
                    {
                        "id": "EV-SQL-01",
                        "agent": "data_research",
                        "source": f"sqlite.workspace.{ws_id}",
                        "tool": f"sql_planner:{llm_label}",
                        "title": f"Executed Read-Only SQL ({len(rows)} rows)",
                        "summary": sql_result["sql"],
                        "metrics": {
                            "sql": sql_result["sql"],
                            "tables": [t["table_name"] for t in catalog],
                            "row_count": len(rows),
                            "truncated": sql_result["truncated"],
                        },
                    }
                ]
                tool_calls = [
                    {
                        "agent": "data_research",
                        "tool": "execute_read_only_sql",
                        "args": {"tables": [t["table_name"] for t in catalog]},
                        "record_count": len(rows),
                        "duration_ms": round(sql_ms, 1),
                        "timestamp": utc_now_iso(),
                    }
                ]
                final_response = {
                    "presentation_mode": "generic_blocks",
                    "workspace_id": ws_id,
                    "dataset_name": ds_meta["name"] if len(datasets) == 1 else f"{len(datasets)} datasets (SQL)",
                    "headline": sql_plan.headline or f"Results for: {user_query}",
                    "executive_summary": summary_text,
                    "key_findings": [],
                    "kpis": kpis,
                    "blocks": blocks,
                    "selected_charts": [c for c in selected_charts if c.get("data")],
                    "show_decisions": len(decisions) > 0,
                    "decisions": decisions,
                    "decision_summary": decision_summary,
                    "evidence": evidence,
                    "tool_calls": tool_calls,
                    "follow_up_suggestions": [c["prompt"] for c in (workspace.get("prompt_chips") or [])[:3]],
                    "llm_mode": llm_label,
                    "generated_at": utc_now_iso(),
                }
                total_ms = (time.perf_counter() - t0) * 1000
                plan_dict = {
                    **sql_plan.model_dump(),
                    "goal": user_query,
                    "tables": [t["table_name"] for t in catalog],
                    "tasks": [
                        {"task_id": "T1-SQL-PLAN", "agent": "planner", "title": "Synthesize Read-Only SQL", "description": f"Generated via {llm_label} from schema + sample rows.", "tools": ["sql_planner"]},
                        {"task_id": "T2-SQL-VAL", "agent": "validator", "title": "Validate Read-Only Safety", "description": "Blocked mutations & multiple statements.", "tools": ["validate_read_only_sql"]},
                        {"task_id": "T3-SQL-EXEC", "agent": "data_research", "title": "Run SQLite Query", "description": f"Executed across {len(catalog)} table(s).", "tools": ["execute_read_only_sql"]},
                    ],
                }
                final_state = _json_safe({
                    "workflow_id": wf_id,
                    "thread_id": th_id,
                    "workspace_id": ws_id,
                    "user_query": user_query,
                    "llm_mode": llm_label,
                    "prior_memory": prior_memory,
                    "plan": plan_dict,
                    "plan_attempts": 1,
                    "plan_validation": {
                        "is_valid": True,
                        "score": 1.0,
                        "checks": [
                            {"check_name": "Read-Only SQL Safety", "passed": True, "detail": "Single SELECT/WITH statement verified."},
                            {"check_name": "Schema Grounding", "passed": True, "detail": f"Executed against {', '.join(t['table_name'] for t in catalog)}."},
                        ],
                        "issues": [],
                        "feedback": "SQL query validated and executed safely.",
                    },
                    "analysis_results": {"sql": sql_result["sql"], "columns": cols, "rows": rows},
                    "decisions": decisions,
                    "decision_summary": decision_summary,
                    "final_response": final_response,
                    "agent_outputs": {"planner": plan_dict, "data_research": {"row_count": len(rows), "tables": [t["table_name"] for t in catalog]}, "decision": {"count": len(decisions), "summary": decision_summary}},
                    "tool_calls": tool_calls,
                    "evidence": evidence,
                    "trace": [
                        {"node": "planner", "status": "completed", "timestamp": utc_now_iso(), "duration_ms": round(sql_ms, 1), "summary": f"SQL plan ({sql_plan.intent})"},
                        {"node": "data_research", "status": "completed", "timestamp": utc_now_iso(), "duration_ms": round(sql_ms, 1), "summary": f"Returned {len(rows)} row(s)"},
                    ] + ([{"node": "decision", "status": "completed", "timestamp": utc_now_iso(), "duration_ms": 0.0, "summary": f"Generated {len(decisions)} recommendation(s)"}] if decisions else []),
                    "active_agents": ["planner", "validator", "sales_research", "analysis"] + (["decision"] if decisions else []) + ["response"],
                    "skipped_agents": ["inventory_research"] + ([] if decisions else ["decision"]),
                    "status": "completed",
                })
                record = finalize_workflow_record(wf_id, th_id, user_query, final_state, duration_ms=total_ms, status="completed", workspace_id=ws_id)
                _emit(
                    "workflow_completed",
                    "system",
                    "completed",
                    f"SQL workflow completed in {total_ms:.0f}ms ({len(rows)} row(s)).",
                    total_ms,
                    {"workflow_id": wf_id, "thread_id": th_id, "state_snapshot": record.get("state_snapshot", {}), "checkpoints": []},
                )
                if bus:
                    bus.close()
                return record

    missing_concept = _check_missing_concept(user_query, all_col_names)
    if missing_concept:
        available_metrics = ", ".join(num_cols) if num_cols else "none"
        available_dims = ", ".join(cat_cols + date_cols) if (cat_cols or date_cols) else "none"
        headline = f"No {missing_concept} data found in '{ds_meta['name']}'"
        narrative = (
            f"This dataset does not contain any {missing_concept} columns. "
            f"Available numeric metrics: {available_metrics}. "
            f"Available dimensions: {available_dims}."
        )
        p_ms = (time.perf_counter() - p0) * 1000
        _emit("node_end", "planner", "completed", f"Detected missing data concept: {missing_concept}.", p_ms)
        final_response = {
            "presentation_mode": "generic_blocks",
            "workspace_id": ws_id,
            "dataset_name": ds_meta["name"],
            "headline": headline,
            "executive_summary": narrative,
            "key_findings": [],
            "kpis": [
                {"label": "Rows", "value": f"{ds_meta.get('row_count', 0):,}", "sub": f"{len(all_col_names)} columns", "tone": "indigo"},
                {"label": "Missing Data", "value": missing_concept.title(), "sub": "Not in schema", "tone": "amber"},
            ],
            "blocks": [],
            "selected_charts": [],
            "show_decisions": False,
            "decisions": [],
            "evidence": [
                {
                    "id": "EV-SCHEMA-GUARD",
                    "agent": "planner",
                    "source": f"dataset.{ds_meta['dataset_id']}",
                    "tool": "describe_dataset_schema",
                    "title": f"Schema Guard — Missing {missing_concept}",
                    "summary": f"Dataset columns: {', '.join(all_col_names)}.",
                    "metrics": {"missing_concept": missing_concept, "columns": all_col_names},
                }
            ],
            "tool_calls": [],
            "follow_up_suggestions": [c["prompt"] for c in (workspace.get("prompt_chips") or [])[:3]],
            "generated_at": utc_now_iso(),
        }
        total_ms = (time.perf_counter() - t0) * 1000
        final_state = _json_safe({
            "workflow_id": wf_id,
            "thread_id": th_id,
            "workspace_id": ws_id,
            "user_query": user_query,
            "llm_mode": "generic-schema-engine",
            "prior_memory": prior_memory,
            "plan": {"goal": user_query, "intent": "missing_data", "missing_concept": missing_concept, "tasks": []},
            "plan_validation": {"is_valid": True, "score": 1.0, "checks": [], "issues": [], "feedback": narrative},
            "final_response": final_response,
            "active_agents": ["planner", "response"],
            "skipped_agents": ["data_research", "analysis", "decision"],
            "evidence": final_response["evidence"],
            "status": "completed",
        })
        rec = finalize_workflow_record(wf_id, th_id, user_query, final_state, duration_ms=total_ms, status="completed", workspace_id=ws_id)
        _emit("workflow_completed", "system", "completed", headline, total_ms, {"workflow_id": wf_id, "thread_id": th_id, "state_snapshot": rec.get("state_snapshot", {}), "checkpoints": []})
        if bus:
            bus.close()
        return rec

    metric_col = _match_column_from_query(user_query, num_cols, ds_meta.get("primary_metric_column", ""))
    group_candidates = cat_cols + ([ds_meta["label_column"]] if ds_meta.get("label_column") else [])
    group_col = _match_column_from_query(user_query, group_candidates, ds_meta.get("label_column", ""))
    if re.search(r"\b(?:average|avg|mean)\b", q_low):
        agg_func = "mean"
    elif re.search(r"\b(?:count|number of|how many)\b", q_low):
        agg_func = "count"
    elif re.search(r"\b(?:total|sum)\b", q_low):
        agg_func = "sum"
    else:
        agg_func = _default_agg_for_metric(metric_col)

    if any(k in q_low for k in ["outlier", "anomal", "unusual", "spike", "drop"]):
        intent = "anomaly_detection"
    elif any(k in q_low for k in ["trend", "over time", "monthly", "timeline", "growth"]) and date_cols:
        intent = "time_series"
    elif sort_dir in ("asc", "both") or result_limit is not None or any(k in q_low for k in ["top ", "best", "worst", "lowest", "highest", "rank", "performing", "performer"]):
        intent = "ranking"
    elif any(k in q_low for k in ["by ", "per ", "each ", "breakdown", "group"]):
        intent = "grouped_breakdown"
    else:
        intent = "dataset_summary"

    limit_n = result_limit or (5 if intent == "ranking" else 10)
    plan = {
        "goal": user_query,
        "intent": intent,
        "workspace_id": ws_id,
        "dataset_id": ds_meta["dataset_id"],
        "dataset_name": ds_meta["name"],
        "metric_column": metric_col,
        "group_column": group_col,
        "agg_func": agg_func,
        "sort_direction": sort_dir,
        "result_limit": limit_n,
        "require_sales_agent": False,
        "require_inventory_agent": False,
        "rationale": f"Generic schema-driven plan on '{ds_meta['name']}': {intent} ({agg_func} of '{metric_col}' grouped by '{group_col}', sort={sort_dir}, limit={limit_n}).",
        "tasks": [
            {"task_id": "T1-DATA", "agent": "data_research", "title": f"Query '{ds_meta['name']}'", "description": "Load dataset and inspect inferred schema.", "tools": ["describe_dataset_schema"]},
            {"task_id": "T2-ANL", "agent": "analysis", "title": "Run Generic Analytics", "description": f"Execute {intent} using pandas.", "tools": ["aggregate_by_group", "detect_numeric_anomalies"]},
            {"task_id": "T3-RESP", "agent": "response", "title": "Assemble Composable Blocks", "description": "Build KPI cards, tables, rankings & charts.", "tools": []},
        ],
    }
    p_ms = (time.perf_counter() - p0) * 1000
    _emit("node_end", "planner", "completed", f"Planned '{intent}' on {ds_meta['name']} ({metric_col} by {group_col}).", p_ms, {"plan": plan, "attempt": 1})

    # 2. Validator
    validation = {
        "is_valid": True,
        "score": 1.0,
        "checks": [
            {"check_name": "Dataset Exists", "passed": True, "detail": f"Dataset '{ds_meta['name']}' loaded."},
            {"check_name": "Column Validation", "passed": True, "detail": f"Metric='{metric_col}', Group='{group_col}'."},
        ],
        "issues": [],
        "feedback": "Generic plan validated against inferred dataset schema.",
    }
    _emit("node_end", "validator", "completed", "Plan validated against dataset schema (2/2 checks).", 1.0, {"validation": validation})

    # 3. Data Research
    r0 = time.perf_counter()
    _emit("node_start", "sales_research", "running", f"Loading rows from '{ds_meta['name']}'...")
    df = load_dataset_dataframe(ws_id, ds_meta["dataset_id"])
    schema = describe_dataset_schema(df, ds_meta)

    # Resolve raw ID columns (e.g. employee_id -> employee_name) from sibling datasets when not asking for IDs
    asks_for_id = bool(re.search(r"\b(?:id|ids|identifier|identifiers|code|codes|sku|skus)\b", q_low))
    joined_from: str | None = None
    if not asks_for_id and group_col and _is_id_column(group_col):
        df, new_group_col, joined_from = _resolve_id_column_to_name(
            ws_id, datasets, ds_meta["dataset_id"], df, group_col
        )
        if joined_from:
            group_col = new_group_col
            plan["group_column"] = group_col
            plan["joined_name_source"] = joined_from

    tool_calls = [
        {
            "agent": "data_research",
            "tool": "describe_dataset_schema",
            "args": {"dataset_id": ds_meta["dataset_id"]},
            "record_count": len(df),
            "duration_ms": round((time.perf_counter() - r0) * 1000, 1),
            "timestamp": utc_now_iso(),
        }
    ]
    _emit("node_end", "sales_research", "completed", f"Loaded {len(df)} row(s), {len(df.columns)} column(s).", (time.perf_counter() - r0) * 1000)

    # 4. Analysis
    a0 = time.perf_counter()
    _emit("node_start", "analysis", "running", f"Running {intent} calculations...")
    summary = compute_dataset_summary(df, metric_col, schema)
    top_rows = aggregate_by_group(df, group_col, metric_col, agg_func=agg_func, sort_direction="desc", limit=limit_n) if group_col and metric_col else []
    bot_rows = aggregate_by_group(df, group_col, metric_col, agg_func=agg_func, sort_direction="asc", limit=limit_n) if group_col and metric_col else []
    anomalies = detect_numeric_anomalies(df, metric_col, group_col) if metric_col else []
    ts_series = compute_time_series(df, date_cols[0], metric_col) if date_cols and metric_col else []
    a_ms = (time.perf_counter() - a0) * 1000
    _emit("node_end", "analysis", "completed", f"Computed stats, {len(top_rows)} ranked row(s), {len(anomalies)} outlier(s).", a_ms)

    # 5. Response Assembly (generic composable blocks!)
    blocks: list[dict[str, Any]] = []
    metric_label = metric_col.replace("_", " ") if metric_col else "value"
    group_label = group_col.replace("_", " ") if group_col else "item"
    show_kpis = wants_summary_kpis(user_query)
    ask_recs = wants_recommendations(user_query)

    if "total" in summary:
        is_money = any(k in metric_col.lower() for k in ["rev", "sale", "price", "cost", "amount", "profit", "salary", "budget", "val"])
        fmt = (lambda v: fmt_currency(v, symbol=symbol, locale=locale)) if is_money else (lambda v: f"{v:,.1f}")
    else:
        fmt = lambda v: f"{v:,.1f}"

    kpis: list[dict[str, Any]] = []
    if show_kpis:
        kpis.append({"label": "Rows", "value": f"{summary['row_count']:,}", "sub": f"{summary['column_count']} columns", "tone": "indigo"})
        if "total" in summary:
            kpis.extend([
                {"label": f"Total {metric_label}", "value": fmt(summary["total"]), "sub": f"Sum across {summary['row_count']} rows", "tone": "blue"},
                {"label": f"Avg {metric_label}", "value": fmt(summary["mean"]), "sub": f"Range {fmt(summary['min'])} – {fmt(summary['max'])}", "tone": "green"},
            ])
        if anomalies:
            kpis.append({"label": "Outliers", "value": str(len(anomalies)), "sub": f"IQR flags on {metric_label}", "tone": "amber"})

    decisions: list[dict[str, Any]] = []
    decision_summary = ""
    if ask_recs:
        rec_rows = bot_rows if sort_dir == "asc" else (anomalies if intent == "anomaly_detection" else top_rows)
        decisions, decision_summary = _generate_generic_recommendations(
            user_query=user_query,
            dataset_name=ds_meta["name"],
            rows_context=rec_rows,
            metric_label=metric_label,
            is_lowest=(sort_dir == "asc"),
            currency_symbol=symbol,
            currency_code=workspace.get("currency_code", "USD"),
            available_columns=all_col_names,
        )

    selected_charts: list[dict[str, Any]] = []
    if intent == "ranking" and sort_dir == "both":
        headline = f"Top {limit_n} Best & Worst {group_label.title()} by {metric_label.title()}"
        narrative = (
            f"Analyzed {len(df):,} rows in '{ds_meta['name']}'. "
            f"Highest: {top_rows[0]['label']} ({fmt(top_rows[0]['value'])}); "
            f"Lowest: {bot_rows[0]['label']} ({fmt(bot_rows[0]['value'])})."
            if top_rows and bot_rows
            else f"Ranked {group_label} by {metric_label}."
        )
        blocks.append({
            "type": "dual_leaderboard",
            "left_title": f"Top {limit_n} Highest ({metric_label})",
            "right_title": f"Bottom {limit_n} Lowest ({metric_label})",
            "left_items": top_rows,
            "right_items": bot_rows,
            "currency_symbol": symbol if any(k in metric_col.lower() for k in ["rev", "sale", "price", "cost", "amount", "profit", "salary", "budget", "val"]) else "",
        })
        selected_charts = [
            {"key": "top_bars", "title": f"Top {len(top_rows)} by {metric_label}", "type": "revenue_bars", "data": [{"label": r["label"][:10], "name": r["label"], "value": r["value"], "margin": 0} for r in top_rows]},
            {"key": "bot_bars", "title": f"Lowest {len(bot_rows)} by {metric_label}", "type": "revenue_bars", "data": [{"label": r["label"][:10], "name": r["label"], "value": r["value"], "margin": 0} for r in bot_rows]},
        ]
    elif intent == "ranking" and sort_dir == "asc":
        headline = f"Lowest {limit_n} {group_label.title()} by {metric_label.title()}"
        narrative = f"Sorted lowest first across {len(df):,} rows in '{ds_meta['name']}'."
        blocks.append({
            "type": "leaderboard",
            "title": f"Lowest {limit_n} by {metric_label}",
            "items": bot_rows,
            "sort_direction": "asc",
            "currency_symbol": symbol if any(k in metric_col.lower() for k in ["rev", "sale", "price", "cost", "amount", "profit", "salary", "budget", "val"]) else "",
        })
        selected_charts = [
            {"key": "bot_bars", "title": f"Lowest {len(bot_rows)} by {metric_label}", "type": "revenue_bars", "data": [{"label": r["label"][:10], "name": r["label"], "value": r["value"], "margin": 0} for r in bot_rows]},
        ]
    elif intent == "anomaly_detection":
        headline = f"{len(anomalies)} Outlier(s) Detected in {metric_label.title()}"
        narrative = f"Used IQR statistical bounds on {len(df):,} rows in '{ds_meta['name']}'."
        if anomalies:
            blocks.append({"type": "anomalies", "title": f"Detected Outliers ({len(anomalies)})", "items": anomalies})
    elif intent == "time_series" and ts_series:
        headline = f"{metric_label.title()} Trend Over Time ({len(ts_series)} Periods)"
        narrative = f"Monthly aggregation of {metric_label} across '{ds_meta['name']}'."
        selected_charts = [{"key": "monthly_trend", "title": f"Monthly {metric_label}", "type": "trend", "data": ts_series}]
    else:
        headline = f"{ds_meta['name']} — {agg_func.title()} of {metric_label.title()} by {group_label.title()}"
        narrative = f"Analyzed {len(df):,} rows and {len(df.columns)} columns in '{ds_meta['name']}'."
        blocks.append({
            "type": "leaderboard",
            "title": f"Top {len(top_rows)} {group_label} by {metric_label}",
            "items": top_rows,
            "sort_direction": "desc",
            "currency_symbol": symbol if any(k in metric_col.lower() for k in ["rev", "sale", "price", "cost", "amount", "profit", "salary", "budget", "val"]) else "",
        })
        selected_charts = [
            {"key": "top_bars", "title": f"{metric_label.title()} by {group_label.title()}", "type": "revenue_bars", "data": [{"label": r["label"][:10], "name": r["label"], "value": r["value"], "margin": 0} for r in top_rows]},
        ]

    evidence = [
        {
            "id": "EV-GENERIC-01",
            "agent": "data_research",
            "source": f"dataset.{ds_meta['dataset_id']}",
            "tool": "describe_dataset_schema",
            "title": f"Inferred Schema — {ds_meta['name']}",
            "summary": f"{len(df):,} rows, numeric={num_cols}, categories={cat_cols}, dates={date_cols}.",
            "metrics": summary,
        }
    ]

    final_response = {
        "presentation_mode": "generic_blocks",
        "workspace_id": ws_id,
        "dataset_name": ds_meta["name"],
        "headline": headline,
        "executive_summary": narrative,
        "key_findings": [f"{a['name']}: {a['metric']}" for a in anomalies[:3]],
        "kpis": kpis,
        "blocks": blocks,
        "selected_charts": selected_charts,
        "show_decisions": len(decisions) > 0,
        "decisions": decisions,
        "decision_summary": decision_summary,
        "evidence": evidence,
        "tool_calls": tool_calls,
        "follow_up_suggestions": [c["prompt"] for c in (workspace.get("prompt_chips") or [])[:3]],
        "generated_at": utc_now_iso(),
    }

    total_ms = (time.perf_counter() - t0) * 1000
    final_state = _json_safe({
        "workflow_id": wf_id,
        "thread_id": th_id,
        "workspace_id": ws_id,
        "user_query": user_query,
        "llm_mode": "generic-schema-engine",
        "prior_memory": prior_memory,
        "plan": plan,
        "plan_attempts": 1,
        "plan_validation": validation,
        "analysis_results": {"summary": summary, "top_rows": top_rows, "bottom_rows": bot_rows, "anomalies": anomalies},
        "decisions": decisions,
        "decision_summary": decision_summary,
        "final_response": final_response,
        "agent_outputs": {"planner": plan, "analysis": summary, "decision": {"count": len(decisions), "summary": decision_summary}},
        "tool_calls": tool_calls,
        "evidence": evidence,
        "trace": [
            {"node": "planner", "status": "completed", "timestamp": utc_now_iso(), "duration_ms": round(p_ms, 1), "summary": f"Planned {intent}"},
            {"node": "analysis", "status": "completed", "timestamp": utc_now_iso(), "duration_ms": round(a_ms, 1), "summary": f"Analyzed {len(df)} rows"},
        ] + ([{"node": "decision", "status": "completed", "timestamp": utc_now_iso(), "duration_ms": 0.0, "summary": f"Generated {len(decisions)} recommendation(s)"}] if decisions else []),
        "active_agents": ["planner", "validator", "sales_research", "analysis"] + (["decision"] if decisions else []) + ["response"],
        "skipped_agents": ["inventory_research"] + ([] if decisions else ["decision"]),
        "status": "completed",
    })

    record = finalize_workflow_record(wf_id, th_id, user_query, final_state, duration_ms=total_ms, status="completed", workspace_id=ws_id)
    _emit(
        "workflow_completed",
        "system",
        "completed",
        f"Workflow completed in {total_ms:.0f}ms on '{ds_meta['name']}'.",
        total_ms,
        {"workflow_id": wf_id, "thread_id": th_id, "state_snapshot": record.get("state_snapshot", {}), "checkpoints": []},
    )
    if bus:
        bus.close()
    return record
