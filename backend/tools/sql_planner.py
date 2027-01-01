"""Schema-driven LLM SQL query planner with strict read-only SQLite execution.

Enables arbitrary analytical queries over ANY uploaded workspace dataset(s):
- Multi-condition WHERE filters (e.g., region = 'North' AND category = 'Electronics')
- Computed ratios and derived metrics (e.g., profit / units_sold)
- Cross-dataset JOINs across multiple uploaded CSV/JSON files in the same workspace
- Custom groupings, rankings, date filtering, CASE expressions, and window functions
- Honest missing-data detection (`can_answer=False`) before falling back
"""

from __future__ import annotations

import logging
import re
import sqlite3
from typing import Any, Literal

logger = logging.getLogger(__name__)

import pandas as pd
from pydantic import BaseModel, Field

from backend.data_connectors import load_dataset_dataframe
from backend.events import _json_safe
from backend.llm import get_llm_candidates

MAX_SQL_ROWS = 100

_FORBIDDEN_SQL_KEYWORDS = (
    "insert", "update", "delete", "drop", "alter", "create",
    "attach", "detach", "pragma", "replace", "vacuum", "reindex",
    "load_extension", "truncate", "grant", "revoke", "exec",
)


class SQLQueryPlan(BaseModel):
    can_answer: bool = Field(
        description="True if the question can be answered from the provided table schemas. False if required data/concepts are missing."
    )
    missing_reason: str = Field(
        default="",
        description="If can_answer is False, concisely explain which concept/column is missing and what columns ARE available.",
    )
    intent: str = Field(
        default="sql_analysis",
        description="Short snake_case label such as filtered_aggregation, ratio_analysis, ranking, time_series, comparison, or cross_dataset_join.",
    )
    headline: str = Field(
        default="",
        description="Short, clear title describing the exact result (e.g., 'Electronics Revenue in North Region').",
    )
    explanation: str = Field(
        default="",
        description="One concise sentence explaining what the query computed.",
    )
    sql: str = Field(
        default="",
        description="Single read-only SQLite SELECT (or WITH ... SELECT) query using ONLY the provided table and column names.",
    )
    chart_type: Literal["none", "bar", "trend"] = Field(
        default="none",
        description="Use 'bar' for categorical/ranked comparisons, 'trend' for date/month series, or 'none' for scalar/wide tables.",
    )
    label_column: str = Field(
        default="",
        description="Result column alias to use as the label for bar/trend charts.",
    )
    value_column: str = Field(
        default="",
        description="Result column alias to use as the numeric value for bar/trend charts.",
    )


def sanitize_table_name(name: str, fallback: str = "dataset") -> str:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", (name or "").strip().lower()).strip("_")
    if not slug:
        slug = fallback
    if slug[0].isdigit():
        slug = f"t_{slug}"
    return slug[:48]


def _strip_sql_comments(sql: str) -> str:
    # Remove /* ... */ and -- ... comments for safety checks
    no_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", " ", no_block)
    return no_line.strip()


def validate_read_only_sql(sql: str) -> tuple[bool, str]:
    """Validate that SQL is a single read-only SELECT/WITH query with no mutating keywords."""
    cleaned = _strip_sql_comments(sql or "")
    if not cleaned:
        return False, "SQL query is empty."

    # Allow a single trailing semicolon, disallow multiple statements
    stripped = cleaned.rstrip().rstrip(";").strip()
    if ";" in stripped:
        return False, "Multiple SQL statements are not allowed."

    if not re.match(r"^(?:select|with)\b", stripped, flags=re.IGNORECASE):
        return False, "Only read-only SELECT or WITH queries are allowed."

    # Strip single-quoted string literals before checking keywords so values like 'delete_flag' don't false-positive
    no_strings = re.sub(r"'(?:''|[^'])*'", "''", stripped)
    low = no_strings.lower()
    for kw in _FORBIDDEN_SQL_KEYWORDS:
        if re.search(rf"\b{kw}\b", low):
            return False, f"Forbidden SQL keyword detected: '{kw}'."

    return True, stripped


def build_workspace_sqlite_conn(
    workspace_id: str,
    datasets: list[dict[str, Any]],
) -> tuple[sqlite3.Connection, list[dict[str, Any]]]:
    """Load all uploaded datasets in a workspace into an in-memory SQLite database.

    Returns (connection, table_catalog) where each catalog entry includes its safe
    SQL table name, column schema, row count, and 3 sample rows for LLM grounding.
    """
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    used_names: set[str] = set()
    catalog: list[dict[str, Any]] = []

    for idx, ds in enumerate(datasets):
        ds_id = ds.get("dataset_id", f"ds_{idx}")
        base_name = sanitize_table_name(ds.get("name", ""), fallback=f"dataset_{idx + 1}")
        table_name = base_name
        suffix = 2
        while table_name in used_names:
            table_name = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(table_name)

        df = load_dataset_dataframe(workspace_id, ds_id)
        if df.empty:
            continue

        # Ensure numeric columns declared by the schema are stored as numeric in SQLite
        for col in ds.get("numeric_columns") or []:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df.to_sql(table_name, conn, index=False, if_exists="replace")

        sample_rows = _json_safe(df.where(pd.notna(df), None).head(3).to_dict(orient="records"))
        catalog.append(
            {
                "dataset_id": ds_id,
                "dataset_name": ds.get("name", table_name),
                "table_name": table_name,
                "row_count": int(len(df)),
                "columns": [
                    {"name": c.get("name"), "type": c.get("type")}
                    for c in (ds.get("columns") or [])
                ],
                "sample_rows": sample_rows,
            }
        )

    return conn, catalog


def execute_read_only_sql(conn: sqlite3.Connection, sql: str, max_rows: int = MAX_SQL_ROWS) -> dict[str, Any]:
    """Validate and execute a single read-only SQLite query against `conn`."""
    ok, result_or_err = validate_read_only_sql(sql)
    if not ok:
        raise ValueError(result_or_err)

    safe_sql = result_or_err
    cur = conn.cursor()
    cur.execute(safe_sql)
    columns = [desc[0] for desc in (cur.description or [])]
    raw_rows = cur.fetchmany(max_rows + 1)
    truncated = len(raw_rows) > max_rows
    raw_rows = raw_rows[:max_rows]
    rows = [{col: _json_safe(row[idx]) for idx, col in enumerate(columns)} for row in raw_rows]
    return {
        "sql": safe_sql,
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
    }


def _format_catalog_for_prompt(catalog: list[dict[str, Any]]) -> str:
    sections: list[str] = []
    for entry in catalog:
        cols_desc = ", ".join(f"{c['name']} ({c['type']})" for c in entry["columns"])
        sections.append(
            f"Table: {entry['table_name']} (source: {entry['dataset_name']}, {entry['row_count']} rows)\n"
            f"  Columns: {cols_desc}\n"
            f"  Sample rows: {entry['sample_rows']}"
        )
    return "\n\n".join(sections)


def plan_and_execute_sql(
    *,
    user_query: str,
    conn: sqlite3.Connection,
    catalog: list[dict[str, Any]],
    prior_memory: list[dict[str, Any]] | None = None,
    workspace_memory: list[dict[str, Any]] | None = None,
) -> tuple[SQLQueryPlan, dict[str, Any] | None, str] | None:
    """Use the configured LLM to synthesize, validate, and run a read-only SQLite query.

    Returns (plan, query_result_or_None, llm_label) when the LLM produced a valid plan,
    or None if no LLM is configured or generation/execution failed after retry.
    """
    if not catalog:
        return None

    candidates = get_llm_candidates(temperature=0.0)
    if not candidates:
        return None

    schema_text = _format_catalog_for_prompt(catalog)
    mem_text = ""
    if workspace_memory:
        mem_text += "\nWorkspace long-term memory (facts & preferences):\n" + "\n".join(
            f"- [{m.get('category', 'note')}] {m.get('content')}" for m in workspace_memory[:8]
        )
    if prior_memory:
        turns = []
        for m in prior_memory[-3:]:
            turn_str = f"- Q: {m.get('user_query')} | Result: {m.get('headline')}"
            if m.get("sql"):
                turn_str += f" | SQL: {m.get('sql')}"
            if m.get("sample_rows"):
                turn_str += f" | Top rows: {m.get('sample_rows')[:3]}"
            turns.append(turn_str)
        mem_text += "\nPrior conversation turns in this thread (use to resolve pronouns like 'them', 'those', 'these'):\n" + "\n".join(turns)

    base_prompt = (
        "You are an expert SQLite data analyst for a multi-domain agent orchestration platform.\n"
        "Using ONLY the table schemas below, answer the user's question by writing a single "
        "read-only SQLite SELECT (or WITH ... SELECT) query.\n"
        "Rules:\n"
        "1. If the user asks about a completely unrelated domain that has NO relevant columns (e.g., stock/inventory, "
        "suppliers, churn when absent), set can_answer=False and clearly list what columns ARE available. "
        "However, if the user asks about a derivable/proxy concept (e.g., 'efficiency', 'productivity', 'workload', "
        "'cost per unit', 'margin'), DO NOT set can_answer=False — compute it from existing columns (e.g., "
        "projects_completed / NULLIF(hours_logged + overtime_hours, 0), performance_score, overtime_hours)!\n"
        "2. Double-quote column names only if they contain spaces or special characters.\n"
        "3. Never fabricate columns or data. Use SQLite-compatible syntax (strftime/substr for dates, ROUND, NULLIF for ratios).\n"
        "4. You may JOIN multiple tables when more than one table is listed and they share a key.\n"
        "5. For 'top N' use ORDER BY ... DESC LIMIT N. For 'lowest/bottom/worst N' use ORDER BY ... ASC LIMIT N. "
        "For 'both best and worst N' use a UNION ALL of two subqueries with a 'group_label' column ('Top' / 'Bottom').\n"
        "6. Keep result sets concise (LIMIT <= 50 unless more rows are explicitly requested).\n"
        "7. Prefer human-readable name columns (e.g., employee_name, product_name, account_name) over ID columns "
        "(e.g., employee_id, review_id, order_id). Use IDs only for JOIN conditions — do NOT include ID columns in the "
        "final SELECT list unless the user explicitly asks for IDs.\n"
        "8. If a bar or trend chart makes sense, set chart_type and exact result column aliases for label_column and value_column.\n\n"
        f"Available Tables:\n{schema_text}{mem_text}\n\n"
        f"User Question: {user_query}"
    )

    for llm, llm_label in candidates:
        structured_llm = llm.with_structured_output(SQLQueryPlan)
        last_error = ""
        provider_failed = False
        for attempt in range(2):
            prompt = (
                base_prompt
                if attempt == 0
                else f"{base_prompt}\n\nYour previous SQL failed with error: {last_error}\nFix the SQL and try again."
            )
            try:
                plan = structured_llm.invoke(prompt)
            except Exception as exc:
                logger.warning(
                    "SQL planner LLM call failed on %s (%s): %s — trying next provider if available.",
                    llm_label,
                    type(exc).__name__,
                    exc,
                )
                provider_failed = True
                break

            if plan is None:
                provider_failed = True
                break

            if not plan.can_answer:
                return plan, None, llm_label

            if not (plan.sql or "").strip():
                last_error = "Empty SQL returned."
                continue

            try:
                result = execute_read_only_sql(conn, plan.sql)
                return plan, result, llm_label
            except Exception as exc:
                last_error = str(exc)
                logger.warning("SQL planner (%s) attempt %d execution failed: %s | SQL: %s", llm_label, attempt + 1, last_error, plan.sql)

        if provider_failed:
            continue

    return None
