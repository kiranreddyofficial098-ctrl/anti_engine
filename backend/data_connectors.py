"""Generic CSV & JSON data connector with automatic schema inference.

Allows any user to upload tabular data into a workspace and immediately query it
with the schema-driven multi-agent orchestration pipeline — no hardcoded schemas.
"""

from __future__ import annotations

import io
import json
import re
import uuid
from typing import Any

import pandas as pd

from backend.db import get_db
from backend.events import _json_safe, utc_now_iso
from backend.workspaces import (
    DatasetSchema,
    attach_dataset_to_workspace,
    get_workspace,
)

MAX_UPLOAD_ROWS = 25000


def _clean_column_name(col: Any) -> str:
    s = str(col).strip()
    s = re.sub(r"\s+", "_", s)
    return s or "column"


def _infer_schema(df: pd.DataFrame, dataset_id: str, name: str, filename: str, file_type: str) -> DatasetSchema:
    columns_info: list[dict[str, Any]] = []
    numeric_cols: list[str] = []
    date_cols: list[str] = []
    category_cols: list[str] = []

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        col_low = col.lower()
        sample_vals = [_json_safe(v) for v in non_null.head(3).tolist()]

        inferred = "text"
        if pd.api.types.is_numeric_dtype(series):
            inferred = "number"
            numeric_cols.append(col)
        else:
            # Try parsing as date if column name suggests time/date
            is_date_hint = any(k in col_low for k in ["date", "month", "year", "time", "created", "updated", "period", "day"])
            if is_date_hint and len(non_null) > 0:
                parsed = pd.to_datetime(non_null.head(50), errors="coerce")
                if parsed.notna().mean() >= 0.7:
                    inferred = "date"
                    date_cols.append(col)
            if inferred == "text":
                # Check if mostly numeric strings (e.g. "$123.45" or "1,200")
                cleaned_num = non_null.astype(str).str.replace(r"[$,₹€£%\s]", "", regex=True)
                parsed_num = pd.to_numeric(cleaned_num, errors="coerce")
                if len(non_null) > 0 and parsed_num.notna().mean() >= 0.85:
                    df[col] = pd.to_numeric(
                        df[col].astype(str).str.replace(r"[$,₹€£%\s]", "", regex=True),
                        errors="coerce",
                    )
                    inferred = "number"
                    numeric_cols.append(col)
                else:
                    nunique = int(non_null.nunique()) if len(non_null) > 0 else 0
                    if 1 < nunique <= max(30, int(len(df) * 0.6)):
                        inferred = "category"
                        category_cols.append(col)

        columns_info.append(
            {
                "name": col,
                "type": inferred,
                "null_count": int(series.isna().sum()),
                "unique_count": int(non_null.nunique()) if len(non_null) > 0 else 0,
                "samples": sample_vals,
            }
        )

    # Pick sensible default label column (entity name / title / product / first category or text)
    label_candidates = [c for c in df.columns if c not in numeric_cols and c not in date_cols]
    preferred_label_hints = ("name", "product", "item", "title", "customer", "employee", "account", "sku", "id", "city", "region")
    label_col = ""
    for hint in preferred_label_hints:
        match = next((c for c in label_candidates if hint in c.lower()), None)
        if match:
            label_col = match
            break
    if not label_col:
        label_col = label_candidates[0] if label_candidates else (df.columns[0] if len(df.columns) > 0 else "")

    # Pick sensible default primary metric column
    preferred_metric_hints = (
        "revenue", "sales", "amount", "total", "profit", "value", "price", "cost",
        "score", "rating", "units", "quantity", "qty", "count", "salary", "budget",
    )
    primary_metric = ""
    for hint in preferred_metric_hints:
        match = next((c for c in numeric_cols if hint in c.lower() and not c.lower().endswith("_id")), None)
        if match:
            primary_metric = match
            break
    if not primary_metric:
        primary_metric = numeric_cols[0] if numeric_cols else ""

    return DatasetSchema(
        dataset_id=dataset_id,
        name=name,
        filename=filename,
        file_type="json" if file_type == "json" else "csv",
        row_count=int(len(df)),
        columns=columns_info,
        numeric_columns=numeric_cols,
        date_columns=date_cols,
        category_columns=category_cols,
        label_column=label_col,
        primary_metric_column=primary_metric,
        uploaded_at=utc_now_iso(),
    )


def build_suggested_chips(schema: DatasetSchema) -> list[dict[str, str]]:
    metric = schema.primary_metric_column.replace("_", " ") if schema.primary_metric_column else "value"
    label = schema.label_column.replace("_", " ") if schema.label_column else "items"
    chips = [
        {"label": "Dataset Summary", "prompt": f"Give me a summary of {schema.name} and key KPIs."},
        {"label": f"Top 5 & Bottom 5", "prompt": f"Find the top 5 best and worst {label} by {metric}."},
        {"label": f"Lowest 3", "prompt": f"Show the 3 lowest {label} by {metric}."},
    ]
    if schema.category_columns:
        cat = schema.category_columns[0].replace("_", " ")
        chips.append({"label": f"By {cat.title()}", "prompt": f"Break down {metric} by {cat}."})
    if schema.date_columns:
        chips.append({"label": "Trends", "prompt": f"Show {metric} trends over time."})
    if schema.numeric_columns:
        chips.append({"label": "Outliers", "prompt": f"Detect anomalies and outliers in {metric}."})
    return chips[:6]


def ingest_dataset_bytes(
    *,
    workspace_id: str,
    raw_bytes: bytes,
    filename: str,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    """Parse uploaded CSV or JSON bytes, infer schema, persist rows to MongoDB, and attach to workspace."""
    ws = get_workspace(workspace_id)
    if not ws:
        raise ValueError(f"Workspace '{workspace_id}' not found.")

    lower_name = (filename or "dataset.csv").lower()
    if lower_name.endswith(".json"):
        file_type = "json"
        parsed = json.loads(raw_bytes.decode("utf-8-sig"))
        if isinstance(parsed, dict):
            # Accept {"items": [...]} or {"data": [...]} wrapper objects
            for key in ("items", "data", "records", "rows"):
                if isinstance(parsed.get(key), list):
                    parsed = parsed[key]
                    break
            else:
                parsed = [parsed]
        if not isinstance(parsed, list) or not parsed:
            raise ValueError("JSON file must contain a non-empty array of objects.")
        df = pd.DataFrame(parsed)
    else:
        file_type = "csv"
        df = pd.read_csv(io.BytesIO(raw_bytes))

    if df.empty:
        raise ValueError("Uploaded dataset has 0 rows.")
    if len(df) > MAX_UPLOAD_ROWS:
        df = df.head(MAX_UPLOAD_ROWS)

    df.columns = [_clean_column_name(c) for c in df.columns]
    # Deduplicate identical column names if any
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for c in df.columns:
        if c in seen:
            seen[c] += 1
            new_cols.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            new_cols.append(c)
    df.columns = new_cols

    dataset_id = f"ds-{uuid.uuid4().hex[:8]}"
    display_name = (dataset_name or re.sub(r"\.(csv|json)$", "", filename or "Dataset", flags=re.IGNORECASE)).strip()
    schema = _infer_schema(df, dataset_id=dataset_id, name=display_name, filename=filename, file_type=file_type)

    # Persist rows in workspace-scoped collection
    db = get_db()
    records = _json_safe(df.where(pd.notna(df), None).to_dict(orient="records"))
    docs = [
        {"workspace_id": workspace_id, "dataset_id": dataset_id, "row_index": i, "data": row}
        for i, row in enumerate(records)
    ]
    if docs:
        db.custom_records.insert_many(docs)

    suggested_chips = build_suggested_chips(schema)
    updated_ws = attach_dataset_to_workspace(workspace_id, schema.model_dump(), suggested_chips=suggested_chips)
    return {
        "dataset": schema.model_dump(),
        "suggested_chips": suggested_chips,
        "workspace": updated_ws,
    }


def load_dataset_dataframe(workspace_id: str, dataset_id: str) -> pd.DataFrame:
    db = get_db()
    cursor = db.custom_records.find(
        {"workspace_id": workspace_id, "dataset_id": dataset_id},
        {"_id": 0, "data": 1},
    ).sort("row_index", 1)
    rows = [d["data"] for d in cursor]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def browse_dataset_rows(
    workspace_id: str,
    dataset_id: str,
    *,
    search: str = "",
    limit: int = 25,
    skip: int = 0,
) -> dict[str, Any]:
    df = load_dataset_dataframe(workspace_id, dataset_id)
    if df.empty:
        return {"dataset_id": dataset_id, "total": 0, "limit": limit, "skip": skip, "items": []}
    if search.strip():
        q = search.strip().lower()
        mask = df.apply(lambda row: any(q in str(v).lower() for v in row.values if v is not None), axis=1)
        df = df[mask]
    total = int(len(df))
    page = df.iloc[skip : skip + limit]
    items = _json_safe(page.where(pd.notna(page), None).to_dict(orient="records"))
    return {"dataset_id": dataset_id, "total": total, "limit": limit, "skip": skip, "items": items}
