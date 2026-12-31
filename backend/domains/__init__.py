"""Domain Pack & Tool Registry.

Makes the orchestration platform pluggable:
- `retail_demo`: Built-in NovaGrid Retail India Pvt. Ltd. domain pack.
- `custom_dataset`: Generic schema-driven domain pack for any uploaded CSV/JSON dataset.
"""

from __future__ import annotations

from typing import Any

DOMAIN_REGISTRY: dict[str, dict[str, Any]] = {
    "retail_demo": {
        "domain_id": "retail_demo",
        "name": "Retail Sales & Inventory (Demo)",
        "description": "Pre-seeded NovaGrid Retail India Pvt. Ltd. workspace with sales, stock, warehouse & supplier tools.",
        "agents": [
            {"id": "planner", "label": "Planning Agent", "role": "Intent & Task Decomposition"},
            {"id": "validator", "label": "Plan Validator", "role": "6-Gate Audit"},
            {"id": "sales_research", "label": "Sales Research", "role": "MongoDB Sales Tools"},
            {"id": "inventory_research", "label": "Inventory Research", "role": "MongoDB Stock Tools"},
            {"id": "analysis", "label": "Analysis Agent", "role": "Pandas KPI Models"},
            {"id": "decision", "label": "Decision Agent", "role": "Strategy & ROI"},
            {"id": "response", "label": "Response Agent", "role": "Answer & Evidence"},
        ],
        "tools": [
            {"name": "get_sales_summary", "agent": "sales_research", "scope": "retail_demo"},
            {"name": "get_sales_by_sku", "agent": "sales_research", "scope": "retail_demo"},
            {"name": "get_sales_by_region", "agent": "sales_research", "scope": "retail_demo"},
            {"name": "get_sales_by_category", "agent": "sales_research", "scope": "retail_demo"},
            {"name": "get_monthly_sales_trend", "agent": "sales_research", "scope": "retail_demo"},
            {"name": "get_inventory_snapshot", "agent": "inventory_research", "scope": "retail_demo"},
            {"name": "get_low_stock_items", "agent": "inventory_research", "scope": "retail_demo"},
            {"name": "get_overstock_candidates", "agent": "inventory_research", "scope": "retail_demo"},
            {"name": "get_warehouse_utilization", "agent": "inventory_research", "scope": "retail_demo"},
            {"name": "get_suppliers_summary", "agent": "inventory_research", "scope": "retail_demo"},
            {"name": "compute_cross_domain_metrics", "agent": "analysis", "scope": "retail_demo"},
        ],
    },
    "custom_dataset": {
        "domain_id": "custom_dataset",
        "name": "Custom Dataset (Bring Your Own Data)",
        "description": "Generic schema-driven orchestration over any uploaded CSV or JSON file.",
        "agents": [
            {"id": "planner", "label": "Planning Agent", "role": "Schema-Aware Intent Parsing"},
            {"id": "validator", "label": "Plan Validator", "role": "Schema & Column Check"},
            {"id": "data_research", "label": "Data Research", "role": "Generic Dataset Loader"},
            {"id": "analysis", "label": "Analysis Agent", "role": "Aggregations, Rankings & Outliers"},
            {"id": "response", "label": "Response Agent", "role": "Composable UI Blocks"},
        ],
        "tools": [
            {"name": "describe_dataset_schema", "agent": "data_research", "scope": "generic"},
            {"name": "aggregate_by_group", "agent": "analysis", "scope": "generic"},
            {"name": "compute_time_series", "agent": "analysis", "scope": "generic"},
            {"name": "detect_numeric_anomalies", "agent": "analysis", "scope": "generic"},
            {"name": "compute_dataset_summary", "agent": "analysis", "scope": "generic"},
        ],
    },
}


def get_registry_overview() -> dict[str, Any]:
    return {
        "domains": list(DOMAIN_REGISTRY.values()),
        "domain_count": len(DOMAIN_REGISTRY),
    }
