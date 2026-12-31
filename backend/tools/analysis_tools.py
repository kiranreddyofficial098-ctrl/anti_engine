"""Quantitative pandas/numpy calculation tools used by the Analysis Agent."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def compute_cross_domain_metrics(
    sales_by_sku: list[dict[str, Any]],
    inventory_items: list[dict[str, Any]],
    time_window_days: int = 90,
) -> dict[str, Any]:
    """Combine sales and inventory data using pandas to calculate KPIs, stockout risks,
    overstock capital lockup, reorder quantities, annualized turnover, and ABC tiers.
    """
    if not inventory_items and not sales_by_sku:
        return {"sku_metrics": [], "portfolio_kpis": {}, "stockout_risks": [], "overstock_items": [], "anomalies": []}

    inv_df = pd.DataFrame(inventory_items) if inventory_items else pd.DataFrame()
    sales_df = pd.DataFrame(sales_by_sku) if sales_by_sku else pd.DataFrame()

    if not inv_df.empty and not sales_df.empty:
        merged = inv_df.merge(
            sales_df[
                [
                    "sku",
                    "units_sold",
                    "revenue_usd",
                    "cogs_usd",
                    "gross_profit_usd",
                    "gross_margin_pct",
                    "avg_daily_units",
                    "recent_30d_daily_units",
                    "prior_30d_daily_units",
                    "momentum_pct",
                    "return_rate_pct",
                    "avg_discount_pct",
                ]
            ],
            on="sku",
            how="left",
        )
    elif not inv_df.empty:
        merged = inv_df.copy()
        for col in [
            "units_sold",
            "revenue_usd",
            "cogs_usd",
            "gross_profit_usd",
            "gross_margin_pct",
            "avg_daily_units",
            "recent_30d_daily_units",
            "prior_30d_daily_units",
            "momentum_pct",
            "return_rate_pct",
            "avg_discount_pct",
        ]:
            merged[col] = 0.0
    else:
        merged = sales_df.copy()
        return {
            "sku_metrics": merged.fillna(0).to_dict(orient="records"),
            "portfolio_kpis": {
                "total_revenue_usd": round(float(merged["revenue_usd"].sum()), 2),
                "total_gross_profit_usd": round(float(merged["gross_profit_usd"].sum()), 2),
                "blended_margin_pct": round(
                    float(merged["gross_profit_usd"].sum() / max(merged["revenue_usd"].sum(), 1e-6) * 100), 2
                ),
                "sku_count": int(len(merged)),
            },
            "stockout_risks": [],
            "overstock_items": [],
            "anomalies": _detect_sales_anomalies(merged),
        }

    # Fill numeric NAs cleanly
    numeric_defaults = {
        "units_sold": 0.0,
        "revenue_usd": 0.0,
        "cogs_usd": 0.0,
        "gross_profit_usd": 0.0,
        "gross_margin_pct": 0.0,
        "avg_daily_units": 0.0,
        "recent_30d_daily_units": 0.0,
        "prior_30d_daily_units": 0.0,
        "momentum_pct": 0.0,
        "return_rate_pct": 0.0,
        "avg_discount_pct": 0.0,
    }
    for col, val in numeric_defaults.items():
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(val)

    # Effective velocity weights recent 30-day velocity heavier to capture momentum
    merged["effective_daily_demand"] = np.where(
        merged["recent_30d_daily_units"] > 0,
        0.65 * merged["recent_30d_daily_units"] + 0.35 * merged["avg_daily_units"],
        merged["avg_daily_units"],
    )

    # Days of Supply (available units / effective daily demand)
    merged["days_of_supply"] = np.where(
        merged["effective_daily_demand"] > 0.05,
        merged["available_qty"] / merged["effective_daily_demand"],
        999.0,
    )

    # Lead time coverage ratio (< 1.0 means it WILL stock out before supplier arrives!)
    merged["lead_time_gap_days"] = merged["days_of_supply"] - merged["lead_time_days"]

    # Annualized inventory turnover = (Annualized COGS) / Current Inventory Value
    annual_factor = 365.0 / max(time_window_days, 1)
    merged["annualized_turnover"] = np.where(
        merged["inventory_value_usd"] > 0,
        (merged["cogs_usd"] * annual_factor) / merged["inventory_value_usd"],
        0.0,
    )

    # Recommended order quantity to cover 45 days + lead time + safety stock - available
    target_cover_days = 45.0
    raw_rop_qty = (
        merged["effective_daily_demand"] * (merged["lead_time_days"] + target_cover_days)
        + merged["safety_stock"]
        - merged["available_qty"]
    )

    def _round_order_qty(row: pd.Series) -> int:
        if row["days_of_supply"] > row["lead_time_days"] + 15:
            return 0
        needed = max(0.0, float(row["raw_order_qty"]))
        if needed <= 0:
            return 0
        moq = int(row.get("min_order_qty", 50) or 50)
        return int(math.ceil(max(needed, moq) / 10.0) * 10)

    merged["raw_order_qty"] = raw_rop_qty
    merged["recommended_order_qty"] = merged.apply(_round_order_qty, axis=1)
    merged["recommended_order_cost_usd"] = merged["recommended_order_qty"] * merged["unit_cost"]

    # Potential lost revenue during stockout window
    stockout_shortfall_days = np.maximum(0.0, merged["lead_time_days"] - merged["days_of_supply"])
    merged["at_risk_revenue_usd"] = stockout_shortfall_days * merged["effective_daily_demand"] * merged["unit_price"]

    # Excess capital tied up above 90 days of supply
    excess_units = np.maximum(0.0, merged["on_hand_qty"] - (merged["effective_daily_demand"] * 90.0))
    merged["excess_units"] = excess_units
    merged["excess_capital_usd"] = excess_units * merged["unit_cost"]

    # Risk status classification
    def _classify(row: pd.Series) -> str:
        dos = row["days_of_supply"]
        lt = row["lead_time_days"]
        if dos <= lt:
            return "CRITICAL_STOCKOUT"
        if dos <= lt + 12 or row["available_qty"] <= row["reorder_point"]:
            return "LOW_STOCK"
        if dos >= 150 or (row["days_since_last_restock"] >= 110 and dos >= 100):
            return "OVERSTOCK"
        return "HEALTHY"

    merged["stock_status"] = merged.apply(_classify, axis=1)

    # ABC revenue classification
    merged = merged.sort_values("revenue_usd", ascending=False).reset_index(drop=True)
    total_rev = float(merged["revenue_usd"].sum())
    if total_rev > 0:
        cum_share = merged["revenue_usd"].cumsum() / total_rev
        merged["abc_class"] = np.where(cum_share <= 0.70, "A", np.where(cum_share <= 0.92, "B", "C"))
    else:
        merged["abc_class"] = "C"

    # Build clean serializable records
    keep_cols = [
        "sku",
        "name",
        "category",
        "warehouse_id",
        "warehouse_region",
        "supplier_id",
        "supplier_name",
        "supplier_reliability",
        "on_hand_qty",
        "reserved_qty",
        "available_qty",
        "reorder_point",
        "safety_stock",
        "lead_time_days",
        "unit_cost",
        "unit_price",
        "inventory_value_usd",
        "days_since_last_restock",
        "units_sold",
        "revenue_usd",
        "gross_profit_usd",
        "gross_margin_pct",
        "effective_daily_demand",
        "momentum_pct",
        "return_rate_pct",
        "avg_discount_pct",
        "days_of_supply",
        "lead_time_gap_days",
        "annualized_turnover",
        "recommended_order_qty",
        "recommended_order_cost_usd",
        "at_risk_revenue_usd",
        "excess_units",
        "excess_capital_usd",
        "stock_status",
        "abc_class",
    ]
    existing_cols = [c for c in keep_cols if c in merged.columns]
    rounded = merged[existing_cols].copy()
    for c in rounded.select_dtypes(include=[np.floating]).columns:
        rounded[c] = rounded[c].round(2)
    sku_metrics = rounded.to_dict(orient="records")

    stockout_risks = sorted(
        [m for m in sku_metrics if m["stock_status"] in ("CRITICAL_STOCKOUT", "LOW_STOCK")],
        key=lambda x: x["lead_time_gap_days"],
    )
    overstock_items = sorted(
        [m for m in sku_metrics if m["stock_status"] == "OVERSTOCK"],
        key=lambda x: x["excess_capital_usd"],
        reverse=True,
    )

    total_inv_value = float(merged["inventory_value_usd"].sum())
    total_profit = float(merged["gross_profit_usd"].sum())
    total_cogs = float(merged["cogs_usd"].sum())
    blended_turnover = (total_cogs * annual_factor) / total_inv_value if total_inv_value > 0 else 0.0

    portfolio_kpis = {
        "sku_count": int(len(merged)),
        "total_revenue_usd": round(total_rev, 2),
        "total_gross_profit_usd": round(total_profit, 2),
        "blended_margin_pct": round((total_profit / total_rev) * 100, 2) if total_rev > 0 else 0.0,
        "total_inventory_value_usd": round(total_inv_value, 2),
        "blended_turnover_ratio": round(blended_turnover, 2),
        "critical_stockout_count": sum(1 for m in sku_metrics if m["stock_status"] == "CRITICAL_STOCKOUT"),
        "low_stock_count": sum(1 for m in sku_metrics if m["stock_status"] == "LOW_STOCK"),
        "overstock_count": len(overstock_items),
        "healthy_count": sum(1 for m in sku_metrics if m["stock_status"] == "HEALTHY"),
        "total_at_risk_revenue_usd": round(float(merged["at_risk_revenue_usd"].sum()), 2),
        "total_reorder_budget_usd": round(float(merged["recommended_order_cost_usd"].sum()), 2),
        "total_excess_capital_usd": round(float(merged["excess_capital_usd"].sum()), 2),
        "abc_counts": {
            "A": int((merged["abc_class"] == "A").sum()),
            "B": int((merged["abc_class"] == "B").sum()),
            "C": int((merged["abc_class"] == "C").sum()),
        },
    }

    anomalies = _detect_combined_anomalies(sku_metrics)

    return {
        "sku_metrics": sku_metrics,
        "portfolio_kpis": portfolio_kpis,
        "stockout_risks": stockout_risks,
        "overstock_items": overstock_items,
        "anomalies": anomalies,
    }


def _detect_sales_anomalies(df: pd.DataFrame) -> list[dict[str, Any]]:
    anomalies: list[dict[str, Any]] = []
    if df.empty or "momentum_pct" not in df.columns:
        return anomalies
    for _, row in df.iterrows():
        mom = float(row.get("momentum_pct", 0.0))
        if abs(mom) >= 18.0:
            anomalies.append(
                {
                    "sku": row.get("sku", ""),
                    "name": row.get("product_name", row.get("name", "")),
                    "type": "DEMAND_SURGE" if mom > 0 else "DEMAND_DROP",
                    "severity": "HIGH" if abs(mom) >= 25.0 else "MEDIUM",
                    "metric": f"{mom:+.1f}% 30d momentum",
                }
            )
    return anomalies


from backend.events import fmt_inr


def _detect_combined_anomalies(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    anomalies: list[dict[str, Any]] = []
    for m in metrics:
        if m["stock_status"] == "CRITICAL_STOCKOUT" and m["momentum_pct"] > 5:
            anomalies.append(
                {
                    "sku": m["sku"],
                    "name": m["name"],
                    "type": "SURGE_STOCKOUT_COLLISION",
                    "severity": "CRITICAL",
                    "metric": f"{m['days_of_supply']:.1f}d supply vs {m['lead_time_days']}d lead ({m['momentum_pct']:+.1f}% demand)",
                }
            )
        elif m["momentum_pct"] <= -15 and m["days_of_supply"] >= 120:
            anomalies.append(
                {
                    "sku": m["sku"],
                    "name": m["name"],
                    "type": "AGING_OVERSTOCK_DROP",
                    "severity": "HIGH",
                    "metric": f"{m['days_of_supply']:.0f}d supply & {m['momentum_pct']:+.1f}% demand ({fmt_inr(m['excess_capital_usd'])} tied up)",
                }
            )
        elif m.get("return_rate_pct", 0) >= 6.0:
            anomalies.append(
                {
                    "sku": m["sku"],
                    "name": m["name"],
                    "type": "ELEVATED_RETURNS",
                    "severity": "MEDIUM",
                    "metric": f"{m['return_rate_pct']:.1f}% return rate",
                }
            )
    return anomalies
