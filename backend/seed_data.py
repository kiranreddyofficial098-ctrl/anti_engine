"""Deterministic realistic sample dataset for NovaGrid Retail India Pvt. Ltd. in MongoDB.

Simulates 6 months of multi-region Indian sales transactions (INR), multi-warehouse
inventory, suppliers with lead times, stockout risks, fast movers, and overstock aging SKUs.
"""

from __future__ import annotations

import logging
import random
from datetime import datetime, timedelta, timezone
from typing import Any

from pymongo.database import Database

logger = logging.getLogger(__name__)

WAREHOUSES: list[dict[str, Any]] = [
    {
        "warehouse_id": "WH-NORTH",
        "name": "Gurugram Fulfillment Hub",
        "region": "North",
        "capacity_units": 12000,
        "monthly_overhead_usd": 3500000,
    },
    {
        "warehouse_id": "WH-SOUTH",
        "name": "Bengaluru Distribution Center",
        "region": "South",
        "capacity_units": 10000,
        "monthly_overhead_usd": 3000000,
    },
    {
        "warehouse_id": "WH-EAST",
        "name": "Kolkata Coastal Depot",
        "region": "East",
        "capacity_units": 15000,
        "monthly_overhead_usd": 4500000,
    },
    {
        "warehouse_id": "WH-WEST",
        "name": "Mumbai Bhiwandi Hub",
        "region": "West",
        "capacity_units": 11000,
        "monthly_overhead_usd": 3800000,
    },
]

SUPPLIERS: list[dict[str, Any]] = [
    {
        "supplier_id": "SUP-APEX",
        "name": "Bharat Silicon & Audio Pvt. Ltd.",
        "country": "India (Noida)",
        "lead_time_days": 21,
        "reliability_score": 0.94,
        "min_order_qty": 100,
        "payment_terms": "Net 30",
    },
    {
        "supplier_id": "SUP-NORDIC",
        "name": "Deccan Home Appliances",
        "country": "India (Pune)",
        "lead_time_days": 28,
        "reliability_score": 0.91,
        "min_order_qty": 80,
        "payment_terms": "Net 45",
    },
    {
        "supplier_id": "SUP-VERTEX",
        "name": "Aravali Ergo Designs",
        "country": "India (Jaipur)",
        "lead_time_days": 10,
        "reliability_score": 0.97,
        "min_order_qty": 40,
        "payment_terms": "Net 30",
    },
    {
        "supplier_id": "SUP-KINETIC",
        "name": "Tiruppur Kinetic Apparel",
        "country": "India (Tiruppur)",
        "lead_time_days": 32,
        "reliability_score": 0.86,
        "min_order_qty": 150,
        "payment_terms": "Net 60",
    },
]

# Realistic INR retail pricing; every prompt scenario (stockout, overstock, margin, trend) has vivid signal
SKU_CATALOG: list[dict[str, Any]] = [
    {
        "sku": "EL-101",
        "name": "NovaBuds Pro ANC",
        "category": "Electronics",
        "supplier_id": "SUP-APEX",
        "warehouse_id": "WH-EAST",
        "unit_cost": 4899.0,
        "unit_price": 12499.0,
        "on_hand_qty": 85,
        "reserved_qty": 22,
        "reorder_point": 220,
        "safety_stock": 95,
        "lead_time_days": 21,
        "days_since_last_restock": 42,
        "base_daily_demand": 13.5,
        "trend_slope": 0.28,  # booming demand -> urgent stockout!
    },
    {
        "sku": "EL-102",
        "name": "PulseWatch Series 5",
        "category": "Electronics",
        "supplier_id": "SUP-APEX",
        "warehouse_id": "WH-WEST",
        "unit_cost": 9899.0,
        "unit_price": 23499.0,
        "on_hand_qty": 62,
        "reserved_qty": 15,
        "reorder_point": 160,
        "safety_stock": 70,
        "lead_time_days": 21,
        "days_since_last_restock": 36,
        "base_daily_demand": 8.8,
        "trend_slope": 0.22,  # acute stockout risk
    },
    {
        "sku": "EL-103",
        "name": "GaNCharge 140W Hub",
        "category": "Electronics",
        "supplier_id": "SUP-APEX",
        "warehouse_id": "WH-NORTH",
        "unit_cost": 2449.0,
        "unit_price": 6599.0,
        "on_hand_qty": 540,
        "reserved_qty": 30,
        "reorder_point": 180,
        "safety_stock": 80,
        "lead_time_days": 21,
        "days_since_last_restock": 12,
        "base_daily_demand": 9.2,
        "trend_slope": 0.08,  # healthy
    },
    {
        "sku": "EL-104",
        "name": "CineBar Mini Soundbar",
        "category": "Electronics",
        "supplier_id": "SUP-APEX",
        "warehouse_id": "WH-SOUTH",
        "unit_cost": 7699.0,
        "unit_price": 14199.0,
        "on_hand_qty": 465,
        "reserved_qty": 6,
        "reorder_point": 90,
        "safety_stock": 40,
        "lead_time_days": 21,
        "days_since_last_restock": 118,
        "base_daily_demand": 1.6,
        "trend_slope": -0.25,  # heavy overstock & falling sales
    },
    {
        "sku": "OF-201",
        "name": "ErgoFlex Mesh Chair",
        "category": "Office",
        "supplier_id": "SUP-VERTEX",
        "warehouse_id": "WH-NORTH",
        "unit_cost": 13899.0,
        "unit_price": 32499.0,
        "on_hand_qty": 74,
        "reserved_qty": 18,
        "reorder_point": 115,
        "safety_stock": 45,
        "lead_time_days": 10,
        "days_since_last_restock": 27,
        "base_daily_demand": 5.4,
        "trend_slope": 0.16,  # low stock / reorder soon
    },
    {
        "sku": "OF-202",
        "name": "LiftDesk Dual Motor 60\"",
        "category": "Office",
        "supplier_id": "SUP-VERTEX",
        "warehouse_id": "WH-EAST",
        "unit_cost": 19999.0,
        "unit_price": 45999.0,
        "on_hand_qty": 148,
        "reserved_qty": 12,
        "reorder_point": 95,
        "safety_stock": 35,
        "lead_time_days": 10,
        "days_since_last_restock": 19,
        "base_daily_demand": 3.5,
        "trend_slope": 0.10,  # healthy
    },
    {
        "sku": "OF-203",
        "name": "LuminTask Desk Lamp",
        "category": "Office",
        "supplier_id": "SUP-VERTEX",
        "warehouse_id": "WH-WEST",
        "unit_cost": 1999.0,
        "unit_price": 5699.0,
        "on_hand_qty": 610,
        "reserved_qty": 8,
        "reorder_point": 110,
        "safety_stock": 45,
        "lead_time_days": 10,
        "days_since_last_restock": 135,
        "base_daily_demand": 1.9,
        "trend_slope": -0.18,  # aging overstock
    },
    {
        "sku": "HM-301",
        "name": "PureAir HEPA Purifier",
        "category": "Home",
        "supplier_id": "SUP-NORDIC",
        "warehouse_id": "WH-WEST",
        "unit_cost": 6999.0,
        "unit_price": 16499.0,
        "on_hand_qty": 54,
        "reserved_qty": 11,
        "reorder_point": 145,
        "safety_stock": 60,
        "lead_time_days": 28,
        "days_since_last_restock": 48,
        "base_daily_demand": 6.4,
        "trend_slope": 0.24,  # critical stockout (long 28d lead time!)
    },
    {
        "sku": "HM-302",
        "name": "BrewCraft Espresso Maker",
        "category": "Home",
        "supplier_id": "SUP-NORDIC",
        "warehouse_id": "WH-EAST",
        "unit_cost": 12799.0,
        "unit_price": 27499.0,
        "on_hand_qty": 195,
        "reserved_qty": 14,
        "reorder_point": 105,
        "safety_stock": 45,
        "lead_time_days": 28,
        "days_since_last_restock": 22,
        "base_daily_demand": 3.8,
        "trend_slope": 0.06,  # healthy
    },
    {
        "sku": "HM-303",
        "name": "ThermalCore Ceramic Kettle",
        "category": "Home",
        "supplier_id": "SUP-NORDIC",
        "warehouse_id": "WH-SOUTH",
        "unit_cost": 2599.0,
        "unit_price": 5399.0,
        "on_hand_qty": 720,
        "reserved_qty": 5,
        "reorder_point": 120,
        "safety_stock": 50,
        "lead_time_days": 28,
        "days_since_last_restock": 152,
        "base_daily_demand": 1.4,
        "trend_slope": -0.30,  # severe overstock
    },
    {
        "sku": "AP-401",
        "name": "AeroWeave Commuter Jacket",
        "category": "Apparel",
        "supplier_id": "SUP-KINETIC",
        "warehouse_id": "WH-NORTH",
        "unit_cost": 3849.0,
        "unit_price": 10799.0,
        "on_hand_qty": 98,
        "reserved_qty": 21,
        "reorder_point": 230,
        "safety_stock": 95,
        "lead_time_days": 32,
        "days_since_last_restock": 54,
        "base_daily_demand": 7.6,
        "trend_slope": 0.25,  # critical stockout (32d lead time)
    },
    {
        "sku": "AP-402",
        "name": "CloudStride Running Shoe",
        "category": "Apparel",
        "supplier_id": "SUP-KINETIC",
        "warehouse_id": "WH-SOUTH",
        "unit_cost": 3499.0,
        "unit_price": 9899.0,
        "on_hand_qty": 330,
        "reserved_qty": 26,
        "reorder_point": 210,
        "safety_stock": 85,
        "lead_time_days": 32,
        "days_since_last_restock": 18,
        "base_daily_demand": 6.5,
        "trend_slope": 0.09,  # healthy
    },
    {
        "sku": "AP-403",
        "name": "ThermoGrid Base Layer",
        "category": "Apparel",
        "supplier_id": "SUP-KINETIC",
        "warehouse_id": "WH-NORTH",
        "unit_cost": 1599.0,
        "unit_price": 4099.0,
        "on_hand_qty": 890,
        "reserved_qty": 7,
        "reorder_point": 140,
        "safety_stock": 60,
        "lead_time_days": 32,
        "days_since_last_restock": 164,
        "base_daily_demand": 1.8,
        "trend_slope": -0.22,  # severe overstock
    },
    {
        "sku": "EL-105",
        "name": "UltraView 4K Webcam",
        "category": "Electronics",
        "supplier_id": "SUP-APEX",
        "warehouse_id": "WH-SOUTH",
        "unit_cost": 3999.0,
        "unit_price": 10399.0,
        "on_hand_qty": 280,
        "reserved_qty": 16,
        "reorder_point": 140,
        "safety_stock": 60,
        "lead_time_days": 21,
        "days_since_last_restock": 24,
        "base_daily_demand": 4.9,
        "trend_slope": 0.12,  # healthy
    },
]

REGIONS = ["North", "South", "East", "West"]
REGION_WEIGHTS = {
    "North": 0.24,
    "South": 0.20,
    "East": 0.31,
    "West": 0.25,
}
CHANNELS = ["Direct Web", "Marketplace", "B2B Wholesale", "Retail Partner"]
SEGMENTS = ["Consumer", "SMB", "Enterprise"]


def seed_database(db: Database, force: bool = False) -> dict[str, int]:
    """Seed MongoDB with NovaGrid Retail India Pvt. Ltd. data. Idempotent unless force=True."""
    if not force and db.inventory.count_documents({}) > 0 and db.sales_transactions.count_documents({}) > 0:
        return {
            "warehouses": db.warehouses.count_documents({}),
            "suppliers": db.suppliers.count_documents({}),
            "inventory": db.inventory.count_documents({}),
            "sales_transactions": db.sales_transactions.count_documents({}),
            "seeded": 0,
        }

    if force:
        db.warehouses.delete_many({})
        db.suppliers.delete_many({})
        db.inventory.delete_many({})
        db.sales_transactions.delete_many({})

    rng = random.Random(20261231)
    now = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    # Seed warehouses & suppliers
    db.warehouses.insert_many([dict(w) for w in WAREHOUSES])
    db.suppliers.insert_many([dict(s) for s in SUPPLIERS])

    # Seed inventory documents
    inventory_docs: list[dict[str, Any]] = []
    for item in SKU_CATALOG:
        available = max(0, item["on_hand_qty"] - item["reserved_qty"])
        restock_date = (now - timedelta(days=item["days_since_last_restock"])).strftime("%Y-%m-%d")
        inventory_docs.append(
            {
                "sku": item["sku"],
                "name": item["name"],
                "category": item["category"],
                "supplier_id": item["supplier_id"],
                "warehouse_id": item["warehouse_id"],
                "unit_cost": item["unit_cost"],
                "unit_price": item["unit_price"],
                "on_hand_qty": item["on_hand_qty"],
                "reserved_qty": item["reserved_qty"],
                "available_qty": available,
                "reorder_point": item["reorder_point"],
                "safety_stock": item["safety_stock"],
                "lead_time_days": item["lead_time_days"],
                "last_restock_date": restock_date,
                "days_since_last_restock": item["days_since_last_restock"],
                "inventory_value_usd": round(item["on_hand_qty"] * item["unit_cost"], 2),
                "updated_at": now.isoformat(),
            }
        )
    db.inventory.insert_many(inventory_docs)

    # Seed 180 days of sales transactions (aggregated daily-region-SKU orders for rich fast analytics)
    sales_docs: list[dict[str, Any]] = []
    tx_counter = 10000
    days_back = 180

    for day_offset in range(days_back, 0, -1):
        dt = now - timedelta(days=day_offset)
        progress = (days_back - day_offset) / days_back  # 0.0 -> 1.0 over 6 months
        date_str = dt.strftime("%Y-%m-%d")
        month_str = dt.strftime("%Y-%m")
        is_weekend = dt.weekday() >= 5
        weekend_mult = 1.18 if is_weekend else 1.0

        # Sample a realistic subset of transactions each day per SKU (faster + ~2,400 docs total)
        for item in SKU_CATALOG:
            trend_mult = max(0.35, 1.0 + item["trend_slope"] * (progress - 0.5) * 2.0)
            expected_daily_units = item["base_daily_demand"] * trend_mult * weekend_mult
            # Generate 1-2 region orders per day on active probability
            daily_units_total = max(0, int(round(rng.gauss(expected_daily_units, max(1.0, expected_daily_units * 0.22)))))
            if daily_units_total == 0:
                continue

            # Pick 1 or 2 regions to assign the day's units
            n_orders = 2 if daily_units_total >= 8 else 1
            split_units = (
                [daily_units_total]
                if n_orders == 1
                else [daily_units_total // 2, daily_units_total - (daily_units_total // 2)]
            )

            for units in split_units:
                if units <= 0:
                    continue
                tx_counter += 1
                region = rng.choices(REGIONS, weights=[REGION_WEIGHTS[r] for r in REGIONS], k=1)[0]
                channel = rng.choices(CHANNELS, weights=[0.42, 0.28, 0.18, 0.12], k=1)[0]
                segment = (
                    "Enterprise"
                    if channel == "B2B Wholesale"
                    else rng.choices(SEGMENTS, weights=[0.62, 0.26, 0.12], k=1)[0]
                )

                # Overstock items had slightly higher discounting in recent weeks
                discount_pct = 0.0
                if item["trend_slope"] < -0.15 and rng.random() < 0.45:
                    discount_pct = rng.choice([0.10, 0.15, 0.20])
                elif rng.random() < 0.22:
                    discount_pct = rng.choice([0.05, 0.08, 0.12])

                gross_unit_price = item["unit_price"]
                net_unit_price = round(gross_unit_price * (1.0 - discount_pct), 2)
                revenue = round(net_unit_price * units, 2)
                cogs = round(item["unit_cost"] * units, 2)
                gross_profit = round(revenue - cogs, 2)

                # Subtle higher return rate on discounted electronics/apparel
                return_prob = 0.045 if item["category"] in ("Apparel", "Electronics") else 0.022
                returned_units = 1 if (units >= 3 and rng.random() < return_prob * 2.2) else 0

                sales_docs.append(
                    {
                        "transaction_id": f"TX-{tx_counter}",
                        "date": date_str,
                        "month": month_str,
                        "sku": item["sku"],
                        "product_name": item["name"],
                        "category": item["category"],
                        "region": region,
                        "channel": channel,
                        "customer_segment": segment,
                        "units_sold": units,
                        "returned_units": returned_units,
                        "unit_price": gross_unit_price,
                        "discount_pct": discount_pct,
                        "unit_cost": item["unit_cost"],
                        "revenue_usd": revenue,
                        "cogs_usd": cogs,
                        "gross_profit_usd": gross_profit,
                    }
                )

    # Batch insert sales transactions
    if sales_docs:
        db.sales_transactions.insert_many(sales_docs)

    summary = {
        "warehouses": len(WAREHOUSES),
        "suppliers": len(SUPPLIERS),
        "inventory": len(inventory_docs),
        "sales_transactions": len(sales_docs),
        "seeded": 1,
    }
    logger.info("Seeded NovaGrid Retail India Pvt. Ltd. dataset: %s", summary)
    return summary
