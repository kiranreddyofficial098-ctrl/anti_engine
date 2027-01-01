"""MongoDB connection management, index initialization, and health status."""

from __future__ import annotations

import logging
import threading
from typing import Any

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from backend.config import get_settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_client: Any = None
_db: Database | None = None
_mode: str = "disconnected"  # "mongodb" | "mongomock" | "disconnected"
_last_error: str | None = None


def init_db(force_mock: bool = False) -> Database:
    """Initialize the MongoDB client (with optional mongomock fallback)."""
    global _client, _db, _mode, _last_error

    with _lock:
        if _db is not None and not force_mock:
            return _db

        settings = get_settings()

        if force_mock:
            import mongomock

            _client = mongomock.MongoClient()
            _db = _client[settings.mongodb_db_name]
            _mode = "mongomock"
            _last_error = None
            ensure_indexes(_db)
            logger.info("Initialized in-memory mongomock database '%s'.", settings.mongodb_db_name)
            return _db

        try:
            client = MongoClient(
                settings.mongodb_uri,
                serverSelectionTimeoutMS=2000,
                connectTimeoutMS=2000,
                tz_aware=False,
            )
            client.admin.command("ping")
            _client = client
            _db = client[settings.mongodb_db_name]
            _mode = "mongodb"
            _last_error = None
            ensure_indexes(_db)
            logger.info("Connected to MongoDB at %s (db=%s).", settings.mongodb_uri, settings.mongodb_db_name)
            return _db
        except PyMongoError as exc:
            _last_error = str(exc)
            if not settings.mongo_fallback_in_memory:
                _mode = "disconnected"
                raise
            import mongomock

            logger.warning(
                "MongoDB unreachable (%s). Falling back to in-memory mongomock. "
                "Start mongod to persist across server restarts.",
                exc,
            )
            _client = mongomock.MongoClient()
            _db = _client[settings.mongodb_db_name]
            _mode = "mongomock"
            ensure_indexes(_db)
            return _db


def get_db() -> Database:
    if _db is None:
        return init_db()
    return _db


def get_db_status() -> dict[str, Any]:
    settings = get_settings()
    connected = False
    collections: dict[str, int] = {}
    if _db is not None:
        try:
            if _mode == "mongodb":
                _client.admin.command("ping")
            connected = True
            for name in sorted(_db.list_collection_names()):
                collections[name] = _db[name].count_documents({})
        except Exception as exc:
            connected = False
            global _last_error
            _last_error = str(exc)

    return {
        "connected": connected,
        "mode": _mode,
        "database": settings.mongodb_db_name,
        "uri": settings.mongodb_uri if _mode == "mongodb" else "in-memory://mongomock",
        "persistent": _mode == "mongodb",
        "collections": collections,
        "last_error": _last_error,
    }


def ensure_indexes(db: Database) -> None:
    """Create indexes for fast agent tool queries and persistent checkpoint lookup."""
    try:
        # Company data
        db.inventory.create_index([("sku", ASCENDING)], unique=True)
        db.inventory.create_index([("category", ASCENDING)])
        db.inventory.create_index([("warehouse_id", ASCENDING)])
        db.inventory.create_index([("supplier_id", ASCENDING)])

        db.sales_transactions.create_index([("transaction_id", ASCENDING)], unique=True)
        db.sales_transactions.create_index([("sku", ASCENDING), ("date", DESCENDING)])
        db.sales_transactions.create_index([("category", ASCENDING), ("date", DESCENDING)])
        db.sales_transactions.create_index([("region", ASCENDING), ("date", DESCENDING)])
        db.sales_transactions.create_index([("date", DESCENDING)])

        db.suppliers.create_index([("supplier_id", ASCENDING)], unique=True)
        db.warehouses.create_index([("warehouse_id", ASCENDING)], unique=True)

        # Workflow memory & event logs
        db.workflows.create_index([("workflow_id", ASCENDING)], unique=True)
        db.workflows.create_index([("thread_id", ASCENDING), ("created_at", DESCENDING)])
        db.workflows.create_index([("created_at", DESCENDING)])

        db.workflow_events.create_index([("workflow_id", ASCENDING), ("seq", ASCENDING)])
        db.conversation_memory.create_index([("thread_id", ASCENDING), ("timestamp", DESCENDING)])
        db.workspace_memory.create_index([("workspace_id", ASCENDING), ("created_at", DESCENDING)])

        # LangGraph checkpoints
        db.langgraph_checkpoints.create_index(
            [
                ("thread_id", ASCENDING),
                ("checkpoint_ns", ASCENDING),
                ("checkpoint_id", DESCENDING),
            ],
            unique=True,
        )
        db.langgraph_writes.create_index(
            [
                ("thread_id", ASCENDING),
                ("checkpoint_ns", ASCENDING),
                ("checkpoint_id", ASCENDING),
                ("task_id", ASCENDING),
                ("idx", ASCENDING),
            ],
            unique=True,
        )
    except Exception as exc:
        logger.debug("Index creation warning (harmless on mock backends): %s", exc)


def reset_db_state() -> None:
    """Reset module-level DB references (used by tests)."""
    global _client, _db, _mode, _last_error
    with _lock:
        if _client is not None and _mode == "mongodb":
            try:
                _client.close()
            except Exception:
                pass
        _client = None
        _db = None
        _mode = "disconnected"
        _last_error = None
