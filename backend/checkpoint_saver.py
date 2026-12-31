"""Custom LangGraph BaseCheckpointSaver persisted directly in MongoDB.

Stores serialized checkpoints and pending writes in:
- `langgraph_checkpoints`
- `langgraph_writes`

Uses LangGraph's built-in `serde.dumps_typed` / `loads_typed` for full fidelity
across complex Python objects and works on both live MongoDB and mongomock.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Iterator, Sequence

from bson.binary import Binary
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from pymongo import DESCENDING
from pymongo.database import Database

logger = logging.getLogger(__name__)


def _to_binary(data: bytes) -> Binary:
    return Binary(data)


def _to_bytes(val: Any) -> bytes:
    if isinstance(val, (bytes, bytearray)):
        return bytes(val)
    return bytes(val)


class MongoDBCheckpointSaver(BaseCheckpointSaver[str]):
    """Persistent LangGraph checkpointer backed by PyMongo collections."""

    def __init__(self, db: Database) -> None:
        super().__init__()
        self.db = db
        self.checkpoints_col = db["langgraph_checkpoints"]
        self.writes_col = db["langgraph_writes"]

    def _dump(self, obj: Any) -> dict[str, Any]:
        type_tag, payload = self.serde.dumps_typed(obj)
        return {"type": type_tag, "data": _to_binary(payload)}

    def _load(self, doc: dict[str, Any] | None) -> Any:
        if not doc:
            return None
        return self.serde.loads_typed((doc["type"], _to_bytes(doc["data"])))

    def _doc_to_tuple(self, doc: dict[str, Any]) -> CheckpointTuple:
        thread_id = doc["thread_id"]
        checkpoint_ns = doc.get("checkpoint_ns", "")
        checkpoint_id = doc["checkpoint_id"]
        parent_checkpoint_id = doc.get("parent_checkpoint_id")

        checkpoint = self._load(doc["checkpoint"])
        metadata = self._load(doc.get("metadata")) or {}

        write_docs = list(
            self.writes_col.find(
                {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            ).sort("idx", 1)
        )
        pending_writes = [
            (
                w["task_id"],
                w["channel"],
                self._load(w["value"]),
            )
            for w in write_docs
        ]

        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }
        parent_config: RunnableConfig | None = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": parent_checkpoint_id,
                }
            }
            if parent_checkpoint_id
            else None
        )
        return CheckpointTuple(
            config=config,
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config.get("configurable", {})
        thread_id = configurable["thread_id"]
        checkpoint_ns = configurable.get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        query: dict[str, Any] = {
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
        }
        if checkpoint_id:
            query["checkpoint_id"] = checkpoint_id
            doc = self.checkpoints_col.find_one(query)
        else:
            doc = self.checkpoints_col.find_one(query, sort=[("checkpoint_id", DESCENDING)])

        if not doc:
            return None
        return self._doc_to_tuple(doc)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        query: dict[str, Any] = {}
        if config:
            configurable = config.get("configurable", {})
            if "thread_id" in configurable:
                query["thread_id"] = configurable["thread_id"]
            if "checkpoint_ns" in configurable:
                query["checkpoint_ns"] = configurable["checkpoint_ns"]
        if before:
            before_id = get_checkpoint_id(before)
            if before_id:
                query["checkpoint_id"] = {"$lt": before_id}

        cursor = self.checkpoints_col.find(query).sort("checkpoint_id", DESCENDING)
        count = 0
        for doc in cursor:
            tup = self._doc_to_tuple(doc)
            if filter:
                meta = tup.metadata or {}
                if not all(meta.get(k) == v for k, v in filter.items()):
                    continue
            yield tup
            count += 1
            if limit is not None and count >= limit:
                break

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        configurable = config["configurable"]
        thread_id = configurable["thread_id"]
        checkpoint_ns = configurable.get("checkpoint_ns", "")
        checkpoint_id = checkpoint["id"]
        parent_checkpoint_id = configurable.get("checkpoint_id")

        meta_clean = get_checkpoint_metadata(config, metadata)
        doc = {
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
            "checkpoint_id": checkpoint_id,
            "parent_checkpoint_id": parent_checkpoint_id,
            "checkpoint": self._dump(checkpoint),
            "metadata": self._dump(meta_clean),
            "step": meta_clean.get("step", 0),
            "source": meta_clean.get("source", "loop"),
            "writes_summary": list((meta_clean.get("writes") or {}).keys())
            if isinstance(meta_clean.get("writes"), dict)
            else [],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.checkpoints_col.replace_one(
            {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            },
            doc,
            upsert=True,
        )
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        configurable = config["configurable"]
        thread_id = configurable["thread_id"]
        checkpoint_ns = configurable.get("checkpoint_ns", "")
        checkpoint_id = configurable["checkpoint_id"]

        for idx, (channel, value) in enumerate(writes):
            self.writes_col.replace_one(
                {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                    "task_id": task_id,
                    "idx": idx,
                },
                {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                    "task_id": task_id,
                    "task_path": task_path,
                    "idx": idx,
                    "channel": channel,
                    "value": self._dump(value),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
                upsert=True,
            )

    def delete_thread(self, thread_id: str) -> None:
        self.checkpoints_col.delete_many({"thread_id": thread_id})
        self.writes_col.delete_many({"thread_id": thread_id})

    # Async helpers delegating cleanly for FastAPI async callers
    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self.get_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ):
        for item in self.list(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self.put(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self.put_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        self.delete_thread(thread_id)

    def inspect_thread_checkpoints(self, thread_id: str, limit: int = 30) -> list[dict[str, Any]]:
        """Return a JSON-safe summary of all checkpoints persisted in MongoDB for a thread."""
        docs = list(
            self.checkpoints_col.find(
                {"thread_id": thread_id},
                sort=[("checkpoint_id", DESCENDING)],
                limit=limit,
            )
        )
        summaries: list[dict[str, Any]] = []
        for doc in reversed(docs):
            ckpt = self._load(doc.get("checkpoint")) or {}
            channel_values = ckpt.get("channel_values", {}) if isinstance(ckpt, dict) else {}
            state_keys = sorted(k for k in channel_values.keys() if not k.startswith("__"))
            metadata = self._load(doc.get("metadata")) or {}
            writes = metadata.get("writes") if isinstance(metadata, dict) else {}
            node_names = list(writes.keys()) if isinstance(writes, dict) else doc.get("writes_summary", [])
            summaries.append(
                {
                    "checkpoint_id": doc["checkpoint_id"],
                    "parent_checkpoint_id": doc.get("parent_checkpoint_id"),
                    "step": doc.get("step", metadata.get("step", 0)),
                    "source": doc.get("source", metadata.get("source", "loop")),
                    "nodes": node_names,
                    "state_keys": state_keys,
                    "status": channel_values.get("status", "in_progress"),
                    "created_at": doc.get("created_at"),
                }
            )
        return summaries
