"""Thread-safe event bus that streams live workflow events over SSE and persists them to MongoDB."""

from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timezone
from typing import Any

from backend.db import get_db


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def fmt_inr(amount: float | int, decimals: int = 0) -> str:
    """Format a number in Indian Rupee (INR) style, e.g. 1234567 -> '₹12,34,567'."""
    val = float(amount or 0)
    sign = "-" if val < 0 else ""
    val = abs(val)
    formatted = f"{val:.{decimals}f}"
    int_part, _, frac_part = formatted.partition(".")
    if len(int_part) > 3:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        int_part = ",".join(reversed(groups)) + "," + last3
    if decimals > 0:
        return f"{sign}₹{int_part}.{frac_part}"
    return f"{sign}₹{int_part}"


class WorkflowEventBus:
    """Broadcasts granular workflow events to an asyncio.Queue and logs to MongoDB."""

    def __init__(self, workflow_id: str, thread_id: str, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self.workflow_id = workflow_id
        self.thread_id = thread_id
        self._loop = loop
        self._queue: asyncio.Queue[dict[str, Any]] | None = asyncio.Queue() if loop else None
        self._seq = 0
        self._lock = threading.Lock()
        self.events: list[dict[str, Any]] = []

    def emit(
        self,
        event_type: str,
        *,
        node: str | None = None,
        status: str | None = None,
        message: str = "",
        data: dict[str, Any] | None = None,
        duration_ms: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            event: dict[str, Any] = {
                "workflow_id": self.workflow_id,
                "thread_id": self.thread_id,
                "seq": self._seq,
                "timestamp": utc_now_iso(),
                "type": event_type,
                "node": node,
                "status": status,
                "message": message,
                "duration_ms": round(duration_ms, 1) if duration_ms is not None else None,
                "data": _json_safe(data or {}),
            }
            self.events.append(event)

        # Persist event immediately in MongoDB for replay & auditability
        try:
            db = get_db()
            db.workflow_events.insert_one(dict(event))
        except Exception:
            pass

        # Push non-blockingly into SSE queue
        if self._loop and self._queue is not None:
            try:
                self._loop.call_soon_threadsafe(self._queue.put_nowait, event)
            except Exception:
                pass
        return event

    def close(self) -> None:
        if self._loop and self._queue is not None:
            try:
                self._loop.call_soon_threadsafe(self._queue.put_nowait, {"type": "__EOF__"})
            except Exception:
                pass

    async def stream(self):
        if self._queue is None:
            return
        while True:
            item = await self._queue.get()
            if item.get("type") == "__EOF__":
                break
            yield item


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items() if k != "_id"}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


# Thread-local registry so sync LangGraph nodes running inside a worker thread can emit live events
_tls = threading.local()


def set_current_bus(bus: WorkflowEventBus | None) -> None:
    _tls.bus = bus


def get_current_bus() -> WorkflowEventBus | None:
    return getattr(_tls, "bus", None)
