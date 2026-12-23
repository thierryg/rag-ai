"""Admin notifications: bounded event bus and watcher status monitor.

Every notification has the shape::

    {"id": int, "ts": float, "level": "info"|"success"|"warning"|"error",
     "source": str, "title": str, "message": str, "link_app": str}

Producers run in any thread (index jobs, ``RagService`` listeners, HTTP handlers,
the watcher poller); :class:`EventBus` is thread-safe and keeps the last
``capacity`` events in a ring buffer. ``GET /api/v1/admin/events`` streams them as
Server-Sent Events and replays what a client missed through ``Last-Event-ID``.

Standard library only: testable without Starlette.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

from ..metrics import read_watch_status, watch_health

LEVELS = ("info", "success", "warning", "error")
DEFAULT_CAPACITY = 200


class EventBus:
    def __init__(self, capacity: int = DEFAULT_CAPACITY) -> None:
        self._events: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._next = 1
        self._recent: dict[str, float] = {}          # throttle key -> last publication

    def publish(self, level: str, source: str, title: str, message: str = "", *,
                link_app: str = "dashboard", throttle_key: str | None = None,
                throttle_s: float = 0.0) -> dict[str, Any] | None:
        """Record an event; with ``throttle_key``, drop repeats within ``throttle_s`` seconds."""
        if level not in LEVELS:
            level = "info"
        now = time.time()
        with self._lock:
            if throttle_key:
                last = self._recent.get(throttle_key, 0.0)
                if now - last < throttle_s:
                    return None
                self._recent[throttle_key] = now
            event = {"id": self._next, "ts": round(now, 3), "level": level, "source": source,
                     "title": title[:200], "message": message[:2000], "link_app": link_app}
            self._next += 1
            self._events.append(event)
        return event

    def since(self, last_id: int) -> list[dict[str, Any]]:
        """Events newer than ``last_id`` still in the buffer, oldest first."""
        with self._lock:
            return [e for e in self._events if e["id"] > last_id]

    @property
    def last_id(self) -> int:
        with self._lock:
            return self._next - 1


class WatchMonitor:
    """Turn successive watcher status files into notifications.

    The first observation only sets the baseline. Then: watcher up/down
    transitions, per-collection mode changes, new errors, and files indexed by the
    watcher (increase of ``files_indexed``).
    """

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self._seen = False
        self._up = False
        self._modes: dict[str, Any] = {}
        self._indexed: dict[str, int] = {}
        self._errors: dict[str, Any] = {}

    def poll(self, status_file: str, heartbeat_s: float, now: float | None = None) -> None:
        status, _ = read_watch_status(status_file) if status_file else (None, "no status file")
        health = watch_health(status, heartbeat_s, now)
        colls = {n: c for n, c in ((status or {}).get("collections") or {}).items() if isinstance(c, dict)}
        if not self._seen:
            self._seen, self._up = True, health["up"]
            self._remember(colls)
            return
        if health["up"] != self._up:
            if health["up"]:
                self.bus.publish("success", "watcher", "Watcher is up",
                                 "The file watcher heartbeat is fresh again.", link_app="watcher")
            else:
                why = "no status file" if status is None else f"last heartbeat {health['age_s']} s ago"
                self.bus.publish("error", "watcher", "Watcher is down",
                                 f"No fresh heartbeat ({why}): new files are not picked up.", link_app="watcher")
            self._up = health["up"]
        for name, coll in colls.items():
            mode = coll.get("mode")
            if name in self._modes and mode != self._modes[name]:
                level = "warning" if mode in ("poll", "error") else "info"
                self.bus.publish(level, "watcher", f"{name}: watch mode {mode}",
                                 f"Changed from {self._modes[name]} to {mode}."
                                 + (f" {coll.get('last_error')}" if coll.get("last_error") else ""),
                                 link_app="watcher")
            err = coll.get("last_error")
            if err and err != self._errors.get(name) and mode == self._modes.get(name):
                self.bus.publish("error", "watcher", f"{name}: watcher error", str(err), link_app="watcher")
            count = coll.get("files_indexed")
            prev = self._indexed.get(name)
            if isinstance(count, int) and isinstance(prev, int) and count > prev:
                n = count - prev
                self.bus.publish("info", "watcher", f"{name}: {n} file{'s' if n > 1 else ''} indexed",
                                 "Picked up by the file watcher.", link_app="sources")
        self._remember(colls)

    def _remember(self, colls: dict[str, dict[str, Any]]) -> None:
        self._modes = {n: c.get("mode") for n, c in colls.items()}
        self._indexed = {n: c.get("files_indexed") for n, c in colls.items()
                         if isinstance(c.get("files_indexed"), int)}
        self._errors = {n: c.get("last_error") for n, c in colls.items()}


def service_listener(bus: EventBus):
    """``RagService`` listener (§3.1) that reports LLM, reranker and embedding problems."""

    def on_event(event: str, data: dict[str, Any]) -> None:
        if event == "llm_error":
            kind = data.get("kind", "error")
            bus.publish("error", "llm", "LLM request failed",
                        f"Model {data.get('model', '?')}: {kind}.", link_app="models",
                        throttle_key=f"llm:{kind}", throttle_s=30)
        elif event == "rerank_error":
            bus.publish("warning", "rerank", "Reranker unavailable",
                        f"Model {data.get('model', '?')}: {data.get('kind', 'error')}; results kept unranked.",
                        link_app="models", throttle_key="rerank", throttle_s=60)
        elif event == "retrieval" and data.get("fallback") and data.get("reason") != "embeddings_disabled":
            bus.publish("warning", "embeddings", "Vector retrieval fell back to lexical",
                        str(data.get("reason") or "embeddings unavailable"), link_app="models",
                        throttle_key="retrieval-fallback", throttle_s=60)
    return on_event
