"""Prometheus metrics with the standard library only (text exposition format 0.0.4).

No dependency on ``prometheus_client``: thread-safe counters, gauges and
histograms rendered in the text format. Names and labels are frozen by the
contract (docs/architecture/CONTRACTS.md §5) and consumed by the Monitoring lot.

Two sources feed the metrics:

* ``RagService`` events (§3.1), through :meth:`Metrics.on_event`, registered
  in ``service.listeners``;
* the HTTP layer, through :meth:`Metrics.observe_http`.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Iterable
from typing import Any

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

# prometheus_client default buckets (seconds): suited to HTTP requests.
HTTP_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
# Retrieval is fast; local LLM generation can take several minutes.
RETRIEVAL_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
LLM_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0)


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _fmt(value: float) -> str:
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    if math.isnan(value):
        return "NaN"
    if float(value).is_integer() and abs(value) < 1e15:
        return f"{int(value)}"
    return repr(float(value))


def _labels(names: tuple[str, ...], values: tuple[str, ...], extra: str = "") -> str:
    parts = [f'{n}="{_escape(v)}"' for n, v in zip(names, values)]
    if extra:
        parts.append(extra)
    return "{" + ",".join(parts) + "}" if parts else ""


class _Metric:
    kind = ""

    def __init__(self, name: str, help_: str, labelnames: Iterable[str] = ()) -> None:
        self.name, self.help, self.labelnames = name, help_, tuple(labelnames)
        self._lock = threading.Lock()

    def _key(self, labels: dict[str, Any]) -> tuple[str, ...]:
        if set(labels) != set(self.labelnames):
            raise ValueError(f"{self.name}: expected labels {self.labelnames}, got {tuple(labels)}")
        return tuple(str(labels[n]) for n in self.labelnames)

    def header(self) -> list[str]:
        return [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} {self.kind}"]


class Counter(_Metric):
    kind = "counter"

    def __init__(self, name: str, help_: str, labelnames: Iterable[str] = ()) -> None:
        super().__init__(name, help_, labelnames)
        self._values: dict[tuple[str, ...], float] = {} if self.labelnames else {(): 0.0}

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        if amount < 0:
            raise ValueError("a counter never decreases")
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def value(self, **labels: Any) -> float:
        with self._lock:
            return self._values.get(self._key(labels), 0.0)

    def render(self) -> list[str]:
        with self._lock:
            items = sorted(self._values.items())
        return self.header() + [f"{self.name}{_labels(self.labelnames, k)} {_fmt(v)}" for k, v in items]


class Gauge(Counter):
    kind = "gauge"

    def set(self, value: float, **labels: Any) -> None:
        key = self._key(labels)
        with self._lock:
            self._values[key] = float(value)

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def replace_all(self, values: dict[tuple[str, ...], float]) -> None:
        """Atomically replace every series (removed collections included)."""
        with self._lock:
            self._values = dict(values)


class Histogram(_Metric):
    kind = "histogram"

    def __init__(self, name: str, help_: str, labelnames: Iterable[str] = (),
                 buckets: Iterable[float] = HTTP_BUCKETS) -> None:
        super().__init__(name, help_, labelnames)
        self.buckets = tuple(sorted(float(b) for b in buckets))
        # key -> (count per bucket, sum, total)
        self._series: dict[tuple[str, ...], tuple[list[int], float, int]] = {}

    def observe(self, value: float, **labels: Any) -> None:
        key = self._key(labels)
        value = float(value)
        with self._lock:
            counts, total, n = self._series.get(key) or ([0] * len(self.buckets), 0.0, 0)
            for i, bound in enumerate(self.buckets):
                if value <= bound:
                    counts[i] += 1
            self._series[key] = (counts, total + value, n + 1)

    def count(self, **labels: Any) -> int:
        with self._lock:
            series = self._series.get(self._key(labels))
        return series[2] if series else 0

    def render(self) -> list[str]:
        with self._lock:
            items = sorted((k, (list(c), s, n)) for k, (c, s, n) in self._series.items())
        out = self.header()
        for key, (counts, total, n) in items:
            for bound, c in zip(self.buckets, counts):
                le = 'le="' + _fmt(bound) + '"'
                out.append(f"{self.name}_bucket{_labels(self.labelnames, key, le)} {c}")
            inf = 'le="+Inf"'
            out.append(f"{self.name}_bucket{_labels(self.labelnames, key, inf)} {n}")
            out.append(f"{self.name}_sum{_labels(self.labelnames, key)} {_fmt(total)}")
            out.append(f"{self.name}_count{_labels(self.labelnames, key)} {n}")
        return out


class Metrics:
    """Registry of the §5 contract metrics, subscribed to the §3.1 events."""

    def __init__(self, version: str) -> None:
        self.build_info = Gauge("local_rag_build_info", "Running local-rag version.",
                                ("version",))
        self.build_info.set(1, version=version)
        self.http_requests = Counter("local_rag_http_requests_total", "HTTP requests handled.",
                                     ("route", "method", "status"))
        self.http_duration = Histogram("local_rag_http_request_duration_seconds",
                                       "HTTP request duration, response body included.", ("route",))
        self.retrieval_duration = Histogram("local_rag_retrieval_duration_seconds",
                                            "Retrieval duration.", ("mode",), RETRIEVAL_BUCKETS)
        self.llm_duration = Histogram("local_rag_llm_request_duration_seconds",
                                      "LLM server call duration.", ("model",), LLM_BUCKETS)
        self.llm_errors = Counter("local_rag_llm_errors_total", "LLM server call errors.",
                                  ("model", "kind"))
        self.llm_tokens = Counter("local_rag_llm_tokens_total", "Tokens consumed, as reported by the LLM server.",
                                  ("model", "type"))
        self.truncation = Counter("local_rag_context_truncation_suspected_total",
                                  "Answers whose prompt looks truncated by the LLM server.", ("model",))
        self.no_sources = Counter("local_rag_answers_without_sources_total",
                                  "Questions answered without any retrieved source.")
        self.index_chunks = Gauge("local_rag_index_chunks", "Indexed chunks per collection.", ("collection",))
        self.index_files = Gauge("local_rag_index_files", "Indexed files per collection.", ("collection",))
        self.index_last_success = Gauge("local_rag_index_last_success_timestamp_seconds",
                                        "Unix timestamp of the last successful indexing run.", ("collection",))
        self._all: list[_Metric] = [
            self.build_info, self.http_requests, self.http_duration, self.retrieval_duration,
            self.llm_duration, self.llm_errors, self.llm_tokens, self.truncation, self.no_sources,
            self.index_chunks, self.index_files, self.index_last_success]

    # -- RagService events (§3.1) ----------------------------------------
    def on_event(self, event: str, data: dict[str, Any]) -> None:
        if event == "retrieval":
            self.retrieval_duration.observe(float(data.get("seconds", 0.0)), mode=data.get("mode", ""))
        elif event == "llm":
            model = data.get("model", "")
            self.llm_duration.observe(float(data.get("seconds", 0.0)), model=model)
            for kind in ("prompt", "completion"):
                tokens = data.get(f"{kind}_tokens")
                if isinstance(tokens, (int, float)) and tokens > 0:
                    self.llm_tokens.inc(tokens, model=model, type=kind)
        elif event == "llm_error":
            self.llm_errors.inc(model=data.get("model", ""), kind=data.get("kind", ""))
        elif event == "truncation_suspected":
            self.truncation.inc(model=data.get("model", ""))
        elif event == "no_sources":
            self.no_sources.inc()
        elif event == "index":
            coll = str(data.get("collection", ""))
            if data.get("ok"):
                self.index_last_success.set(time.time(), collection=coll)
            for gauge, key in ((self.index_files, "files"), (self.index_chunks, "chunks")):
                if isinstance(data.get(key), (int, float)):
                    gauge.set(data[key], collection=coll)

    def attach(self, service: Any) -> None:
        """Subscribe the registry to the events of a ``RagService``."""
        service.listeners.append(self.on_event)

    # -- HTTP layer ---------------------------------------------------------------
    def observe_http(self, route: str, method: str, status: int, seconds: float) -> None:
        self.http_requests.inc(route=route, method=method, status=str(status))
        self.http_duration.observe(seconds, route=route)

    def set_collections(self, collections: Iterable[dict[str, Any]]) -> None:
        """Current index state (re-read at every scrape): files and chunks per collection."""
        files, chunks = {}, {}
        for c in collections:
            key = (str(c.get("name", "")),)
            files[key], chunks[key] = float(c.get("files", 0) or 0), float(c.get("chunks", 0) or 0)
        self.index_files.replace_all(files)
        self.index_chunks.replace_all(chunks)

    # -- exposition ----------------------------------------------------------------
    def render(self) -> str:
        lines: list[str] = []
        for metric in self._all:
            lines += metric.render()
        return "\n".join(lines) + "\n"
