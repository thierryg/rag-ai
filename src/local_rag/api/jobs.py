"""Background indexing jobs started from the admin UI.

A single one-thread executor: indexing runs are serialized (the SQLite index
has a single writer). Each job has an id and a queryable state.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

log = logging.getLogger("local_rag.api")

MAX_KEPT = 50


@dataclass
class Job:
    id: str
    collection: str
    path: str
    state: str = "queued"                 # queued, running, done, error
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    report: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JobAlreadyRunning(Exception):
    pass


class IndexJobs:
    def __init__(self, run: Callable[[str, str], Any],
                 on_done: Callable[[Job], None] | None = None,
                 on_start: Callable[[Job], None] | None = None) -> None:
        self._run, self._on_done, self._on_start = run, on_done, on_start
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-rag-index")

    def submit(self, collection: str, path: str) -> Job:
        with self._lock:
            if any(j.collection == collection and j.state in ("queued", "running")
                   for j in self._jobs.values()):
                raise JobAlreadyRunning(f"indexing of {collection!r} is already in progress")
            job = Job(id=secrets.token_hex(8), collection=collection, path=path)
            self._jobs[job.id] = job
            done = [j for j in self._jobs.values() if j.state in ("done", "error")]
            for old in sorted(done, key=lambda j: j.created)[:max(0, len(self._jobs) - MAX_KEPT)]:
                del self._jobs[old.id]
        self._pool.submit(self._execute, job)
        return job

    def _execute(self, job: Job) -> None:
        job.state, job.started = "running", time.time()
        log.info("index_job_start", extra={"fields": {"job": job.id, "collection": job.collection}})
        if self._on_start:
            try:
                self._on_start(job)
            except Exception:
                pass
        try:
            report = self._run(job.collection, job.path)
            job.report = dict(getattr(report, "__dict__", {}) or {}) or None
            job.state = "done"
        except Exception as exc:              # the error is reported in the job state
            job.error, job.state = f"{type(exc).__name__}: {exc}", "error"
        job.finished = time.time()
        log.info("index_job_end", extra={"fields": {"job": job.id, "collection": job.collection,
                                                    "state": job.state,
                                                    "seconds": round(job.finished - job.started, 3)}})
        if self._on_done:
            try:
                self._on_done(job)
            except Exception:
                pass

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
