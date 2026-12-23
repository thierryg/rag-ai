"""Single application facade: the only entry point of the API, webchat, MCP and CLI layers.

Stable contract (docs/architecture/CONTRACTS.md §3). Presentation layers must never
access the index, the LLM or the embeddings directly: they go through ``RagService``,
which enforces ACLs (``Principal``) and emits observation events (§3.1).

Engine:

* ``bm25`` / ``exact``: SQLite FTS5 lexical index (``index.py``);
* ``vector``: OpenAI-compatible embeddings (``embeddings.py``) and exact cosine search
  in the same database (``vectors.py``);
* ``hybrid``: RRF fusion of lexical + vector (``hybrid.py``). When
  ``embeddings.enabled = false``, falls back to lexical only and says so
  (``retrieval`` event with ``fallback``);
* optional reranking (``rerank.py``), falling back to the RRF order when the reranker
  is unavailable (``rerank_error`` event);
* AST chunking of source code at indexing time (``code_chunker.py``).
"""

from __future__ import annotations

import copy
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import __version__
from . import acl
from .config import config_files, load_config, secret
from .embeddings import EmbeddingClient, EmbeddingConfig, EmbeddingError, document_text
from .hybrid import fuse_hits
from .index import IndexError_, IndexReport, LexicalIndex, SearchHit
from .rag import Answer, LLMConfig, LLMError, build_messages, chat, chat_stream
from .rerank import RerankClient, RerankConfig, RerankError
from .vectors import SQLiteVectorStore, VectorError

log = logging.getLogger(__name__)

MODES = ("bm25", "exact", "vector", "hybrid")
TRUNCATION_SUSPECTS = frozenset({2048, 4096, 8192})
RELOAD_CHECK_INTERVAL_S = 2.0       # CONTRACTS.md §2.1: mtime check at most every 2 s


@dataclass(frozen=True)
class Principal:
    """Calling identity. ``groups`` determines the visible collections."""
    name: str
    groups: frozenset[str] = field(default_factory=lambda: frozenset({"public"}))
    admin: bool = False


class AccessDenied(PermissionError):
    pass


class IndexAllError(RuntimeError):
    """At least one collection of ``index_all`` failed; the others were processed."""

    def __init__(self, failures: dict[str, str], reports: dict[str, IndexReport]) -> None:
        super().__init__("indexing failed: " + "; ".join(f"{k}: {v}" for k, v in failures.items()))
        self.failures, self.reports = failures, reports


class RagService:
    def __init__(self, cfg: dict[str, Any] | None = None, *,
                 config_paths: list[Path] | None = None) -> None:
        """``cfg``: effective configuration (default: ``load_config(config_paths)``).

        ``config_paths``: configuration files to re-read on reload (default: the standard
        ``config.config_files()`` when ``cfg`` is not given). When ``cfg`` is given without
        ``config_paths``, a reload keeps ``cfg`` and only re-reads the managed sources file.
        """
        if not cfg:
            config_paths = list(config_paths) if config_paths is not None else config_files()
            cfg = load_config(config_paths)
        self.cfg = cfg
        self._config_paths = list(config_paths) if config_paths is not None else None
        _derive_paths(self.cfg)
        # Snapshot without the admin-managed collections: base of a sources-only reload.
        self._base_cfg = copy.deepcopy(self.cfg)
        self._base_cfg["collections"] = {n: c for n, c in self.cfg.get("collections", {}).items()
                                         if (c or {}).get("managed_by") != "admin"}
        self._reload_lock = threading.Lock()
        self._stamps = self._config_stamps()
        self._next_reload_check = time.monotonic() + RELOAD_CHECK_INTERVAL_S
        self.index = LexicalIndex(Path(self.cfg["paths"]["db"]).expanduser())
        self.vectors = SQLiteVectorStore(self.index.conn, self.index._lock)
        self.started = time.time()
        # Event observers (metrics, audit). Contract: CONTRACTS.md §3.1.
        self.listeners: list[Callable[[str, dict[str, Any]], None]] = []
        self._embedder: EmbeddingClient | None = None
        self._reranker: RerankClient | None = None

    def emit(self, event: str, **data: Any) -> None:
        for fn in list(self.listeners):
            try:
                fn(event, data)
            except Exception:                    # an observer must never break a request
                pass

    def close(self) -> None:
        self.index.close()

    # -- live configuration reload (CONTRACTS.md §2.1) -------------------------
    def _watched_files(self) -> list[Path]:
        files = [Path(self.cfg["paths"]["sources_file"]).expanduser()]
        return files + list(self._config_paths or [])

    def _config_stamps(self) -> tuple[tuple[str, int, int], ...]:
        out = []
        for p in self._watched_files():
            try:
                st = p.stat()
                out.append((str(p), st.st_mtime_ns, st.st_size))
            except OSError:
                out.append((str(p), 0, -1))
        return tuple(out)

    @property
    def config_paths(self) -> list[Path]:
        """Configuration files re-read by ``reload_config`` (empty: managed sources only)."""
        return list(self._config_paths or [])

    @property
    def sources_file(self) -> Path:
        return Path(self.cfg["paths"]["sources_file"]).expanduser()

    def config_changed(self) -> bool:
        """``True`` when the managed sources file or a configuration file changed since
        the last (re)load (mtime and size check, no parsing)."""
        return self._config_stamps() != self._stamps

    def reload_config(self) -> list[str]:
        """Re-read the configuration files used at construction and the managed sources
        file; returns warnings (``sources.validate_file`` and reload problems). On an invalid
        configuration file the current configuration is kept and the error is returned as a
        warning. ``paths.db`` never changes at run time (the index stays open)."""
        from .config import ConfigError
        from .sources import merge_managed, validate_file
        with self._reload_lock:
            stamps = self._config_stamps()
            warnings: list[str] = []
            try:
                if self._config_paths is not None:
                    new = load_config(self._config_paths)
                else:
                    new = copy.deepcopy(self._base_cfg)
                    merge_managed(new)
            except ConfigError as exc:
                self._stamps = stamps            # do not retry the same broken file every 2 s
                return [f"configuration not reloaded: {exc}"]
            db = self.cfg["paths"]["db"]
            if str(Path(new["paths"]["db"]).expanduser()) != str(Path(db).expanduser()) \
                    and self._config_paths is not None:
                warnings.append(f"paths.db changed to {new['paths']['db']}: restart the services to use it")
            new["paths"]["db"] = db
            _derive_paths(new)
            warnings += validate_file(new)
            old = self.cfg
            if new.get("embeddings") != old.get("embeddings"):
                self._embedder = None
            if new.get("rerank") != old.get("rerank"):
                self._reranker = None
            self.cfg = new
            self._stamps = stamps
        added = sorted(set(new.get("collections", {})) - set(old.get("collections", {})))
        removed = sorted(set(old.get("collections", {})) - set(new.get("collections", {})))
        log.info("configuration reloaded (collections added: %s; removed: %s)",
                 ", ".join(added) or "none", ", ".join(removed) or "none")
        for w in warnings:
            log.warning("configuration: %s", w)
        return warnings

    def _maybe_reload(self) -> None:
        """Automatic reload before a public call, checked at most every 2 s."""
        now = time.monotonic()
        if now < self._next_reload_check:
            return
        self._next_reload_check = now + RELOAD_CHECK_INTERVAL_S
        if self.config_changed():
            try:
                self.reload_config()
            except Exception as exc:              # never fail a request because of a reload
                log.warning("configuration reload failed: %s", exc)

    # -- derived configuration ------------------------------------------------
    def llm_config(self) -> LLMConfig:
        llm = self.cfg["llm"]
        return LLMConfig(base_url=llm["base_url"], model=llm["model"], api_key=secret(llm),
                         temperature=float(llm["temperature"]), max_tokens=int(llm["max_tokens"]),
                         timeout=float(llm["timeout_s"]))

    @property
    def embeddings_enabled(self) -> bool:
        return bool(self.cfg.get("embeddings", {}).get("enabled"))

    @property
    def rerank_enabled(self) -> bool:
        return bool(self.cfg.get("rerank", {}).get("enabled"))

    def embedder(self) -> EmbeddingClient:
        if self._embedder is None:
            self._embedder = EmbeddingClient(EmbeddingConfig.from_section(self.cfg.get("embeddings", {})))
        return self._embedder

    def reranker(self) -> RerankClient:
        if self._reranker is None:
            self._reranker = RerankClient(RerankConfig.from_section(self.cfg.get("rerank", {})))
        return self._reranker

    def _retrieval(self, key: str, default: Any) -> Any:
        return self.cfg.get("retrieval", {}).get(key, default)

    # -- ACL --------------------------------------------------------------------
    def local_principal(self, *, admin: bool | None = None) -> Principal:
        """Principal of a local process (CLI, MCP stdio): the operating-system user,
        groups from ``security.users.<name>.groups``, otherwise ``security.default_groups``.
        ``admin=None``: administrator if declared, or if no user is declared at all."""
        name = acl.os_user()
        if admin is None:
            admin = acl.is_admin(self.cfg, name, single_user_admin=True)
        return Principal(name, acl.groups_for(self.cfg, name), bool(admin))

    def allowed_collections(self, principal: Principal) -> set[str]:
        """Visible collections: those whose ``groups`` (config) intersect the principal's.
        A collection missing from the configuration belongs to the ``public`` group."""
        self._maybe_reload()
        names = {c["name"] for c in self.index.collections()}
        return acl.visible(self.cfg, names, principal.groups, principal.admin)

    def _scope(self, principal: Principal, collections: list[str] | None) -> list[str]:
        allowed = self.allowed_collections(principal)
        if collections:
            denied = set(collections) - allowed
            if denied:
                self.emit("access_denied", principal=principal.name, collections=sorted(denied))
                raise AccessDenied(f"collections not allowed: {', '.join(sorted(denied))}")
            return list(dict.fromkeys(collections))
        return sorted(allowed)

    # -- reads ------------------------------------------------------------------
    def collections(self, principal: Principal) -> list[dict[str, Any]]:
        allowed = self.allowed_collections(principal)
        return [c for c in self.index.collections() if c["name"] in allowed]

    def search(self, query: str, *, principal: Principal, collections: list[str] | None = None,
               k: int | None = None, mode: str | None = None,
               languages: list[str] | None = None, rerank: bool | None = None) -> list[SearchHit]:
        """Search in ``bm25``, ``exact``, ``vector`` or ``hybrid`` mode (default: ``retrieval.mode``).

        ``rerank``: ``None`` = per ``rerank.enabled`` (``vector`` and ``hybrid`` modes).
        Raises ``AccessDenied``, ``IndexError_`` (invalid query or mode), ``EmbeddingError``
        or ``VectorError``/``ModelMismatch`` (vector modes)."""
        k = max(1, int(k or self._retrieval("k", 6)))
        mode = (mode or self._retrieval("mode", "hybrid")).lower()
        if mode not in MODES:
            raise IndexError_(f"unknown search mode: {mode} ({', '.join(MODES)})")
        scope = self._scope(principal, collections)
        t0 = time.perf_counter()
        info: dict[str, Any] = {}
        effective = mode
        if mode == "hybrid" and not self.embeddings_enabled:
            effective = "bm25"
            info["fallback"] = "lexical_only"
            info["reason"] = "embeddings_disabled"
            log.info("hybrid mode: embeddings disabled, lexical search only")
        do_rerank = bool(self.rerank_enabled if rerank is None else rerank) and effective in ("hybrid", "vector")
        n_cand = max(k, int(self.cfg.get("rerank", {}).get("candidates", 40))) if do_rerank else k
        if effective in ("bm25", "exact"):
            hits = self._lexical(query, scope, k, effective, languages)
        elif effective == "vector":
            hits = self._vector(query, scope, n_cand, languages)
        else:
            lex = self._lexical(query, scope, int(self._retrieval("lexical_candidates", 40)), "bm25", languages)
            vec = self._vector(query, scope, int(self._retrieval("vector_candidates", 40)), languages)
            hits = fuse_hits(lex, vec, k=int(self._retrieval("rrf_k", 60)), limit=n_cand)
            info["lexical_hits"], info["vector_hits"] = len(lex), len(vec)
        if do_rerank:
            hits, info["reranked"] = self._rerank(query, hits)
        hits = hits[:k]
        self.emit("retrieval", mode=mode, seconds=round(time.perf_counter() - t0, 6), hits=len(hits),
                  collections=scope, effective_mode=effective, **info)
        return hits

    def _lexical(self, query: str, scope: list[str], n: int, mode: str,
                 languages: list[str] | None) -> list[SearchHit]:
        hits: list[SearchHit] = []
        for coll in scope:
            hits += self.index.search(query, collection=coll, limit=n, mode=mode, languages=languages)
        return sorted(hits, key=lambda h: h.score, reverse=True)[:n]

    def _vector(self, query: str, scope: list[str], n: int, languages: list[str] | None) -> list[SearchHit]:
        if not self.embeddings_enabled:
            raise EmbeddingError("vector mode requested but embeddings.enabled = false", "disabled")
        emb = self.embedder()
        indexed = [c for c in scope if self.vectors.collection_model(c)]
        if not indexed:
            return []
        qv = emb.embed_query(query)
        # Oversample when a language filter is applied after the search.
        scored = self.vectors.search(qv, indexed, n * 4 if languages else n, model=emb.model)
        return self.index.hits_for_chunks(scored, languages)[:n]

    def _rerank(self, query: str, hits: list[SearchHit]) -> tuple[list[SearchHit], bool]:
        if len(hits) < 2:
            return hits, False
        rr = self.reranker()
        docs = [document_text(h.path, h.heading, self.index.chunk_text_for(h)) for h in hits]
        try:
            order = rr.rerank(query, docs)
        except RerankError as exc:
            log.warning("reranker unavailable, keeping RRF order: %s", exc)
            self.emit("rerank_error", model=rr.cfg.model, kind=exc.kind)
            return hits, False
        seen = {i for i, _ in order}
        out = [replace(hits[i], score=round(s, 6)) for i, s in order]
        out += [h for i, h in enumerate(hits) if i not in seen]     # partial top_n: the rest stays at the tail
        return out, True

    def read_lines(self, collection: str, path: str, start: int, end: int, *, principal: Principal) -> str:
        self._scope(principal, [collection])
        return self.index.read_lines(collection, path, start, end)

    def metadata(self, collection: str, path: str, *, principal: Principal) -> dict[str, Any]:
        self._scope(principal, [collection])
        return self.index.metadata(collection, path)

    # -- generation -------------------------------------------------------------
    def _llm_done(self, cfg: LLMConfig, seconds: float, usage: dict[str, Any]) -> None:
        pt, ct = usage.get("prompt_tokens"), usage.get("completion_tokens")
        self.emit("llm", model=cfg.model, seconds=round(seconds, 3),
                  prompt_tokens=int(pt or 0), completion_tokens=int(ct or 0))
        window = int(self.cfg["llm"].get("context_window", 0) or 0)
        if pt and (pt in TRUNCATION_SUSPECTS or (window and pt >= window)):
            log.warning("prompt_tokens = %s: context probably truncated by the LLM server", pt)
            self.emit("truncation_suspected", model=cfg.model, prompt_tokens=int(pt))

    def _retrieve_for_answer(self, question: str, principal: Principal, collections: list[str] | None,
                             k: int | None) -> list[SearchHit]:
        hits = self.search(question, principal=principal, collections=collections, k=k)
        if not hits:
            self.emit("no_sources", question_chars=len(question))
        return hits

    def ask(self, question: str, *, principal: Principal, collections: list[str] | None = None,
            k: int | None = None) -> Answer:
        hits = self._retrieve_for_answer(question, principal, collections, k)
        cfg = self.llm_config()
        t0 = time.perf_counter()
        try:
            text, usage = chat(cfg, build_messages(question, hits, self.index))
        except LLMError as exc:
            self.emit("llm_error", model=cfg.model, kind=exc.kind)
            raise
        seconds = time.perf_counter() - t0
        self._llm_done(cfg, seconds, usage)
        return Answer(text, hits, cfg.model, round(seconds, 3), usage)

    def ask_stream(self, question: str, *, principal: Principal, collections: list[str] | None = None,
                   k: int | None = None) -> Iterator[dict[str, Any]]:
        """Events: ``{"type":"sources","sources":[...]}``, ``{"type":"delta","text":...}``,
        then ``{"type":"done","model":...,"latency_s":...}`` (plus ``usage`` when the server
        provides it). LLM errors are raised (LLMError)."""
        hits = self._retrieve_for_answer(question, principal, collections, k)
        yield {"type": "sources", "sources": [hit_to_dict(h) for h in hits]}
        cfg, t0 = self.llm_config(), time.perf_counter()
        usage: dict[str, int] = {}
        try:
            for delta in chat_stream(cfg, build_messages(question, hits, self.index), usage):
                yield {"type": "delta", "text": delta}
        except LLMError as exc:
            self.emit("llm_error", model=cfg.model, kind=exc.kind)
            raise
        seconds = time.perf_counter() - t0
        self._llm_done(cfg, seconds, usage)
        done: dict[str, Any] = {"type": "done", "model": cfg.model, "latency_s": round(seconds, 3)}
        if usage:
            done["usage"] = usage
            for key in ("prompt_tokens", "completion_tokens"):
                if key in usage:
                    done[key] = int(usage[key])
        yield done

    # -- administration ---------------------------------------------------------
    def _chunker(self):
        from .code_chunker import make_chunker
        return make_chunker(self.cfg.get("retrieval", {}))

    def index_collection(self, collection: str, path: str | Path, *, principal: Principal,
                         reembed: bool = False, trigger: str = "manual") -> IndexReport:
        """Incremental indexing, then computation of missing embeddings if ``embeddings.enabled``.
        ``reembed``: delete the collection's vectors and recompute them (model change).
        ``trigger``: carried by the ``index`` event (``manual``, ``schedule``, ``watch``, ``api``)."""
        if not principal.admin:
            self.emit("access_denied", principal=principal.name, collections=[collection])
            raise AccessDenied("indexing is restricted to administrators")
        self._maybe_reload()
        t0 = time.perf_counter()
        conf = (self.cfg.get("collections") or {}).get(collection) or {}
        try:
            report = self.index.index_directory(Path(path).expanduser(), collection, chunker=self._chunker(),
                                                include=conf.get("include") or None,
                                                exclude=conf.get("exclude") or None)
            report.embedded = 0                   # type: ignore[attr-defined]
            if self.embeddings_enabled:
                report.embedded = self._embed_collection(collection, reembed=reembed)  # type: ignore
        except Exception:
            self._emit_index(collection, t0, ok=False, trigger=trigger)
            raise
        self._emit_index(collection, t0, ok=True, report=report, trigger=trigger)
        return report

    def index_paths(self, collection: str, paths: list[str | Path], *, principal: Principal) -> IndexReport:
        """Reindex only ``paths`` of a collection (created, modified, moved or deleted files
        and directories), with the rules of a full run; then compute missing embeddings.
        Used by the watcher; the ``index`` event carries ``trigger="watch"``."""
        if not principal.admin:
            self.emit("access_denied", principal=principal.name, collections=[collection])
            raise AccessDenied("indexing is restricted to administrators")
        self._maybe_reload()
        conf = (self.cfg.get("collections") or {}).get(collection) or {}
        root = Path(conf["path"]).expanduser() if conf.get("path") else self.index.collection_root(collection)
        t0 = time.perf_counter()
        try:
            report = self.index.index_paths(root, collection, [Path(p) for p in paths], chunker=self._chunker(),
                                            include=conf.get("include") or None,
                                            exclude=conf.get("exclude") or None)
            report.embedded = 0                   # type: ignore[attr-defined]
            if self.embeddings_enabled and (report.indexed or report.deleted):
                report.embedded = self._embed_collection(collection, reembed=False)  # type: ignore
        except Exception:
            self._emit_index(collection, t0, ok=False, trigger="watch")
            raise
        self._emit_index(collection, t0, ok=True, report=report, trigger="watch")
        return report

    def _emit_index(self, collection: str, t0: float, *, ok: bool, report: IndexReport | None = None,
                    trigger: str = "manual") -> None:
        totals = next((c for c in self.index.collections() if c["name"] == collection), {})
        extra = {"indexed": report.indexed, "deleted": report.deleted,
                 "embedded": getattr(report, "embedded", 0)} if report else {}
        self.emit("index", collection=collection, seconds=round(time.perf_counter() - t0, 3),
                  files=int(totals.get("files", 0) or 0), chunks=int(totals.get("chunks", 0) or 0),
                  ok=ok, trigger=trigger, **extra)

    def _embed_collection(self, collection: str, *, reembed: bool) -> int:
        """Compute vectors for chunks that have none (new or modified)."""
        emb = self.embedder()
        if reembed:
            self.vectors.reset(collection)
        stored = self.vectors.collection_model(collection)
        if stored:                               # refuse to mix two models, before any computation
            self.vectors.check_model(collection, emb.model, stored[1] if stored[0] == emb.model else 0)
        total, batch = 0, max(1, emb.cfg.batch_size) * 8
        while True:
            todo = self.vectors.pending(collection, limit=batch)
            if not todo:
                break
            vecs = emb.embed_documents([document_text(p, h, c) for _, p, h, c in todo])
            n = self.vectors.put(collection, emb.model, [(row[0], v) for row, v in zip(todo, vecs)])
            total += n
            if n == 0:                           # chunks vanished during computation: avoid looping
                break
        return total

    def index_all(self, principal: Principal, *, reembed: bool = False) -> dict[str, IndexReport]:
        """Reindex every ``collections.<name>.path`` of the configuration.
        Processes each collection even if another fails; raises ``IndexAllError`` at the end
        if at least one failed (non-zero exit code for the systemd timer)."""
        if not principal.admin:
            raise AccessDenied("indexing is restricted to administrators")
        self._maybe_reload()
        reports: dict[str, IndexReport] = {}
        failures: dict[str, str] = {}
        for name, conf in sorted((self.cfg.get("collections") or {}).items()):
            path = (conf or {}).get("path")
            if not path:
                failures[name] = "collections.<name>.path missing"
                continue
            try:
                reports[name] = self.index_collection(name, path, principal=principal, reembed=reembed)
            except (OSError, IndexError_, EmbeddingError, VectorError, ValueError) as exc:
                log.error("indexing %s failed: %s", name, exc)
                failures[name] = str(exc)
        if failures:
            raise IndexAllError(failures, reports)
        return reports

    def remove_collection(self, collection: str, *, principal: Principal) -> None:
        if not principal.admin:
            raise AccessDenied("removal is restricted to administrators")
        self.index.collection_root(collection)          # raises if unknown
        self.index.remove_collection(collection)

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "uptime_s": round(time.time() - self.started, 1),
                "collections": len(self.index.collections())}

    def status(self) -> dict[str, Any]:
        """Detailed engine status, without any network call: schema, vectors, modes, grammars."""
        self._maybe_reload()
        from .code_chunker import cached_grammars
        from .vectors import numpy_available
        r = self.cfg.get("retrieval", {})
        emb, rr = self.cfg.get("embeddings", {}), self.cfg.get("rerank", {})
        return {
            **self.health(),
            "db": str(self.index.db_path), "schema_version": self.index.schema_version,
            "retrieval": {"mode": r.get("mode", "hybrid"), "k": r.get("k", 6),
                          "code_chunker": r.get("code_chunker", "ast")},
            "embeddings": {"enabled": bool(emb.get("enabled")), "model": emb.get("model"),
                           "base_url": emb.get("base_url")},
            "rerank": {"enabled": bool(rr.get("enabled")), "model": rr.get("model"),
                       "base_url": rr.get("base_url")},
            "vector_backend": "numpy" if numpy_available() else "stdlib",
            "vectors": self.vectors.stats(),
            "grammars": cached_grammars(str(r.get("code_grammar_dir", "") or "")),
        }


def _derive_paths(cfg: dict[str, Any]) -> None:
    """Fill ``paths.sources_file`` and ``watch.status_file`` next to the index when empty
    (``load_config`` does it; a configuration built from ``DEFAULTS`` may not)."""
    paths = cfg.setdefault("paths", {})
    db_dir = Path(os.path.expanduser(paths.get("db") or ".")).parent
    if not paths.get("sources_file"):
        paths["sources_file"] = str(db_dir / "sources.toml")
    watch = cfg.setdefault("watch", {})
    if not watch.get("status_file"):
        watch["status_file"] = str(db_dir / "watch-status.json")


def hit_to_dict(h: SearchHit) -> dict[str, Any]:
    return {"citation": h.citation, "collection": h.collection, "path": h.path,
            "start_line": h.start_line, "end_line": h.end_line, "heading": h.heading,
            "language": h.language, "score": round(h.score, 4), "snippet": h.snippet}
