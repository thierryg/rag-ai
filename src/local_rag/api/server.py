"""HTTP API, webchat, admin UI and ``/metrics`` (Starlette + uvicorn).

Contract: docs/architecture/CONTRACTS.md §4 (network) and §5 (routes, metrics).
Every operation goes through :class:`local_rag.service.RagService`; this module
never touches the index or the LLM directly, except the ``GET {base_url}/models``
probe used by ``/readyz`` and the admin status, which performs no inference.

Usage::

    local-rag serve [--host 127.0.0.1] [--port 8780] [--config path.toml]

Security (details in docs/chapters/20-api-webchat-admin.md): refuses to start
off loopback without a token, constant-time Bearer comparison, separate admin
token, ``Host``/``Origin`` checks against DNS rebinding, bounded request size,
per-IP rate limiting, strict CSP, JSON logs without tokens or questions.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets as _secrets
import sys
import time
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from starlette.applications import Starlette
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Match, Mount, Route
from starlette.staticfiles import StaticFiles

from .. import __version__
from ..config import ConfigError, config_files, load_config, secret
from ..metrics import CONTENT_TYPE as METRICS_CONTENT_TYPE
from ..metrics import Metrics
from ..service import AccessDenied, Principal, RagService, hit_to_dict
from . import config_admin
from .jobs import IndexJobs, Job, JobAlreadyRunning
from .security import (SECURITY_HEADERS, RateLimiter, TokenRegistry, allowed_hosts, allowed_origin_set,
                       is_loopback_client, is_loopback_host)

try:                                            # engine exceptions, imported for their type only
    from ..rag import LLMError
except ImportError:                             # pragma: no cover
    class LLMError(RuntimeError):               # type: ignore[no-redef]
        pass
try:
    from ..index import IndexError_
except ImportError:                             # pragma: no cover
    class IndexError_(Exception):               # type: ignore[no-redef]
        pass
from ..embeddings import EmbeddingError
from ..vectors import ModelMismatch, VectorError

log = logging.getLogger("local_rag.api")
STATIC = Path(__file__).resolve().parent / "static"

DEFAULT_MAX_BODY = 1024 * 1024                  # api.max_body_bytes
DEFAULT_RATE = 120                              # api.rate_limit_per_minute (0 = disabled)
MAX_QUESTION_CHARS = 8000
SEARCH_MODES = ("bm25", "exact", "vector", "hybrid")
MODEL_PREFIX = "local-rag"


# ----------------------------------------------------------------------------- errors


class ApiError(Exception):
    """Error returned to the client in the uniform JSON format (OpenAI-compatible)."""

    def __init__(self, status: int, code: str, message: str, *, headers: dict[str, str] | None = None,
                 details: Any = None) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.headers, self.details = status, code, message, headers, details


_TYPES = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
          404: "not_found_error", 409: "conflict_error", 413: "invalid_request_error",
          422: "invalid_request_error", 429: "rate_limit_error"}


def error_body(status: int, code: str, message: str, details: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"message": message, "type": _TYPES.get(status, "api_error"),
                           "code": code, "status": status}
    if details is not None:
        err["details"] = details
    return {"error": err}


def error_response(status: int, code: str, message: str, headers: dict[str, str] | None = None,
                   details: Any = None) -> JSONResponse:
    return JSONResponse(error_body(status, code, message, details), status_code=status, headers=headers)


async def _send_error(send, status: int, code: str, message: str,
                      extra_headers: list[tuple[bytes, bytes]] = ()) -> None:
    body = json.dumps(error_body(status, code, message), ensure_ascii=False).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode()), *extra_headers]})
    await send({"type": "http.response.body", "body": body})


# ----------------------------------------------------------------------------- logging


class JsonFormatter(logging.Formatter):
    """One JSON line per event (journald). Fields come from ``extra={"fields": ...}``."""

    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": round(record.created, 3), "level": record.levelname.lower(),
               "logger": record.name, "event": record.getMessage()}
        out.update(getattr(record, "fields", {}) or {})
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info).splitlines()[-1]
        return json.dumps(out, ensure_ascii=False, default=str)


def _redact_url(url: str) -> str:
    """Strip ``user:pass@`` credentials from a URL before display."""
    parts = urlsplit(url)
    if parts.username or parts.password:
        host = parts.hostname or ""
        netloc = host + (f":{parts.port}" if parts.port else "")
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    return url


# ----------------------------------------------------------------------------- context


@dataclass
class Ctx:
    service: Any
    cfg: dict[str, Any]
    tokens: TokenRegistry
    metrics: Metrics
    hosts: set[str]
    origins: set[str]
    limiter: RateLimiter
    max_body: int
    config_path: Path | None
    log_questions: bool
    jobs: IndexJobs | None = None
    routes: list = field(default_factory=list)
    started: float = field(default_factory=time.time)

    @property
    def admin_principal(self) -> Principal:
        return Principal("admin", frozenset(self.cfg["security"].get("default_groups") or ["public"]),
                         admin=True)


def _ctx(request: Request) -> Ctx:
    return request.app.state.ctx


def principal_for(request: Request, *, admin: bool = False) -> Principal:
    """Authenticate the request. 401 without a valid token, 403 if the token lacks the required role."""
    ctx = _ctx(request)
    found = ctx.tokens.resolve(request.headers.get("authorization"))
    challenge = {"WWW-Authenticate": 'Bearer realm="local-rag"'}
    if admin:
        if not ctx.tokens.admin_enabled:
            raise ApiError(403, "admin_disabled", "administration disabled: set the variable "
                           f"{ctx.cfg['api'].get('admin_token_env', 'LOCAL_RAG_ADMIN_TOKEN')}")
        if found is None:
            raise ApiError(401, "unauthorized", "admin token required", headers=challenge)
        if not found.admin:
            raise ApiError(403, "forbidden", "this token has no admin rights")
        return found
    if found is not None:
        return found
    if request.headers.get("authorization") or ctx.tokens.api_required:
        raise ApiError(401, "unauthorized", "missing or invalid Bearer token", headers=challenge)
    return ctx.tokens.anonymous


async def read_json(request: Request) -> dict[str, Any]:
    raw = await read_body(request)
    if not raw:
        raise ApiError(400, "invalid_json", "JSON body expected")
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ApiError(400, "invalid_json", f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ApiError(400, "invalid_json", "a JSON object is expected")
    return data


async def read_body(request: Request) -> bytes:
    limit, chunks, size = _ctx(request).max_body, [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise ApiError(413, "payload_too_large", f"request limited to {limit} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def _str_list(value: Any, name: str) -> list[str] | None:
    if value is None or value == []:
        return None
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(x, str) and x for x in value) or len(value) > 64:
        raise ApiError(400, "invalid_parameter", f"'{name}' must be a list of collection names")
    return value


def _int(value: Any, name: str, lo: int, hi: int) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ApiError(400, "invalid_parameter", f"'{name}' must be an integer between {lo} and {hi}")
    return value


def _text(value: Any, name: str, limit: int = MAX_QUESTION_CHARS) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ApiError(400, "invalid_parameter", f"'{name}' is required (non-empty string)")
    if len(value) > limit:
        raise ApiError(400, "invalid_parameter", f"'{name}' is limited to {limit} characters")
    return value.strip()


async def call(fn, *args, **kwargs):
    """Run a blocking facade call in the thread pool and translate its errors."""
    try:
        return await run_in_threadpool(fn, *args, **kwargs)
    except AccessDenied as exc:
        raise ApiError(403, "access_denied", str(exc)) from exc
    except IndexError_ as exc:
        raise ApiError(404, "not_found", str(exc)) from exc
    except FileNotFoundError as exc:
        raise ApiError(404, "not_found", "file not found") from exc
    except LLMError as exc:
        raise ApiError(502, "llm_unavailable", str(exc)) from exc
    except EmbeddingError as exc:
        raise ApiError(503, "embeddings_unavailable", str(exc)) from exc
    except ModelMismatch as exc:
        raise ApiError(409, "embedding_model_mismatch", str(exc)) from exc
    except VectorError as exc:
        raise ApiError(503, "vector_store_error", str(exc)) from exc


def _log_question(ctx: Ctx, question: str) -> dict[str, Any]:
    fields: dict[str, Any] = {"question_chars": len(question)}
    if ctx.log_questions:
        fields["question"] = question[:200]
    return fields


# ----------------------------------------------------------------------------- sonde LLM


def probe_models(base_url: str, api_key: str | None, timeout: float = 3.0) -> dict[str, Any]:
    """``GET {base_url}/models``: server reachability and exposed models (no inference)."""
    req = urllib.request.Request(base_url.rstrip("/") + "/models", headers={"Accept": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read(2 * 1024 * 1024) or b"{}")
        models = sorted(str(m.get("id")) for m in data.get("data", []) if isinstance(m, dict) and m.get("id"))
        return {"reachable": True, "models": models, "latency_s": round(time.perf_counter() - t0, 3)}
    except urllib.error.HTTPError as exc:
        return {"reachable": False, "models": [], "error": f"HTTP {exc.code}"}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        return {"reachable": False, "models": [], "error": f"unreachable: {reason}"}
    except (ValueError, AttributeError) as exc:
        return {"reachable": False, "models": [], "error": f"non-compliant response: {exc}"}


# ----------------------------------------------------------------------------- health


async def healthz(request: Request) -> Response:
    return JSONResponse({"status": "ok", "version": __version__})


async def readyz(request: Request) -> Response:
    ctx = _ctx(request)
    checks: dict[str, Any] = {}
    try:
        await run_in_threadpool(ctx.service.health)
        checks["index"] = True
    except Exception:
        checks["index"] = False
    llm = ctx.cfg["llm"]
    probe = await run_in_threadpool(probe_models, llm["base_url"], secret(llm))
    checks["llm"] = probe["reachable"]
    ready = all(checks.values())
    return JSONResponse({"status": "ready" if ready else "not_ready", "checks": checks},
                        status_code=200 if ready else 503)


async def metrics_endpoint(request: Request) -> Response:
    ctx = _ctx(request)
    client = request.client.host if request.client else None
    if not is_loopback_client(client, dict(request.headers)):
        found = ctx.tokens.resolve(request.headers.get("authorization"))
        if found is None:
            raise ApiError(401, "unauthorized", "Bearer token required outside loopback",
                           headers={"WWW-Authenticate": 'Bearer realm="local-rag"'})
    try:
        cols = await run_in_threadpool(ctx.service.collections, ctx.admin_principal)
        ctx.metrics.set_collections(cols)
    except Exception:
        log.warning("metrics_collections_failed")
    return PlainTextResponse(ctx.metrics.render(), media_type=METRICS_CONTENT_TYPE)


# ----------------------------------------------------------------------------- API v1


async def api_collections(request: Request) -> Response:
    p = principal_for(request)
    cols = await call(_ctx(request).service.collections, p)
    return JSONResponse({"collections": cols})


async def api_search(request: Request) -> Response:
    p = principal_for(request)
    body = await read_json(request)
    query = _text(body.get("query"), "query")
    mode = body.get("mode")
    if mode is not None and mode not in SEARCH_MODES:
        raise ApiError(400, "invalid_parameter", f"'mode' must be one of {', '.join(SEARCH_MODES)}")
    hits = await call(_ctx(request).service.search, query, principal=p,
                      collections=_str_list(body.get("collections"), "collections"),
                      k=_int(body.get("k"), "k", 1, 50), mode=mode)
    return JSONResponse({"hits": [hit_to_dict(h) for h in hits]})


def _sse(event: str, data: Any) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


async def _prime(iterator: Iterator[Any]) -> tuple[Any, bool]:
    """First item of a sync generator (ACL errors surface before anything is sent)."""
    sentinel = object()
    first = await call(next, iterator, sentinel)
    return first, first is sentinel


async def api_ask(request: Request) -> Response:
    ctx = _ctx(request)
    p = principal_for(request)
    body = await read_json(request)
    question = _text(body.get("question"), "question")
    collections = _str_list(body.get("collections"), "collections")
    k = _int(body.get("k"), "k", 1, 50)
    log.info("ask", extra={"fields": {"principal": p.name, "stream": bool(body.get("stream")),
                                      **_log_question(ctx, question)}})
    if not body.get("stream"):
        ans = await call(ctx.service.ask, question, principal=p, collections=collections, k=k)
        return JSONResponse({"answer": ans.text, "sources": [hit_to_dict(h) for h in ans.sources],
                             "model": ans.model, "latency_s": ans.latency_s, "usage": ans.usage})
    it = ctx.service.ask_stream(question, principal=p, collections=collections, k=k)
    first, empty = await _prime(it)

    async def events() -> AsyncIterator[bytes]:
        if empty:
            return
        yield _sse(first.get("type", "message"), first)
        try:
            async for ev in iterate_in_threadpool(it):
                yield _sse(ev.get("type", "message"), ev)
        except Exception as exc:                 # the 200 header is already sent: report the error as an SSE event
            code = "llm_unavailable" if isinstance(exc, LLMError) else "internal_error"
            log.warning("ask_stream_error", extra={"fields": {"code": code}})
            yield _sse("error", {"type": "error", "code": code,
                                 "message": str(exc) if isinstance(exc, LLMError) else "internal error"})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


async def api_source(request: Request) -> Response:
    p = principal_for(request)
    q = request.query_params
    collection, path = q.get("collection", ""), q.get("path", "")
    if not collection or not path:
        raise ApiError(400, "invalid_parameter", "'collection' and 'path' parameters are required")
    try:
        start, end = int(q.get("start", "1")), int(q.get("end", q.get("start", "1")))
    except ValueError as exc:
        raise ApiError(400, "invalid_parameter", "'start' and 'end' must be integers") from exc
    if start < 1 or end < start:
        raise ApiError(400, "invalid_parameter", "invalid line range")
    text = await call(_ctx(request).service.read_lines, collection, path, start, end, principal=p)
    return JSONResponse({"collection": collection, "path": path, "start": start, "end": end, "text": text})


# ----------------------------------------------------------------------------- OpenAI compatibility


def _model_collections(model: Any, visible: list[str]) -> list[str] | None:
    if model in (None, "", MODEL_PREFIX):
        return None
    if isinstance(model, str) and model.startswith(MODEL_PREFIX + ":"):
        coll = model[len(MODEL_PREFIX) + 1:]
        if coll in visible:
            return [coll]
    raise ApiError(404, "model_not_found", f"unknown model: {model!r} (see GET /v1/models)")


def _last_user_message(messages: Any) -> str:
    if not isinstance(messages, list) or not messages:
        raise ApiError(400, "invalid_parameter", "'messages' must be a non-empty list")
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, list):          # multipart format: keep the text parts
                content = "\n".join(str(part.get("text", "")) for part in content
                                    if isinstance(part, dict) and part.get("type") == "text")
            return _text(content, "messages[].content")
    raise ApiError(400, "invalid_parameter", "no message with role 'user'")


def sources_footer(sources: list[dict[str, Any]]) -> str:
    """Citation list appended to the answer, numbered as in the prompt."""
    if not sources:
        return "\n\nSources: no source found in the authorized collections."
    return "\n\nSources:\n" + "\n".join(f"[{n}] {s['citation']}" for n, s in enumerate(sources, 1))


def openai_chunk(cid: str, created: int, model: str, delta: dict[str, Any],
                 finish_reason: str | None = None) -> dict[str, Any]:
    return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
            "system_fingerprint": None,
            "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}]}


async def v1_models(request: Request) -> Response:
    ctx = _ctx(request)
    p = principal_for(request)
    cols = await call(ctx.service.collections, p)
    created = int(ctx.started)
    ids = [MODEL_PREFIX] + [f"{MODEL_PREFIX}:{c['name']}" for c in cols]
    return JSONResponse({"object": "list", "data": [
        {"id": i, "object": "model", "created": created, "owned_by": "local-rag"} for i in ids]})


async def v1_chat_completions(request: Request) -> Response:
    ctx = _ctx(request)
    p = principal_for(request)
    body = await read_json(request)
    model = body.get("model") or MODEL_PREFIX
    visible = [c["name"] for c in await call(ctx.service.collections, p)]
    collections = _model_collections(model, visible)
    question = _last_user_message(body.get("messages"))
    cid, created = "chatcmpl-" + _secrets.token_hex(12), int(time.time())
    log.info("chat_completions", extra={"fields": {"principal": p.name, "stream": bool(body.get("stream")),
                                                   **_log_question(ctx, question)}})
    if not body.get("stream"):
        ans = await call(ctx.service.ask, question, principal=p, collections=collections)
        content = ans.text + sources_footer([hit_to_dict(h) for h in ans.sources])
        usage = ans.usage or {}
        pt, ct = int(usage.get("prompt_tokens", 0) or 0), int(usage.get("completion_tokens", 0) or 0)
        return JSONResponse({
            "id": cid, "object": "chat.completion", "created": created, "model": model,
            "system_fingerprint": None,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "logprobs": None, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}})

    it = ctx.service.ask_stream(question, principal=p, collections=collections)
    first, empty = await _prime(it)

    def data(obj: Any) -> bytes:
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()

    async def chunks() -> AsyncIterator[bytes]:
        sources: list[dict[str, Any]] = []
        yield data(openai_chunk(cid, created, model, {"role": "assistant", "content": ""}))
        try:
            pending = [] if empty else [first]
            async def all_events():
                for ev in pending:
                    yield ev
                async for ev in iterate_in_threadpool(it):
                    yield ev
            async for ev in all_events():
                kind = ev.get("type")
                if kind == "sources":
                    sources = ev.get("sources") or []
                elif kind == "delta" and ev.get("text"):
                    yield data(openai_chunk(cid, created, model, {"content": ev["text"]}))
            yield data(openai_chunk(cid, created, model, {"content": sources_footer(sources)}))
            yield data(openai_chunk(cid, created, model, {}, "stop"))
        except Exception as exc:
            code = "llm_unavailable" if isinstance(exc, LLMError) else "internal_error"
            log.warning("chat_stream_error", extra={"fields": {"code": code}})
            yield data(error_body(502 if code == "llm_unavailable" else 500, code,
                                  str(exc) if isinstance(exc, LLMError) else "internal error"))
        yield b"data: [DONE]\n\n"

    return StreamingResponse(chunks(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


# ----------------------------------------------------------------------------- static pages


def _page(name: str, enabled_key: str):
    async def handler(request: Request) -> Response:
        if not _ctx(request).cfg["api"].get(enabled_key, True):
            raise ApiError(404, "not_found", "interface disabled by configuration")
        return FileResponse(STATIC / name, media_type="text/html; charset=utf-8",
                            headers={"Cache-Control": "no-cache"})
    return handler


# ----------------------------------------------------------------------------- administration


def _config_target(ctx: Ctx) -> Path | None:
    return ctx.config_path


async def admin_config(request: Request) -> Response:
    ctx = _ctx(request)
    principal_for(request, admin=True)
    target = _config_target(ctx)
    if request.method == "GET":
        source = target if target else next((p for p in reversed(config_files()) if p.is_file()), None)
        text = ""
        if source and source.is_file():
            try:
                text = source.read_text(encoding="utf-8")
            except OSError as exc:
                raise ApiError(409, "config_unreadable", f"cannot read {source} ({exc.strerror})")
        writable, reason = False, "no designated file: start the server with --config or LOCAL_RAG_CONFIG"
        if target:
            try:
                config_admin.check_writable(target)
                writable, reason = True, None
            except config_admin.ConfigWriteError as exc:
                reason = str(exc)
        return JSONResponse({"path": str(target) if target else None, "source": str(source) if source else None,
                             "writable": writable, "reason": reason, "toml": text})

    raw = await read_body(request)
    ctype = request.headers.get("content-type", "")
    try:
        text = json.loads(raw)["toml"] if ctype.startswith("application/json") else raw.decode("utf-8")
    except (KeyError, TypeError, ValueError) as exc:
        raise ApiError(400, "invalid_body", "expected body: raw TOML or JSON {\"toml\": ...}") from exc
    if not isinstance(text, str):
        raise ApiError(400, "invalid_body", "'toml' must be a string")
    v = await run_in_threadpool(config_admin.validate_toml, text)
    if not v.ok:
        raise ApiError(422, "invalid_config", "configuration rejected", details={"errors": v.errors,
                                                                              "warnings": v.warnings})
    dry = request.query_params.get("dry_run", "").lower() in ("1", "true", "yes")
    if dry:
        return JSONResponse({"ok": True, "dry_run": True, "warnings": v.warnings})
    if target is None:
        raise ApiError(409, "config_not_designated", "no designated configuration file: start the "
                       "server with --config or set LOCAL_RAG_CONFIG")
    try:
        backup = await run_in_threadpool(config_admin.write_atomic, target, text)
    except config_admin.ConfigWriteError as exc:
        raise ApiError(exc.status, "config_not_writable", str(exc)) from exc
    except PermissionError as exc:
        raise ApiError(409, "config_not_writable", f"permission denied: {target}") from exc
    log.info("config_written", extra={"fields": {"path": str(target), "backup": str(backup) if backup else None}})
    return JSONResponse({"ok": True, "path": str(target), "backup": str(backup) if backup else None,
                         "warnings": v.warnings, "restart_required": True})


async def admin_index(request: Request) -> Response:
    ctx = _ctx(request)
    admin = principal_for(request, admin=True)
    if request.method == "GET":
        return JSONResponse({"jobs": [j.to_dict() for j in ctx.jobs.list()]})
    body = await read_json(request)
    collection = _text(body.get("collection"), "collection", 128)
    path = body.get("path")
    if path is None:
        conf = ctx.cfg.get("collections", {}).get(collection, {})
        path = conf.get("path") if isinstance(conf, dict) else None
    if path is None:
        cols = await call(ctx.service.collections, admin)
        path = next((c.get("root") for c in cols if c.get("name") == collection), None)
    if not isinstance(path, str) or not path:
        raise ApiError(400, "invalid_parameter", f"unknown path for collection {collection!r}: "
                       "pass 'path' or declare collections.<name>.path")
    try:
        job = ctx.jobs.submit(collection, str(Path(path).expanduser()))
    except JobAlreadyRunning as exc:
        raise ApiError(409, "job_running", str(exc)) from exc
    return JSONResponse({"job": job.to_dict()}, status_code=202,
                        headers={"Location": f"/api/v1/admin/index/{job.id}"})


async def admin_index_job(request: Request) -> Response:
    ctx = _ctx(request)
    principal_for(request, admin=True)
    job = ctx.jobs.get(request.path_params["job_id"])
    if job is None:
        raise ApiError(404, "not_found", "unknown job")
    return JSONResponse({"job": job.to_dict()})


async def admin_status(request: Request) -> Response:
    ctx = _ctx(request)
    admin = principal_for(request, admin=True)
    health = await call(ctx.service.health)
    indexed = await call(ctx.service.collections, admin)
    names = {c["name"] for c in indexed}
    configured = ctx.cfg.get("collections", {}) or {}
    collections = [dict(c, indexed=True, configured=c["name"] in configured,
                        groups=(configured.get(c["name"], {}) or {}).get("groups", ["public"]))
                   for c in indexed]
    collections += [{"name": n, "root": (c or {}).get("path"), "files": 0, "chunks": 0, "indexed": False,
                     "configured": True, "groups": (c or {}).get("groups", ["public"])}
                    for n, c in configured.items() if n not in names]

    def component(section: str, enabled: bool) -> dict[str, Any]:
        sec = ctx.cfg.get(section, {})
        out = {"enabled": enabled, "base_url": _redact_url(str(sec.get("base_url", ""))),
               "model": sec.get("model")}
        if enabled and sec.get("base_url"):
            out.update(probe_models(sec["base_url"], secret(sec)))
        return out

    llm = await run_in_threadpool(component, "llm", True)
    emb = await run_in_threadpool(component, "embeddings", bool(ctx.cfg.get("embeddings", {}).get("enabled")))
    rr = await run_in_threadpool(component, "rerank", bool(ctx.cfg.get("rerank", {}).get("enabled")))
    if llm.get("reachable") and llm.get("model") not in llm.get("models", []):
        llm["warning"] = "the configured model is not listed by the LLM server"
    return JSONResponse({
        "health": health, "ready": {"index": True, "llm": bool(llm.get("reachable"))},
        "version": __version__, "uptime_s": round(time.time() - ctx.started, 1),
        "collections": sorted(collections, key=lambda c: c["name"]),
        "llm": llm, "embeddings": emb, "rerank": rr,
        "retrieval": ctx.cfg.get("retrieval", {}),
        "jobs": [j.to_dict() for j in ctx.jobs.list()[:20]],
        "security": {"api_token_required": ctx.tokens.api_required, "rate_limit_per_minute":
                     int(ctx.limiter.capacity), "max_body_bytes": ctx.max_body},
    })


# ----------------------------------------------------------------------------- middleware ASGI


class Guard:
    """Pure ASGI middleware (streaming-safe) applied to every HTTP request:

    structured log and metrics, security headers, Host/Origin checks, rate
    limiting and declared maximum size.
    """

    RATE_LIMITED_PREFIXES = ("/api/", "/v1/")

    def __init__(self, app, ctx: Ctx) -> None:
        self.app, self.ctx = app, ctx

    def route_of(self, scope) -> str:
        partial = None
        for route in self.ctx.routes:
            match, _ = route.matches(scope)
            if match == Match.FULL:
                return getattr(route, "path", "") or "/"
            if match == Match.PARTIAL and partial is None:
                partial = getattr(route, "path", "") or "/"
        return partial or "unmatched"

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        ctx, t0 = self.ctx, time.perf_counter()
        route, method = self.route_of(scope), scope.get("method", "GET")
        status_holder = {"status": 500}
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}

        async def send_wrapped(message):
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                status_holder["started"] = True
                hdrs = [(k, v) for k, v in message.get("headers", [])
                        if k.lower() not in {h for h, _ in SECURITY_HEADERS}]
                hdrs += SECURITY_HEADERS
                if route.startswith(("/api/", "/v1/", "/metrics", "/readyz", "/healthz")):
                    if not any(k.lower() == b"cache-control" for k, _ in hdrs):
                        hdrs.append((b"cache-control", b"no-store"))
                message = dict(message, headers=hdrs)
            await send(message)

        try:
            rejection = self.check(scope, headers)
            if rejection:
                await _send_error(send_wrapped, *rejection)
            else:
                await self.app(scope, receive, send_wrapped)
        except Exception as exc:
            log.error("internal_error", exc_info=exc, extra={"fields": {"route": route}})
            if status_holder.get("started"):
                raise
            status_holder["status"] = 500
            await _send_error(send_wrapped, 500, "internal_error", "internal error")
        finally:
            seconds = time.perf_counter() - t0
            status = status_holder["status"]
            ctx.metrics.observe_http(route, method, status, seconds)
            client = scope.get("client")
            log.info("request", extra={"fields": {
                "method": method, "route": route, "status": status,
                "duration_ms": round(seconds * 1000, 1), "client": client[0] if client else None}})

    def check(self, scope, headers: dict[str, str]) -> tuple | None:
        ctx = self.ctx
        host = headers.get("host", "").lower()
        if host not in ctx.hosts:
            return (421 if host else 400, "invalid_host",
                    "Host header not allowed (DNS rebinding protection): add the public "
                    "origin to api.allowed_origins")
        origin = headers.get("origin")
        if origin is not None and origin.rstrip("/").lower() not in ctx.origins:
            return (403, "invalid_origin", "origin not allowed (api.allowed_origins)")
        path = scope.get("path", "")
        if path.startswith(self.RATE_LIMITED_PREFIXES):
            client = scope.get("client")
            wait = ctx.limiter.check(client[0] if client else "unknown")
            if wait > 0:
                return (429, "rate_limited", "too many requests, retry later",
                        [(b"retry-after", str(max(1, int(wait + 0.999))).encode())])
        length = headers.get("content-length")
        if length is not None:
            try:
                too_big = int(length) > ctx.max_body
            except ValueError:
                return (400, "invalid_header", "invalid Content-Length")
            if too_big:
                return (413, "payload_too_large", f"request limited to {ctx.max_body} bytes")
        return None


# ----------------------------------------------------------------------------- application


async def _api_error(request: Request, exc: ApiError) -> Response:
    return error_response(exc.status, exc.code, exc.message, exc.headers, exc.details)


async def _http_error(request: Request, exc: HTTPException) -> Response:
    codes = {404: "not_found", 405: "method_not_allowed"}
    return error_response(exc.status_code, codes.get(exc.status_code, "http_error"),
                          str(exc.detail), getattr(exc, "headers", None))


async def _internal_error(request: Request, exc: Exception) -> Response:
    log.error("internal_error", exc_info=exc, extra={"fields": {"path": request.url.path}})
    return error_response(500, "internal_error", "internal error")


def create_app(service: Any, cfg: dict[str, Any] | None = None, *, config_path: str | Path | None = None,
               metrics: Metrics | None = None) -> Starlette:
    """ASGI application. ``service``: a ``RagService`` instance (or compatible).

    Tokens are read from the environment at creation time (variable names given
    by ``api.token_env`` and ``api.admin_token_env``). ``config_path`` (or
    ``$LOCAL_RAG_CONFIG``) designates the file the admin UI may edit.
    """
    cfg = cfg or service.cfg
    api, sec = cfg["api"], cfg.get("security", {})
    tokens = TokenRegistry(secret(api, "token_env"), secret(api, "admin_token_env"),
                           list(sec.get("default_groups") or ["public"]))
    origins_cfg = [str(o) for o in api.get("allowed_origins") or []]
    hosts = allowed_hosts(str(api.get("host", "127.0.0.1")), int(api.get("port", 8780)), origins_cfg)
    if config_path is None and os.environ.get("LOCAL_RAG_CONFIG"):
        config_path = os.environ["LOCAL_RAG_CONFIG"]
    metrics = metrics or Metrics(__version__)
    metrics.attach(service)
    ctx = Ctx(service=service, cfg=cfg, tokens=tokens, metrics=metrics, hosts=hosts,
              origins=allowed_origin_set(hosts, origins_cfg),
              limiter=RateLimiter(int(api.get("rate_limit_per_minute", DEFAULT_RATE))),
              max_body=int(api.get("max_body_bytes", DEFAULT_MAX_BODY)),
              config_path=Path(config_path).expanduser().resolve() if config_path else None,
              log_questions=bool(api.get("log_questions", False)))

    def run_index(collection: str, path: str):
        return service.index_collection(collection, path, principal=ctx.admin_principal)

    def on_done(job: Job) -> None:
        if job.state == "done":
            metrics.index_last_success.set(job.finished or time.time(), collection=job.collection)

    ctx.jobs = IndexJobs(run_index, on_done)

    routes = [
        Route("/healthz", healthz, methods=["GET"]),
        Route("/readyz", readyz, methods=["GET"]),
        Route("/metrics", metrics_endpoint, methods=["GET"]),
        Route("/api/v1/collections", api_collections, methods=["GET"]),
        Route("/api/v1/search", api_search, methods=["POST"]),
        Route("/api/v1/ask", api_ask, methods=["POST"]),
        Route("/api/v1/source", api_source, methods=["GET"]),
        Route("/v1/models", v1_models, methods=["GET"]),
        Route("/v1/chat/completions", v1_chat_completions, methods=["POST"]),
        Route("/api/v1/admin/config", admin_config, methods=["GET", "PUT"]),
        Route("/api/v1/admin/index", admin_index, methods=["GET", "POST"]),
        Route("/api/v1/admin/index/{job_id:str}", admin_index_job, methods=["GET"]),
        Route("/api/v1/admin/status", admin_status, methods=["GET"]),
        Route("/", _page("index.html", "webchat"), methods=["GET"]),
        Route("/admin", _page("admin.html", "admin_ui"), methods=["GET"]),
        Mount("/static", app=StaticFiles(directory=str(STATIC)), name="static"),
    ]
    ctx.routes = routes

    @asynccontextmanager
    async def lifespan(app):
        yield
        ctx.jobs.shutdown()

    app = Starlette(routes=routes, lifespan=lifespan, exception_handlers={
        ApiError: _api_error, HTTPException: _http_error, Exception: _internal_error})
    app.state.ctx = ctx
    app.add_middleware(Guard, ctx=ctx)
    return app


# ----------------------------------------------------------------------------- entry point


def check_startup(host: str, cfg: dict[str, Any]) -> str | None:
    """Reason to refuse startup, or ``None``."""
    api = cfg["api"]
    token, admin = secret(api, "token_env"), secret(api, "admin_token_env")
    if not is_loopback_host(host) and not token:
        return (f"refusing to listen on {host} without a token: set {api.get('token_env')} "
                "(secrets.env file) or listen on 127.0.0.1")
    if token and admin and token == admin:
        return "the admin token must differ from the API token"
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="local-rag serve", description="HTTP API, webchat and admin UI")
    p.add_argument("--host", help="listen address (default: api.host, 127.0.0.1)")
    p.add_argument("--port", type=int, help="port (default: api.port, 8780)")
    p.add_argument("--config", type=Path, help="TOML file (otherwise $LOCAL_RAG_CONFIG or the standard locations)")
    p.add_argument("--log-level", default="info", choices=("debug", "info", "warning", "error"))
    args = p.parse_args(argv)

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("local_rag")
    root.handlers[:] = [handler]
    root.setLevel(args.log_level.upper())
    root.propagate = False

    if args.config:
        os.environ["LOCAL_RAG_CONFIG"] = str(args.config.expanduser().resolve())
    try:
        cfg = load_config()
    except ConfigError as exc:
        log.error("config_invalid", extra={"fields": {"error": str(exc)}})
        return 2
    if args.host:
        cfg["api"]["host"] = args.host
    if args.port:
        cfg["api"]["port"] = args.port
    host, port = cfg["api"]["host"], int(cfg["api"]["port"])
    refusal = check_startup(host, cfg)
    if refusal:
        log.error("startup_refused", extra={"fields": {"reason": refusal}})
        print(f"error: {refusal}", file=sys.stderr)
        return 2
    try:
        import uvicorn
    except ImportError:
        print("error: uvicorn is missing: pip install 'local-rag-platform[server]'", file=sys.stderr)
        return 2
    service = RagService(cfg)
    app = create_app(service, cfg, config_path=args.config)
    log.info("listening", extra={"fields": {"url": f"http://{host}:{port}/", "version": __version__,
                                            "api_token": bool(secret(cfg['api'], 'token_env')),
                                            "admin": bool(secret(cfg['api'], 'admin_token_env'))}})
    try:
        uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False, server_header=False,
                    timeout_graceful_shutdown=5)
    finally:
        service.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
