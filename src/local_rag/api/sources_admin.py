"""Helpers behind the admin "Sources" page (``/api/v1/admin/sources*`` routes).

Standard library only, no Starlette: everything here can be tested in isolation.
The registry itself (validation, atomic writes, locking) lives in
:mod:`local_rag.sources`; this module only adds what the HTTP layer needs:

* re-reading the managed sources file into a configuration dictionary;
* reloading the service configuration after a write (``RagService.reload_config``
  when available);
* the watcher view of each collection, read from the status file;
* the "Check path" helpers: bounded file-count estimate and systemd sandbox hint;
* the directory listing behind "Browse", limited by the same source policy.

Contract: docs/architecture/CONTRACTS.md §2.1 and §5.
"""

from __future__ import annotations

import os
import shlex
import time
from pathlib import Path
from typing import Any

from .. import sources
from ..metrics import read_watch_status, to_timestamp, watch_health

# Bounds of the file-count estimate of "Check path".
ESTIMATE_MAX_ENTRIES = 20000
ESTIMATE_MAX_SECONDS = 2.0
# Bounds of one directory listing of "Browse".
BROWSE_MAX_ENTRIES = 20000
BROWSE_MAX_DIRS = 1000
# Directories hidden by ProtectHome=yes in the hardened systemd units.
SANDBOXED_PREFIXES = ("/home", "/root", "/run/user")
DROPIN_FILE = "deploy/systemd/dropins/10-read-sources.conf"
SANDBOXED_UNITS = ("local-rag-index", "local-rag-api", "local-rag-mcp", "local-rag-watch")
SERVICE_GROUP = "local-rag"
EDITABLE_FIELDS = tuple(sources.FIELDS)

try:                                            # same pruning as the indexer, when available
    from ..index import DEFAULT_EXCLUDED_DIRS as _EXCLUDED_DIRS
except ImportError:                             # pragma: no cover
    _EXCLUDED_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv"})


# ----------------------------------------------------------------------------- configuration


def refresh_collections(cfg: dict[str, Any]) -> None:
    """Re-read the managed sources file into ``cfg["collections"]``.

    Collections defined by configuration files are kept as they are; admin-managed
    ones are replaced by the current content of ``paths.sources_file``, so that a
    change made by another process (CLI, another API worker) is visible. The new
    mapping is assigned in one step: readers in other threads never see a
    half-updated dictionary.
    """
    current = cfg.get("collections") or {}
    kept = {n: s for n, s in current.items() if (s or {}).get("managed_by", "config") != "admin"}
    scratch = {"paths": cfg["paths"], "collections": kept}
    sources.merge_managed(scratch)
    cfg["collections"] = scratch["collections"]


def reload_service(service: Any, cfg: dict[str, Any]) -> list[str]:
    """Make the service see the current sources; returns the reload warnings.

    Uses ``RagService.reload_config()`` (engine package) when it exists. Otherwise,
    and for a configuration dictionary that is not the service's own, re-merges the
    managed sources file into it, which is all a source change needs.
    """
    warnings: list[str] = []
    reload = getattr(service, "reload_config", None)
    if callable(reload):
        try:
            warnings = [str(w) for w in (reload() or [])]
        except Exception as exc:                 # the write succeeded; report, do not fail
            warnings = [f"configuration reload failed: {exc}"]
    svc_cfg = getattr(service, "cfg", None)
    if isinstance(svc_cfg, dict) and "paths" in svc_cfg:
        if not callable(reload):
            refresh_collections(svc_cfg)
    if svc_cfg is not cfg:
        refresh_collections(cfg)
    return warnings


def effective_cfg(service: Any, fallback: dict[str, Any]) -> dict[str, Any]:
    """The service configuration (it may be replaced by a reload), else ``fallback``."""
    svc_cfg = getattr(service, "cfg", None)
    if isinstance(svc_cfg, dict) and "collections" in svc_cfg and "paths" in svc_cfg:
        return svc_cfg
    return fallback


def field_errors(errors: list[str]) -> dict[str, list[str]]:
    """Map ``SourceError.errors`` messages to form fields (``_`` for the form as a whole)."""
    out: dict[str, list[str]] = {}
    known = ("name", *EDITABLE_FIELDS)
    for err in errors:
        first = err.split(" ", 1)[0].rstrip(":")
        if first in known:
            key = first
        elif err.startswith("/") or "path" in err.split(":", 1)[0]:
            key = "path"
        else:
            key = "_"
        out.setdefault(key, []).append(err)
    return out


def spec_from_body(body: dict[str, Any]) -> dict[str, Any]:
    """Source definition fields of a request body (``name`` removed, unknown keys kept
    so that :func:`local_rag.sources.validate` reports them)."""
    return {k: v for k, v in body.items() if k != "name"}


def public_spec(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    out = {"name": name, "managed_by": spec.get("managed_by", "config")}
    for key in EDITABLE_FIELDS:
        default = sources.SOURCE_DEFAULTS.get(key)
        value = spec.get(key, default)
        out[key] = list(value) if isinstance(value, list) else value
    out["path"] = spec.get("path")
    out["editable"] = out["managed_by"] == "admin"
    return out


# ----------------------------------------------------------------------------- watcher


def watch_state(cfg: dict[str, Any], now: float | None = None) -> dict[str, Any]:
    """Watcher status file plus ``up``, ``age_s`` and ``reason`` (never raises)."""
    watch = cfg.get("watch", {}) or {}
    status_file = str(watch.get("status_file") or "")
    heartbeat_s = float(watch.get("heartbeat_s", 15) or 15)
    base = {"enabled": bool(watch.get("enabled", True)), "status_file": status_file,
            "heartbeat_s": heartbeat_s}
    if not status_file:
        return {**base, "up": False, "age_s": None, "reason": "no status file"}
    status, reason = read_watch_status(status_file)
    if status is None:
        return {**base, "up": False, "age_s": None, "reason": reason}
    health = watch_health(status, heartbeat_s, now)
    out = {**status, **base, "up": health["up"], "age_s": health["age_s"]}
    if not health["up"]:
        out["reason"] = ("heartbeat missing" if health["age_s"] is None
                         else f"stale heartbeat ({health['age_s']} s old)")
    return out


def collection_watch(state: dict[str, Any], name: str) -> dict[str, Any] | None:
    coll = (state.get("collections") or {}).get(name)
    if not isinstance(coll, dict):
        return None
    keys = ("mode", "watched_dirs", "pending", "last_event_at", "last_index_at", "last_index_ok",
            "last_error", "files_indexed", "files_deleted", "reason")
    out = {k: coll.get(k) for k in keys}
    for k in ("last_event_at", "last_index_at"):          # numbers for the UI, ISO strings accepted
        out[k] = to_timestamp(out[k])
    return out


# ----------------------------------------------------------------------------- listing


def build_rows(cfg: dict[str, Any], indexed: list[dict[str, Any]], state: dict[str, Any],
               last_success: dict[str, float], jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per effective collection, plus index-only collections (definition removed)."""
    by_name = {str(c.get("name")): c for c in indexed}
    active = {}
    for j in jobs:                               # newest first
        active.setdefault(j["collection"], j)
    rows = []
    names = sorted(set(cfg.get("collections") or {}) | set(by_name))
    for name in names:
        spec = (cfg.get("collections") or {}).get(name)
        idx = by_name.get(name)
        if spec is not None:
            row = public_spec(name, spec)
            errors = sources.check_path(cfg, str(spec.get("path") or ""))
            row["path_errors"] = errors
            row["path_visible"] = not errors
        else:
            row = {"name": name, "managed_by": "index", "editable": False, "path": idx.get("root"),
                   "groups": [], "include": [], "exclude": [], "watch": False, "schedule": None,
                   "description": "", "path_errors": [], "path_visible": None}
        w = collection_watch(state, name)
        last = [t for t in (last_success.get(name),) if t]
        if w and w.get("last_index_ok") is not False:
            watcher_ts = to_timestamp(w.get("last_index_at"))
            if watcher_ts:
                last.append(watcher_ts)
        row["index"] = {"indexed": idx is not None, "root": (idx or {}).get("root"),
                        "files": int((idx or {}).get("files") or 0), "chunks": int((idx or {}).get("chunks") or 0),
                        "last_indexed_at": max(last) if last else None}
        row["watcher"] = w
        job = active.get(name)
        row["job"] = {k: job.get(k) for k in ("id", "state", "created", "finished", "error")} if job else None
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- check path


def file_estimate(root: str | Path, *, max_entries: int = ESTIMATE_MAX_ENTRIES,
                  max_seconds: float = ESTIMATE_MAX_SECONDS) -> dict[str, Any]:
    """Count regular files under ``root`` without following symlinks.

    The walk stops after ``max_entries`` directory entries or ``max_seconds``;
    ``capped`` then says that ``files`` is a lower bound. Directories pruned by the
    indexer (``.git``, ``node_modules``...) are skipped.
    """
    t0 = time.monotonic()
    files = dirs = entries = 0
    capped = False
    stack = [str(root)]
    while stack and not capped:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    entries += 1
                    if entries >= max_entries or time.monotonic() - t0 > max_seconds:
                        capped = True
                        break
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name not in _EXCLUDED_DIRS:
                                dirs += 1
                                stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            files += 1
                    except OSError:
                        continue
        except OSError:
            continue
    return {"files": files, "directories": dirs, "capped": capped,
            "seconds": round(time.monotonic() - t0, 3)}


# ----------------------------------------------------------------------------- browse


def _browse_blocked(cfg: dict[str, Any], path: Path) -> str | None:
    """Why the content of ``path`` (resolved) must not be listed, or ``None``.

    Same policy as :func:`local_rag.sources.check_path`, except that a parent of a
    denied location can be opened (to reach its other children) but not selected.
    """
    sec = cfg.get("security", {})
    db_dir = Path(cfg["paths"]["db"]).expanduser().resolve().parent
    for denied in [*sec.get("denied_source_paths", []), str(db_dir)]:
        if sources._under(path, sources._expand(denied)):
            return "denied location"
    roots = [sources._expand(r) for r in sec.get("source_roots", [])]
    if roots and not any(sources._under(path, r) for r in roots):
        return "outside the allowed roots"
    return None


def _browse_problem(cfg: dict[str, Any], path: Path) -> str | None:
    blocked = _browse_blocked(cfg, path)
    if blocked:
        return blocked
    if not path.is_dir():
        return "not found, or not visible to the service"
    if not os.access(path, os.R_OK | os.X_OK):
        return "not readable by the service account"
    return None


def _browse_entry(cfg: dict[str, Any], path: str, name: str) -> dict[str, Any]:
    try:
        problem = _browse_problem(cfg, Path(path).resolve())
    except (OSError, RuntimeError):              # symlink loop, stale mount
        problem = "not readable by the service account"
    return {"name": name, "path": path, "hidden": name.startswith("."), "problem": problem}


def browse(cfg: dict[str, Any], raw: str) -> dict[str, Any]:
    """Sub-directories of ``raw``, as seen by this process; names of files are never returned.

    An empty path opens the starting point: the only allowed root, the list of roots
    (``path`` is then ``None``) or ``/``. A path that cannot be listed opens its nearest
    usable parent, and ``notice`` says why.
    """
    roots = [str(sources._expand(r)) for r in cfg.get("security", {}).get("source_roots", [])]
    start = None if len(roots) > 1 else Path(roots[0] if roots else "/")
    target, notice = start, None
    if raw and os.path.isabs(os.path.expanduser(raw)):
        try:
            wanted = sources._expand(raw)
            problem = _browse_problem(cfg, wanted)
            target = wanted
            while problem and target is not None and _browse_problem(cfg, target):
                target = target.parent if target.parent != target else start
                if target == start:
                    break
        except (OSError, RuntimeError, ValueError):
            wanted, problem, target = Path(raw), "invalid path", start
        if problem:
            notice = f"{wanted}: {problem}"
    out: dict[str, Any] = {"path": None, "parent": None, "roots": roots, "directories": [],
                           "truncated": False, "selectable": False, "errors": [], "notice": notice}
    if target is None:
        out["directories"] = [_browse_entry(cfg, r, r) for r in roots]
        return out
    out["path"] = str(target)
    if target.parent != target and _browse_problem(cfg, target.parent) is None:
        out["parent"] = str(target.parent)
    elif start is None:
        out["parent"] = ""                       # back to the list of roots
    out["errors"] = sources.check_path(cfg, str(target))
    out["selectable"] = not out["errors"]
    if _browse_problem(cfg, target):             # the starting point itself is unusable
        return out
    names: list[str] = []
    try:
        with os.scandir(target) as it:
            for count, entry in enumerate(it, 1):
                if count > BROWSE_MAX_ENTRIES:
                    out["truncated"] = True
                    break
                try:
                    if entry.is_dir():           # follows symlinks: their target is checked below
                        names.append(entry.name)
                except OSError:
                    continue
    except OSError as exc:
        out["notice"] = f"{target}: {exc.strerror or exc}"
    names.sort(key=lambda n: (n.casefold(), n))
    if len(names) > BROWSE_MAX_DIRS:
        out["truncated"] = True
        del names[BROWSE_MAX_DIRS:]
    out["directories"] = [_browse_entry(cfg, os.path.join(target, n), n) for n in names]
    return out


def _sandboxed(path: str) -> bool:
    return any(path == p or path.startswith(p + "/") for p in SANDBOXED_PREFIXES)


def sandbox_hint(raw: str, errors: list[str]) -> dict[str, Any] | None:
    """How to expose a directory hidden by ``ProtectHome`` to the services, or ``None``.

    Given only when the path is not visible to this process, is under ``/home``,
    ``/root`` or ``/run/user``, and is not refused by the source policy itself
    (denied location, outside ``security.source_roots``): in that case a drop-in
    would not help.
    """
    if not raw or not os.path.isabs(os.path.expanduser(raw)):
        return None
    path = os.path.normpath(os.path.expanduser(raw))
    if not _sandboxed(path):
        return None
    if any("denied location" in e or "source_roots" in e for e in errors):
        return None
    if os.path.isdir(path) and os.access(path, os.R_OK | os.X_OK):
        return None
    q = shlex.quote(path)
    parents = []
    parent = os.path.dirname(path)
    while parent not in ("/", "") and not any(parent == p for p in SANDBOXED_PREFIXES):
        parents.append(parent)
        parent = os.path.dirname(parent)
    dropin = ["[Service]", "ProtectHome=tmpfs", f"BindReadOnlyPaths={path}"]
    acl = [f"setfacl -R -m g:{SERVICE_GROUP}:rX {q}",
           f"setfacl -R -d -m g:{SERVICE_GROUP}:rX {q}"]
    if parents:
        acl.append(f"setfacl -m g:{SERVICE_GROUP}:x " + " ".join(shlex.quote(p) for p in reversed(parents)))
    units = list(SANDBOXED_UNITS)
    return {
        "reason": ("The local-rag services run with the systemd setting ProtectHome=yes: /home, /root "
                   "and /run/user look empty to them, so this directory is not visible even if it "
                   "exists on the host. Bind-mount it read-only with a drop-in, then grant the "
                   f"{SERVICE_GROUP} group read access."),
        "dropin_template": DROPIN_FILE,
        "dropin_paths": [f"/etc/systemd/system/{u}.service.d/10-read-sources.conf" for u in units],
        "dropin": "\n".join(dropin),
        "acl": acl,
        "commands": ["systemctl daemon-reload", "systemctl restart " + " ".join(units)],
    }
