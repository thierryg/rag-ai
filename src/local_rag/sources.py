"""Registry of indexed sources (collections) that can be changed at run time.

Collections come from two places:

* **configuration files** (``[collections.<name>]`` in ``config.toml``): read-only for the
  admin UI, typically managed by Ansible or by hand;
* the **managed sources file** (``paths.sources_file``, by default ``sources.toml`` next to the
  index, i.e. ``/var/lib/local-rag/sources.toml`` on a system install): written by the admin
  UI and the ``local-rag sources`` CLI. It lives in the data directory because the hardened
  services cannot write to ``/etc`` (``ProtectSystem=strict``).

The watcher (``local_rag.watcher``) and the API reload this file when it changes.
Contract: docs/architecture/CONTRACTS.md §2.1.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import re
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any, Iterator

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
SCHEDULES = ("daily", "hourly", "manual")
FIELDS = {"path": str, "groups": list, "include": list, "exclude": list, "watch": bool,
          "schedule": str, "description": str}
SOURCE_DEFAULTS: dict[str, Any] = {"groups": ["public"], "include": [], "exclude": [], "watch": True,
                                   "schedule": "daily", "description": ""}


class SourceError(ValueError):
    """Invalid source definition or forbidden operation; ``errors`` lists every problem."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


# --------------------------------------------------------------------------- reading


def sources_file(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["sources_file"]).expanduser()


def load_managed(path: Path) -> dict[str, dict[str, Any]]:
    """Collections of the managed sources file (``{}`` if the file does not exist)."""
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise SourceError([f"{path}: {exc}"]) from exc
    return {name: {**SOURCE_DEFAULTS, **spec} for name, spec in data.get("collections", {}).items()}


def merge_managed(cfg: dict[str, Any]) -> None:
    """Add managed collections to ``cfg["collections"]`` and tag every collection's origin."""
    for spec in cfg["collections"].values():
        spec.setdefault("managed_by", "config")
        spec.setdefault("watch", SOURCE_DEFAULTS["watch"])
    try:
        managed = load_managed(sources_file(cfg))
    except SourceError:
        managed = {}                         # reported by validate_file(); never block startup
    for name, spec in managed.items():
        if name not in cfg["collections"]:
            cfg["collections"][name] = {**spec, "managed_by": "admin"}


def validate_file(cfg: dict[str, Any]) -> list[str]:
    """Problems in the managed sources file (syntax, shadowed names), for status displays."""
    try:
        managed = load_managed(sources_file(cfg))
    except SourceError as exc:
        return exc.errors
    return [f"collection '{n}' of {sources_file(cfg)} is shadowed by a configuration file"
            for n in managed if cfg["collections"].get(n, {}).get("managed_by") == "config"]


# --------------------------------------------------------------------------- validation


def _expand(p: str) -> Path:
    return Path(os.path.expanduser(p)).resolve()


def _under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def check_path(cfg: dict[str, Any], raw: str) -> list[str]:
    """Policy checks for a source directory, as seen by *this* process."""
    errors: list[str] = []
    if not raw or not os.path.isabs(os.path.expanduser(raw)):
        return ["path must be an absolute directory path"]
    path = _expand(raw)
    sec = cfg.get("security", {})
    db_dir = Path(cfg["paths"]["db"]).expanduser().resolve().parent
    for denied in [*sec.get("denied_source_paths", []), str(db_dir)]:
        d = _expand(denied)
        if _under(path, d) or _under(d, path):
            errors.append(f"path overlaps a denied location: {d}")
    roots = [_expand(r) for r in sec.get("source_roots", [])]
    if roots and not any(_under(path, r) for r in roots):
        errors.append("path is outside security.source_roots: " + ", ".join(map(str, roots)))
    if not errors:
        if not path.exists():
            errors.append(f"{path} does not exist or is not visible to the service "
                          "(systemd sandbox: see the 10-read-sources.conf drop-in)")
        elif not path.is_dir():
            errors.append(f"{path} is not a directory")
        elif not os.access(path, os.R_OK | os.X_OK):
            errors.append(f"{path} is not readable by the service account")
    return errors


def validate(cfg: dict[str, Any], name: str, spec: dict[str, Any], *, check_fs: bool = True) -> dict[str, Any]:
    """Normalized source definition, or ``SourceError`` listing every problem."""
    errors: list[str] = []
    if not NAME_RE.match(name or ""):
        errors.append("name must match [a-z0-9][a-z0-9_-]{0,63}")
    unknown = set(spec) - set(FIELDS) - {"managed_by"}
    if unknown:
        errors.append("unknown fields: " + ", ".join(sorted(unknown)))
    out = {**SOURCE_DEFAULTS, **{k: v for k, v in spec.items() if k in FIELDS}}
    for key, typ in FIELDS.items():
        if key in out and not isinstance(out[key], typ):
            errors.append(f"{key} must be a {typ.__name__}")
    for key in ("groups", "include", "exclude"):
        if isinstance(out.get(key), list) and not all(isinstance(x, str) and x for x in out[key]):
            errors.append(f"{key} must contain non-empty strings")
    if not out.get("groups"):
        errors.append("groups must not be empty (use [\"public\"] for everyone)")
    if out.get("schedule") not in SCHEDULES:
        errors.append("schedule must be one of " + ", ".join(SCHEDULES))
    if "path" not in spec:
        errors.append("path is required")
    elif check_fs and isinstance(out["path"], str):
        errors += check_path(cfg, out["path"])
    if errors:
        raise SourceError(errors)
    out["path"] = str(_expand(out["path"])) if check_fs else out["path"]
    return out


# --------------------------------------------------------------------------- writing


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"unsupported TOML value: {v!r}")


def dumps(collections: dict[str, dict[str, Any]]) -> str:
    lines = ["# Managed by local-rag (admin UI / `local-rag sources`). Do not edit while the",
             "# services run; collections defined in config.toml take precedence.", ""]
    for name in sorted(collections):
        lines.append(f"[collections.{name}]")
        for key in FIELDS:
            if key in collections[name]:
                lines.append(f"{key} = {_toml_value(collections[name][key])}")
        lines.append("")
    return "\n".join(lines)


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(path.suffix + ".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o640)
        if path.exists():
            backup = path.with_name(path.name + ".bak")
            backup.write_bytes(path.read_bytes())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def upsert(cfg: dict[str, Any], name: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Create or replace a managed collection; refuses names owned by a configuration file."""
    if cfg["collections"].get(name, {}).get("managed_by") == "config":
        raise SourceError([f"collection '{name}' is defined in a configuration file and is read-only here"])
    clean = validate(cfg, name, spec)
    path = sources_file(cfg)
    with _locked(path):
        managed = load_managed(path)
        managed[name] = clean
        _write_atomic(path, dumps(managed))
    cfg["collections"][name] = {**clean, "managed_by": "admin"}
    return clean


def delete(cfg: dict[str, Any], name: str) -> None:
    """Remove a managed collection definition (the index content is removed by the caller)."""
    if cfg["collections"].get(name, {}).get("managed_by") == "config":
        raise SourceError([f"collection '{name}' is defined in a configuration file and is read-only here"])
    path = sources_file(cfg)
    with _locked(path):
        managed = load_managed(path)
        if name not in managed:
            raise SourceError([f"unknown managed collection '{name}'"])
        del managed[name]
        _write_atomic(path, dumps(managed))
    cfg["collections"].pop(name, None)


def mtime(cfg: dict[str, Any]) -> float:
    """Modification time of the managed sources file (0 if absent), for cheap reload checks."""
    try:
        return sources_file(cfg).stat().st_mtime
    except FileNotFoundError:
        return 0.0


def now() -> float:
    return time.time()
