"""Configuration editing from the admin UI.

Pipeline applied to a ``PUT /api/v1/admin/config``:

1. TOML parsing (``tomllib``);
2. rejection of any plaintext secret (contract §2: only ``*_env`` keys holding
   an environment variable *name* are allowed);
3. type checks against ``config.DEFAULTS``;
4. final validation with ``load_config([temporary file])``;
5. timestamped backup of the existing file, then atomic write (temporary file
   in the same directory, ``fsync``, ``os.replace``).

The server never tries to write where it lacks permission (for example
``/etc/local-rag`` for the service account): it returns an explicit error.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import DEFAULTS, ConfigError, load_config

SECRET_WORDS = frozenset({"token", "key", "password", "passwd", "secret", "apikey", "credential",
                          "credentials", "passphrase"})
ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
MAX_TOML_BYTES = 256 * 1024


class ConfigWriteError(Exception):
    """Write impossible (permissions, no designated file). ``status``: suggested HTTP code."""

    def __init__(self, message: str, status: int = 409) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class Validation:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def _looks_secret(key: str) -> bool:
    parts = re.split(r"[_\-.\s]+", key.lower())
    return any(p in SECRET_WORDS for p in parts) or "apikey" in key.lower().replace("_", "")


def find_plaintext_secrets(data: Any, prefix: str = "") -> list[str]:
    """Paths of keys that look like a plaintext secret.

    A key containing the word ``token``, ``key``, ``password``... is only allowed
    if it ends with ``_env`` and its value is an environment variable name
    (``[A-Za-z_][A-Za-z0-9_]*``).
    """
    found: list[str] = []
    if isinstance(data, dict):
        for k, v in data.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                found += find_plaintext_secrets(v, path)
            elif str(k).lower().endswith("_env"):
                if not (isinstance(v, str) and (v == "" or ENV_NAME.match(v))):
                    found.append(f"{path} (value is not an environment variable name)")
            elif _looks_secret(str(k)):
                found.append(path)
    elif isinstance(data, list):
        for i, v in enumerate(data):
            found += find_plaintext_secrets(v, f"{prefix}[{i}]")
    return found


def _type_name(t: type) -> str:
    return {bool: "boolean", int: "integer", float: "number", str: "string", list: "array",
            dict: "table"}.get(t, t.__name__)


def check_types(data: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Compare types with the default values. Returns (errors, warnings)."""
    errors, warnings = [], []
    for section, value in data.items():
        if section not in DEFAULTS:
            warnings.append(f"unknown section, ignored by the engine: [{section}]")
            continue
        if not isinstance(value, dict):
            errors.append(f"[{section}] must be a table")
            continue
        if section == "collections":
            for name, coll in value.items():
                if not isinstance(coll, dict):
                    errors.append(f"collections.{name} must be a table")
                    continue
                if not isinstance(coll.get("path"), str) or not coll.get("path"):
                    errors.append(f"collections.{name}.path is required (string)")
                for lst in ("groups", "include", "exclude"):
                    if lst in coll and not (isinstance(coll[lst], list)
                                            and all(isinstance(x, str) for x in coll[lst])):
                        errors.append(f"collections.{name}.{lst} must be an array of strings")
            continue
        for key, v in value.items():
            if key not in DEFAULTS[section]:
                warnings.append(f"unknown key: {section}.{key}")
                continue
            ref = DEFAULTS[section][key]
            expected = type(ref)
            ok = (isinstance(v, bool) if expected is bool else
                  isinstance(v, (int, float)) and not isinstance(v, bool) if expected is float else
                  isinstance(v, int) and not isinstance(v, bool) if expected is int else
                  isinstance(v, expected))
            if not ok:
                errors.append(f"{section}.{key}: expected {_type_name(expected)}, "
                              f"got {_type_name(type(v))}")
    port = data.get("api", {}).get("port") if isinstance(data.get("api"), dict) else None
    if isinstance(port, int) and not 1 <= port <= 65535:
        errors.append("api.port out of range 1-65535")
    return errors, warnings


def validate_toml(text: str) -> Validation:
    v = Validation()
    if len(text.encode("utf-8")) > MAX_TOML_BYTES:
        v.errors.append(f"configuration too large (> {MAX_TOML_BYTES} bytes)")
        return v
    try:
        v.data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        v.errors.append(f"invalid TOML: {exc}")
        return v
    secrets = find_plaintext_secrets(v.data)
    if secrets:
        v.errors += [f"plaintext secret rejected: {s}; use a *_env key naming the environment "
                     "variable (secrets.env file)" for s in secrets]
    errors, warnings = check_types(v.data)
    v.errors += errors
    v.warnings += warnings
    if v.errors:
        return v
    with tempfile.TemporaryDirectory(prefix="local-rag-cfg-") as tmp:
        p = Path(tmp) / "config.toml"
        p.write_text(text, encoding="utf-8")
        try:
            load_config([p])
        except (ConfigError, ValueError, TypeError, KeyError) as exc:
            v.errors.append(f"configuration rejected by load_config: {exc}")
    return v


def check_writable(target: Path) -> None:
    parent = target.parent
    if not parent.is_dir():
        raise ConfigWriteError(f"directory does not exist: {parent}")
    if not os.access(parent, os.W_OK | os.X_OK):
        raise ConfigWriteError(
            f"the server has no write permission on {parent}: edit {target.name} as the system "
            "administrator (for example with sudoedit), or start the server with --config pointing "
            "to a file it owns", status=409)
    if target.exists() and not os.access(target, os.W_OK):
        raise ConfigWriteError(f"the server has no write permission on {target}", status=409)


def write_atomic(target: Path, text: str, *, now: float | None = None) -> Path | None:
    """Timestamped backup, then atomic replacement. Returns the backup path."""
    check_writable(target)
    backup = None
    mode = 0o640
    if target.exists():
        mode = target.stat().st_mode & 0o777
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now if now is not None else time.time()))
        backup = target.with_name(f"{target.name}.{stamp}.bak")
        n = 1
        while backup.exists():
            backup = target.with_name(f"{target.name}.{stamp}.{n}.bak")
            n += 1
        shutil.copy2(target, backup)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    try:
        dfd = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass
    return backup
