"""Access control: local principal resolution and collection visibility.

Rules (CONTRACTS.md §2 and §3):

* the principal of a local process (CLI, MCP stdio) is the **operating-system user**;
* its groups: ``security.users.<name>.groups``, otherwise ``security.default_groups``;
* administrator: ``security.users.<name>.admin = true``; when ``security.users`` has no
  entry at all (single-user install), the local user is an administrator for the CLI
  administration commands (indexing, removal);
* a collection is visible when its ``groups`` (default ``["public"]``) intersect the
  principal's groups; an administrator sees everything.
"""

from __future__ import annotations

import getpass
import os
from collections.abc import Iterable
from typing import Any


def os_user() -> str:
    try:
        return getpass.getuser()
    except (KeyError, OSError):                   # uid without a passwd entry (container)
        return str(os.getuid())


def user_entry(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    entry = (cfg.get("security", {}).get("users") or {}).get(name)
    return entry if isinstance(entry, dict) else {}


def groups_for(cfg: dict[str, Any], name: str) -> frozenset[str]:
    entry = user_entry(cfg, name)
    groups = entry.get("groups")
    if groups is None:
        groups = cfg.get("security", {}).get("default_groups", ["public"])
    return frozenset(str(g) for g in groups)


def is_admin(cfg: dict[str, Any], name: str, *, single_user_admin: bool = False) -> bool:
    entry = user_entry(cfg, name)
    if "admin" in entry:
        return bool(entry["admin"])
    return single_user_admin and not (cfg.get("security", {}).get("users") or {})


def collection_groups(cfg: dict[str, Any], collection: str) -> frozenset[str]:
    conf = (cfg.get("collections") or {}).get(collection) or {}
    return frozenset(conf.get("groups", ["public"]))


def visible(cfg: dict[str, Any], names: Iterable[str], groups: frozenset[str], admin: bool) -> set[str]:
    names = set(names)
    if admin:
        return names
    return {n for n in names if collection_groups(cfg, n) & groups}
