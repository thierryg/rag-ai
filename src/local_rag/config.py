"""Platform configuration: TOML file, environment overrides, default values.

Precedence order (last one wins):

1. default values from ``DEFAULTS``;
2. ``/etc/local-rag/config.toml`` (system-wide installation);
3. ``$XDG_CONFIG_HOME/local-rag/config.toml`` (per user);
4. the file named by ``$LOCAL_RAG_CONFIG`` (replaces 2 and 3 when set);
5. environment variables listed in ``ENV_OVERRIDES``.

Secrets are never stored in the file: it holds the *name* of the environment
variable that carries them (``*_env`` keys). Contract: docs/architecture/CONTRACTS.md.
"""

from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path
from typing import Any


def data_home() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")


def config_home() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")


DEFAULTS: dict[str, Any] = {
    "paths": {"db": "", "data_dir": ""},               # empty = XDG locations
    "llm": {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:0.5b",
            "api_key_env": "LOCAL_RAG_LLM_KEY", "context_window": 8192,
            "max_tokens": 1024, "temperature": 0.1, "timeout_s": 300},
    "embeddings": {"enabled": False, "base_url": "http://127.0.0.1:11434/v1",
                   "model": "bge-m3", "api_key_env": "LOCAL_RAG_EMBED_KEY",
                   "dimensions": 0, "batch_size": 32, "query_prefix": "", "document_prefix": "",
                   "timeout_s": 120, "max_chars": 6000},
    "rerank": {"enabled": False, "base_url": "http://127.0.0.1:9932/v1",
               "model": "bge-reranker-v2-m3", "api_key_env": "LOCAL_RAG_RERANK_KEY", "candidates": 40,
               "timeout_s": 30, "max_chars": 4000},
    "retrieval": {"mode": "hybrid", "k": 6, "rrf_k": 60, "lexical_candidates": 40, "vector_candidates": 40,
                  "code_chunker": "ast", "code_max_lines": 120, "code_grammar_dir": "",
                  "code_grammar_download": False},
    "api": {"host": "127.0.0.1", "port": 8780, "token_env": "LOCAL_RAG_API_TOKEN",
            "admin_token_env": "LOCAL_RAG_ADMIN_TOKEN", "allowed_origins": [],
            "webchat": True, "admin_ui": True, "max_body_bytes": 1048576,
            "rate_limit_per_minute": 120, "log_questions": False},
    "mcp": {"host": "127.0.0.1", "port": 8765, "token_env": "LOCAL_RAG_MCP_TOKEN"},
    "security": {"default_groups": ["public"], "users": {}},
    "collections": {},
}

ENV_OVERRIDES: dict[str, tuple[str, str]] = {
    "LOCAL_RAG_DB": ("paths", "db"),
    "LOCAL_RAG_LLM_URL": ("llm", "base_url"),
    "LOCAL_RAG_LLM_MODEL": ("llm", "model"),
    "LOCAL_RAG_EMBED_URL": ("embeddings", "base_url"),
    "LOCAL_RAG_EMBED_MODEL": ("embeddings", "model"),
    "LOCAL_RAG_API_HOST": ("api", "host"),
    "LOCAL_RAG_API_PORT": ("api", "port"),
}


class ConfigError(ValueError):
    pass


def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict) and k not in ("collections", "users"):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def config_files() -> list[Path]:
    explicit = os.environ.get("LOCAL_RAG_CONFIG")
    if explicit:
        return [Path(explicit).expanduser()]
    return [Path("/etc/local-rag/config.toml"), config_home() / "local-rag" / "config.toml"]


def load_config(paths: list[Path] | None = None) -> dict[str, Any]:
    """Effective configuration. Raises ``ConfigError`` if a file is invalid."""
    cfg = copy.deepcopy(DEFAULTS)
    for p in paths if paths is not None else config_files():
        if not p.is_file():
            continue
        try:
            _merge(cfg, tomllib.loads(p.read_text(encoding="utf-8")))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            raise ConfigError(f"{p}: {exc}") from exc
    for env, (section, key) in ENV_OVERRIDES.items():
        if os.environ.get(env):
            val: Any = os.environ[env]
            cfg[section][key] = int(val) if isinstance(DEFAULTS[section][key], int) else val
    if not cfg["paths"]["db"]:
        cfg["paths"]["db"] = str(data_home() / "local-rag" / "index.db")
    return cfg


def secret(section: dict[str, Any], key: str = "api_key_env") -> str | None:
    """Value of the secret whose *variable name* is stored in ``section[key]``."""
    name = section.get(key)
    return os.environ.get(name) if name else None


def default_db_path() -> Path:
    """``$LOCAL_RAG_DB``, else the configuration file, else ``$XDG_DATA_HOME/local-rag/index.db``."""
    if os.environ.get("LOCAL_RAG_DB"):
        return Path(os.environ["LOCAL_RAG_DB"]).expanduser()
    try:
        return Path(load_config()["paths"]["db"]).expanduser()
    except ConfigError:
        return data_home() / "local-rag" / "index.db"


def llm_defaults() -> dict[str, Any]:
    try:
        llm = load_config()["llm"]
    except ConfigError:
        llm = DEFAULTS["llm"]
    return {"base_url": llm["base_url"], "model": llm["model"], "api_key": secret(llm)}
