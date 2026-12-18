#!/usr/bin/env python3
"""Generates (and, on request, installs) the configuration of CLI/IDE clients.

Connects each client to:

1. the **local MCP server** ``local-rag`` (stdio by default, Streamable HTTP as an option);
2. the **local LLM** when the client supports it (OpenAI-compatible, Responses API,
   or Anthropic Messages, depending on the client).

Formats follow the official documentation as verified on 2026-12-18 (see
``docs/chapters/16-cli-clients.md``). Supported clients:
opencode, claude-code, gemini-cli, antigravity, codex, qwen-code, continue,
cline, goose, aider. ChatGPT cannot be configured locally (it requires a public
HTTPS MCP server or an OpenAI tunnel): see the documentation.

Usage ::

    python3 tools/configure_clients.py render                 # writes clients/generated/
    python3 tools/configure_clients.py render --client codex --stdout
    python3 tools/configure_clients.py install --client claude-code --scope project --yes
    python3 tools/configure_clients.py list

Safety: ``install`` never writes without ``--yes`` (otherwise: dry run), creates
a timestamped backup of every modified file, merges instead of overwriting,
and refuses to overwrite a different existing ``local-rag`` entry without ``--force``.
No secret is written: tokens are referenced by environment variable name.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER_NAME = "local-rag"
TOOLS = ["list_collections", "search_documents", "search_code", "get_source_lines",
         "get_document_metadata"]


# ----------------------------------------------------------------------- settings


@dataclass(frozen=True)
class Settings:
    python: str                      # interpreter that can import local_rag
    db: str                          # index path
    mcp_url: str = "http://127.0.0.1:8765/mcp"
    token_env: str = "LOCAL_RAG_MCP_TOKEN"
    llm_openai_url: str = "http://127.0.0.1:11434/v1"   # Ollama; llama-server: explicit port
    llm_anthropic_url: str = "http://127.0.0.1:11434"   # Ollama / llama-server (/v1/messages)
    model: str = "qwen3-coder"
    llm_key_env: str = "LOCAL_LLM_KEY"

    @property
    def mcp_args(self) -> list[str]:
        return ["-m", "local_rag.mcp_server", "--db", self.db]

    pythonpath: str | None = None    # required only if local_rag is not installed (pip install -e .)

    @property
    def mcp_env(self) -> dict[str, str]:
        return {"PYTHONPATH": self.pythonpath} if self.pythonpath else {}


@dataclass
class Artifact:
    """Configuration file produced for a client."""
    name: str                     # file name in clients/generated/<client>/
    content: str
    fmt: str                      # json | toml | yaml | env | md
    targets: dict[str, str] = field(default_factory=dict)  # scope -> installation path
    merge_key: tuple[str, ...] = ()   # JSON key to merge under (installation)


class Client(ABC):
    id: str
    label: str
    llm_support: str
    data_leaves_machine: str

    @abstractmethod
    def artifacts(self, s: Settings) -> list[Artifact]: ...


def _json(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def _stdio(s: Settings, **extra) -> dict:
    base = {"command": s.python, "args": s.mcp_args}
    if s.mcp_env:
        base["env"] = s.mcp_env
    return {**base, **extra}


def _toml_env(s: Settings, table: str) -> str:
    if not s.mcp_env:
        return ""
    lines = "\n".join(f"{k} = {json.dumps(v)}" for k, v in s.mcp_env.items())
    return f"\n[{table}.env]\n{lines}\n"


# ------------------------------------------------------------------------ clients


class OpenCode(Client):
    id, label = "opencode", "OpenCode (config V2)"
    llm_support = "OpenAI-compatible (providers.*.package openai-compatible)"
    data_leaves_machine = "no, if the provider and MCP server are local"

    def artifacts(self, s):
        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "providers": {"local": {
                "name": "Local LLM",
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": {"baseURL": s.llm_openai_url, "apiKey": f"{{env:{s.llm_key_env}}}"},
                "models": {s.model: {"name": f"{s.model} (local)"}}}},
            "model": f"local/{s.model}",
            "mcp": {"servers": {
                SERVER_NAME: {"type": "local", "command": [s.python, *s.mcp_args],
                              **({"environment": s.mcp_env} if s.mcp_env else {})},
                f"{SERVER_NAME}-http": {"type": "remote", "url": s.mcp_url, "oauth": False,
                                        "disabled": True,
                                        "headers": {"Authorization": f"Bearer {{env:{s.token_env}}}"}}}},
        }
        return [Artifact("opencode.json", _json(cfg), "json",
                         {"user": "~/.config/opencode/opencode.json", "project": "opencode.json"})]


class ClaudeCode(Client):
    id, label = "claude-code", "Claude Code"
    llm_support = "Anthropic Messages (/v1/messages): Ollama, llama-server, vLLM — not supported by Anthropic"
    data_leaves_machine = ("no with settings.local.json (local LLM); YES with a Claude model: "
                           "snippets returned by MCP are sent to Anthropic")

    def artifacts(self, s):
        mcp = {"mcpServers": {
            SERVER_NAME: {"type": "stdio", **_stdio(s)},
            f"{SERVER_NAME}-http": {"type": "http", "url": s.mcp_url,
                                    "headers": {"Authorization": f"Bearer ${{{s.token_env}}}"}}}}
        local_llm = {"env": {
            "ANTHROPIC_BASE_URL": s.llm_anthropic_url,
            "ANTHROPIC_AUTH_TOKEN": "local",
            "ANTHROPIC_API_KEY": "",
            "ANTHROPIC_MODEL": s.model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": s.model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": s.model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": s.model,
            "CLAUDE_CODE_SUBAGENT_MODEL": s.model,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_TELEMETRY": "1",
            "DISABLE_ERROR_REPORTING": "1",
            "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"},
            "skipWebFetchPreflight": True}
        env = "".join(f"--env {k}={v} " for k, v in s.mcp_env.items())
        cmd = (f"claude mcp add --transport stdio --scope project {env}{SERVER_NAME} "
               f"-- {s.python} {' '.join(s.mcp_args)}\n")
        return [
            Artifact(".mcp.json", _json(mcp), "json", {"project": ".mcp.json"}, ("mcpServers",)),
            Artifact("settings.local.json", _json(local_llm), "json",
                     {"project": ".claude/settings.local.json", "user": "~/.claude/settings.json"}),
            Artifact("claude-mcp-add.sh", cmd, "sh"),
        ]


class _GeminiFamily(Client):
    settings_paths: dict[str, str]

    def _servers(self, s):
        return {SERVER_NAME: {**_stdio(s), "timeout": 600000, "trust": False, "includeTools": TOOLS},
                f"{SERVER_NAME}-http": {"httpUrl": s.mcp_url,
                                        "headers": {"Authorization": f"Bearer ${s.token_env}"}}}


class GeminiCli(_GeminiFamily):
    id, label = "gemini-cli", "Gemini CLI"
    llm_support = "no (hosted Gemini models; GOOGLE_GEMINI_BASE_URL expects the Gemini format)"
    data_leaves_machine = "YES: prompts and MCP snippets are sent to Google"

    def artifacts(self, s):
        cfg = {"mcpServers": self._servers(s), "privacy": {"usageStatisticsEnabled": False}}
        return [Artifact("settings.json", _json(cfg), "json",
                         {"user": "~/.gemini/settings.json", "project": ".gemini/settings.json"},
                         ("mcpServers",))]


class QwenCode(_GeminiFamily):
    id, label = "qwen-code", "Qwen Code"
    llm_support = "OpenAI-compatible (modelProviders.openai[])"
    data_leaves_machine = "no, if the provider and MCP server are local"

    def artifacts(self, s):
        cfg = {"env": {s.llm_key_env: "local"},
               "security": {"auth": {"selectedType": "openai"}},
               "model": {"name": s.model},
               "modelProviders": {"openai": [{"id": s.model, "name": f"{s.model} (local)",
                                              "envKey": s.llm_key_env, "baseUrl": s.llm_openai_url}]},
               "mcpServers": self._servers(s)}
        return [Artifact("settings.json", _json(cfg), "json",
                         {"user": "~/.qwen/settings.json", "project": ".qwen/settings.json"},
                         ("mcpServers",))]


class Antigravity(Client):
    id, label = "antigravity", "Google Antigravity"
    llm_support = "no (hosted Gemini / Claude models)"
    data_leaves_machine = "YES: reasoning runs on hosted models"

    def artifacts(self, s):
        cfg = {"mcpServers": {
            SERVER_NAME: {**_stdio(s), "enabledTools": TOOLS},
            f"{SERVER_NAME}-http": {"serverUrl": s.mcp_url, "disabled": True,
                                    "headers": {"Authorization": f"Bearer ${s.token_env}"},
                                    "timeoutSeconds": 300}}}
        return [Artifact("mcp_config.json", _json(cfg), "json",
                         {"user": "~/.gemini/config/mcp_config.json",
                          "project": ".agents/mcp_config.json"}, ("mcpServers",))]


class Codex(Client):
    id, label = "codex", "OpenAI Codex CLI"
    llm_support = "Responses API only (wire_api = \"responses\"): llama-server, recent Ollama, vLLM"
    data_leaves_machine = "no with a local provider, analytics and web_search disabled"

    def artifacts(self, s):
        q = json.dumps  # basic TOML strings are JSON-compatible
        args = ", ".join(q(a) for a in s.mcp_args)
        toml = f"""# Generated by tools/configure_clients.py — merge into ~/.codex/config.toml
# (providers are ignored in a project-level .codex/config.toml).
model = {q(s.model)}
model_provider = "localllm"
web_search = "disabled"

[analytics]
enabled = false

[model_providers.localllm]
name = "Local LLM"
base_url = {q(s.llm_openai_url)}
env_key = {q(s.llm_key_env)}
wire_api = "responses"

[mcp_servers.local_rag]
command = {q(s.python)}
args = [{args}]
startup_timeout_sec = 20
tool_timeout_sec = 120
enabled_tools = [{", ".join(q(t) for t in TOOLS)}]
{_toml_env(s, "mcp_servers.local_rag")}
[mcp_servers.local_rag_http]
url = {q(s.mcp_url)}
bearer_token_env_var = {q(s.token_env)}
enabled = false
"""
        return [Artifact("config.toml", toml, "toml", {"user": "~/.codex/config.toml"})]


class Continue(Client):
    id, label = "continue", "Continue"
    llm_support = "OpenAI-compatible (provider: openai + apiBase) or provider: ollama"
    data_leaves_machine = "no, telemetry disabled in the settings"

    def artifacts(self, s):
        args = ", ".join(json.dumps(a) for a in s.mcp_args)
        yaml = f"""name: Local RAG
version: 0.0.1
schema: v1
models:
  - name: Local LLM
    provider: openai
    model: {s.model}
    apiBase: {s.llm_openai_url}
    apiKey: local
    roles: [chat, edit, apply]
    capabilities: [tool_use]
mcpServers:
  - name: {SERVER_NAME}
    type: stdio
    command: {json.dumps(s.python)}
    args: [{args}]
"""
        if s.mcp_env:
            yaml += "    env:\n" + "".join(f"      {k}: {json.dumps(v)}\n" for k, v in s.mcp_env.items())
        return [Artifact("local-rag.yaml", yaml, "yaml",
                         {"project": ".continue/mcpServers/local-rag.yaml"})]


class Cline(Client):
    id, label = "cline", "Cline"
    llm_support = "OpenAI-compatible (set in the UI, no documented file key)"
    data_leaves_machine = "partially (feature flags); telemetry can be disabled"

    def artifacts(self, s):
        cfg = {"mcpServers": {
            SERVER_NAME: {**_stdio(s), "disabled": False, "autoApprove": []},
            f"{SERVER_NAME}-http": {"type": "streamableHttp", "url": s.mcp_url, "disabled": True,
                                    "headers": {"Authorization": "Bearer <TOKEN>"}, "autoApprove": []}}}
        return [Artifact("cline_mcp_settings.json", _json(cfg), "json",
                         {"user": "~/.cline/data/settings/cline_mcp_settings.json"}, ("mcpServers",))]


class Goose(Client):
    id, label = "goose", "Goose"
    llm_support = "Ollama or OpenAI-compatible (OPENAI_HOST + OPENAI_BASE_PATH)"
    data_leaves_machine = "no (telemetry disabled by default)"

    def artifacts(self, s):
        args = ", ".join(json.dumps(a) for a in s.mcp_args)
        host = s.llm_openai_url.rsplit("/v1", 1)[0]
        yaml = f"""# Block to merge into ~/.config/goose/config.yaml (extensions section)
extensions:
  {SERVER_NAME}:
    name: {SERVER_NAME}
    type: stdio
    cmd: {json.dumps(s.python)}
    args: [{args}]
    envs: {json.dumps(s.mcp_env)}
    enabled: true
    timeout: 300
"""
        env = (f"export GOOSE_PROVIDER=openai\nexport OPENAI_HOST={host}\n"
               f"export OPENAI_BASE_PATH=v1/chat/completions\nexport OPENAI_API_KEY=local\n"
               f"export GOOSE_MODEL={s.model}\nexport GOOSE_TELEMETRY_ENABLED=false\n")
        return [Artifact("config.extensions.yaml", yaml, "yaml"), Artifact("goose.env", env, "env")]


class Aider(Client):
    id, label = "aider", "Aider"
    llm_support = "OpenAI-compatible (openai/ model prefix)"
    data_leaves_machine = "no (analytics disabled)"

    def artifacts(self, s):
        yaml = (f"# Aider does not support MCP: only the local LLM is configured.\n"
                f"model: openai/{s.model}\nopenai-api-base: {s.llm_openai_url}\n"
                f"openai-api-key: local\nanalytics-disable: true\n")
        return [Artifact(".aider.conf.yml", yaml, "yaml", {"project": ".aider.conf.yml"})]


CLIENTS: dict[str, Client] = {c.id: c for c in (OpenCode(), ClaudeCode(), GeminiCli(), QwenCode(),
                                                 Antigravity(), Codex(), Continue(), Cline(), Goose(),
                                                 Aider())}


# ------------------------------------------------------------------- installation


class InstallError(Exception):
    pass


def _deep_get(obj: dict, keys: tuple[str, ...]) -> dict:
    for k in keys:
        obj = obj.setdefault(k, {})
    return obj


def merge_json(existing: dict, generated: dict, key: tuple[str, ...], force: bool) -> dict:
    """Merges the entries of ``generated[key]`` into ``existing[key]``.

    An existing entry with the same name but different content is a conflict,
    unless ``force`` is set. The user's other keys are preserved.
    """
    if not key:
        for k, v in generated.items():
            if k in existing and existing[k] != v and not force:
                raise InstallError(f"key {k!r} already defined differently (use --force)")
            existing[k] = v
        return existing
    dst, src = _deep_get(existing, key), _deep_get(generated, key)
    for name, entry in src.items():
        if name in dst and dst[name] != entry and not force:
            raise InstallError(f"entry {'.'.join(key)}.{name} already defined differently (--force)")
        dst[name] = entry
    return existing


def install(client: Client, s: Settings, scope: str, project_dir: Path, apply: bool,
            force: bool, out=sys.stdout) -> list[Path]:
    written = []
    for art in client.artifacts(s):
        target = art.targets.get(scope)
        if not target:
            continue
        path = Path(target).expanduser()
        if not path.is_absolute():
            path = project_dir / path
        if art.fmt == "json" and path.exists():
            try:
                current = json.loads(path.read_text(encoding="utf-8") or "{}")
            except json.JSONDecodeError as exc:
                raise InstallError(f"{path} is not valid JSON ({exc}); not modified") from exc
            content = _json(merge_json(current, json.loads(art.content), art.merge_key, force))
        elif path.exists():
            raise InstallError(f"{path} already exists ({art.fmt}): manual merge required, "
                               f"see clients/generated/{client.id}/{art.name}")
        else:
            content = art.content
        if not apply:
            print(f"[dry run] would write {path} ({len(content)} bytes)", file=out)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            backup = path.with_name(f"{path.name}.bak-{dt.datetime.now():%Y%m%d%H%M%S}")
            shutil.copy2(path, backup)
            print(f"backup: {backup}", file=out)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
        written.append(path)
        print(f"written: {path}", file=out)
    if not written and apply:
        print(f"no '{scope}' target for {client.id}", file=out)
    return written


# --------------------------------------------------------------------------- main


def default_settings(args) -> Settings:
    venv_python = ROOT / ".venv" / "bin" / "python"
    python = args.python or (str(venv_python) if venv_python.exists() else sys.executable)
    # Without the project venv (package not installed), the server needs src/ in PYTHONPATH.
    pythonpath = args.pythonpath or (None if venv_python.exists() or args.python else str(ROOT / "src"))
    db = args.db or str(Path("~/.local/share/local-rag/index.db").expanduser())
    kw = {k: v for k, v in {"mcp_url": args.mcp_url, "llm_openai_url": args.llm_url,
                            "llm_anthropic_url": args.llm_anthropic_url, "model": args.model}.items() if v}
    return Settings(python=python, db=db, pythonpath=pythonpath, **kw)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("action", choices=("render", "install", "list"))
    p.add_argument("--client", choices=sorted(CLIENTS), action="append")
    p.add_argument("--scope", choices=("user", "project"), default="project")
    p.add_argument("--project-dir", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, default=ROOT / "clients" / "generated")
    p.add_argument("--stdout", action="store_true")
    p.add_argument("--yes", action="store_true", help="actually write files (otherwise dry run)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--python")
    p.add_argument("--db")
    p.add_argument("--pythonpath", help="add this path to the MCP server PYTHONPATH")
    p.add_argument("--mcp-url")
    p.add_argument("--llm-url", help="OpenAI-compatible URL of the local LLM")
    p.add_argument("--llm-anthropic-url", help="Anthropic-compatible URL (Claude Code)")
    p.add_argument("--model")
    args = p.parse_args(argv)
    s = default_settings(args)
    selected = [CLIENTS[c] for c in (args.client or sorted(CLIENTS))]

    if args.action == "list":
        for c in selected:
            print(f"{c.id:<12} {c.label:<24} local LLM: {c.llm_support}\n{'':<37} data: "
                  f"{c.data_leaves_machine}")
        return 0
    if args.action == "render":
        for c in selected:
            for art in c.artifacts(s):
                if args.stdout:
                    print(f"# ---- {c.id}/{art.name}\n{art.content}")
                    continue
                dest = args.out / c.id / art.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(art.content, encoding="utf-8")
                print(f"{dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest}")
        return 0
    if not args.client:
        p.error("install requires --client")
    try:
        for c in selected:
            install(c, s, args.scope, args.project_dir.resolve(), args.yes, args.force)
    except InstallError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
