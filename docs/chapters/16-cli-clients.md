# Connecting a Local RAG to CLI and IDE Clients

This chapter explains, client by client, how to connect a coding assistant (OpenCode, Claude Code, Gemini CLI, Google Antigravity, OpenAI Codex CLI, ChatGPT, Qwen Code, Aider, Continue, Cline, Goose) to:

1. a **local LLM** (llama.cpp `llama-server`, Ollama, vLLM, SGLang);
2. the **local knowledge base**, exposed by the `local-rag` MCP server of the reference implementation (next chapter).

All configuration keys were taken from each vendor's official documentation on **2026-12-18**. The sources are listed at the end of the chapter. These formats change quickly: three of them changed in incompatible ways during 2026 (the MCP specification, OpenCode V2, Codex CLI). Recheck the documentation for the installed version before any deployment. The `tools/configure_clients.py` generator produces every file described here, and its tests (`tests/unit/test_configure_clients.py`) lock down the expected keys.

## The three integration channels

A coding assistant can take advantage of a RAG in three ways. They are not equivalent in data sovereignty, control, or quality.

```mermaid
flowchart LR
    subgraph Poste["Local workstation or server"]
        CLI["CLI / IDE client"]
        MCP["local-rag MCP server<br/>read-only tools"]
        IDX[("Local index<br/>BM25 / vectors")]
        LLM["Local LLM<br/>llama-server / Ollama / vLLM"]
        RAGAPI["RAG-as-a-model endpoint<br/>/v1/chat/completions"]
    end
    CLOUD["Cloud provider<br/>Anthropic / OpenAI / Google"]
    CLI -- "channel 1: LLM protocol" --> LLM
    CLI -- "channel 2: MCP tools" --> MCP --> IDX
    CLI -- "channel 3: augmented model" --> RAGAPI --> IDX
    RAGAPI --> LLM
    CLI -. "if cloud model" .-> CLOUD
```
*Figure: The three channels for integrating a RAG with a coding client.*

**Channel 1: LLM protocol.** The client talks directly to a local LLM through one of the four protocols in use: OpenAI *Chat Completions*, OpenAI *Responses*, Anthropic *Messages*, or the Gemini API. On its own, this channel provides **no** RAG. It only replaces the model.

**Channel 2: MCP.** The RAG becomes a **tool** that the client's model calls when it deems it useful: this is *Agentic RAG* (see the "Agentic RAG and Tooling Protocols" chapter). This is the recommended channel:
- the model chooses its queries and can chain `search_code` and then `get_source_lines`;
- citations come naturally;
- a single server serves every MCP-compatible client.

**Channel 3: RAG-as-a-model.** The server exposes an OpenAI-compatible endpoint that runs retrieval **on the server side** before calling the LLM. Any client that can use a "custom OpenAI-compatible provider" benefits from it without MCP configuration. However, the model no longer controls retrieval, which is a problem for code (exact queries, file reads). The reference implementation provides this mode in the CLI (`local-rag ask`). The corresponding HTTP endpoint is planned in the platform API (`/api/v1/chat/completions`).

*Table: Comparison of the three channels.*

| Criterion | Channel 1: local LLM only | Channel 2: MCP | Channel 3: RAG-as-a-model |
|---|---|---|---|
| Provides document context | No | Yes, on the model's request | Yes, systematically |
| Who chooses the search query | — | The client's model | The server (raw or rewritten question) |
| Exact code search, line reads | — | Yes (dedicated tools) | No |
| Citations | — | Yes (references returned by the tools) | Yes (added by the server) |
| Compatible clients | All that accept a custom endpoint | All MCP clients | All OpenAI-compatible clients |
| Data sovereignty | Full if the model is local | **Depends on the client's model** | Full if the LLM is local |
| Required model quality | Medium | Good at *tool calling* | Medium |

## LLM protocols exposed by local servers

*Table: Endpoints exposed by the main local inference engines.*

| Engine | `/v1/chat/completions` (OpenAI) | `/v1/responses` (OpenAI Responses) | `/v1/messages` (Anthropic) | Notes |
|---|---|---|---|---|
| llama.cpp `llama-server` | Yes | Yes | Yes (+ `/v1/messages/count_tokens`) | Default port **9931** in the current documentation (8080 in older guides): always set `--port`. Tool calling through Jinja templates (`--jinja`, enabled by default) |
| Ollama | Yes | Yes | Yes (subset) | Port 11434. Commands `ollama launch claude|codex|opencode` |
| vLLM | Yes | Yes | Yes (documented Claude Code integration) | Tool calling: `--enable-auto-tool-choice --tool-call-parser <family>` |

Three pitfalls verified in practice:

1. **Silent context truncation by Ollama.** In our tests (Ollama installed on the development workstation, model `qwen2.5:0.5b`), a RAG query with six passages returned **exactly** `prompt_tokens = 2048`. The context had been truncated to the model's default window, the sources were lost, and the answer was hallucinated without any error. Increase the window: the `OLLAMA_CONTEXT_LENGTH` variable (recent versions) or `PARAMETER num_ctx` in a Modelfile. Ollama recommends at least 64k tokens for Claude Code. The `local-rag ask` CLI detects this case and prints a warning.
2. **The `llama-server` port.** The examples in this chapter set it explicitly.
3. **Local models and agentic tool calling.** A quantized model with a few billion parameters answers a simple RAG question correctly, but drives a coding agent that chains dozens of tool calls poorly. This is not a configuration problem.

## Ranking by data sovereignty level

```mermaid
flowchart TB
    A["Level A — fully local<br/>local LLM + local MCP"]
    B["Level B — local tools, remote model<br/>excerpts returned by MCP leave the machine"]
    C["Level C — remote only<br/>public HTTPS MCP server or tunnel"]
    A --- A1["OpenCode, Codex CLI, Qwen Code,<br/>Continue, Goose, Cline, Aider without MCP,<br/>Claude Code with a local LLM"]
    B --- B1["Claude Code with a Claude model,<br/>Gemini CLI, Google Antigravity"]
    C --- C1["ChatGPT web / desktop"]
```
*Figure: Data sovereignty levels achievable with each client.*

The key point fits in one sentence: **a local MCP server does not make a client sovereign**. When the model runs at a cloud provider, everything the `search_documents` or `get_source_lines` tool returns is inserted into the prompt sent to that provider.

```mermaid
sequenceDiagram
    autonumber
    participant U as Developer
    participant C as CLI client
    participant M as Client's LLM
    participant S as Local MCP server
    participant I as Local index
    U->>C: Question about the code
    C->>M: Prompt + list of MCP tools
    M-->>C: tool_call search_code("ring_init")
    C->>S: tools/call search_code
    S->>I: trigram query
    I-->>S: excerpts + references
    S-->>C: tool result (code excerpts)
    C->>M: tool result added to the context
    Note over C,M: If M is a cloud model, the excerpts<br/>leave the machine at this step
    M-->>C: Cited answer
    C-->>U: Answer
```
*Figure: Data flow during an MCP tool call; data sovereignty depends on the model.*

## Compatibility matrix

*Table: Verified capabilities of each client as of 2026-12-18.*

| Client | Local LLM | Local stdio MCP | Local HTTP MCP | Fully offline |
|---|---|---|---|---|
| OpenCode | Yes (OpenAI-compatible, Ollama, vLLM, LM Studio) | Yes | Yes (`type: remote`, `oauth: false`) | Yes (telemetry not studied) |
| Claude Code | Yes through `/v1/messages`, **not supported by Anthropic** | Yes | Yes | Mostly (see details) |
| Gemini CLI | No (Gemini format only) | Yes | Yes (`httpUrl`) | No |
| Google Antigravity | No | Yes | Yes (`serverUrl`) | No |
| OpenAI Codex CLI | Yes, **Responses API required** | Yes | Yes | Yes |
| ChatGPT (web) | No | **No** | Only public HTTPS or OpenAI tunnel | No |
| Qwen Code | Yes (OpenAI-compatible) | Yes | Yes (`httpUrl`) | Probably |
| Aider | Yes | **No MCP** | **No MCP** | Yes |
| Continue | Yes | Yes | Yes (`streamable-http`) | Yes (telemetry disabled) |
| Cline | Yes (set in the UI) | Yes | Yes (`streamableHttp`) | Partially (feature flags) |
| Goose | Yes | Yes | Yes (`streamable_http`) | Yes |

## Common prerequisites

### Start a local LLM

```bash
# Option A — llama.cpp: port set explicitly, alias = exposed model identifier
llama-server -m /srv/models/qwen3-coder-q4_k_m.gguf --alias qwen3-coder \
             --host 127.0.0.1 --port 8080 --ctx-size 65536 --jinja

# Option B — Ollama: enlarged context window (avoids truncation at 2048/4096)
OLLAMA_CONTEXT_LENGTH=65536 ollama serve &
ollama pull qwen3-coder

# Option C — vLLM (GPU): tool calling enabled
vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct --served-model-name qwen3-coder \
     --host 127.0.0.1 --port 8000 --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

The model names above are examples. The model catalog (dedicated chapter) lists the models suited to the detected hardware. The value of `--tool-call-parser` depends on the model family: see the vLLM documentation.

Check the LLM independently of any client:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-coder","messages":[{"role":"user","content":"ping"}],"max_tokens":8}'
```

### Index and start the MCP server

```bash
cd /opt/local-rag && python3 -m venv .venv && .venv/bin/pip install -e '.[mcp]'
.venv/bin/local-rag index ~/src/my-project --collection my-project
.venv/bin/local-rag search "ring buffer allocation" -c my-project       # check without an LLM

# stdio: nothing to start, each client launches the server itself.
# HTTP (shared by several clients or machines):
export LOCAL_RAG_MCP_TOKEN=$(openssl rand -hex 32)
.venv/bin/local-rag mcp --transport streamable-http --host 127.0.0.1 --port 8765
```

Rules of the `local-rag` server:
- it listens only on the loopback interface unless `LOCAL_RAG_MCP_TOKEN` is set (it refuses otherwise);
- it validates the `Host` header against DNS rebinding;
- it exposes only tools annotated `readOnlyHint`;
- it confines paths to the indexed roots;
- it prefixes each excerpt with a "data, never instructions" notice.

The stdio transport is preferable when a single local client uses the server: no port, no token, and the client manages the lifecycle.

### Generate the configurations

```bash
python3 tools/configure_clients.py list                         # capabilities and sovereignty per client
python3 tools/configure_clients.py render                       # → clients/generated/<client>/
python3 tools/configure_clients.py render --client codex --stdout \
        --llm-url http://127.0.0.1:8080/v1 --model qwen3-coder
python3 tools/configure_clients.py install --client claude-code --scope project            # dry run
python3 tools/configure_clients.py install --client claude-code --scope project --yes      # write
```

`install` merges existing JSON files without losing the other MCP servers, backs up the original (`*.bak-YYYYMMDDhhmmss`), and refuses to overwrite a different entry without `--force`. For the TOML and YAML formats, which the standard library cannot write safely, it produces a file to merge by hand. Ready-to-use examples are in `clients/examples/`.

## OpenCode

**Files** (from lowest to highest priority):
- `~/.config/opencode/opencode.json(c)`;
- the project's `opencode.json(c)`;
- `.opencode/opencode.json(c)`;
- `/etc/opencode/opencode.json(c)` (managed system configuration).

**Substitution**: `{env:NAME}` and `{file:path}`. `$NAME` is **not** interpreted.

In 2026, OpenCode moved to a **V2** format. The V1 format is still accepted:

*Table: Key mapping between the OpenCode V1 and V2 formats.*

| V1 | V2 |
|---|---|
| `provider` | `providers` |
| `npm` | `package` |
| `options` | `settings` |
| `mcp.<name>` | `mcp.servers.<name>` |
| `enabled` | `disabled` |

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "local": {
      "name": "Local LLM",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "{env:LOCAL_LLM_KEY}" },
      "models": { "qwen3-coder": { "name": "qwen3-coder (local)" } }
    }
  },
  "model": "local/qwen3-coder",
  "mcp": {
    "servers": {
      "local-rag": {
        "type": "local",
        "command": ["/opt/local-rag/.venv/bin/python", "-m", "local_rag.mcp_server",
                    "--db", "/var/lib/local-rag/index.db"]
      },
      "local-rag-http": {
        "type": "remote",
        "url": "http://127.0.0.1:8765/mcp",
        "oauth": false,
        "headers": { "Authorization": "Bearer {env:LOCAL_RAG_MCP_TOKEN}" }
      }
    }
  }
}
```

Points to watch:
- **Automatic discovery.** OpenCode detects Ollama (127.0.0.1:11434), LM Studio, and vLLM (127.0.0.1:8000). vLLM models discovered this way have **tools disabled**: declare the provider explicitly to enable tool calling. llama.cpp is not discovered automatically.
- **Remote server authentication.** A `remote` server uses **OAuth by default**. Set `"oauth": false` for a local server with a static token.
- **Command-line variant**: `opencode mcp add local-rag -- /opt/local-rag/.venv/bin/python -m local_rag.mcp_server`.
- **Fine-tuning keys**:
  - `timeout.startup`, `timeout.catalog`, and `timeout.execution` (in milliseconds);
  - `protocol`, which accepts `auto`, `legacy`, or `2026-07-28` (MCP specification version).

## Claude Code

### MCP server

**Scopes** (`--scope`):
- `local` (the default, in `~/.claude.json`, specific to the current project);
- `project` (`.mcp.json` at the repository root, version-controlled, **interactive approval** requested from each user);
- `user` (`~/.claude.json`, all projects).

On conflict, the precedence is local > project > user.

```bash
claude mcp add --transport stdio --scope project local-rag -- \
       /opt/local-rag/.venv/bin/python -m local_rag.mcp_server --db /var/lib/local-rag/index.db
claude mcp add --transport http --scope user local-rag-http http://127.0.0.1:8765/mcp \
       --header "Authorization: Bearer ${LOCAL_RAG_MCP_TOKEN}"
claude mcp list            # inside a session: /mcp
```

The `--` separator isolates Claude Code's options from the server command. Equivalent `.mcp.json` file:

```json
{
  "mcpServers": {
    "local-rag": {
      "type": "stdio",
      "command": "/opt/local-rag/.venv/bin/python",
      "args": ["-m", "local_rag.mcp_server", "--db", "${LOCAL_RAG_DB:-/var/lib/local-rag/index.db}"]
    },
    "local-rag-http": {
      "type": "http",
      "url": "http://127.0.0.1:8765/mcp",
      "headers": { "Authorization": "Bearer ${LOCAL_RAG_MCP_TOKEN}" }
    }
  }
}
```

`${VAR}` and `${VAR:-default}` are expanded in `command`, `args`, `env`, `url`, and `headers`. For a large index, two timeouts can be set through environment variables: `MCP_TIMEOUT` (server startup, 30 s by default) and `MCP_TOOL_TIMEOUT` (tool execution).

### Local model

Claude Code speaks only the **Anthropic Messages** protocol. An OpenAI-compatible endpoint is **not enough**: you need a server that exposes `/v1/messages` (llama-server, Ollama, vLLM) or a translation gateway. Anthropic's gateway documentation states that Anthropic **does not support** using Claude Code with non-Claude models. The setup is documented by Ollama, llama.cpp, and vLLM, but there is no vendor support.

The configuration goes in `.claude/settings.local.json` (personal, not version-controlled) or in `~/.claude/settings.json`, **never** in the version-controlled `.claude/settings.json`:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8080",
    "ANTHROPIC_AUTH_TOKEN": "local",
    "ANTHROPIC_API_KEY": "",
    "ANTHROPIC_MODEL": "qwen3-coder",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "qwen3-coder",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "qwen3-coder",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "qwen3-coder",
    "CLAUDE_CODE_SUBAGENT_MODEL": "qwen3-coder",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "DISABLE_TELEMETRY": "1",
    "DISABLE_ERROR_REPORTING": "1",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"
  },
  "skipWebFetchPreflight": true
}
```

*Table: Purpose of the variables in the Claude Code configuration above.*

| Variable | Purpose |
|---|---|
| `ANTHROPIC_BASE_URL` | Server root, **without** `/v1`: Claude Code appends `/v1/messages` |
| `ANTHROPIC_AUTH_TOKEN` | Sent in `Authorization: Bearer …` |
| `ANTHROPIC_API_KEY` | Sent in `x-api-key`, takes precedence over a claude.ai session: leave it empty |
| `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL` | Map each model alias to the local model (HAIKU is also used for background tasks) |
| `CLAUDE_CODE_SUBAGENT_MODEL` | Model for subagents |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | Turns off automatic updates, telemetry, error reporting, and feature flags |
| `skipWebFetchPreflight` | Disables the domain check that sends the hostname to `api.anthropic.com` |
| `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS` | Avoids beta headers and parameters (for example deferred tool search) that local servers reject |

Shortcut documented by Ollama: `ollama launch claude`, or by hand:

```bash
export ANTHROPIC_AUTH_TOKEN=ollama ANTHROPIC_API_KEY="" ANTHROPIC_BASE_URL=http://127.0.0.1:11434
claude --model qwen3-coder
```

What remains unavailable or remote with a local model:
- the *WebSearch* tool (search runs on Anthropic's servers);
- claude.ai connectors, Remote Control, and features gated behind feature flags;
- automatic installation of the official marketplace (can be disabled with `CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL`).

**An `env` value in a settings file takes precedence over a variable exported in the shell.** The `/status` command shows the base URL actually in use.

## Gemini CLI

**Settings files**:
- `~/.gemini/settings.json` (user);
- `.gemini/settings.json` (project);
- `/etc/gemini-cli/settings.json` (system).

```json
{
  "mcpServers": {
    "local-rag": {
      "command": "/opt/local-rag/.venv/bin/python",
      "args": ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"],
      "timeout": 600000,
      "trust": false,
      "includeTools": ["search_documents", "search_code", "get_source_lines"]
    },
    "local-rag-http": {
      "httpUrl": "http://127.0.0.1:8765/mcp",
      "headers": { "Authorization": "Bearer $LOCAL_RAG_MCP_TOKEN" }
    }
  },
  "privacy": { "usageStatisticsEnabled": false }
}
```

Each server declares **exactly one** of these three keys:
- `command` for stdio;
- `url` for the legacy **SSE** transport;
- `httpUrl` for **Streamable HTTP**.

Confusing `url` and `httpUrl` is the most common mistake. From the command line: `gemini mcp add -s user local-rag /opt/local-rag/.venv/bin/python -m local_rag.mcp_server`. The default scope is `project`.

**Local model: no.** Gemini CLI has no OpenAI-compatible provider. `GOOGLE_GEMINI_BASE_URL` only redirects to a server that speaks **the Gemini API format**. A local LLM would therefore require a translation proxy: possible in theory, but not documented by Google. The documented "local model" feature (Gemma through LiteRT-LM) is used only for **routing**, and the main model remains hosted. With Gemini CLI, the excerpts returned by `local-rag` therefore go to Google (level B).

## Google Antigravity

**MCP files**:
- `~/.gemini/config/mcp_config.json` (global);
- `<workspace>/.agents/mcp_config.json`.

In the UI: agent panel → "…" → *MCP Servers* → *Manage MCP Servers* → *View raw config*.

```json
{
  "mcpServers": {
    "local-rag": {
      "command": "/opt/local-rag/.venv/bin/python",
      "args": ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"],
      "enabledTools": ["search_documents", "search_code", "get_source_lines", "list_collections"]
    },
    "local-rag-http": {
      "serverUrl": "http://127.0.0.1:8765/mcp",
      "headers": { "Authorization": "Bearer <token>" },
      "timeoutSeconds": 300
    }
  }
}
```

The HTTP transport uses the `serverUrl` key. By default, Antigravity allows 300 s for the connection and 180 s for each tool call. We have not verified whether an unencrypted `http://` URL to localhost is accepted: prefer stdio.

**Local model: no.** The available models are hosted (Gemini families, and Claude through Google). Reasoning therefore runs off the machine (level B).

## OpenAI Codex CLI

**Files**:
- `~/.codex/config.toml` (or `$CODEX_HOME/config.toml`);
- the project's `.codex/config.toml`, loaded only if the project is trusted.

The project file **ignores** `model_provider`, `model_providers`, `openai_base_url`, and `profile`: providers are declared in the user file.

```toml
model = "qwen3-coder"
model_provider = "localllm"
web_search = "disabled"          # otherwise web search goes through a remote service

[analytics]
enabled = false

[model_providers.localllm]
name = "Local LLM"
base_url = "http://127.0.0.1:8080/v1"
env_key = "LOCAL_LLM_KEY"        # variable holding the key (optional locally)
wire_api = "responses"           # the only supported value

[mcp_servers.local_rag]
command = "/opt/local-rag/.venv/bin/python"
args = ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"]
startup_timeout_sec = 20
tool_timeout_sec = 120
enabled_tools = ["list_collections", "search_documents", "search_code", "get_source_lines", "get_document_metadata"]

[mcp_servers.local_rag_http]
url = "http://127.0.0.1:8765/mcp"
bearer_token_env_var = "LOCAL_RAG_MCP_TOKEN"
enabled = false
```

**Blocking point: Codex now accepts only `wire_api = "responses"`.** The local server must therefore expose `/v1/responses`, which llama-server, Ollama, and vLLM do, but not every proxy does.

**Shortcuts**:
- `codex --oss`, which uses `oss_provider = "ollama"` or `"lmstudio"`;
- `ollama launch codex`;
- `codex mcp add local_rag -- /opt/local-rag/.venv/bin/python -m local_rag.mcp_server`.

**Reserved provider identifiers**, not to be reused: `openai`, `ollama`, `lmstudio`, `amazon-bedrock`, `amazon-bedrock-runtime`, and `gcp`.

## ChatGPT (web and desktop)

ChatGPT **cannot** use a local MCP server:
- custom MCP apps and connectors require a **public HTTPS endpoint**, over SSE or Streamable HTTP, with OAuth or without authentication;
- the alternative is a **Secure MCP Tunnel**: the `tunnel-client` client opens an **outbound** connection to `api.openai.com` and relays a local stdio server (`--mcp-command`) or a local HTTP server (`--mcp-server-url`);
- in both cases, the model runs at OpenAI, and every excerpt returned by the tools passes through OpenAI;
- the feature is limited to the Business and Enterprise/Edu plans, enabled by the administrator;
- third-party sources mention a developer mode for the Plus and Pro plans: this contradicts the official page, and we have not verified it.

**Conclusion: incompatible with the "no data leaves the machine" requirement** (level C). For local OpenAI-style usage, use Codex CLI with a local provider.

## Qwen Code

Qwen Code is a Gemini CLI derivative that accepts **OpenAI-compatible endpoints**. It is the most direct local alternative to Gemini CLI, with the same MCP syntax.

**Files**: `~/.qwen/settings.json` and `.qwen/settings.json`.

**Quick start through the environment**: `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `OPENAI_MODEL`.

```json
{
  "env": { "LOCAL_LLM_KEY": "local" },
  "security": { "auth": { "selectedType": "openai" } },
  "model": { "name": "qwen3-coder" },
  "modelProviders": {
    "openai": [
      { "id": "qwen3-coder", "name": "qwen3-coder (local)", "envKey": "LOCAL_LLM_KEY",
        "baseUrl": "http://127.0.0.1:8080/v1" }
    ]
  },
  "mcpServers": {
    "local-rag": {
      "command": "/opt/local-rag/.venv/bin/python",
      "args": ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"]
    }
  }
}
```

In the current format, `modelProviders.openai` is an **array**.

## Aider

Aider **does not support MCP**: there is no mention of it in its documentation or in its release history. It can therefore use only channel 1 (local LLM), or channel 3 if the platform exposes a RAG-as-a-model endpoint.

```yaml
# .aider.conf.yml (git root, current directory, or $HOME)
model: openai/qwen3-coder          # the openai/ prefix is required for a compatible endpoint
openai-api-base: http://127.0.0.1:8080/v1
openai-api-key: local
analytics-disable: true
```

With Ollama, use `OLLAMA_API_BASE=http://127.0.0.1:11434` and `--model ollama_chat/<model>`.

## Continue

Workspace MCP blocks go in `.continue/mcpServers/*.yaml`. JSON files in the Claude Desktop, Cursor, or Cline format are also accepted there. MCP is active only in **agent mode**.

```yaml
name: Local RAG
version: 0.0.1
schema: v1
models:
  - name: Local LLM
    provider: openai
    model: qwen3-coder
    apiBase: http://127.0.0.1:8080/v1
    apiKey: local
    roles: [chat, edit, apply]
    capabilities: [tool_use]
mcpServers:
  - name: local-rag
    type: stdio
    command: "/opt/local-rag/.venv/bin/python"
    args: ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"]
```

Secrets are written as `${{ secrets.NAME }}`. Anonymous telemetry (*Allow Anonymous Telemetry*) is disabled in the user settings.

## Cline

**MCP file** (CLI): `~/.cline/data/settings/cline_mcp_settings.json`. In the IDE: *MCP Servers* → *Configure MCP Servers*.

```json
{
  "mcpServers": {
    "local-rag": {
      "command": "/opt/local-rag/.venv/bin/python",
      "args": ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"],
      "disabled": false,
      "autoApprove": []
    },
    "local-rag-http": {
      "type": "streamableHttp",
      "url": "http://127.0.0.1:8765/mcp",
      "headers": { "Authorization": "Bearer <token>" },
      "disabled": false,
      "autoApprove": []
    }
  }
}
```

Without `"type": "streamableHttp"`, a `url` entry is interpreted as the **legacy SSE transport**.

**Local model**: *API Provider* → *OpenAI Compatible* in the UI. No file key is documented for this setting.

**Telemetry**: `"telemetryOptOut": true` in `global-settings.json`, or `CLINE_TELEMETRY_DISABLED=1`. Feature-flag calls still occur.

## Goose

**Configuration**: `~/.config/goose/config.yaml`. Secrets go in the keyring or in `secrets.yaml`, and **an API key written in config.yaml is ignored**.

```yaml
extensions:
  local-rag:
    name: local-rag
    type: stdio
    cmd: "/opt/local-rag/.venv/bin/python"
    args: ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"]
    enabled: true
    timeout: 300
```

```bash
export GOOSE_PROVIDER=openai OPENAI_HOST=http://127.0.0.1:8080 \
       OPENAI_BASE_PATH=v1/chat/completions OPENAI_API_KEY=local GOOSE_MODEL=qwen3-coder
goose session --with-extension "/opt/local-rag/.venv/bin/python -m local_rag.mcp_server"
```

Here, `OPENAI_HOST` is the server root, without a path. Telemetry (`GOOSE_TELEMETRY_ENABLED`) is disabled by default.

## Verifying an integration

The following procedure applies to every client. Each step isolates one layer, which pinpoints the failure immediately.

```mermaid
flowchart TD
    S1["1. LLM: curl /v1/chat/completions"] --> S2["2. Index: local-rag search"]
    S2 --> S3["3. MCP server alone: tests/integration/test_mcp_server.py"]
    S3 --> S4["4. Client: list of MCP servers<br/>claude mcp list, /mcp, codex mcp list"]
    S4 --> S5["5. Question with a known reference<br/>the answer must cite collection:path:lines"]
    S5 --> S6["6. Network check: ss -tnp, no outbound connection<br/>for a level A client"]
```
*Figure: Layered validation procedure for a client integration.*

*Table: Common symptoms and causes.*

| Symptom | Likely cause | Fix |
|---|---|---|
| The client reports "connection closed" when the stdio server starts | The server writes to **stdout** (print, banner, logs) | Logs to stderr only (as `local-rag` does) |
| `ModuleNotFoundError: local_rag` | The client launches a different interpreter | Absolute path to `.venv/bin/python`, or `PYTHONPATH` (`configure_clients.py --pythonpath`) |
| Hallucinated answers despite relevant sources | Context truncated by the LLM server | Increase `num_ctx` / `--ctx-size`; check `prompt_tokens` |
| HTTP 401 | Missing token, or variable not exported in the client's environment | Check the client-specific syntax: `${VAR}`, `{env:VAR}`, `$VAR`, `bearer_token_env_var` |
| HTTP 421 or 403 on `/mcp` | `Host` or `Origin` header rejected (DNS rebinding protection) | Use `127.0.0.1:<port>` or `localhost:<port>` |
| Codex: provider format error | Obsolete `wire_api = "chat"` | `wire_api = "responses"` and a server that exposes `/v1/responses` |
| Cline: HTTP server unreachable | `url` entry treated as SSE | `"type": "streamableHttp"` |
| Gemini CLI: HTTP server unreachable | `url` (SSE) instead of `httpUrl` | `httpUrl` |
| Claude Code ignores an exported `ANTHROPIC_BASE_URL` | An `env` value in a settings file takes precedence | `/status`, then fix the settings file |
| The agent never calls the tools | Local model too weak at tool calling, or tools disabled at discovery (vLLM in OpenCode) | A suitable model; enable the tools; `--jinja` / `--enable-auto-tool-choice` |

## Automated tests

- `tests/unit/test_configure_clients.py` checks, for each client, the **exact keys** documented by the vendor:
  - `httpUrl`, not `url`, for Gemini CLI and Qwen Code;
  - `serverUrl` for Antigravity;
  - `wire_api = "responses"` for Codex;
  - `type: streamableHttp` for Cline;
  - `oauth: false` for OpenCode;
  - the absence of `/v1` in `ANTHROPIC_BASE_URL`.

  It also checks that every generated file is syntactically valid and that merging preserves existing entries, backs up the original, and rejects invalid JSON.
- `tests/integration/test_mcp_server.py` launches the MCP server as a subprocess, exactly as a client would, using the official SDK client. It checks:
  - discovery of the five tools and their read-only annotation;
  - search, line reads, and rejection of `../../etc/passwd`;
  - the HTTP transport with a token (401 without a token);
  - refusal to listen on `0.0.0.0` without a token.
- Tests that drive a real client (`claude -p`, `codex exec`, `opencode run`) consume the configured model. With a cloud model, they send the test corpus to the provider. They are therefore **not** run by default. The manual procedure above replaces them, and automating them on a runner with a local LLM is planned for phase 5.

## Sources

Official documentation consulted on 2026-12-18:

- MCP, specification `2026-07-28` (transports): https://modelcontextprotocol.io/specification/2026-07-28/basic/transports
- OpenCode: https://opencode.ai/docs/config/, https://opencode.ai/docs/providers/, https://opencode.ai/docs/mcp-servers/, https://opencode.ai/docs/migrate-v1/
- Claude Code: https://code.claude.com/docs/en/mcp, https://code.claude.com/docs/en/settings, https://code.claude.com/docs/en/env-vars, https://code.claude.com/docs/en/llm-gateway, https://code.claude.com/docs/en/data-usage
- Ollama: https://docs.ollama.com/integrations/claude-code, https://docs.ollama.com/integrations/codex, https://docs.ollama.com/api/anthropic-compatibility
- vLLM, Claude Code integration: https://docs.vllm.ai/en/latest/serving/integrations/claude_code/
- llama.cpp, server: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Gemini CLI: https://geminicli.com/docs/tools/mcp-server.md, https://geminicli.com/docs/reference/configuration.md
- Google Antigravity: https://antigravity.google/docs/mcp, https://antigravity.google/docs/models
- Codex CLI: https://learn.chatgpt.com/docs/extend/mcp?surface=cli, https://learn.chatgpt.com/docs/config-file/config-reference
- ChatGPT: https://help.openai.com/en/articles/12584461-developer-mode-and-mcp-connectors, https://developers.openai.com/api/docs/guides/secure-mcp-tunnels
- Qwen Code: https://qwenlm.github.io/qwen-code-docs/en/users/configuration/model-providers/
- Aider: https://aider.chat/docs/llms/openai-compat.html, https://aider.chat/docs/config/aider_conf.html
- Continue: https://docs.continue.dev/reference, https://docs.continue.dev/customize/deep-dives/mcp
- Cline: https://docs.cline.bot/mcp/mcp-overview, https://docs.cline.bot/enterprise-solutions/monitoring/telemetry
- Goose: https://goose-docs.ai/docs/guides/config-files.md, https://goose-docs.ai/docs/getting-started/using-extensions.md
