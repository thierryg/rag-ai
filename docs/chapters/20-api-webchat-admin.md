# HTTP API, webchat and admin UI

The `local-rag serve` command starts a single HTTP server. It exposes four things: a JSON API for search and question answering, an OpenAI-compatible endpoint that presents the RAG pipeline as a "model" (*RAG-as-a-model*), a static webchat, and an admin UI. It also serves a Prometheus `/metrics` endpoint. This chapter describes the architecture, every route, the security model, the metrics and the known limits of this implementation.

The server is built on Starlette and uvicorn (the optional `server` extra). Every operation goes through the `RagService` facade, so the server applies the same access control lists (ACL) as the CLI and the MCP server. Answers follow the classic retrieve-then-generate pattern of Retrieval-Augmented Generation [@lewis2020].

## Scope

*Table: features of the HTTP server and their status.*

| Feature | Status | Module |
|---|---|---|
| JSON API: collections, search, ask (JSON or SSE), source lines | Implemented, tested | `local_rag.api.server` |
| OpenAI-compatible `/v1/models` and `/v1/chat/completions` (streamed and not) | Implemented, tested with a real Ollama | `local_rag.api.server` |
| Webchat (vanilla HTML, CSS and JS, no CDN) | Implemented, visually checked | `local_rag/api/static` |
| Admin UI: status, collections, reindexing, configuration editor | Implemented, visually checked | `local_rag/api/static` |
| Prometheus metrics in the standard library | Implemented, tested | `local_rag.metrics` |
| Per-user tokens and groups | **Not implemented**: one API token and one admin token | — |
| Tool calling through `/v1/chat/completions` | **Not implemented**: `tools` is ignored | — |

## Architecture

### Components

```mermaid
flowchart LR
    B["Browser: webchat and admin UI"] -->|"HTTPS via reverse proxy, or loopback HTTP"| G
    C["OpenAI-compatible clients"] --> G
    P["Prometheus"] -->|"GET /metrics"| G
    subgraph S["local-rag serve (uvicorn)"]
        G["Guard middleware: Host, Origin, rate limit, size, headers, logs"] --> R["Starlette routes"]
        R --> A["Authentication: API token, admin token"]
        A --> F["RagService facade"]
        R --> J["Background index jobs"]
        J --> F
        R --> CFG["Config editor: validate, back up, atomic write"]
        F -->|"events"| M["Metrics registry"]
        G -->|"HTTP metrics"| M
    end
    F --> I["SQLite index"]
    F --> L["Local LLM server (OpenAI-compatible)"]
    R -->|"GET /models probe only"| L
```
*Figure: components of the HTTP server. Only the facade reaches the index and the LLM; the server itself only probes the LLM model list.*

The `Guard` middleware is a pure ASGI middleware, so it does not buffer streamed responses. It runs on every request, in this order:

1. checks the `Host` header;
2. checks the `Origin` header, when present;
3. applies the per-IP rate limit on `/api/` and `/v1/`;
4. checks the declared `Content-Length`;
5. adds the security headers to the response;
6. records the HTTP metrics and writes one structured log line.

### Streamed question

```mermaid
sequenceDiagram
    participant U as "Browser (webchat)"
    participant S as "local-rag serve"
    participant F as "RagService"
    participant L as "LLM server"
    U->>S: "POST /api/v1/ask {question, stream: true}"
    S->>S: "Guard checks, then Bearer token to Principal"
    S->>F: "ask_stream(question, principal)"
    F->>F: "ACL scope and retrieval"
    F-->>S: "first event: sources"
    Note over S: "ACL errors surface here, before any byte is sent (HTTP 403)"
    S-->>U: "200 text/event-stream, event: sources"
    F->>L: "POST /chat/completions (stream)"
    loop "each token batch"
        L-->>F: "data: delta"
        F-->>S: "delta event"
        S-->>U: "event: delta"
    end
    F-->>S: "done event (model, latency)"
    S-->>U: "event: done"
    U->>S: "GET /api/v1/source?collection&path&start&end"
    S->>F: "read_lines(..., principal)"
    F-->>S: "numbered lines"
    S-->>U: "JSON with the source text"
```
*Figure: sequence of a streamed question from the webchat, then opening a citation.*

The server pulls the first event of the facade iterator before it sends the response headers. An unauthorized collection therefore yields a clean HTTP 403 instead of a broken stream. Once streaming has started, an LLM failure arrives as an `error` SSE event.

## Route reference

### Health and metrics

*Table: health and metrics routes.*

| Method and path | Authentication | Response |
|---|---|---|
| `GET /healthz` | None | `{"status": "ok", "version": ...}` (liveness) |
| `GET /readyz` | None | 200 if the index answers and `GET {llm.base_url}/models` succeeds, otherwise 503; body `{"status", "checks": {"index", "llm"}}` |
| `GET /metrics` | None from loopback, Bearer otherwise | Prometheus text format 0.0.4 |

### Search API

*Table: search and question routes under /api/v1.*

| Method and path | Body or parameters | Response |
|---|---|---|
| `GET /api/v1/collections` | — | `{"collections": [{name, root, files, chunks}]}`, filtered by ACL |
| `POST /api/v1/search` | `{query, collections?, k?, mode?}`; `mode` is `bm25`, `exact`, `vector` or `hybrid`; `k` is 1 to 50 | `{"hits": [...]}` |
| `POST /api/v1/ask` | `{question, collections?, k?, stream?}` | JSON `{answer, sources, model, latency_s, usage}`, or SSE |
| `GET /api/v1/source` | `collection`, `path`, `start`, `end` | `{collection, path, start, end, text}`, through `read_lines` and the ACL |

Each hit and each source contains `citation` (`collection:path:start-end`), `collection`, `path`, `start_line`, `end_line`, `heading`, `language`, `score` and `snippet`.

With `stream: true`, `/api/v1/ask` emits these SSE events, each as an `event:` line and a JSON `data:` line:

- `sources` with `{"type": "sources", "sources": [...]}`;
- one `delta` per text fragment, with `{"type": "delta", "text": ...}`;
- `done` with `{"type": "done", "model": ..., "latency_s": ...}`;
- `error` with `{"type": "error", "code", "message"}`, only when a failure happens after the stream has started.

### OpenAI-compatible endpoint

*Table: RAG-as-a-model routes.*

| Method and path | Behavior |
|---|---|
| `GET /v1/models` | Lists `local-rag` (every authorized collection) and one `local-rag:<collection>` entry per visible collection |
| `POST /v1/chat/completions` | The question is the **last** `user` message; text parts of multipart content are joined. Sources are appended at the end of the answer as a citation list. Supports `stream: true` |

The streamed format follows the OpenAI chunk format exactly:

- every line is `data: <json>` followed by a blank line;
- each chunk has the keys `id`, `object` (`chat.completion.chunk`), `created`, `model`, `system_fingerprint` and `choices[{index, delta, logprobs, finish_reason}]`;
- the first chunk carries `delta: {"role": "assistant", "content": ""}`;
- the sources arrive in a final content chunk;
- an empty `delta` with `finish_reason: "stop"` closes the answer, followed by `data: [DONE]`.

The non-streamed response is a `chat.completion` object. Its `usage` field holds the token counts that the LLM server reported.

### Pages and administration

*Table: pages and admin routes.*

| Method and path | Authentication | Behavior |
|---|---|---|
| `GET /` | None (static page) | Webchat; disabled by `api.webchat = false` |
| `GET /admin` | None (static shell, no data) | Admin UI; disabled by `api.admin_ui = false`. Every data call requires the admin token |
| `GET /static/*` | None | JS, CSS and icon files |
| `GET /api/v1/admin/config` | Admin | `{path, source, writable, reason, toml}` |
| `PUT /api/v1/admin/config[?dry_run=1]` | Admin | Raw TOML body, or JSON `{"toml": ...}`; validates, backs up, then writes atomically |
| `POST /api/v1/admin/index` | Admin | `{collection, path?}`; returns 202 with a job and a `Location` header |
| `GET /api/v1/admin/index` and `GET /api/v1/admin/index/{job_id}` | Admin | Job list or a single job: `queued`, `running`, `done` or `error`, plus the report |
| `GET /api/v1/admin/status` | Admin | Health, collections (indexed and declared), LLM, embeddings and reranker state, models listed by the LLM server, recent jobs |

When `path` is omitted, `POST /api/v1/admin/index` uses `collections.<name>.path` from the configuration, or else the root already recorded in the index.

### Errors

Every error uses one JSON shape. It is close to the OpenAI error object, so OpenAI clients display the message:

```json
{"error": {"message": "this token has no admin rights", "type": "permission_error",
           "code": "forbidden", "status": 403}}
```

*Table: main error codes.*

| HTTP | `code` | Cause |
|---|---|---|
| 400 | `invalid_json`, `invalid_parameter` | Malformed body or parameter |
| 401 | `unauthorized` | Missing or invalid Bearer token (`WWW-Authenticate: Bearer`) |
| 403 | `forbidden`, `admin_disabled`, `access_denied`, `invalid_origin` | Role, ACL or origin refused |
| 404 | `not_found`, `model_not_found` | Unknown route, file, job or model |
| 409 | `config_not_writable`, `config_not_designated`, `job_running` | Server-side state prevents the action |
| 413 | `payload_too_large` | Body larger than `api.max_body_bytes` |
| 421 | `invalid_host` | `Host` header not allowed (DNS rebinding) |
| 422 | `invalid_config` | Configuration refused; `details.errors` and `details.warnings` list the reasons |
| 429 | `rate_limited` | Rate limit reached; `Retry-After` header |
| 502 | `llm_unavailable` | LLM server unreachable or in error |

## Examples with curl

```bash
export TOKEN="$LOCAL_RAG_API_TOKEN"
BASE=http://127.0.0.1:8780

curl -s $BASE/readyz
curl -s -H "Authorization: Bearer $TOKEN" $BASE/api/v1/collections

curl -s -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
     -d '{"query": "restic retention", "k": 5}' $BASE/api/v1/search

# streamed answer (-N disables curl buffering)
curl -N -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
     -d '{"question": "How is the backup configured?", "stream": true}' $BASE/api/v1/ask

curl -s -H "Authorization: Bearer $TOKEN" \
     "$BASE/api/v1/source?collection=docs&path=guide.md&start=1&end=20"

# RAG-as-a-model
curl -s -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
     -d '{"model": "local-rag:docs", "messages": [{"role": "user", "content": "Which backup tool?"}]}' \
     $BASE/v1/chat/completions

# administration
curl -s -H "Authorization: Bearer $LOCAL_RAG_ADMIN_TOKEN" $BASE/api/v1/admin/status
curl -s -X PUT -H "Authorization: Bearer $LOCAL_RAG_ADMIN_TOKEN" -H 'Content-Type: application/toml' \
     --data-binary @config.toml "$BASE/api/v1/admin/config?dry_run=1"
curl -s -X POST -H "Authorization: Bearer $LOCAL_RAG_ADMIN_TOKEN" -H 'Content-Type: application/json' \
     -d '{"collection": "docs"}' $BASE/api/v1/admin/index
```

## Client configuration for RAG-as-a-model

Any client that speaks the OpenAI Chat Completions protocol can use the RAG pipeline as if it were a model. The base URL is `http://127.0.0.1:8780/v1`, the API key is the value of `LOCAL_RAG_API_TOKEN`, and the model is `local-rag` or `local-rag:<collection>`. The configuration formats below come from the client chapter, which records their sources and the date they were checked.

**OpenCode** (V2 format, `opencode.json`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "local-rag": {
      "name": "Local RAG",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8780/v1", "apiKey": "{env:LOCAL_RAG_API_TOKEN}" },
      "models": {
        "local-rag": { "name": "RAG (all collections)" },
        "local-rag:docs": { "name": "RAG (docs)" }
      }
    }
  }
}
```

**Continue** (`config.yaml`):

```yaml
name: Local RAG
version: 0.0.1
schema: v1
models:
  - name: Local RAG (docs)
    provider: openai
    model: "local-rag:docs"
    apiBase: http://127.0.0.1:8780/v1
    apiKey: ${{ secrets.LOCAL_RAG_API_TOKEN }}
    roles: [chat]
```

**Official OpenAI SDKs and compatible tools** read the `OPENAI_BASE_URL` and `OPENAI_API_KEY` environment variables:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8780/v1
export OPENAI_API_KEY="$LOCAL_RAG_API_TOKEN"
```

RAG-as-a-model fits question answering on documentation. It does not fit agentic coding: the endpoint ignores `tools` and the conversation history, and every answer is grounded in retrieved passages. For an agent, use the MCP server instead and keep a regular LLM as the model.

## Webchat

The webchat is a static page built from `index.html`, `common.js`, `app.js` and `style.css`. It loads nothing from outside the server.

- **Streaming:** `fetch` reads `/api/v1/ask` with `stream: true` through a `ReadableStream` and parses the SSE events.
- **Stop button:** an `AbortController` closes the connection.
- **Sources:** each answer lists its sources. A source, or an `[n]` citation in the text, opens the exact lines in a modal `<dialog>` through `/api/v1/source`, so the ACL apply again.
- **Collections:** checkboxes restrict the scope. With no box checked, the question covers every authorized collection.
- **Session history and copy:** the history lives in `sessionStorage`. A copy button puts the answer and its citation list on the clipboard.
- **Theme:** light or dark, following `prefers-color-scheme`.
- **Accessibility:** labels on every field, a visible focus ring, a skip link, `role="log"` on the conversation, and a polite `aria-live` region that announces the answer state.

**Safe rendering.** Model text is never inserted through `innerHTML`. The in-house Markdown renderer builds DOM nodes with `textContent` and `createElement`. It supports code blocks, inline code, bold, bullet and numbered lists, headings rendered as bold paragraphs, and links. A link is kept only if its URL parses with the `http:` or `https:` scheme, and it receives `rel="noopener noreferrer"`. The `[n]` markers become buttons only when a source `n` exists. A unit test checks that the static files contain neither `innerHTML`, `insertAdjacentHTML` nor `document.write`, neither inline scripts or styles, and no external URL.

**Token.** When `LOCAL_RAG_API_TOKEN` is set, the page asks for the token and keeps it in `sessionStorage` only. For local demonstrations, a URL such as `http://127.0.0.1:8780/admin#token=<value>` stores the token. This works only when the page host is a loopback name. The fragment never reaches the server, and the page removes it from the address bar right away.

## Admin UI

The admin UI (`/admin`) asks for `LOCAL_RAG_ADMIN_TOKEN` and then shows:

- status cards for the index, the LLM, the embeddings and the reranker: enabled or disabled, reachable or not, model, URL with any credentials stripped, and probe latency;
- the models listed by the LLM server, with the configured model marked;
- the collections, indexed or only declared, with a **Reindex** button that starts a background job and a job list refreshed while jobs run;
- a TOML editor with **Validate** (dry run) and **Save** buttons; server-side errors and warnings appear below the editor.

The configuration editor applies this pipeline:

1. parse with `tomllib`;
2. reject plaintext secrets: a key containing the word `token`, `key`, `password`, `passwd`, `secret` or `credential` is refused unless it ends with `_env` and its value is an environment variable name (`[A-Za-z_][A-Za-z0-9_]*`);
3. check value types against `config.DEFAULTS`, and warn about unknown sections or keys;
4. validate the result with `load_config([temporary file])`;
5. back up the current file as `config.toml.<UTC timestamp>.bak`, in the same directory;
6. write a temporary file in the same directory, call `fsync`, keep the original file mode, then call `os.replace`.

The target file is the one given by `--config`, or else `$LOCAL_RAG_CONFIG`. Without either, writing is refused with `config_not_designated`. Before any write, the server checks its permission on the directory and on the file. Under a system installation, `/etc/local-rag` is not writable by the service account, so the UI shows the file as read-only and the API returns `config_not_writable` with an explicit message. The server never tries to work around this. A saved configuration takes effect after a service restart; the response says so with `restart_required: true`.

## Security model

*Table: threats and countermeasures.*

| Threat | Countermeasure |
|---|---|
| Exposure without authentication | The server refuses to start off loopback unless `LOCAL_RAG_API_TOKEN` is set; it also refuses identical API and admin tokens |
| Token guessing or timing leak | Bearer comparison with `hmac.compare_digest`; every token is compared, with no early exit |
| Privilege escalation | Separate admin token for `/api/v1/admin/*`; the API token gets HTTP 403 there |
| DNS rebinding | `Host` restricted to loopback names, the bind address and the hosts of `api.allowed_origins` (HTTP 421); `Origin`, when present, must be the server itself or listed in `api.allowed_origins` (HTTP 403) |
| Cross-site scripting | Strict CSP `default-src 'self'` without `unsafe-inline`, DOM rendering without `innerHTML`, JS and CSS in separate files |
| Clickjacking | `frame-ancestors 'none'` and `X-Frame-Options: DENY` |
| Resource exhaustion | Body size limit (`Content-Length` check plus streamed counting) and a per-IP token bucket |
| Data leaks between groups | Every read goes through `RagService` and its ACL, including `/api/v1/source` and `/v1/models` |
| Secrets in configuration | Plaintext secrets refused by the editor; only `*_env` variable names are allowed |
| Secrets or questions in logs | JSON logs hold method, route template, status, duration and client IP; questions appear only as a length (`question_chars`), unless `api.log_questions = true` |
| Prompt injection through documents | Sources are framed as untrusted data in the prompt; this mitigates but does not remove indirect prompt injection [@greshake2023] |

Every response carries:

- `Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'`;
- `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY`;
- `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Resource-Policy: same-origin` and a restrictive `Permissions-Policy`;
- `Cache-Control: no-store` on the API, health and metrics routes.

The Origin check follows the same rule that the MCP specification requires from Streamable HTTP servers [@mcp2026spec].

**Identity mapping.** In this version, a token resolves to one of three principals:

- API token: `Principal("api", security.default_groups)`;
- admin token: `Principal("admin", security.default_groups, admin=True)`;
- no API token configured (loopback only): `Principal("anonymous", security.default_groups)`.

The `TokenRegistry` class is the only place that maps tokens to principals. The planned extension is a `security.users.<name>` table with `token_env`, `groups` and `admin`, which gives one token per user and one group set per token. Delegated authentication, such as OIDC or an identity header set by a trusted reverse proxy, would replace `TokenRegistry.resolve` without any route change.

**Reverse proxy.** TLS is terminated by a reverse proxy such as Caddy or nginx. The public origin, for example `https://rag.example.org`, must be listed in `api.allowed_origins`; this also allows its host name in `Host`. By default, uvicorn trusts `X-Forwarded-For` only from 127.0.0.1 and ::1 (the `FORWARDED_ALLOW_IPS` variable changes this list). A request that carries `X-Forwarded-For` or `Forwarded` is never treated as loopback, so a local proxy cannot expose `/metrics` without a token.

## Metrics

`/metrics` uses the Prometheus text format 0.0.4, generated with the standard library only. The registry subscribes to the `RagService` events (`retrieval`, `llm`, `llm_error`, `truncation_suspected`, `no_sources`, `index`) and instruments every HTTP request.

*Table: exposed metrics (names frozen by the contract).*

| Metric | Type | Labels | Source |
|---|---|---|---|
| `local_rag_build_info` | gauge | `version` | Constant 1 |
| `local_rag_http_requests_total` | counter | `route`, `method`, `status` | Guard middleware |
| `local_rag_http_request_duration_seconds` | histogram | `route` | Guard, until the end of the body |
| `local_rag_retrieval_duration_seconds` | histogram | `mode` | `retrieval` event |
| `local_rag_llm_request_duration_seconds` | histogram | `model` | `llm` event |
| `local_rag_llm_errors_total` | counter | `model`, `kind` | `llm_error` event |
| `local_rag_llm_tokens_total` | counter | `model`, `type` | `llm` event (`prompt`, `completion`) |
| `local_rag_context_truncation_suspected_total` | counter | `model` | `truncation_suspected` event |
| `local_rag_answers_without_sources_total` | counter | — | `no_sources` event |
| `local_rag_index_chunks` | gauge | `collection` | Read from the index at each scrape |
| `local_rag_index_files` | gauge | `collection` | Read from the index at each scrape |
| `local_rag_index_last_success_timestamp_seconds` | gauge | `collection` | `index` event and admin jobs |

The `route` label is the route template, such as `/api/v1/admin/index/{job_id:str}` or `/static`. Unknown paths become `unmatched`, which keeps label cardinality bounded. Event-based metrics only move when the engine emits the matching events; the event contract belongs to the engine.

## Configuration

The server reads the `api` section and these extra keys. The extra keys are not in `DEFAULTS` yet, so the server applies the defaults shown here when they are missing.

*Table: keys read by the HTTP server.*

| Key | Default | Role |
|---|---|---|
| `api.host`, `api.port` | `127.0.0.1`, `8780` | Listen address; overridden by `--host` and `--port` |
| `api.token_env`, `api.admin_token_env` | `LOCAL_RAG_API_TOKEN`, `LOCAL_RAG_ADMIN_TOKEN` | Names of the variables that hold the tokens |
| `api.allowed_origins` | `[]` | Public origins behind a reverse proxy (`Origin` and `Host`) |
| `api.webchat`, `api.admin_ui` | `true`, `true` | Serve `/` and `/admin` |
| `api.max_body_bytes` (extra) | `1048576` | Maximum request size |
| `api.rate_limit_per_minute` (extra) | `120` | Requests per minute and per IP on `/api/` and `/v1/`; `0` disables the limit |
| `api.log_questions` (extra) | `false` | Log the first 200 characters of each question |
| `security.default_groups` | `["public"]` | Groups of every token principal |

## Limits

- **Single identity per token.** All API-token users share the same groups; per-user ACL need the `security.users` extension described above.
- **No conversation memory.** Only the last user message is used; system prompts, history and `tools` sent to `/v1/chat/completions` are ignored.
- **No usage in streams.** Streamed chat completions carry no `usage`, because the facade stream does not expose token counts.
- **Rate limiting.** The limiter is in memory and per process; it resets on restart and is not shared across instances. Behind a proxy, per-IP accuracy depends on the proxy's `X-Forwarded-For`.
- **Stop button.** Stopping a stream closes the HTTP connection. The thread that reads the LLM stream stops at the next fragment; the LLM server may finish the current generation on its side.
- **Restart required.** A configuration saved from the admin UI takes effect only after a restart.
- **Admin page shell.** `/admin` serves its static shell without authentication. The page holds no data: every data call requires the admin token.
- **Readiness probe.** `/readyz` checks only that the LLM server lists models; it does not run any inference.
