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
| Admin shell: dashboard, sources, index and jobs, search and chat, models and hardware, configuration, watcher, security | Implemented, visually checked | `local_rag/api/static` |
| Source management without restart (add, edit, reindex, remove, purge) | Implemented, tested end to end | `local_rag.api.sources_admin` |
| Live admin notifications (SSE) and watcher monitoring | Implemented, tested | `local_rag.api.events` |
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
| `GET /static/*` | None | JS, CSS, logo and icon files; `site.webmanifest` is served as `application/manifest+json` |
| `GET /favicon.ico` | None | ICO favicon (16, 32 and 48 px), for browsers that request it at the root |
| `GET /api/v1/admin/config` | Admin | `{path, source, writable, reason, toml}` |
| `PUT /api/v1/admin/config[?dry_run=1]` | Admin | Raw TOML body, or JSON `{"toml": ...}`; validates, backs up, then writes atomically |
| `POST /api/v1/admin/index` | Admin | `{collection, path?}`; returns 202 with a job and a `Location` header |
| `GET /api/v1/admin/index` and `GET /api/v1/admin/index/{job_id}` | Admin | Job list or a single job: `queued`, `running`, `done` or `error`, plus the report |
| `GET /api/v1/admin/status` | Admin | Health, collections (indexed and declared), LLM, embeddings and reranker state, models listed by the LLM server, recent jobs |
| `GET /api/v1/admin/sources` | Admin | Every source with its definition, index counters, watcher state and current job; plus `watch`, `warnings`, `sources_file`, `policy` |
| `POST /api/v1/admin/sources` | Admin | Creates a source and starts its first index job; 201 with `{source, job_id, job, warnings}` and a `Location` header |
| `PUT /api/v1/admin/sources/{name}` | Admin | Partial update; a change of `path`, `include` or `exclude` starts a reindex. The name cannot change |
| `DELETE /api/v1/admin/sources/{name}[?purge_index=1]` | Admin | Removes the definition; with `purge_index=1`, the body `{"confirm": "<name>"}` is required and the indexed content is deleted |
| `POST /api/v1/admin/sources/{name}/reindex` | Admin | 202 with a job |
| `POST /api/v1/admin/sources/check-path` | Admin | `{path}`; returns `{ok, errors, file_estimate, sandbox_hint}` without writing anything |
| `POST /api/v1/admin/sources/browse` | Admin | `{path}` (empty: starting point); returns the sub-directories visible to the service, `{path, parent, roots, directories, truncated, selectable, errors, notice}`. File names are never returned |
| `GET /api/v1/admin/watch` | Admin | Watcher status file, liveness (`up`, `age_s`, `reason`) and per-collection state |
| `GET /api/v1/admin/events` | Admin | Server-Sent Events stream of notifications; honors `Last-Event-ID`; `?drain=1` returns the backlog and closes |
| `GET /api/v1/admin/hardware[?refresh=1]` | Admin | CPU, memory, GPU, disk, local LLM servers and clients; cached for 60 s |
| `GET /api/v1/admin/models/recommend?users=&context=` | Admin | Catalog recommendations per role and fit of the configured models |
| `GET /api/v1/admin/security` | Admin | Token variables (set or not, never their values), groups, users, source policy, network settings |
| `GET /api/v1/admin/metrics` | Admin | JSON snapshot of the counters used by the dashboard |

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
| 400 | `confirmation_required` | Purge requested without `{"confirm": "<name>"}` matching the source name |
| 403 | `forbidden`, `admin_disabled`, `access_denied`, `invalid_origin` | Role, ACL or origin refused |
| 404 | `not_found`, `model_not_found` | Unknown route, file, job, source or model |
| 409 | `config_not_writable`, `config_not_designated`, `job_running` | Server-side state prevents the action |
| 409 | `source_exists`, `source_read_only` | Source name already used, or source defined in `config.toml` (`managed_by = "config"`) |
| 413 | `payload_too_large` | Body larger than `api.max_body_bytes` |
| 421 | `invalid_host` | `Host` header not allowed (DNS rebinding) |
| 422 | `invalid_config` | Configuration refused; `details.errors` and `details.warnings` list the reasons |
| 422 | `invalid_source` | Source refused by the policy; `details.errors` lists the messages and `details.fields` maps them to form fields |
| 429 | `rate_limited` | Rate limit reached; `Retry-After` header |
| 502 | `llm_unavailable` | LLM server unreachable or in error |
| 503 | `catalog_unavailable` | Model catalog could not be loaded for `models/recommend` |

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

# sources (admin token)
ADM=(-H "Authorization: Bearer $LOCAL_RAG_ADMIN_TOKEN" -H 'Content-Type: application/json')
curl -s "${ADM[@]}" -d '{"path": "/srv/docs/wiki"}' $BASE/api/v1/admin/sources/check-path
curl -s "${ADM[@]}" -d '{"name": "wiki", "path": "/srv/docs/wiki", "groups": ["ops"],
     "include": ["*.md"], "watch": true}' $BASE/api/v1/admin/sources
curl -s -X PUT "${ADM[@]}" -d '{"exclude": ["drafts/**"]}' $BASE/api/v1/admin/sources/wiki
curl -s -X DELETE "${ADM[@]}" -d '{"confirm": "wiki"}' "$BASE/api/v1/admin/sources/wiki?purge_index=1"
curl -sN -H "Authorization: Bearer $LOCAL_RAG_ADMIN_TOKEN" $BASE/api/v1/admin/events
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

### Shell layout

The admin UI (`/admin`) is a full-screen application shell. It asks for `LOCAL_RAG_ADMIN_TOKEN`, keeps it in `sessionStorage`, and never stores data in `localStorage`. The visual design is specific to local-rag. The logo mark (`static/brand/mark.svg`) appears in the notification bar, on the sign-in screen, in the About dialog and in the webchat header; the "local-rag" wordmark next to it is HTML text whose color follows the theme. Both pages declare the SVG and ICO favicons, an Apple touch icon, the web app manifest and a light and a dark `theme-color`.

```mermaid
flowchart TB
    subgraph TOP["Notification bar (top)"]
        T1["Product and app title"] --- T2["Global search (Ctrl+K)"] --- T3["Bell, unread count"] --- T4["Clock, theme, sign out"]
    end
    subgraph MID["Workspace"]
        D["Dock: one launcher per app (left rail, bottom dock on phones)"] --- W1["Pane 1: tabbed apps"]
        W1 ---|"resizable splitter"| W2["Pane 2: optional, desktop only"]
    end
    subgraph BOT["Status bar (bottom)"]
        B1["API, LLM, embeddings, reranker"] --- B2["Watcher, index, jobs"] --- B3["Version, live connection"]
    end
    TOP --> MID --> BOT
    NC["Notification center (slide-in panel)"] -.->|"opened by the bell"| TOP
```
*Figure: layout of the admin shell. The status bar items open the matching app; the bell opens the notification center.*

*Table: shell regions.*

| Region | Content |
|---|---|
| Notification bar | Product name, active app, global search (runs `/api/v1/search` in the Search & Chat app), bell with unread count, clock, light or dark theme, sign out. Toasts appear under it |
| Dock | Eight launchers with their own inline SVG icons; `Alt+1` to `Alt+9` open them |
| Workspace | On screens of 960 px and wider, two panes side by side with a draggable or keyboard-driven splitter; each pane holds tabs. The layout is kept in `sessionStorage`. Tablets use one pane; phones (600 px and below) show one app at a time and move the dock to the bottom |
| Status bar | API, LLM model and latency, embeddings, reranker, watcher mode and pending paths, index size and age, running jobs, version, event-stream state |
| Notification center | History of the admin events, mark as read, clear |
| About dialog | Opened from the logo in the notification bar or the **About** launcher at the bottom of the dock: logo, version, server uptime, number of collections |

*Table: admin apps.*

| App | Content |
|---|---|
| Dashboard | KPI tiles (documents, chunks, collections, questions per hour, LLM error rate, watcher) with sparklines sampled every 5 s since page load, services, recent notifications, recent jobs |
| Sources | Table of sources with index and watcher state; add, edit, reindex and remove dialogs (see [Managing sources](#managing-sources)) |
| Index & jobs | Indexed collections with **Reindex** and **Purge**, and the job history with reports |
| Search & Chat | Ask (streamed answer with citations) or raw search, retrieval mode, collection filter; it reuses the webchat component from `common.js` |
| Models & hardware | Detected hardware, local LLM servers and protocols, compatible clients, fit of the configured models, catalog recommendations |
| Configuration | TOML editor with **Validate** and **Save** |
| Watcher | Liveness, heartbeat, inotify watch usage, guidance for down, polling or error states, per-collection table |
| Security | Token variables (set or not), groups, users, source policy, network settings. Read-only |

Polling stops while the tab is hidden. Keyboard support: `Ctrl+K` focuses the search, `Esc` closes dialogs and the notification center, and the arrow keys move between tabs. Animations are disabled under `prefers-reduced-motion`.

### Live notifications

`GET /api/v1/admin/events` streams notifications as Server-Sent Events. `EventSource` cannot send an `Authorization` header, so the page reads the stream with `fetch` and sends `Last-Event-ID` when it reconnects. Each event looks like this:

```text
id: 42
event: notification
data: {"id": 42, "ts": 1797671354.7, "level": "success", "source": "index", "title": "Indexing of wiki finished", "message": "12 indexed, 0 deleted", "link_app": "index"}
```

The server keeps the last 200 events in a ring buffer and sends a comment line every 15 s as a heartbeat. Events come from index jobs, source changes, configuration saves, LLM, embedding and reranker errors (throttled), and from the watcher. A background task reads the watcher status file every 2 s and publishes up and down transitions, mode changes, new errors and the number of files that the watcher indexed. A client whose `Last-Event-ID` is larger than the newest server id (the server restarted) receives the whole buffer again.

### Managing sources

A source is a named directory with its access groups, include and exclude globs, a watch flag, an optional schedule and a description. Sources created from the admin UI are stored in the managed sources file (`paths.sources_file`), not in `config.toml`, and are tagged `managed_by = "admin"`. Sources declared in `config.toml` appear with a lock badge: they are read-only in the UI, and the API answers `409 source_read_only`. Every change is applied without a restart: the server reloads the configuration of its `RagService`, and the watcher service detects the changed file and starts or stops watching the directory.

```mermaid
sequenceDiagram
    participant A as "Admin (browser)"
    participant S as "local-rag serve"
    participant F as "Managed sources file"
    participant J as "Index job"
    participant W as "local-rag watch"
    A->>S: "POST /sources/check-path {path}"
    S-->>A: "{ok, errors, file_estimate, sandbox_hint}"
    A->>S: "POST /sources {name, path, groups, include, watch}"
    S->>S: "policy check (source_roots, denied paths)"
    S->>F: "atomic write"
    S->>S: "reload_config()"
    S->>J: "index the new collection"
    S-->>A: "201 {source, job_id}"
    J-->>S: "job done"
    S-->>A: "SSE: Indexing of the source finished"
    W->>F: "detects the changed file"
    W->>W: "adds inotify watches for the new directory"
    Note over W: "a file created later is indexed after watch.debounce_s"
    W-->>S: "status file: files_indexed grows"
    S-->>A: "SSE: N files indexed"
```
*Figure: adding a source from the admin UI, from the path check to the first files picked up by the watcher.*

The workflow in the Sources app:

1. **Add source** opens a form. **Browse** opens a directory chooser and fills in the path; it lists what the service itself can see, inside the source policy, so in a container only the mounted directories appear. **Check path** calls `check-path`, which validates the path against the policy and counts files (at most 20,000 entries or 2 s, symbolic links not followed).
2. **Save** writes the managed file and starts the first index job. Field errors appear inline under each field (`details.fields` of the `invalid_source` error).
3. **Edit** changes any field except the name. A change of `path`, `include` or `exclude` starts a reindex.
4. **Reindex** starts a job for one source.
5. **Remove** deletes the definition and keeps the indexed content by default. **Also delete the indexed content** requires typing the source name; the API needs `?purge_index=1` and `{"confirm": "<name>"}`. A purge is refused with `409 job_running` while a job runs on that source.

*Table: security controls on source management.*

| Control | Rule |
|---|---|
| Authentication | Admin token only, with the same Host, Origin and body-size checks as the other admin routes |
| Source policy | `security.source_roots` (when set, the path must be inside one root) and `security.denied_source_paths` plus the index directory |
| Service visibility | The path is checked as the service account sees it; a path that only the admin user can read is rejected |
| Sandbox hint | For a path under `/home`, `/root` or `/run/user` that the service cannot see, `check-path` returns a systemd drop-in with `ProtectHome=tmpfs` and `BindReadOnlyPaths=<path>` for the four units, plus `setfacl` commands for the `local-rag` group. The server never applies them |
| Purge confirmation | Typed source name in the UI and `{"confirm": "<name>"}` in the API |
| Read-only definitions | Sources from `config.toml` cannot be changed or removed through the API |

The configuration editor applies this pipeline:

1. parse with `tomllib`;
2. reject plaintext secrets: a key containing the word `token`, `key`, `password`, `passwd`, `secret` or `credential` is refused unless it ends with `_env` and its value is an environment variable name (`[A-Za-z_][A-Za-z0-9_]*`);
3. check value types against `config.DEFAULTS`, and warn about unknown sections or keys;
4. validate the result with `load_config([temporary file])`;
5. back up the current file as `config.toml.<UTC timestamp>.bak`, in the same directory;
6. write a temporary file in the same directory, call `fsync`, keep the original file mode, then call `os.replace`.

The target file is the one given by `--config`, or else `$LOCAL_RAG_CONFIG`. Without either, writing is refused with `config_not_designated`. Before any write, the server checks its permission on the directory and on the file. Under a system installation, `/etc/local-rag` is not writable by the service account, so the UI shows the file as read-only and the API returns `config_not_writable` with an explicit message. The server never tries to work around this. `local-rag serve` builds its `RagService` with the list of configuration files it loaded, so a saved file that is part of that list is reloaded at once: retrieval, LLM, embeddings, reranker and collections apply without a restart, and the response holds `applied: true` and `restart_required: false`. The listener settings (`api.*`) and `paths.db` are read at startup only; when they change, the response holds `restart_required: true`.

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

- `Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; font-src 'self'; manifest-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'`;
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

`/metrics` uses the Prometheus text format 0.0.4, generated with the standard library only. The `local_rag_watch_*` gauges are read from the watcher status file at each scrape; when the file is missing, only `local_rag_watch_up 0` is exported. The registry subscribes to the `RagService` events (`retrieval`, `llm`, `llm_error`, `truncation_suspected`, `no_sources`, `index`) and instruments every HTTP request.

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
| `local_rag_watch_up` | gauge | — | 1 when the watcher status file has a heartbeat younger than 3 × `watch.heartbeat_s`, otherwise 0 (also 0 when the file is missing) |
| `local_rag_watch_heartbeat_timestamp_seconds` | gauge | — | `heartbeat_at` of the status file; no series when the file is missing |
| `local_rag_watch_watched_directories` | gauge | `collection` | Directories under inotify watch |
| `local_rag_watch_pending_paths` | gauge | `collection` | Changed paths waiting for the debounce delay |
| `local_rag_watch_last_event_timestamp_seconds` | gauge | `collection` | Last file system event |
| `local_rag_watch_mode` | gauge | `collection`, `mode` | 1 for the current mode among `inotify`, `poll`, `disabled`, `error`, 0 for the others |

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
- **Restart required for the listener.** Changes to `api.*` and `paths.db` take effect only after a restart; other sections are reloaded live.
- **Dashboard history.** Sparklines and the questions-per-hour rate are computed in the browser from samples taken since the page was loaded; the rate needs at least 60 s of samples. The server keeps no time series: use Prometheus for history.
- **Job progress.** Index jobs report no percentage; the UI shows an indeterminate progress bar until the report arrives.
- **Hardware probe.** `GET /api/v1/admin/hardware` probes the usual local LLM server ports on loopback; the result is cached for 60 s.
- **Admin page shell.** `/admin` serves its static shell without authentication. The page holds no data: every data call requires the admin token.
- **Readiness probe.** `/readyz` checks only that the LLM server lists models; it does not run any inference.
