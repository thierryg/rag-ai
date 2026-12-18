# Interface contracts between work packages (v0.2)

This document defines what each work package provides and consumes. A package modifies **only the files it owns** (§6). Any contract change goes through this file.

## 1. Locations and accounts (system installation)

| Item | Value |
|---|---|
| Service account | system user and group `local-rag`, no login shell |
| Code and venv | `/opt/local-rag/` (venv: `/opt/local-rag/.venv`) |
| Configuration | `/etc/local-rag/config.toml` (0640 root:local-rag) |
| Secrets | `/etc/local-rag/secrets.env` (0600 root:root, read by systemd through `EnvironmentFile=`) |
| Data | `/var/lib/local-rag/` (index: `/var/lib/local-rag/index.db`) |
| Logs | journald only (identifiers `local-rag-api`, `local-rag-mcp`, `local-rag-index`) |
| Per-user installation | `~/.local/share/local-rag/`, `~/.config/local-rag/config.toml`, `systemctl --user` units |

## 2. Configuration

Schema and precedence: `src/local_rag/config.py` (`DEFAULTS`, `ENV_OVERRIDES`, `load_config()`). Sections: `paths`, `llm`, `embeddings`, `rerank`, `retrieval`, `api`, `mcp`, `security`, `collections.<name>` (`path`, `groups`, `include`, `exclude`, `schedule`).

Frozen sub-schemas:

- `collections.<name>`: `path` (string), `groups` (list, default `["public"]`), `include` and `exclude` (lists of globs), `schedule` (`"daily"`, `"hourly"`, or `"manual"`; consumed by the index timer).
- `security.users.<name>`: `groups` (list), `admin` (bool), `token_env` (optional: name of the variable that holds this user's API token). When `security.users` is not empty, the `local-rag` service account must be declared with `admin = true`.

Rule: **no secret in the TOML file**. A `*_env` key names the environment variable that holds the secret.

Reference example: `deploy/config/config.example.toml`, provided by the Deployment package and validated by `load_config` in a test.

## 3. Application facade

Module `src/local_rag/service.py`, class `RagService`. API, web chat, MCP, and CLI go **exclusively** through it.

| Method | Returns |
|---|---|
| `collections(principal)` | `list[dict]` |
| `search(query, *, principal, collections=None, k=None, mode=None)` | `list[SearchHit]`; mode `bm25`, `exact`, `vector`, or `hybrid` |
| `read_lines(collection, path, start, end, *, principal)` | `str` |
| `ask(question, *, principal, collections=None, k=None)` | `Answer` |
| `ask_stream(...)` | iterator of `sources`, `delta`, `done` events |
| `index_collection(collection, path, *, principal)` | `IndexReport`; administrators only |
| `health()` | `dict` |

Compatible additions (engine package): optional keyword arguments `search(..., languages=None, rerank=None)` and `index_collection(..., reembed=False)`; methods `index_all(principal)`, `metadata(...)`, `remove_collection(...)`, `local_principal()`, `status()`; exception `IndexAllError`. `search` may raise `EmbeddingError` (HTTP 503), `ModelMismatch` (409) or `VectorError` (503).

`Principal(name, groups, admin)`; access refusal raises `AccessDenied`. The engine may add methods but never break these. When `security.users` is not empty, the `local-rag` service account must be declared with `admin = true` so that `index --all` can run.

### 3.1 Events emitted by `RagService.emit(event, **data)`

Observers subscribe with `service.listeners.append(fn)`, where `fn(event: str, data: dict)`. An exception raised by an observer is ignored. The final `done` event of `ask_stream` carries `usage`, `prompt_tokens`, and `completion_tokens`, and the `llm` event is emitted when the stream ends.

| Event | Data |
|---|---|
| `retrieval` | `mode`, `effective_mode`, `fallback`, `reason`, `reranked`, `seconds`, `hits`, `lexical_hits`, `vector_hits`, `collections` |
| `llm` | `model`, `seconds`, `prompt_tokens`, `completion_tokens` |
| `llm_error` | `model`, `kind` (`unreachable`, `timeout`, `http`, `format`) |
| `truncation_suspected` | `model`, `prompt_tokens` |
| `no_sources` | `question_chars` |
| `index` | `collection`, `seconds`, `files`, `chunks`, `indexed`, `deleted`, `embedded`, `ok` |
| `rerank_error` | `model`, `kind` |
| `access_denied` | `principal`, `collections` |

## 4. Network

| Service | Default listener | Authentication |
|---|---|---|
| LLM server (Ollama, llama-server, vLLM) | `127.0.0.1:11434`, `127.0.0.1:9931`, `127.0.0.1:8000` | — |
| Embeddings | through the LLM server (`/v1/embeddings`) | — |
| Reranker (llama-server `--reranking`) | `127.0.0.1:9932` (`/v1/rerank`) | — |
| HTTP API, web chat, admin, `/metrics` | `127.0.0.1:8780` | Bearer `LOCAL_RAG_API_TOKEN`; admin: `LOCAL_RAG_ADMIN_TOKEN` |
| MCP Streamable HTTP | `127.0.0.1:8765/mcp` | Bearer `LOCAL_RAG_MCP_TOKEN` |
| Prometheus, Grafana (optional) | `127.0.0.1:9090`, `127.0.0.1:3000` | — |

Listening on a non-loopback address requires a token (the service refuses to start otherwise). TLS is terminated by a reverse proxy (Caddy or nginx); the Deployment package provides examples.

## 5. HTTP API (API package)

- `GET /healthz` (no authentication), `GET /readyz` (checks the index and the LLM server).
- `GET /metrics`: Prometheus text format; unauthenticated **only** from loopback.
- `GET /api/v1/collections`.
- `POST /api/v1/search`: `{query, collections?, k?, mode?}`.
- `POST /api/v1/ask`: `{question, collections?, k?, stream?}`. With `stream`, the response is SSE and carries the §3 events.
- `POST /v1/chat/completions` and `GET /v1/models`: OpenAI-compatible RAG-as-a-model. Model `local-rag` or `local-rag:<collection>`. Sources are appended to the end of the answer.
- `GET /`: static web chat, with no external resource (no CDN).
- `GET /admin`: administration UI (configuration, collections, reindexing, status).
- `GET|PUT /api/v1/admin/config`: atomic write with validation and a timestamped backup.
- `POST /api/v1/admin/index`, `GET /api/v1/admin/index` (job list), `GET /api/v1/admin/index/{job_id}`.
- `GET /api/v1/admin/status`; `GET /static/*`; `PUT /api/v1/admin/config?dry_run=1` validates without writing.
- `GET /api/v1/source?collection=&path=&start=&end=` (ACL-checked through `read_lines`).

### Metrics (frozen names, consumed by the Monitoring package)

The `route` label always carries the route **template** (for example `/api/v1/ask` or `/api/v1/admin/index/{job_id}`), never a raw path, to keep cardinality bounded.

| Metric | Type | Labels |
|---|---|---|
| `local_rag_build_info` | gauge | `version` |
| `local_rag_http_requests_total` | counter | `route`, `method`, `status` |
| `local_rag_http_request_duration_seconds` | histogram | `route` |
| `local_rag_retrieval_duration_seconds` | histogram | `mode` |
| `local_rag_llm_request_duration_seconds` | histogram | `model` |
| `local_rag_llm_errors_total` | counter | `model`, `kind` |
| `local_rag_llm_tokens_total` | counter | `model`, `type` (`prompt`, `completion`) |
| `local_rag_context_truncation_suspected_total` | counter | `model` |
| `local_rag_answers_without_sources_total` | counter | — |
| `local_rag_index_chunks` | gauge | `collection` |
| `local_rag_index_files` | gauge | `collection` |
| `local_rag_index_last_success_timestamp_seconds` | gauge | `collection` |

## 6. File ownership by package

| Package | Owns |
|---|---|
| RAG engine | `src/local_rag/{index,rag,embeddings,vectors,hybrid,rerank,chunking,code_chunker,acl,mcp_server,cli}.py`, `service.py` (internal implementation only), `tests/unit/test_engine_*.py`, `tests/integration/test_engine_*.py`, chapter `docs/chapters/17-reference-implementation.md` |
| API, web chat, admin | `src/local_rag/api/**`, `src/local_rag/metrics.py`, `tests/**/test_api_*.py`, chapter `docs/chapters/20-api-webchat-admin.md` and its glossary |
| Deployment and monitoring | `deploy/**`, `install.sh`, `tests/**/test_deploy_*.py`, chapters `docs/chapters/21-installation-operations.md` and `22-monitoring.md` and their glossaries |
| Models and hardware | `src/local_rag/{hardware,models}.py`, `src/local_rag/data/models.toml`, `tools/research/models_survey.py`, `tests/**/test_models_*.py`, chapter `docs/chapters/19-models-hardware.md` and its glossary |
| Coordination | `config.py`, `service.py` (signatures), `pyproject.toml`, `README.md`, `docs/architecture/**`, `tools/build_documentation.py`, `docs/STYLE_GUIDE.md` |

New dependencies are added to `pyproject.toml` by the coordinator at a package's request. They stay optional: the core remains stdlib-only.
