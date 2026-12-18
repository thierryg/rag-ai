# Local RAG Platform

A local, sovereign Retrieval-Augmented Generation (RAG) platform for GNU/Linux. Ask natural-language questions about source code, documents, and multimodal content, with cited sources, from a CLI, an MCP server, a web chat, or coding assistants (OpenCode, Claude Code, Codex CLI, Gemini CLI, Antigravity, Qwen Code, Continue, Cline, Goose, Aider).

## Deliverables

| Deliverable | Path |
|---|---|
| Reference document, master Markdown source (generated from the chapters) | [`docs/LOCAL_RAG_PLATFORM.md`](docs/LOCAL_RAG_PLATFORM.md) |
| Reference document, A4 PDF | `dist/LOCAL_RAG_PLATFORM.pdf` (local build artifact, not versioned) |
| Markdown → PDF build script | [`tools/build_documentation.py`](tools/build_documentation.py) |
| Editorial sources (chapters) | [`docs/chapters/`](docs/chapters/) |
| Glossary, one source file per chapter | [`docs/glossary/`](docs/glossary/) |
| Verified bibliography (arXiv API) | [`docs/bibliography/references.toml`](docs/bibliography/references.toml) |
| Phase 1 state of the art and verification matrix | [`docs/research/`](docs/research/) |
| Interface contracts and architecture notes | [`docs/architecture/`](docs/architecture/) |
| Reference implementation (index, hybrid retrieval, RAG, MCP server, API, CLI) | [`src/local_rag/`](src/local_rag/) |
| CLI/IDE client configuration generator | [`tools/configure_clients.py`](tools/configure_clients.py), examples in [`clients/examples/`](clients/examples/) |
| Installer, systemd units, Ansible, monitoring, backup | [`install.sh`](install.sh), [`deploy/`](deploy/) |

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[all]'

.venv/bin/local-rag index ~/src/project --collection project
.venv/bin/local-rag search "ring buffer allocation" -c project
LOCAL_RAG_LLM_URL=http://127.0.0.1:11434/v1 LOCAL_RAG_LLM_MODEL=qwen3-coder \
  .venv/bin/local-rag ask "How is the ring buffer allocated?" -c project

.venv/bin/local-rag doctor                   # hardware and local inference servers
.venv/bin/local-rag serve                    # API, web chat, and admin UI on 127.0.0.1:8780

python3 tools/configure_clients.py list                                                # capabilities and sovereignty level per client
python3 tools/configure_clients.py install --client claude-code --scope project        # dry run
python3 tools/configure_clients.py install --client claude-code --scope project --yes  # write + backup
```

## Building the documentation

Prerequisites: `pandoc`, WeasyPrint (`pip install weasyprint`), `poppler-utils` (PDF checks), Node.js, and a local Chrome or Chromium for Mermaid.

```bash
cd .tools && PUPPETEER_SKIP_DOWNLOAD=1 npm install @mermaid-js/mermaid-cli && \
  echo '{"executablePath":"/usr/bin/google-chrome","args":["--no-sandbox"]}' > puppeteer.json && cd ..

python3 tools/build_documentation.py             # docs/LOCAL_RAG_PLATFORM.md + dist/LOCAL_RAG_PLATFORM.pdf
python3 tools/build_documentation.py --check     # validation only
python3 tools/build_documentation.py --clean
python3 tools/build_documentation.py --verbose --output dist/
```

The build report is written to `dist/build-report.md` and `dist/build-report.json`. Writing rules: [`docs/STYLE_GUIDE.md`](docs/STYLE_GUIDE.md).

## Tests

```bash
python3 -m unittest discover -s tests/unit -v                    # stdlib-only unit tests
.venv/bin/python -m unittest discover -s tests/unit -v           # plus API tests (Starlette)
.venv/bin/python -m unittest discover -s tests/integration -v    # real MCP server + local LLM server
```

`tests/integration/test_llm_endpoints.py` reports which protocols the local LLM server exposes, and therefore which clients can use it:
- `/v1/chat/completions` for most clients;
- `/v1/responses` for Codex CLI;
- `/v1/messages` for Claude Code.

## Project status

| Phase | Status |
|---|---|
| 1. Research and state of the art | Done; [`docs/research/`](docs/research/) |
| 2. Target architecture and ADRs | Done; chapter "Target Platform Architecture and Decisions", [`docs/architecture/CONTRACTS.md`](docs/architecture/CONTRACTS.md) |
| 3. Scientific documentation (RAG families) | Done; 23 chapters in US English, to be reviewed |
| 4. Development | Hybrid engine (BM25 + vectors + RRF, optional reranking, AST code chunking, collection ACLs), MCP server, HTTP API, web chat, admin UI, model catalog, hardware diagnostics |
| 5. Tests | Unit, integration (real MCP server, real Ollama), retrieval evaluation (27 questions), container-based installer and Ansible runs |
| 6. Final documentation and PDF | Build toolchain operational |
| 7. Industrial validation | Not started: load tests, multi-user identity (OIDC), full monitoring stack end to end |

Known limitations are listed at the end of each implementation chapter.
