"""Local RAG Platform — reference implementation.

This package contains the minimal, *actually working* building block that
connects a CLI client (OpenCode, Claude Code, Gemini CLI, Codex CLI, etc.) to a
local document base:

* :mod:`local_rag.index` — incremental BM25 lexical index (SQLite FTS5);
* :mod:`local_rag.mcp_server` — read-only MCP server (stdio, Streamable HTTP);
* :mod:`local_rag.rag` — complete RAG loop (retrieval → prompt → local
  OpenAI-compatible LLM → cited answer);
* :mod:`local_rag.cli` — ``local-rag`` command-line interface.

Hybrid retrieval (dense + sparse + reranking), AST analysis, and multi-user
access control belong to phase 4: this package does not simulate them.
"""

__version__ = "0.1.0"
