"""``local-rag`` command-line interface. Every command goes through ``RagService``.

Subcommands::

    local-rag index <directory> -c <name> [--reembed]   incremental indexing (+ embeddings)
    local-rag index --all [--reembed]                    every collection of the configuration
    local-rag collections                                list visible collections
    local-rag search "<query>" [--mode M] [-c name]      bm25 | exact | vector | hybrid search
    local-rag ask "<question>" [-c name] [--stream]      full RAG with a local LLM
    local-rag status [--json]                            engine status (no network call)
    local-rag grammars list | download <language>...     tree-sitter grammars (explicit download)
    local-rag mcp [--transport stdio|streamable-http]    MCP server
    local-rag remove <name> --yes                        remove a collection from the index
    local-rag watch [--once] [-c NAME]... [-v]           reindex changed files (inotify watcher)
    local-rag up [--with-mcp] [--background] | down | ps local supervisor (no systemd)
    local-rag token admin|api|mcp                        print an API token (secret)

Principal: the operating-system user (groups ``security.users.<name>.groups``, otherwise
``security.default_groups``). Administration commands require ``admin = true`` as soon as
at least one user is declared in ``security.users``.

Exit codes: 0 success, 1 functional error (including a failed collection with
``index --all``), 2 usage error, 3 LLM unreachable, 4 embeddings service error or
inconsistent model, 5 access denied.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .config import ConfigError, config_files, default_db_path, load_config
from .embeddings import EmbeddingError
from .index import IndexError_
from .rag import LLMError
from .service import MODES, AccessDenied, IndexAllError, RagService
from .vectors import VectorError


class Style:
    """ANSI colors, disabled when stdout is not a terminal or NO_COLOR is set."""

    enabled = sys.stdout.isatty() and "NO_COLOR" not in os.environ

    @classmethod
    def _c(cls, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if cls.enabled else text

    @classmethod
    def ok(cls, t: str) -> str: return cls._c("32", t)
    @classmethod
    def warn(cls, t: str) -> str: return cls._c("33", t)
    @classmethod
    def err(cls, t: str) -> str: return cls._c("31;1", t)
    @classmethod
    def dim(cls, t: str) -> str: return cls._c("2", t)
    @classmethod
    def bold(cls, t: str) -> str: return cls._c("1", t)


def _report_line(rep: Any) -> str:
    line = (f"{rep.collection}: {rep.scanned} files scanned, {rep.indexed} indexed ({rep.chunks} chunks), "
            f"{rep.unchanged} unchanged, {rep.deleted} deleted")
    if getattr(rep, "embedded", 0):
        line += f", {rep.embedded} vectors computed"
    return line


def cmd_index(args, svc: RagService) -> int:
    principal = svc.local_principal()
    if args.all:
        if args.path or args.collection:
            print(Style.err("error: ") + "--all cannot be combined with a path or -c", file=sys.stderr)
            return 2
        try:
            reports = svc.index_all(principal, reembed=args.reembed)
        except IndexAllError as exc:
            for rep in exc.reports.values():
                print(Style.ok("✔ ") + _report_line(rep))
            for name, msg in exc.failures.items():
                print(Style.err("✘ ") + f"{name}: {msg}", file=sys.stderr)
            return 1
        if not reports:
            print(Style.warn("no collection declared in the configuration ([collections.<name>] path)"))
        for rep in reports.values():
            print(Style.ok("✔ ") + _report_line(rep))
        return 0
    if not args.path or not args.collection:
        print(Style.err("error: ") + "give <directory> and -c <name>, or --all", file=sys.stderr)
        return 2
    rep = svc.index_collection(args.collection, args.path, principal=principal, reembed=args.reembed)
    print(Style.ok("✔ ") + _report_line(rep))
    if rep.skipped:
        print(Style.warn("  skipped: ") + ", ".join(f"{k}={v}" for k, v in sorted(rep.skipped.items())))
    return 0


def cmd_collections(args, svc: RagService) -> int:
    cols = svc.collections(svc.local_principal(admin=False))
    if args.json:
        print(json.dumps(cols, indent=2, ensure_ascii=False))
        return 0
    if not cols:
        print(Style.warn("no collection"))
    for c in cols:
        print(f"{Style.bold(c['name']):<24} {c['files']:>7} files {c['chunks']:>8} chunks  {Style.dim(c['root'])}")
    return 0


def cmd_search(args, svc: RagService) -> int:
    mode = "exact" if args.exact else args.mode
    hits = svc.search(args.query, principal=svc.local_principal(admin=False),
                      collections=[args.collection] if args.collection else None, k=args.limit, mode=mode,
                      rerank=True if args.rerank else None)
    if args.json:
        print(json.dumps([h.__dict__ | {"citation": h.citation} for h in hits], indent=2, ensure_ascii=False))
        return 0
    if not hits:
        print(Style.warn("no result"))
    for n, h in enumerate(hits, 1):
        print(f"{Style.bold(f'[{n}]')} {Style.ok(h.citation)} {Style.dim(f'score={h.score} {h.language}')}")
        print("    " + h.snippet.replace("\n", " ")[:240])
    return 0


def _warn_listener(event: str, data: dict) -> None:
    if event == "truncation_suspected":
        # Ollama silently truncates the prompt to num_ctx: the sources are then lost.
        print(Style.warn(f"⚠ prompt_tokens = {data['prompt_tokens']}: context probably truncated by the "
                         "server (Ollama: OLLAMA_CONTEXT_LENGTH or PARAMETER num_ctx). Lower -k or "
                         "enlarge the context window."), file=sys.stderr)
    elif event == "retrieval" and data.get("fallback"):
        print(Style.warn(f"⚠ mode {data['mode']}: fallback {data['fallback']} ({data.get('reason')})"),
              file=sys.stderr)
    elif event == "rerank_error":
        print(Style.warn(f"⚠ reranker unavailable ({data['kind']}): keeping RRF order"), file=sys.stderr)
    elif event == "no_sources":
        print(Style.warn("⚠ no source found: the answer cannot be grounded in the knowledge base"),
              file=sys.stderr)


def cmd_ask(args, svc: RagService) -> int:
    if args.llm_url:
        svc.cfg["llm"]["base_url"] = args.llm_url
    if args.model:
        svc.cfg["llm"]["model"] = args.model
    principal = svc.local_principal(admin=False)
    cols = [args.collection] if args.collection else None
    if args.stream:
        hits = []
        for ev in svc.ask_stream(args.question, principal=principal, collections=cols, k=args.k):
            if ev["type"] == "sources":
                hits = ev["sources"]
            elif ev["type"] == "delta":
                print(ev["text"], end="", flush=True)
        print()
        citations = [h["citation"] for h in hits]
    else:
        ans = svc.ask(args.question, principal=principal, collections=cols, k=args.k)
        print(ans.text.strip())
        print(Style.dim(f"\n— {ans.model}, {ans.latency_s}s, usage={ans.usage}"))
        citations = [h.citation for h in ans.sources]
    print(Style.bold("\nSources:"))
    for n, c in enumerate(citations, 1):
        print(f"  [{n}] {c}")
    return 0


def cmd_status(args, svc: RagService) -> int:
    st = svc.status()
    if args.json:
        print(json.dumps(st, indent=2, ensure_ascii=False))
        return 0
    print(f"{Style.bold('local-rag')} {st['version']}  database {st['db']} (schema v{st['schema_version']})")
    r, e, rr = st["retrieval"], st["embeddings"], st["rerank"]
    print(f"  retrieval   : mode={r['mode']} k={r['k']} code chunker={r['code_chunker']}")
    print(f"  embeddings  : {'enabled' if e['enabled'] else 'disabled'} ({e['model']} @ {e['base_url']}), "
          f"compute {st['vector_backend']}")
    print(f"  reranking   : {'enabled' if rr['enabled'] else 'disabled'} ({rr['model']} @ {rr['base_url']})")
    print(f"  grammars    : {', '.join(st['grammars']) or 'none cached (fallback: Python ast, line windows)'}")
    for name, v in sorted(st["vectors"].items()):
        print(f"  {Style.bold(name):<24} vectors={v['vectors']} missing={v['missing']} model={v['model']}")
    return 0


def cmd_grammars(args, svc: RagService) -> int:
    from .code_chunker import cached_grammars, download_grammars
    gdir = str(svc.cfg.get("retrieval", {}).get("code_grammar_dir", "") or "")
    if args.action == "list":
        print("\n".join(cached_grammars(gdir)) or Style.warn("no grammar in cache"))
        return 0
    if not args.languages:
        print(Style.err("error: ") + "give at least one language", file=sys.stderr)
        return 2
    try:
        present = download_grammars(args.languages, grammar_dir=gdir)
    except ImportError:
        print(Style.err("error: ") + "tree-sitter-language-pack missing (pip install 'local-rag-platform[code]')",
              file=sys.stderr)
        return 2
    print(Style.ok("✔ ") + "grammars in cache: " + ", ".join(present))
    return 0


def cmd_remove(args, svc: RagService) -> int:
    if not args.yes:
        print(Style.err("removal not confirmed: add --yes"), file=sys.stderr)
        return 2
    svc.remove_collection(args.collection, principal=svc.local_principal())
    print(Style.ok("✔ ") + f"collection {args.collection} removed from the index (source files untouched)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="local-rag", description="Local RAG Platform — reference CLI")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--db", type=Path, default=None, help="SQLite index path (default: configuration)")
    p.add_argument("-v", "--verbose", action="store_true")
    p.epilog = "other commands: " + ", ".join(
        f"{k} ({v})" for k, v in [*((k, v[1]) for k, v in DELEGATED.items()), *SUPERVISOR_COMMANDS.items()])
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("index", help="index a directory or every collection (incremental)")
    s.add_argument("path", type=Path, nargs="?")
    s.add_argument("-c", "--collection")
    s.add_argument("--all", action="store_true", help="every collections.<name>.path of the configuration")
    s.add_argument("--reembed", action="store_true",
                   help="delete and recompute every vector (embedding model change)")
    s.set_defaults(fn=cmd_index)

    s = sub.add_parser("collections", help="list collections")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_collections)

    s = sub.add_parser("search", help="search without an LLM")
    s.add_argument("query")
    s.add_argument("-c", "--collection")
    s.add_argument("-n", "--limit", type=int, default=8)
    s.add_argument("-m", "--mode", choices=MODES, help="default: [retrieval] mode")
    s.add_argument("--exact", action="store_true", help="alias for --mode exact (substring, code)")
    s.add_argument("--rerank", action="store_true", help="force reranking (vector and hybrid modes)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_search)

    s = sub.add_parser("ask", help="natural-language question (RAG + local LLM)")
    s.add_argument("question")
    s.add_argument("-c", "--collection")
    s.add_argument("-k", type=int, default=6, help="number of passages")
    s.add_argument("--llm-url", help="OpenAI-compatible URL (default $LOCAL_RAG_LLM_URL)")
    s.add_argument("--model", help="model (default $LOCAL_RAG_LLM_MODEL)")
    s.add_argument("--stream", action="store_true")
    s.set_defaults(fn=cmd_ask)

    s = sub.add_parser("status", help="engine status (index, vectors, models, grammars)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("grammars", help="tree-sitter grammars: list or download (network, explicit)")
    s.add_argument("action", choices=("list", "download"))
    s.add_argument("languages", nargs="*")
    s.set_defaults(fn=cmd_grammars)

    s = sub.add_parser("mcp", help="start the MCP server")
    s.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.set_defaults(fn=None)

    s = sub.add_parser("remove", help="remove a collection from the index")
    s.add_argument("collection")
    s.add_argument("--yes", action="store_true")
    s.set_defaults(fn=cmd_remove)
    return p


# Subcommands provided by optional modules: the remaining argv is delegated to them.
DELEGATED = {
    "serve": ("local_rag.api.server", "HTTP API, webchat and admin UI"),
    "doctor": ("local_rag.hardware", "hardware diagnosis and model recommendation"),
    "models": ("local_rag.models", "model catalog"),
    "watch": ("local_rag.watcher", "reindex changed files automatically (inotify)"),
}


# Local process supervisor (portable installs, no systemd): local_rag.supervisor.
SUPERVISOR_COMMANDS = {
    "up": "run serve + watch (+ mcp), --background to detach",
    "down": "stop the background supervisor",
    "ps": "supervisor and children status",
    "token": "print an API token (admin, api, mcp)",
}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in SUPERVISOR_COMMANDS:
        from .supervisor import main as supervisor_main
        return supervisor_main(argv)
    if argv and argv[0] in DELEGATED:
        import importlib
        try:
            mod = importlib.import_module(DELEGATED[argv[0]][0])
        except ImportError as exc:
            print(Style.err("error: ") + f"\"{argv[0]}\" unavailable ({exc}). "
                  "Install the dependencies: pip install 'local-rag-platform[server]'", file=sys.stderr)
            return 2
        return mod.main(argv[1:])
    args = build_parser().parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    if args.cmd == "mcp":
        from .mcp_server import main as mcp_main
        extra = ["--db", str(args.db)] if args.db else []
        return mcp_main(extra + ["--transport", args.transport, "--host", args.host, "--port", str(args.port)])
    try:
        files = config_files()
        cfg = load_config(files)
    except ConfigError as exc:
        print(Style.err("configuration: ") + str(exc), file=sys.stderr)
        return 2
    cfg["paths"]["db"] = str(args.db or default_db_path())
    try:
        svc = RagService(cfg, config_paths=files)
    except IndexError_ as exc:
        print(Style.err("error: ") + str(exc), file=sys.stderr)
        return 1
    svc.listeners.append(_warn_listener)
    try:
        return args.fn(args, svc)
    except AccessDenied as exc:
        print(Style.err("access denied: ") + str(exc), file=sys.stderr)
        return 5
    except IndexError_ as exc:
        print(Style.err("error: ") + str(exc), file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(Style.err("error: ") + f"not found: {exc.filename}", file=sys.stderr)
        return 1
    except LLMError as exc:
        print(Style.err("LLM: ") + str(exc), file=sys.stderr)
        return 3
    except (EmbeddingError, VectorError) as exc:
        print(Style.err("embeddings: ") + str(exc), file=sys.stderr)
        return 4
    except KeyboardInterrupt:
        return 130
    finally:
        svc.close()


if __name__ == "__main__":
    sys.exit(main())
