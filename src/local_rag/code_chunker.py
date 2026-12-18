"""Source-code chunking along its syntactic structure (functions, methods, classes).

Principle ("AST chunking"):

1. a parser produces the tree of **definitions** (classes and functions, with their exact
   lines and signature);
2. each definition becomes one chunk if it fits in ``max_lines``; an oversized class is
   split into a class header followed by one unit per method; an oversized function is
   re-split into line windows;
3. code outside definitions (imports, constants) forms "module" chunks;
4. each chunk gets a **context header** (``heading`` field):
   ``path › class Parent › def signature(...)``, indexed by BM25 (weight 2) and prepended
   to the embedded text. The content stays an exact copy of the lines, so
   ``collection:path:start-end`` citations remain correct.

Parsers, in order of preference:

* **tree-sitter** through ``tree-sitter-language-pack`` (optional, lazily imported);
* **the stdlib ``ast`` module** for Python (no dependency, no download);
* fallback: line windows from ``index.chunk_text``.

Sovereignty — ``tree-sitter-language-pack`` 2.x ships **no grammar**: it downloads native
libraries on demand from the project's GitHub releases into
``~/.cache/tree-sitter-language-pack/v<version>/libs`` (verified with 2.2.0: without
network access, ``get_language("python")`` raises ``DownloadError`` while trying to fetch
``parsers.json``). This module therefore only calls ``Pack.language_cache_only()``: no
network access at run time. Downloading is an explicit installation step
(``local-rag grammars download python c …``, or copying a cache prepared on a connected
machine into ``[retrieval] code_grammar_dir``). ``code_grammar_download = true`` lifts
this ban (not recommended in production).
"""

from __future__ import annotations

import ast
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .index import DATA_LANGUAGES, PROSE_LANGUAGES, Chunk, chunk_text

log = logging.getLogger(__name__)

DEFAULT_MAX_LINES = 120
DEFAULT_MIN_LINES = 6
WINDOW_OVERLAP = 10

# Local language (index.LANGUAGES) -> language-pack grammar name.
TS_LANGUAGE_NAMES: dict[str, str] = {
    "python": "python", "c": "c", "cpp": "cpp", "rust": "rust", "go": "go", "java": "java",
    "kotlin": "kotlin", "javascript": "javascript", "typescript": "typescript", "php": "php",
    "ruby": "ruby", "bash": "bash", "csharp": "csharp", "lua": "lua", "swift": "swift",
    "zig": "zig", "haskell": "haskell", "ocaml": "ocaml", "elixir": "elixir", "erlang": "erlang",
    "perl": "perl", "scala": "scala",
}

# tree-sitter node types recognized as definitions (union over common grammars).
TS_CLASS_TYPES = frozenset({
    "class_definition", "class_declaration", "class_specifier", "struct_specifier", "union_specifier",
    "struct_item", "enum_item", "trait_item", "impl_item", "mod_item", "interface_declaration",
    "enum_declaration", "record_declaration", "object_declaration", "namespace_definition",
    "class", "module", "abstract_class_declaration", "type_declaration", "protocol_declaration",
})
TS_FUNC_TYPES = frozenset({
    "function_definition", "function_declaration", "function_item", "method_definition",
    "method_declaration", "constructor_declaration", "generator_function_declaration",
    "method", "singleton_method", "function_signature_item", "fun_declaration",
    "secondary_constructor", "init_declaration",
})
TS_WRAPPER_TYPES = frozenset({"decorated_definition", "export_statement", "template_declaration"})
# Containers traversed when looking for methods (class bodies).
TS_BODY_TYPES = frozenset({"block", "class_body", "declaration_list", "field_declaration_list",
                           "body_statement", "enum_body", "interface_body", "object_body", "body"})


@dataclass
class Definition:
    """Extracted definition: 1-based inclusive lines."""
    kind: str                       # "class" or "function"
    name: str
    signature: str
    start: int
    end: int
    children: list[Definition] = field(default_factory=list)


class GrammarUnavailable(RuntimeError):
    pass


# ----------------------------------------------------------------- analyseur stdlib (Python)


def python_definitions(text: str) -> list[Definition] | None:
    """Definitions of a Python source through ``ast`` (stdlib). ``None`` if it does not compile."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    lines = text.splitlines()

    def sig(node: ast.AST) -> str:
        first = node.lineno - 1                                   # type: ignore[attr-defined]
        last = min(node.body[0].lineno - 1, len(lines)) if getattr(node, "body", None) else first + 1
        parts = []
        for line in lines[first:max(first + 1, last)]:
            parts.append(line.strip())
            if line.split("#")[0].rstrip().endswith(":"):       # end of the "def …:" header
                break
        return _clip(" ".join(parts).split("#")[0].rstrip().rstrip(":").strip() if parts else "")

    def convert(node: ast.AST) -> Definition | None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            d = Definition(kind, node.name, sig(node), start, node.end_lineno or node.lineno)
            if kind == "class":
                d.children = [c for c in map(convert, node.body) if c]
            return d
        return None

    return [d for d in map(convert, tree.body) if d]


# ---------------------------------------------------------------- analyseur tree-sitter


_pack_cache: dict[str, Any] = {}


def _pack(grammar_dir: str = "") -> Any:
    key = grammar_dir or ""
    if key not in _pack_cache:
        import tree_sitter_language_pack as tslp          # optionnel, import paresseux
        if grammar_dir:
            _pack_cache[key] = tslp.pack_with_config(tslp.PackConfig(cache_dir=grammar_dir))
        else:
            _pack_cache[key] = tslp.Pack.new()
    return _pack_cache[key]


def load_ts_language(language: str, *, grammar_dir: str = "", allow_download: bool = False) -> Any:
    """tree-sitter grammar for the language, **without network access** unless ``allow_download``.
    Raises ``GrammarUnavailable`` (package missing, unknown language, grammar not preloaded)."""
    name = TS_LANGUAGE_NAMES.get(language)
    if not name:
        raise GrammarUnavailable(f"no tree-sitter grammar mapped to {language!r}")
    try:
        import tree_sitter
        pack = _pack(grammar_dir)
        raw = pack.language(name) if allow_download else pack.language_cache_only(name)
    except ImportError as exc:
        raise GrammarUnavailable(f"tree-sitter not installed ({exc})") from exc
    except Exception as exc:                                    # CacheMissError, DownloadError…
        raise GrammarUnavailable(f"grammar {name!r} unavailable offline: {exc}") from exc
    return raw if isinstance(raw, tree_sitter.Language) else tree_sitter.Language(raw)


def download_grammars(names: Sequence[str], *, grammar_dir: str = "") -> list[str]:
    """EXPLICIT installation step (network): download the requested grammars into the
    language-pack cache. Return the list of grammars present afterwards."""
    pack = _pack(grammar_dir)
    pack.download([TS_LANGUAGE_NAMES.get(n, n) for n in names])
    return sorted(pack.downloaded_languages())


def cached_grammars(grammar_dir: str = "") -> list[str]:
    """Grammars already present locally (no network). Empty list if the package is missing."""
    try:
        return sorted(_pack(grammar_dir).downloaded_languages())
    except Exception:
        return []


def _node_text(node: Any, src: bytes, start: int | None = None, end: int | None = None) -> str:
    return src[node.start_byte if start is None else start:node.end_byte if end is None else end] \
        .decode("utf-8", "replace")


def ts_definitions(tree: Any, src: bytes) -> list[Definition]:
    """Definitions from a tree-sitter tree (py-tree-sitter API ≥ 0.22)."""

    def unwrap(node: Any) -> tuple[Any, Any]:
        """(definition node, node giving the extent); decorators and ``export`` included."""
        outer = node
        while node.type in TS_WRAPPER_TYPES:
            inner = next((c for c in node.named_children
                          if c.type in TS_CLASS_TYPES | TS_FUNC_TYPES | TS_WRAPPER_TYPES), None)
            if inner is None:
                return None, outer
            node = inner
        return node, outer

    def signature(node: Any) -> str:
        body = node.child_by_field_name("body")
        text = _node_text(node, src, end=body.start_byte if body is not None else None)
        if body is None:
            text = text.splitlines()[0] if text else ""
        return _clip(" ".join(text.split()).rstrip("{:").strip())

    def name_of(node: Any) -> str:
        n = node.child_by_field_name("name") or node.child_by_field_name("type")
        if n is None:
            decl = node.child_by_field_name("declarator")
            while decl is not None and decl.child_by_field_name("declarator") is not None:
                decl = decl.child_by_field_name("declarator")
            n = decl
        return _node_text(n, src) if n is not None else ""

    def collect(node: Any, depth: int) -> list[Definition]:
        out: list[Definition] = []
        for child in node.named_children:
            d = convert(child, depth)
            if d:
                out.append(d)
            elif depth < 4 and child.type in TS_BODY_TYPES | {"translation_unit", "program",
                                                              "source_file", "module"}:
                out += collect(child, depth + 1)
        return out

    def convert(node: Any, depth: int) -> Definition | None:
        inner, outer = unwrap(node)
        if inner is None or inner.type not in TS_CLASS_TYPES | TS_FUNC_TYPES:
            return None
        kind = "class" if inner.type in TS_CLASS_TYPES else "function"
        if kind == "class" and inner.child_by_field_name("body") is None and \
                outer.end_point[0] == outer.start_point[0]:
            return None                     # forward declaration "struct x;"
        d = Definition(kind, name_of(inner), signature(inner), outer.start_point[0] + 1,
                       outer.end_point[0] + 1 - (1 if outer.end_point[1] == 0 else 0))
        if kind == "class":
            d.children = collect(inner, depth + 1)
        return d

    return collect(tree.root_node, 0)


# ------------------------------------------------------------------- shared chunking


def _clip(s: str, n: int = 160) -> str:
    return s if len(s) <= n else s[:n - 1] + "…"


def _windows(start: int, end: int, size: int, overlap: int = WINDOW_OVERLAP) -> list[tuple[int, int]]:
    out, i = [], start
    step = max(1, size - overlap)
    while i <= end:
        j = min(i + size - 1, end)
        out.append((i, j))
        if j == end:
            break
        i += step
    return out


def chunks_from_definitions(text: str, defs: Sequence[Definition], path: str, *,
                            max_lines: int = DEFAULT_MAX_LINES,
                            min_lines: int = DEFAULT_MIN_LINES) -> list[Chunk]:
    """Build chunks from definitions. Every non-blank line of the file is covered; line
    numbers are exact."""
    lines = text.splitlines()
    n = len(lines)
    if n == 0:
        return []
    segs: list[tuple[int, int, str, bool]] = []   # (start, end, heading, mergeable)

    def blank(a: int, b: int) -> bool:
        return all(not lines[i - 1].strip() for i in range(a, b + 1))

    def emit(a: int, b: int, heading: str, mergeable: bool = False) -> None:
        a, b = max(a, 1), min(b, n)
        if a > b or blank(a, b):
            return
        if b - a + 1 <= max_lines:
            segs.append((a, b, heading, mergeable))
            return
        parts = _windows(a, b, max_lines)
        for k, (x, y) in enumerate(parts, 1):
            segs.append((x, y, f"{heading} (part {k}/{len(parts)})", False))

    def ctx(parents: list[str], d: Definition | None = None) -> str:
        items = [path] + parents + ([d.signature or d.name] if d else [])
        return " › ".join(i for i in items if i)

    def gap_heading(parents: list[str]) -> str:
        return ctx(parents) if parents else f"{path} › (module)"

    def walk(defs_: Sequence[Definition], lo: int, hi: int, parents: list[str]) -> None:
        cursor = lo
        for d in sorted(defs_, key=lambda x: x.start):
            if d.start < cursor or d.end > hi:          # unexpected overlap: ignore it
                continue
            gap_end = d.start - 1
            # Comments right above a definition are attached to it.
            start = d.start
            while start - 1 >= cursor and lines[start - 2].strip() and \
                    lines[start - 2].lstrip().startswith(("#", "//", "/*", "*", "///", "--", ";")):
                start -= 1
            gap_end = start - 1
            if cursor <= gap_end:
                emit(cursor, gap_end, gap_heading(parents), mergeable=True)
            size = d.end - start + 1
            if size <= max_lines or (d.kind == "class" and not d.children):
                emit(start, d.end, ctx(parents, d), mergeable=size < min_lines)
            elif d.kind == "class":
                first = min(c.start for c in d.children)
                emit(start, first - 1, ctx(parents, d))
                walk(d.children, first, d.end, parents + [d.signature or d.name])
            else:
                emit(start, d.end, ctx(parents, d))
            cursor = d.end + 1
        if cursor <= hi:
            emit(cursor, hi, gap_heading(parents), mergeable=True)

    walk(defs, 1, n, [])

    # Merge small neighboring segments (few-line functions, imports): avoids a swarm of
    # tiny chunks without context.
    def blank_between(b: int, a2: int) -> bool:
        return a2 > b and (a2 == b + 1 or blank(b + 1, a2 - 1))

    merged: list[tuple[int, int, str, bool]] = []
    for seg in segs:
        if merged:
            a, b, h, m = merged[-1]
            if m and seg[3] and seg[1] - a + 1 <= max_lines and blank_between(b, seg[0]) \
                    and (b - a + 1 < min_lines or seg[1] - seg[0] + 1 < min_lines):
                h2 = h if h == seg[2] else f"{h} ; {seg[2].rsplit(' › ', 1)[-1]}"
                merged[-1] = (a, seg[1], _clip(h2, 240), True)
                continue
        merged.append(seg)
    return [Chunk(i, a, b, h, "\n".join(lines[a - 1:b])) for i, (a, b, h, _) in enumerate(merged)]


# -------------------------------------------------------------------------- facade


@dataclass
class CodeChunker:
    """Chunker callable by ``LexicalIndex.index_directory(chunker=...)``.

    ``mode``: ``"ast"`` (recommended default) or ``"lines"`` (line windows only).
    """
    mode: str = "ast"
    max_lines: int = DEFAULT_MAX_LINES
    min_lines: int = DEFAULT_MIN_LINES      # smaller units are merged with their neighbors
    grammar_dir: str = ""
    allow_download: bool = False
    stats: dict[str, int] = field(default_factory=dict)
    _parsers: dict[str, Any] = field(default_factory=dict, repr=False)
    _unavailable: set[str] = field(default_factory=set, repr=False)

    def _count(self, key: str) -> None:
        self.stats[key] = self.stats.get(key, 0) + 1

    def is_code(self, language: str) -> bool:
        return language not in PROSE_LANGUAGES and language not in DATA_LANGUAGES

    def __call__(self, text: str, language: str, path: str) -> list[Chunk]:
        if self.mode != "ast" or not self.is_code(language):
            return chunk_text(text, language)
        defs = self._definitions(text, language)
        if defs is None:
            self._count("lines_fallback")
            return chunk_text(text, language)
        chunks = chunks_from_definitions(text, defs, path, max_lines=self.max_lines,
                                         min_lines=self.min_lines)
        return chunks or chunk_text(text, language)

    def _definitions(self, text: str, language: str) -> list[Definition] | None:
        parser = self._ts_parser(language)
        if parser is not None:
            src = text.encode("utf-8")
            try:
                tree = parser.parse(src)
            except Exception as exc:                     # pragma: no cover - defensive
                log.warning("tree-sitter parse failure (%s): %s", language, exc)
            else:
                if not tree.root_node.has_error or language != "python":
                    self._count("tree_sitter")
                    return ts_definitions(tree, src)
        if language == "python":
            defs = python_definitions(text)
            if defs is not None:
                self._count("python_ast")
            return defs
        return None

    def _ts_parser(self, language: str) -> Any:
        if language in self._parsers:
            return self._parsers[language]
        if language in self._unavailable:
            return None
        try:
            import tree_sitter
            lang = load_ts_language(language, grammar_dir=self.grammar_dir, allow_download=self.allow_download)
            parser = tree_sitter.Parser(lang)
        except (GrammarUnavailable, ImportError) as exc:
            log.info("tree-sitter AST unavailable for %s: %s", language, exc)
            self._unavailable.add(language)
            return None
        self._parsers[language] = parser
        return parser


def make_chunker(retrieval: dict[str, Any]) -> Callable[[str, str, str], list[Chunk]] | None:
    """Chunker from ``[retrieval]``: ``code_chunker`` = ``"ast"`` | ``"lines"``."""
    mode = str(retrieval.get("code_chunker", "ast"))
    if mode == "lines":
        return None
    if mode != "ast":
        raise ValueError(f"unknown retrieval.code_chunker: {mode!r} (ast | lines)")
    return CodeChunker(mode="ast", max_lines=int(retrieval.get("code_max_lines", DEFAULT_MAX_LINES)),
                       grammar_dir=str(retrieval.get("code_grammar_dir", "") or ""),
                       allow_download=bool(retrieval.get("code_grammar_download", False)))

