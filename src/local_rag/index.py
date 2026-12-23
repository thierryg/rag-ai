"""Incremental BM25 lexical index built on SQLite FTS5.

Why SQLite FTS5 for the reference implementation:

* shipped with the Python standard library (no dependency, no service);
* native ``bm25()`` ranking function;
* ``trigram`` tokenizer for exact substring search in code;
* ACID transactions: an interrupted indexing run does not corrupt the index.

Data model::

    collections(name PK, root)
    files(id PK, collection, path, sha256, size, mtime, language, kind)
    chunks(id PK, file_id, ordinal, start_line, end_line, heading, content)
    chunks_fts   — FTS5 unicode61 (BM25, natural language)
    chunks_tri   — FTS5 trigram   (exact substrings, identifiers)
    chunk_vectors, vector_collections, vector_generation — schema v2, see vectors.py

Each chunk keeps its start and end lines: any answer can be cited as
``collection:path:start-end``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import threading
from collections.abc import Callable, Iterator, Sequence
from fnmatch import fnmatch
from functools import wraps
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2          # v1: lexical; v2: + vectors (non-destructive migration)

DEFAULT_EXCLUDED_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".tox", "build", "dist", "target", ".idea", ".vscode",
    ".tools", ".cache",
})
DEFAULT_MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_LINES_PER_READ = 400

# Language inferred from the extension: filtering and citation metadata.
LANGUAGES: dict[str, str] = {
    ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".rs": "rust", ".go": "go", ".py": "python", ".java": "java", ".kt": "kotlin", ".js": "javascript",
    ".mjs": "javascript", ".ts": "typescript", ".tsx": "typescript", ".jsx": "javascript",
    ".php": "php", ".rb": "ruby", ".pl": "perl", ".pm": "perl", ".pas": "pascal", ".pp": "pascal",
    ".dpr": "pascal", ".sh": "bash", ".bash": "bash", ".zsh": "bash", ".ps1": "powershell",
    ".s": "asm", ".asm": "asm", ".sql": "sql", ".lua": "lua", ".cs": "csharp", ".swift": "swift",
    ".m": "objective-c", ".zig": "zig", ".hs": "haskell", ".ml": "ocaml", ".erl": "erlang",
    ".ex": "elixir", ".exs": "elixir", ".f90": "fortran", ".f": "fortran", ".adb": "ada",
    ".ads": "ada", ".vhd": "vhdl", ".vhdl": "vhdl", ".v": "verilog", ".sv": "verilog",
    ".html": "html", ".htm": "html", ".css": "css", ".dts": "devicetree", ".dtsi": "devicetree",
    ".md": "markdown", ".markdown": "markdown", ".rst": "rst", ".txt": "text", ".tex": "latex",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".xml": "xml", ".ini": "ini",
    ".cfg": "ini", ".conf": "config", ".service": "systemd", ".socket": "systemd",
    ".timer": "systemd", ".proto": "protobuf", ".cmake": "cmake", ".tf": "terraform",
    ".csv": "csv", ".tsv": "tsv",
}
SPECIAL_FILENAMES = {
    "Makefile": "make", "makefile": "make", "GNUmakefile": "make", "Dockerfile": "dockerfile",
    "CMakeLists.txt": "cmake", "Kconfig": "kconfig", "meson.build": "meson",
    "docker-compose.yml": "compose", "compose.yaml": "compose", ".config": "kconfig",
}
PROSE_LANGUAGES = frozenset({"markdown", "rst", "text", "latex"})
# Data or configuration formats: never AST-chunked.
DATA_LANGUAGES = frozenset({"json", "yaml", "toml", "xml", "ini", "config", "csv", "tsv", "systemd",
                            "html", "css", "devicetree", "kconfig", "compose", "make", "cmake",
                            "meson", "dockerfile", "protobuf", "terraform"})

# Chunker: (text, language, relative path) -> chunks. Default: chunk_text.
Chunker = Callable[[str, str, str], "list[Chunk]"]


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    start_line: int
    end_line: int
    heading: str
    content: str


@dataclass(frozen=True)
class SearchHit:
    collection: str
    path: str
    start_line: int
    end_line: int
    heading: str
    language: str
    score: float
    snippet: str

    @property
    def citation(self) -> str:
        return f"{self.collection}:{self.path}:{self.start_line}-{self.end_line}"


@dataclass
class IndexReport:
    collection: str
    scanned: int = 0
    indexed: int = 0
    unchanged: int = 0
    deleted: int = 0
    skipped: dict[str, int] = field(default_factory=dict)
    chunks: int = 0

    def skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1


class IndexError_(Exception):
    """Functional index error (unknown collection, rejected path…)."""


# ---------------------------------------------------------------------- chunking


def detect_language(path: Path) -> str:
    return SPECIAL_FILENAMES.get(path.name) or LANGUAGES.get(path.suffix.lower(), "text")


_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def chunk_text(text: str, language: str, window: int = 60, overlap: int = 10) -> list[Chunk]:
    """Split a text into line-bounded chunks.

    * Markdown: one section per heading, re-split into windows when too long; the
      current heading is kept as context (``heading``).
    * Other formats: sliding windows of ``window`` lines with ``overlap`` lines of
      overlap.

    For source code, ``code_chunker.CodeChunker`` (AST) is used instead when
    ``[retrieval] code_chunker = "ast"``; line numbers are exact in both cases.
    """
    if window <= overlap:
        raise ValueError("window must be greater than overlap")
    lines = text.splitlines()
    if not lines:
        return []
    sections: list[tuple[str, int, int]] = []  # (heading, start_idx, end_idx_exclusive)
    if language == "markdown":
        heading, start, in_fence = "", 0, False
        for i, line in enumerate(lines):
            if line.lstrip().startswith(("```", "~~~")):
                in_fence = not in_fence
            m = None if in_fence else _HEADING.match(line)
            if m and i > start:
                sections.append((heading, start, i))
                start = i
            if m:
                heading = m.group(2)
        sections.append((heading, start, len(lines)))
    else:
        sections.append(("", 0, len(lines)))

    chunks: list[Chunk] = []
    step = window - overlap
    for heading, s, e in sections:
        i = s
        while i < e:
            j = min(i + window, e)
            content = "\n".join(lines[i:j])
            if content.strip():
                chunks.append(Chunk(len(chunks), i + 1, j, heading, content))
            if j == e:
                break
            i += step
    return chunks


# ------------------------------------------------------------------------- query

_TOKEN = re.compile(r"[\w][\w.\-]*", re.UNICODE)
STOPWORDS = frozenset(
    "a an and are as at be by de des du en est et for from how il in is it la le les "
    "of on or ou par pour que qui the this to un une what where which with dans sur "
    "comment quel quelle quels quelles quoi what's does do moi".split()
)


def to_fts_query(text: str) -> str | None:
    """Turn a question into a safe FTS5 query.

    Each term is double-quoted (so FTS5 operators such as ``NEAR``, ``*``, ``-``,
    ``:`` are never interpreted) and terms are combined with ``OR``: BM25 then
    favors the chunks containing the most of them, which suits a natural-language
    question.
    """
    terms = []
    for tok in _TOKEN.findall(text.lower()):
        tok = tok.strip(".-")
        if len(tok) < 2 or tok in STOPWORDS:
            continue
        terms.append('"' + tok.replace('"', '""') + '"')
    if not terms:
        return None
    return " OR ".join(dict.fromkeys(terms))


# ------------------------------------------------------------------------- index

_SCHEMA_V1 = """
    CREATE TABLE IF NOT EXISTS collections(
        name TEXT PRIMARY KEY, root TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS files(
        id INTEGER PRIMARY KEY, collection TEXT NOT NULL
            REFERENCES collections(name) ON DELETE CASCADE,
        path TEXT NOT NULL, sha256 TEXT NOT NULL, size INTEGER NOT NULL,
        mtime REAL NOT NULL, language TEXT NOT NULL,
        UNIQUE(collection, path));
    CREATE TABLE IF NOT EXISTS chunks(
        id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL
            REFERENCES files(id) ON DELETE CASCADE,
        ordinal INTEGER NOT NULL, start_line INTEGER NOT NULL,
        end_line INTEGER NOT NULL, heading TEXT NOT NULL, content TEXT NOT NULL);
    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        content, heading, content='chunks', content_rowid='id',
        tokenize="unicode61 remove_diacritics 2 tokenchars '_'");
    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_tri USING fts5(
        content, content='chunks', content_rowid='id', tokenize='trigram');
    CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
        INSERT INTO chunks_fts(rowid, content, heading) VALUES (new.id, new.content, new.heading);
        INSERT INTO chunks_tri(rowid, content) VALUES (new.id, new.content);
    END;
    CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
        INSERT INTO chunks_fts(chunks_fts, rowid, content, heading)
            VALUES ('delete', old.id, old.content, old.heading);
        INSERT INTO chunks_tri(chunks_tri, rowid, content) VALUES ('delete', old.id, old.content);
    END;
"""



def _locked(fn: Callable) -> Callable:
    """Serialize access to the SQLite connection shared between threads."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)
    return wrapper


class LexicalIndex:
    """Persistent, multi-collection BM25 index with incremental updates.

    Thread-safe: a single connection (``check_same_thread=False``) guarded by a
    reentrant lock; the MCP SDK runs synchronous tools in worker threads.
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        # Several writers may coexist (watcher, API reindex jobs, index timer): wait instead of failing.
        self.conn.execute("PRAGMA busy_timeout = 30000")
        self._migrate()

    # -- schema ---------------------------------------------------------------
    def _migrate(self) -> None:
        """Successive migrations, each in its own transaction, never destructive.

        v0 (empty database) -> v1: lexical tables; v1 -> v2: vector tables
        (``vectors.migrate_v2``). A database newer than the code is refused.
        """
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise IndexError_(f"index schema v{version} not supported (expected ≤ v{SCHEMA_VERSION})")
        if version < 1:
            self.conn.executescript(_SCHEMA_V1)
            self.conn.execute("PRAGMA user_version = 1")
            self.conn.commit()
            version = 1
        if version < 2:
            from .vectors import migrate_v2
            with self.conn:
                migrate_v2(self.conn)
                self.conn.execute("PRAGMA user_version = 2")

    @property
    def schema_version(self) -> int:
        return self.conn.execute("PRAGMA user_version").fetchone()[0]

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> LexicalIndex:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- collections ------------------------------------------------------------
    @_locked
    def collections(self) -> list[dict[str, object]]:
        rows = self.conn.execute("""
            SELECT c.name, c.root, COUNT(DISTINCT f.id) AS files, COUNT(ch.id) AS chunks
            FROM collections c LEFT JOIN files f ON f.collection = c.name
            LEFT JOIN chunks ch ON ch.file_id = f.id GROUP BY c.name ORDER BY c.name""").fetchall()
        return [dict(r) for r in rows]

    @_locked
    def collection_root(self, name: str) -> Path:
        row = self.conn.execute("SELECT root FROM collections WHERE name = ?", (name,)).fetchone()
        if row is None:
            raise IndexError_(f"unknown collection: {name!r}")
        return Path(row["root"])

    @_locked
    def remove_collection(self, name: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM chunks WHERE file_id IN "
                              "(SELECT id FROM files WHERE collection = ?)", (name,))
            self.conn.execute("DELETE FROM collections WHERE name = ?", (name,))

    # -- indexing ---------------------------------------------------------------
    def _open_collection(self, root: Path | str, collection: str) -> Path:
        """Resolve ``root``, validate ``collection`` and register it (same root only)."""
        root = Path(root).resolve(strict=True)
        if not root.is_dir():
            raise IndexError_(f"{root} is not a directory")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}", collection):
            raise IndexError_("invalid collection name (letters, digits, _ . -, 64 max)")
        with self.conn:
            existing = self.conn.execute("SELECT root FROM collections WHERE name = ?",
                                         (collection,)).fetchone()
            if existing and Path(existing["root"]) != root:
                raise IndexError_(f"collection {collection!r} already points to {existing['root']}")
            self.conn.execute("INSERT OR IGNORE INTO collections(name, root) VALUES (?, ?)",
                              (collection, str(root)))
        return root

    def _index_file(self, path: Path, rel: str, collection: str, prev: sqlite3.Row | None,
                    report: IndexReport, *, max_file_bytes: int, chunker: Chunker | None,
                    include: Sequence[str] | None, exclude: Sequence[str] | None) -> bool:
        """Index one candidate file. Returns ``True`` when ``rel`` stays in the index
        (indexed or unchanged), ``False`` when the caller must drop any previous entry
        (filtered, too large, unreadable, binary)."""
        report.scanned += 1
        if (include and not any(fnmatch(rel, pat) for pat in include)) or \
                (exclude and any(fnmatch(rel, pat) for pat in exclude)):
            report.skip("filtered")
            return False
        try:
            st = path.stat()
            if st.st_size > max_file_bytes:
                report.skip("too_large")
                return False
            if prev and prev["size"] == st.st_size and prev["mtime"] == st.st_mtime:
                report.unchanged += 1
                return True
            data = path.read_bytes()
        except OSError as exc:
            log.warning("cannot read %s: %s", path, exc)
            report.skip("unreadable")
            return False
        if b"\x00" in data[:8192]:
            report.skip("binary")
            return False
        digest = hashlib.sha256(data).hexdigest()
        if prev and prev["sha256"] == digest:  # touched but identical content
            with self.conn:
                self.conn.execute("UPDATE files SET mtime = ? WHERE id = ?", (st.st_mtime, prev["id"]))
            report.unchanged += 1
            return True
        text = _decode(data)
        language = detect_language(path)
        chunks = chunker(text, language, rel) if chunker else chunk_text(text, language)
        with self.conn:  # one file = one transaction
            if prev:
                # Deleting the chunks cascades to their vectors (vectors.py): they are recomputed.
                self.conn.execute("DELETE FROM chunks WHERE file_id = ?", (prev["id"],))
                self.conn.execute("DELETE FROM files WHERE id = ?", (prev["id"],))
            cur = self.conn.execute(
                "INSERT INTO files(collection, path, sha256, size, mtime, language) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (collection, rel, digest, st.st_size, st.st_mtime, language))
            self.conn.executemany(
                "INSERT INTO chunks(file_id, ordinal, start_line, end_line, heading, content) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(cur.lastrowid, c.ordinal, c.start_line, c.end_line, c.heading, c.content)
                 for c in chunks])
        report.indexed += 1
        report.chunks += len(chunks)
        return True

    def _drop_files(self, rows: Sequence[sqlite3.Row]) -> int:
        with self.conn:
            for r in rows:
                self.conn.execute("DELETE FROM chunks WHERE file_id = ?", (r["id"],))
                self.conn.execute("DELETE FROM files WHERE id = ?", (r["id"],))
        return len(rows)

    @_locked
    def index_directory(self, root: Path | str, collection: str, *,
                        excluded_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
                        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
                        chunker: Chunker | None = None,
                        include: Sequence[str] | None = None,
                        exclude: Sequence[str] | None = None) -> IndexReport:
        """Incremental indexing of ``root`` into ``collection``.

        ``chunker`` replaces ``chunk_text`` (AST chunking of code, for example).
        ``include`` / ``exclude``: glob patterns (``fnmatch``) applied to the relative path;
        an excluded file that was already indexed is removed from the index.
        """
        root = self._open_collection(root, collection)
        report = IndexReport(collection)
        known = {r["path"]: r for r in self.conn.execute(
            "SELECT id, path, sha256, size, mtime FROM files WHERE collection = ?", (collection,))}
        seen: set[str] = set()
        for path in self._walk(root, excluded_dirs, report):
            rel = path.relative_to(root).as_posix()
            if self._index_file(path, rel, collection, known.get(rel), report, max_file_bytes=max_file_bytes,
                                chunker=chunker, include=include, exclude=exclude):
                seen.add(rel)
        report.deleted = self._drop_files([r for p, r in known.items() if p not in seen])
        return report

    @_locked
    def index_paths(self, root: Path | str, collection: str, paths: Sequence[Path | str], *,
                    excluded_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
                    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
                    chunker: Chunker | None = None,
                    include: Sequence[str] | None = None,
                    exclude: Sequence[str] | None = None) -> IndexReport:
        """Incremental update of only ``paths`` (absolute, or relative to ``root``).

        Applies exactly the rules of ``index_directory`` (size/mtime/SHA-256 skip, binary
        detection, size limit, ``include``/``exclude``, excluded directories, symbolic
        links followed only inside the root), to the given paths only:

        * an existing file is (re)indexed, or dropped if it is no longer eligible;
        * an existing directory is walked: its files are (re)indexed and indexed files
          under it that disappeared are dropped (a directory created already populated,
          or moved into the root);
        * a missing path is dropped together with every indexed file under that prefix
          (file or directory deleted or moved away).

        Paths outside the root are ignored (``skipped["outside_root"]``). Passing the root
        itself is equivalent to ``index_directory``. Vectors of modified or deleted chunks
        are removed by the delete cascade; new chunks wait in ``vectors.pending()``.
        """
        root = self._open_collection(root, collection)
        report = IndexReport(collection)
        rels: set[str] = set()
        for raw in paths:
            rel = self._relative(root, Path(raw))
            if rel is None:
                report.skip("outside_root")
            elif rel == ".":
                return self.index_directory(root, collection, excluded_dirs=excluded_dirs,
                                            max_file_bytes=max_file_bytes, chunker=chunker,
                                            include=include, exclude=exclude)
            else:
                rels.add(rel)
        covered: list[str] = []          # directories already walked in this call
        for rel in sorted(rels):
            if any(rel.startswith(d + "/") for d in covered):
                continue
            path = root / rel
            parts = rel.split("/")
            if any(p in excluded_dirs for p in parts[:-1]) or not self._real_ancestors(root, path):
                # Never reached by a full run: drop whatever is indexed there, if anything.
                report.skip("excluded_dir")
                report.deleted += self._drop_files(self._known_under(collection, rel))
                continue
            if path.is_dir() and not path.is_symlink():
                covered.append(rel)
                if parts[-1] in excluded_dirs:
                    report.skip("excluded_dir")
                    report.deleted += self._drop_files(self._known_under(collection, rel))
                    continue
                known = {r["path"]: r for r in self._known_under(collection, rel)}
                seen: set[str] = set()
                for f in self._walk(path, excluded_dirs, report, root=root):
                    frel = f.relative_to(root).as_posix()
                    if self._index_file(f, frel, collection, known.get(frel), report,
                                        max_file_bytes=max_file_bytes, chunker=chunker,
                                        include=include, exclude=exclude):
                        seen.add(frel)
                report.deleted += self._drop_files([r for p, r in known.items() if p not in seen])
                continue
            known_rows = self._known_under(collection, rel)
            prev = next((r for r in known_rows if r["path"] == rel), None)
            # Entries below rel/: it was a directory and is now a file, or is gone.
            report.deleted += self._drop_files([r for r in known_rows if r["path"] != rel])
            if self._eligible(path, root, report) and \
                    self._index_file(path, rel, collection, prev, report, max_file_bytes=max_file_bytes,
                                     chunker=chunker, include=include, exclude=exclude):
                continue
            if prev is not None:
                report.deleted += self._drop_files([prev])
        return report

    @staticmethod
    def _relative(root: Path, path: Path) -> str | None:
        """Path relative to ``root`` (already resolved), or ``None`` when outside.
        The final component is never resolved: a deleted file or a symbolic link keeps
        its own name. The parent is resolved as a fallback (unresolved root prefix)."""
        if not path.is_absolute():
            path = root / path
        path = Path(os.path.normpath(path))
        candidates = [path]
        try:
            candidates.append(path.parent.resolve() / path.name)
        except OSError:
            pass
        for cand in candidates:
            if cand == root:
                return "."
            if cand.is_relative_to(root):
                return cand.relative_to(root).as_posix()
        return None

    @staticmethod
    def _real_ancestors(root: Path, path: Path) -> bool:
        """``False`` when a directory between ``root`` and ``path`` is a symbolic link:
        ``os.walk(followlinks=False)`` never descends into it."""
        cur = path.parent
        while cur != root and cur.is_relative_to(root):
            if cur.is_symlink():
                return False
            cur = cur.parent
        return True

    def _known_under(self, collection: str, rel: str) -> list[sqlite3.Row]:
        """Indexed files whose path is ``rel`` or starts with ``rel/``."""
        prefix = rel.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "/%"
        return self.conn.execute(
            "SELECT id, path, sha256, size, mtime FROM files WHERE collection = ? "
            "AND (path = ? OR path LIKE ? ESCAPE '\\')", (collection, rel, prefix)).fetchall()

    @staticmethod
    def _eligible(p: Path, root: Path, report: IndexReport) -> bool:
        """File rule shared by every walk: a regular file, or a symbolic link whose
        target stays inside the root."""
        if p.is_symlink():
            try:
                target = p.resolve(strict=True)
            except OSError:
                report.skip("broken_symlink")
                return False
            if not target.is_relative_to(root):
                report.skip("symlink_outside_root")
                return False
        return p.is_file()

    @classmethod
    def _walk(cls, top: Path, excluded: frozenset[str], report: IndexReport, *,
              root: Path | None = None) -> Iterator[Path]:
        """Eligible files under ``top``; ``root`` (default ``top``) bounds symbolic links."""
        root = root or top
        for dirpath, dirnames, filenames in os.walk(top, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in excluded)
            for name in sorted(filenames):
                p = Path(dirpath) / name
                if cls._eligible(p, root, report):
                    yield p

    # -- search ------------------------------------------------------------------
    @_locked
    def search(self, query: str, *, collection: str | None = None, limit: int = 8,
               languages: list[str] | None = None, mode: str = "bm25") -> list[SearchHit]:
        """BM25 search (``mode='bm25'``) or exact substring (``mode='exact'``)."""
        limit = max(1, min(int(limit), 50))
        if mode == "exact":
            needle = query.strip()
            if len(needle) < 3:
                raise IndexError_("exact search requires at least 3 characters")
            table, match = "chunks_tri", '"' + needle.replace('"', '""') + '"'
            rank = "bm25(chunks_tri)"
            snippet = "snippet(chunks_tri, 0, '»', '«', ' … ', 24)"
        elif mode == "bm25":
            match = to_fts_query(query)
            if match is None:
                return []
            # Weights: content 1.0, section heading 2.0.
            table, rank = "chunks_fts", "bm25(chunks_fts, 1.0, 2.0)"
            snippet = "snippet(chunks_fts, 0, '»', '«', ' … ', 24)"
        else:
            raise IndexError_(f"unknown search mode: {mode}")
        sql = [f"""SELECT f.collection, f.path, f.language, c.start_line, c.end_line, c.heading,
                          {rank} AS score, {snippet} AS snip
                   FROM {table} JOIN chunks c ON c.id = {table}.rowid
                   JOIN files f ON f.id = c.file_id
                   WHERE {table} MATCH ?"""]
        params: list[object] = [match]
        if collection:
            sql.append("AND f.collection = ?")
            params.append(collection)
        if languages:
            sql.append(f"AND f.language IN ({','.join('?' * len(languages))})")
            params.extend(languages)
        sql.append("ORDER BY score LIMIT ?")
        params.append(limit)
        rows = self.conn.execute(" ".join(sql), params).fetchall()
        # bm25() returns a negative score: smaller = more relevant.
        return [SearchHit(r["collection"], r["path"], r["start_line"], r["end_line"], r["heading"],
                          r["language"], round(-r["score"], 4), r["snip"]) for r in rows]

    @_locked
    def hits_for_chunks(self, scored: Sequence[tuple[int, float]],
                        languages: Sequence[str] | None = None) -> list[SearchHit]:
        """Convert ``(chunk_id, score)`` pairs into ``SearchHit`` objects, keeping the order.
        Chunks deleted in the meantime are skipped; ``languages`` filters when given."""
        if not scored:
            return []
        ids = [cid for cid, _ in scored]
        rows = {}
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            for r in self.conn.execute(
                    "SELECT c.id, f.collection, f.path, f.language, c.start_line, c.end_line, c.heading, "
                    f"substr(c.content, 1, 240) AS snip FROM chunks c JOIN files f ON f.id = c.file_id "
                    f"WHERE c.id IN ({','.join('?' * len(part))})", part):
                rows[r["id"]] = r
        out = []
        for cid, score in scored:
            r = rows.get(cid)
            if r is None or (languages and r["language"] not in languages):
                continue
            out.append(SearchHit(r["collection"], r["path"], r["start_line"], r["end_line"], r["heading"],
                                 r["language"], round(float(score), 6), r["snip"]))
        return out

    @_locked
    def chunk_text_for(self, hit: SearchHit) -> str:
        row = self.conn.execute(
            "SELECT c.content FROM chunks c JOIN files f ON f.id = c.file_id "
            "WHERE f.collection = ? AND f.path = ? AND c.start_line = ? AND c.end_line = ?",
            (hit.collection, hit.path, hit.start_line, hit.end_line)).fetchone()
        return row["content"] if row else ""

    # -- source access ---------------------------------------------------------------
    @_locked
    def resolve_path(self, collection: str, rel_path: str) -> Path:
        """Resolve a relative path, refusing any escape from the indexed root."""
        root = self.collection_root(collection)
        candidate = (root / rel_path).resolve()
        if not candidate.is_relative_to(root):
            raise IndexError_("path outside the collection refused")
        known = self.conn.execute("SELECT 1 FROM files WHERE collection = ? AND path = ?",
                                  (collection, candidate.relative_to(root).as_posix())).fetchone()
        if known is None:
            raise IndexError_(f"file not indexed: {rel_path}")
        return candidate

    @_locked
    def read_lines(self, collection: str, rel_path: str, start: int, end: int) -> str:
        if start < 1 or end < start:
            raise IndexError_("invalid line range")
        end = min(end, start + MAX_LINES_PER_READ - 1)
        path = self.resolve_path(collection, rel_path)
        lines = _decode(path.read_bytes()).splitlines()
        width = len(str(min(end, len(lines))))
        return "\n".join(f"{n:>{width}}  {lines[n - 1]}" for n in range(start, min(end, len(lines)) + 1))

    @_locked
    def metadata(self, collection: str, rel_path: str) -> dict[str, object]:
        path = self.resolve_path(collection, rel_path)
        row = self.conn.execute(
            "SELECT f.path, f.sha256, f.size, f.mtime, f.language, COUNT(c.id) AS chunks "
            "FROM files f LEFT JOIN chunks c ON c.file_id = f.id "
            "WHERE f.collection = ? AND f.path = ? GROUP BY f.id",
            (collection, path.relative_to(self.collection_root(collection)).as_posix())).fetchone()
        return {"collection": collection, **dict(row)}


def _decode(data: bytes) -> str:
    for enc in ("utf-8", "utf-16"):
        try:
            if enc == "utf-16" and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
                continue
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")  # total decoding guaranteed; non-UTF-8 input falls back here
