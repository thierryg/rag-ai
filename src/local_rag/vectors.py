"""Storage and search of embedding vectors inside the index SQLite database.

Schema v2 (added by ``migrate_v2``, non-destructive migration from v1)::

    chunk_vectors(chunk_id PK -> chunks(id) ON DELETE CASCADE, collection, model, dim, vector BLOB)
    vector_collections(collection PK -> collections(name) ON DELETE CASCADE, model, dim)
    vector_generation(id = 1, gen)   — incremented by a trigger on every write

* Vectors are stored **normalized** (L2 norm = 1) as little-endian float32: cosine
  similarity reduces to a dot product.
* **Invalidation**: reindexing a modified file deletes its chunks; the cascade deletes
  their vectors. New chunks have no vector and are listed by ``pending()``: only they are
  recomputed.
* **Model consistency**: a collection is bound to one (model, dimension) pair. Mixing two
  models is refused (``ModelMismatch``); ``reset()`` (CLI ``--reembed``) clears the
  collection's vectors so they can be recomputed with the new model.
* **Search**: exact brute force. A collection's vectors are loaded into memory once (a
  single contiguous ``array('f')``, ~4 bytes per component) and reloaded when
  ``vector_generation`` changes. numpy is used when importable (and not disabled),
  otherwise ``math.sumprod`` (Python ≥ 3.12) or ``sum(map(mul))``.

``VectorStore`` is the protocol another backend would implement (none provided):

* **sqlite-vec**: loadable SQLite extension (``vec0``), KNN search in the same database;
  would keep the single transaction and the delete cascade.
* **Qdrant**: separate service (HNSW, payload filters, quantization); ``collection`` and
  ``chunk_id`` would have to be carried as payload and deletions replayed (no cascade).
"""

from __future__ import annotations

import array
import heapq
import math
import operator
import os
import sqlite3
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

_LITTLE = sys.byteorder == "little"

SCHEMA_V2 = """
    CREATE TABLE IF NOT EXISTS chunk_vectors(
        chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
        collection TEXT NOT NULL, model TEXT NOT NULL, dim INTEGER NOT NULL, vector BLOB NOT NULL);
    CREATE INDEX IF NOT EXISTS chunk_vectors_collection ON chunk_vectors(collection);
    CREATE TABLE IF NOT EXISTS vector_collections(
        collection TEXT PRIMARY KEY REFERENCES collections(name) ON DELETE CASCADE,
        model TEXT NOT NULL, dim INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS vector_generation(id INTEGER PRIMARY KEY CHECK (id = 1), gen INTEGER NOT NULL);
    INSERT OR IGNORE INTO vector_generation(id, gen) VALUES (1, 0);
    CREATE TRIGGER IF NOT EXISTS chunk_vectors_ai AFTER INSERT ON chunk_vectors BEGIN
        UPDATE vector_generation SET gen = gen + 1 WHERE id = 1;
    END;
    CREATE TRIGGER IF NOT EXISTS chunk_vectors_ad AFTER DELETE ON chunk_vectors BEGIN
        UPDATE vector_generation SET gen = gen + 1 WHERE id = 1;
    END;
"""


def migrate_v2(conn: sqlite3.Connection) -> None:
    """Migration v1 -> v2: add the vector tables, never touch existing data.
    Called by ``LexicalIndex._migrate`` inside a transaction."""
    for stmt in _split_sql(SCHEMA_V2):
        conn.execute(stmt)


def _split_sql(script: str) -> list[str]:
    # Minimal splitter: triggers contain inner ";" and end with "END;".
    out, buf = [], []
    for line in script.strip().splitlines():
        buf.append(line)
        joined = "\n".join(buf).strip()
        if joined.endswith(";") and ("BEGIN" not in joined or joined.endswith("END;")):
            out.append(joined)
            buf = []
    return out


class VectorError(RuntimeError):
    """Vector storage error."""


class ModelMismatch(VectorError):
    def __init__(self, collection: str, stored: tuple[str, int], wanted: tuple[str, int]) -> None:
        super().__init__(
            f"collection {collection!r} holds vectors from model {stored[0]!r} (dim {stored[1]}); "
            f"the configured model is {wanted[0]!r} (dim {wanted[1]}). Mixing refused: "
            f"reindex with --reembed to recompute everything, or switch back to the original model.")
        self.collection, self.stored, self.wanted = collection, stored, wanted


# ----------------------------------------------------------------------- encoding


def normalize(vec: Sequence[float]) -> array.array:
    a = array.array("f", vec)
    norm = math.sqrt(_dot(a, a))
    if norm == 0.0 or not math.isfinite(norm):
        raise VectorError("zero or non-finite vector")
    return array.array("f", (x / norm for x in a))


def to_blob(vec: array.array) -> bytes:
    if not _LITTLE:
        vec = array.array("f", vec)
        vec.byteswap()
    return vec.tobytes()


def from_blob(blob: bytes) -> array.array:
    a = array.array("f")
    a.frombytes(blob)
    if not _LITTLE:
        a.byteswap()
    return a


_sumprod = getattr(math, "sumprod", None)


def _dot(a, b) -> float:
    if _sumprod is not None:
        return _sumprod(a, b)
    return sum(map(operator.mul, a, b))


def numpy_available() -> bool:
    if os.environ.get("LOCAL_RAG_NO_NUMPY"):
        return False
    try:
        import numpy  # noqa: F401
    except ImportError:
        return False
    return True


# ----------------------------------------------------------------------- matrices


class FlatMatrix:
    """Dense (n × dim) matrix of normalized vectors; exact top-k search by dot product."""

    def __init__(self, ids: Sequence[int], data: array.array, dim: int, *, use_numpy: bool | None = None) -> None:
        if len(data) != len(ids) * dim:
            raise VectorError("inconsistent matrix size")
        self.ids, self.dim = list(ids), dim
        self.backend = "numpy" if (numpy_available() if use_numpy is None else use_numpy) else "stdlib"
        if self.backend == "numpy":
            import numpy as np
            self._np = np.frombuffer(data, dtype=np.float32).reshape(len(self.ids), dim) if self.ids \
                else np.zeros((0, dim), dtype=np.float32)
        else:
            self._data = data
            self._mv = memoryview(data)

    def __len__(self) -> int:
        return len(self.ids)

    def top_k(self, query: array.array, k: int) -> list[tuple[int, float]]:
        n = len(self.ids)
        if n == 0 or k <= 0:
            return []
        if len(query) != self.dim:
            raise VectorError(f"query dimension {len(query)} ≠ stored dimension {self.dim}")
        k = min(k, n)
        if self.backend == "numpy":
            import numpy as np
            q = np.frombuffer(query, dtype=np.float32) if isinstance(query, array.array) \
                else np.asarray(query, dtype=np.float32)
            scores = self._np @ q
            idx = np.argpartition(-scores, k - 1)[:k] if k < n else np.arange(n)
            idx = idx[np.argsort(-scores[idx], kind="stable")]
            return [(self.ids[i], float(scores[i])) for i in idx]
        mv, d = self._mv, self.dim
        scores = [_dot(query, mv[i * d:(i + 1) * d]) for i in range(n)]
        best = heapq.nlargest(k, range(n), key=scores.__getitem__)
        return [(self.ids[i], scores[i]) for i in best]


# ----------------------------------------------------------------------- protocol


@runtime_checkable
class VectorStore(Protocol):
    """Contract of a vector backend. Identifiers = ``chunks.id`` of the lexical index."""

    def collection_model(self, collection: str) -> tuple[str, int] | None: ...
    def check_model(self, collection: str, model: str, dim: int) -> None: ...
    def pending(self, collection: str, limit: int | None = None) -> list[tuple[int, str, str, str]]: ...
    def put(self, collection: str, model: str, items: Sequence[tuple[int, Sequence[float]]]) -> int: ...
    def reset(self, collection: str) -> int: ...
    def count(self, collection: str) -> int: ...
    def search(self, query: Sequence[float], collections: Sequence[str], k: int) -> list[tuple[int, float]]: ...


@dataclass
class _Cached:
    gen: int
    model: str
    matrix: FlatMatrix


class SQLiteVectorStore:
    """Reference implementation: vectors in the index database, brute-force search.

    Shares the connection and lock of ``LexicalIndex`` (pass ``index.conn`` and ``index._lock``).
    """

    def __init__(self, conn: sqlite3.Connection, lock: threading.RLock | None = None,
                 *, use_numpy: bool | None = None) -> None:
        self.conn, self._lock = conn, lock or threading.RLock()
        self.use_numpy = use_numpy
        self._cache: dict[str, _Cached] = {}

    # -- metadata -------------------------------------------------------------------
    def _gen(self) -> int:
        return self.conn.execute("SELECT gen FROM vector_generation WHERE id = 1").fetchone()[0]

    def collection_model(self, collection: str) -> tuple[str, int] | None:
        with self._lock:
            row = self.conn.execute("SELECT model, dim FROM vector_collections WHERE collection = ?",
                                    (collection,)).fetchone()
        return (row[0], int(row[1])) if row else None

    def check_model(self, collection: str, model: str, dim: int) -> None:
        stored = self.collection_model(collection)
        if stored and (stored[0] != model or (dim and stored[1] != dim)):
            raise ModelMismatch(collection, stored, (model, dim))

    def count(self, collection: str) -> int:
        with self._lock:
            return self.conn.execute("SELECT COUNT(*) FROM chunk_vectors WHERE collection = ?",
                                     (collection,)).fetchone()[0]

    def stats(self) -> dict[str, dict[str, object]]:
        """Per collection: model, dimension, stored vectors, chunks without a vector."""
        with self._lock:
            rows = self.conn.execute("""
                SELECT f.collection AS collection, COUNT(c.id) AS chunks, COUNT(v.chunk_id) AS vectors
                FROM chunks c JOIN files f ON f.id = c.file_id
                LEFT JOIN chunk_vectors v ON v.chunk_id = c.id GROUP BY f.collection""").fetchall()
            models = {r[0]: (r[1], r[2]) for r in self.conn.execute(
                "SELECT collection, model, dim FROM vector_collections")}
        out = {}
        for r in rows:
            m = models.get(r[0])
            out[r[0]] = {"model": m[0] if m else None, "dim": m[1] if m else None,
                         "vectors": r[2], "missing": r[1] - r[2]}
        return out

    # -- writes ---------------------------------------------------------------------
    def pending(self, collection: str, limit: int | None = None) -> list[tuple[int, str, str, str]]:
        """Chunks without a vector: ``(chunk_id, path, heading, content)``."""
        sql = ("SELECT c.id, f.path, c.heading, c.content FROM chunks c JOIN files f ON f.id = c.file_id "
               "LEFT JOIN chunk_vectors v ON v.chunk_id = c.id "
               "WHERE f.collection = ? AND v.chunk_id IS NULL ORDER BY c.id")
        params: list[object] = [collection]
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock:
            return [tuple(r) for r in self.conn.execute(sql, params)]

    def put(self, collection: str, model: str, items: Sequence[tuple[int, Sequence[float]]]) -> int:
        """Store vectors (normalized here). Set or check the collection model."""
        if not items:
            return 0
        dims = {len(v) for _, v in items}
        if len(dims) != 1:
            raise VectorError(f"mixed dimensions in one batch: {sorted(dims)}")
        dim = dims.pop()
        rows = [(cid, collection, model, dim, to_blob(normalize(v))) for cid, v in items]
        with self._lock, self.conn:
            stored = self.conn.execute("SELECT model, dim FROM vector_collections WHERE collection = ?",
                                       (collection,)).fetchone()
            if stored and (stored[0] != model or stored[1] != dim):
                raise ModelMismatch(collection, (stored[0], stored[1]), (model, dim))
            if not stored:
                self.conn.execute("INSERT INTO vector_collections(collection, model, dim) VALUES (?, ?, ?)",
                                  (collection, model, dim))
            # A chunk deleted between pending() and put() would fail the foreign key: skip it.
            existing = {r[0] for r in self.conn.execute(
                f"SELECT id FROM chunks WHERE id IN ({','.join('?' * len(rows))})", [r[0] for r in rows])}
            rows = [r for r in rows if r[0] in existing]
            self.conn.executemany("INSERT OR REPLACE INTO chunk_vectors(chunk_id, collection, model, dim, vector) "
                                  "VALUES (?, ?, ?, ?, ?)", rows)
        return len(rows)

    def reset(self, collection: str) -> int:
        """Delete all vectors and the model bound to the collection (``--reembed``)."""
        with self._lock, self.conn:
            n = self.conn.execute("DELETE FROM chunk_vectors WHERE collection = ?", (collection,)).rowcount
            self.conn.execute("DELETE FROM vector_collections WHERE collection = ?", (collection,))
        self._cache.pop(collection, None)
        return n

    # -- reads ----------------------------------------------------------------------
    def _matrix(self, collection: str) -> _Cached | None:
        with self._lock:
            gen = self._gen()
            cached = self._cache.get(collection)
            if cached and cached.gen == gen:
                return cached
            meta = self.conn.execute("SELECT model, dim FROM vector_collections WHERE collection = ?",
                                     (collection,)).fetchone()
            if meta is None:
                self._cache.pop(collection, None)
                return None
            ids, data = [], array.array("f")
            for cid, blob in self.conn.execute(
                    "SELECT chunk_id, vector FROM chunk_vectors WHERE collection = ? ORDER BY chunk_id",
                    (collection,)):
                ids.append(cid)
                data.frombytes(blob)
        if not _LITTLE:
            data.byteswap()
        entry = _Cached(gen, meta[0], FlatMatrix(ids, data, int(meta[1]), use_numpy=self.use_numpy))
        with self._lock:
            self._cache[collection] = entry
        return entry

    def search(self, query: Sequence[float], collections: Sequence[str], k: int,
               *, model: str | None = None) -> list[tuple[int, float]]:
        """Cosine top-k over the union of collections. ``model``: refuse a collection
        embedded with a model other than the query's."""
        q = normalize(query)
        results: list[tuple[int, float]] = []
        for coll in collections:
            entry = self._matrix(coll)
            if entry is None:
                continue
            if model and entry.model != model:
                raise ModelMismatch(coll, (entry.model, entry.matrix.dim), (model, len(q)))
            results += entry.matrix.top_k(q, k)
        return heapq.nlargest(k, results, key=operator.itemgetter(1))
