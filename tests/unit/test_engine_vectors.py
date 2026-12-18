"""Vector storage (src/local_rag/vectors.py) and schema migration v1 -> v2."""

from __future__ import annotations

import random
import sqlite3
import tempfile
import unittest
from pathlib import Path

from test_engine_fakes import fake_embedding

from local_rag.index import SCHEMA_VERSION, IndexError_, LexicalIndex, _SCHEMA_V1
from local_rag.vectors import (FlatMatrix, ModelMismatch, SQLiteVectorStore, VectorError, VectorStore,
                               normalize, numpy_available)


def store_for(idx: LexicalIndex) -> SQLiteVectorStore:
    return SQLiteVectorStore(idx.conn, idx._lock)


def embed_pending(store: SQLiteVectorStore, coll: str, model: str = "m1", dim: int = 64) -> int:
    todo = store.pending(coll)
    return store.put(coll, model, [(cid, fake_embedding(f"{p} {h} {c}", dim)) for cid, p, h, c in todo])


class MigrationTest(unittest.TestCase):
    def test_v1_database_is_migrated_without_data_loss(self):
        tmp = Path(tempfile.mkdtemp())
        db = tmp / "v1.db"
        conn = sqlite3.connect(db)
        conn.executescript(_SCHEMA_V1)
        conn.execute("INSERT INTO collections VALUES ('c', ?)", (str(tmp),))
        conn.execute("INSERT INTO files(collection, path, sha256, size, mtime, language) "
                     "VALUES ('c', 'a.md', 'x', 1, 1.0, 'markdown')")
        conn.execute("INSERT INTO chunks(file_id, ordinal, start_line, end_line, heading, content) "
                     "VALUES (1, 0, 1, 3, 'T', 'PagedAttention gère le KV cache')")
        conn.execute("PRAGMA user_version = 1")
        conn.commit()
        conn.close()
        with LexicalIndex(db) as idx:
            self.assertEqual(idx.schema_version, SCHEMA_VERSION)
            self.assertEqual(SCHEMA_VERSION, 2)
            self.assertEqual(idx.search("PagedAttention")[0].citation, "c:a.md:1-3")
            self.assertEqual(store_for(idx).pending("c")[0][1:], ("a.md", "T", "PagedAttention gère le KV cache"))
        with LexicalIndex(db) as idx:                            # idempotent reopening
            self.assertEqual(idx.schema_version, 2)

    def test_newer_schema_is_refused(self):
        db = Path(tempfile.mkdtemp()) / "future.db"
        conn = sqlite3.connect(db)
        conn.execute("PRAGMA user_version = 99")
        conn.commit()
        conn.close()
        with self.assertRaises(IndexError_):
            LexicalIndex(db)


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "repo"
        self.root.mkdir()
        (self.root / "a.md").write_text("# Voiture\nLa voiture roule vite.\n", encoding="utf-8")
        (self.root / "b.md").write_text("# Chien\nLe chien aboie fort.\n", encoding="utf-8")
        self.idx = LexicalIndex(self.tmp / "idx.db")
        self.idx.index_directory(self.root, "c")
        self.store = store_for(self.idx)

    def tearDown(self):
        self.idx.close()

    def test_protocol_put_search_and_stats(self):
        self.assertIsInstance(self.store, VectorStore)
        self.assertEqual(embed_pending(self.store, "c"), 2)
        self.assertEqual(self.store.pending("c"), [])
        self.assertEqual(self.store.collection_model("c"), ("m1", 64))
        scored = self.store.search(fake_embedding("automobile"), ["c"], 2, model="m1")
        hits = self.idx.hits_for_chunks(scored)
        self.assertEqual(hits[0].path, "a.md")                  # paraphrase: voiture ≈ automobile
        self.assertGreater(hits[0].score, hits[1].score)
        self.assertEqual(self.store.stats()["c"], {"model": "m1", "dim": 64, "vectors": 2, "missing": 0})
        self.assertEqual(self.store.search(fake_embedding("x"), ["inconnue"], 3), [])

    def test_vectors_invalidated_on_incremental_reindex(self):
        embed_pending(self.store, "c")
        self.store.search(fake_embedding("chien"), ["c"], 1)     # fills the cache
        (self.root / "b.md").write_text("# Chien\nLe chien dort.\n\nUn autre paragraphe.\n", encoding="utf-8")
        self.idx.index_directory(self.root, "c")
        pending = self.store.pending("c")
        self.assertEqual([p[1] for p in pending], ["b.md"])     # only the modified file must be recomputed
        self.assertEqual(self.store.count("c"), 1)
        hits = self.idx.hits_for_chunks(self.store.search(fake_embedding("chien"), ["c"], 5))
        self.assertEqual([h.path for h in hits], ["a.md"])       # cache invalidated: no stale vector left
        embed_pending(self.store, "c")
        (self.root / "a.md").unlink()
        self.idx.index_directory(self.root, "c")
        self.assertEqual(self.store.count("c"), 1)

    def test_model_mixing_refused_then_reset(self):
        embed_pending(self.store, "c")
        (self.root / "c.md").write_text("nouveau\n", encoding="utf-8")
        self.idx.index_directory(self.root, "c")
        with self.assertRaises(ModelMismatch) as cm:
            embed_pending(self.store, "c", model="m2")
        self.assertIn("--reembed", str(cm.exception))
        with self.assertRaises(ModelMismatch):
            self.store.check_model("c", "m2", 64)
        with self.assertRaises(ModelMismatch):
            embed_pending(self.store, "c", model="m1", dim=32)  # same name, different dimension
        with self.assertRaises(ModelMismatch):
            self.store.search(fake_embedding("x"), ["c"], 1, model="m2")
        self.assertEqual(self.store.reset("c"), 2)
        self.assertIsNone(self.store.collection_model("c"))
        self.assertEqual(embed_pending(self.store, "c", model="m2"), 3)
        self.assertEqual(self.store.collection_model("c"), ("m2", 64))

    def test_remove_collection_cascades(self):
        embed_pending(self.store, "c")
        self.idx.remove_collection("c")
        self.assertEqual(self.idx.conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0], 0)
        self.assertIsNone(self.store.collection_model("c"))

    def test_heterogeneous_batch_and_zero_vector(self):
        ids = [p[0] for p in self.store.pending("c")]
        with self.assertRaises(VectorError):
            self.store.put("c", "m", [(ids[0], [1.0, 0.0]), (ids[1], [1.0])])
        with self.assertRaises(VectorError):
            normalize([0.0, 0.0])


class FlatMatrixTest(unittest.TestCase):
    def _data(self, n=300, d=16):
        import array
        rnd = random.Random(1)
        rows = [normalize([rnd.gauss(0, 1) for _ in range(d)]) for _ in range(n)]
        data = array.array("f")
        for r in rows:
            data.extend(r)
        return list(range(n)), data, d, rnd

    def test_stdlib_matches_bruteforce(self):
        ids, data, d, rnd = self._data()
        m = FlatMatrix(ids, data, d, use_numpy=False)
        q = normalize([rnd.gauss(0, 1) for _ in range(d)])
        expected = sorted(((i, sum(q[j] * data[i * d + j] for j in range(d))) for i in ids),
                          key=lambda p: -p[1])[:5]
        got = m.top_k(q, 5)
        self.assertEqual([i for i, _ in got], [i for i, _ in expected])
        with self.assertRaises(VectorError):
            m.top_k(normalize([1.0] * (d + 1)), 1)
        self.assertEqual(FlatMatrix([], data[:0], d, use_numpy=False).top_k(q, 3), [])

    @unittest.skipUnless(numpy_available(), "numpy absent")
    def test_numpy_matches_stdlib(self):
        ids, data, d, rnd = self._data()
        q = normalize([rnd.gauss(0, 1) for _ in range(d)])
        a = FlatMatrix(ids, data, d, use_numpy=False).top_k(q, 10)
        b = FlatMatrix(ids, data, d, use_numpy=True).top_k(q, 10)
        self.assertEqual([i for i, _ in a], [i for i, _ in b])
        for (_, x), (_, y) in zip(a, b):
            self.assertAlmostEqual(x, y, places=5)
        self.assertEqual(len(FlatMatrix(ids, data, d, use_numpy=True).top_k(q, 1000)), len(ids))


if __name__ == "__main__":
    unittest.main()
