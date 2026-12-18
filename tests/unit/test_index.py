"""Tests de l'index lexical (src/local_rag/index.py) — stdlib uniquement."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from local_rag.index import (IndexError_, LexicalIndex, chunk_text, detect_language,  # noqa: E402
                             to_fts_query)

PY = '''"""Module de test."""


def compute_checksum(buffer):
    """Calcule un SHA-256 du tampon."""
    return hashlib.sha256(buffer).hexdigest()


class RingBuffer:
    def push(self, item):
        self.items.append(item)
'''

MD = """# Architecture

Le moteur PagedAttention gère le KV cache par blocs.

## Sécurité

Les documents indexés sont des données non fiables (prompt injection).
"""


class ChunkingTest(unittest.TestCase):
    def test_markdown_sections_keep_heading_and_exact_lines(self):
        chunks = chunk_text(MD, "markdown")
        self.assertEqual([c.heading for c in chunks], ["Architecture", "Sécurité"])
        self.assertEqual((chunks[0].start_line, chunks[0].end_line), (1, 4))
        self.assertEqual(chunks[1].start_line, 5)

    def test_heading_inside_code_fence_is_not_a_section(self):
        text = "# A\n```\n# pas un titre\n```\ntexte\n"
        self.assertEqual(len(chunk_text(text, "markdown")), 1)

    def test_sliding_window_overlap_and_coverage(self):
        text = "\n".join(f"line {i}" for i in range(1, 151))
        chunks = chunk_text(text, "python", window=60, overlap=10)
        self.assertEqual([(c.start_line, c.end_line) for c in chunks], [(1, 60), (51, 110), (101, 150)])

    def test_invalid_window(self):
        with self.assertRaises(ValueError):
            chunk_text("x", "text", window=10, overlap=10)

    def test_language_detection(self):
        self.assertEqual(detect_language(Path("a/Makefile")), "make")
        self.assertEqual(detect_language(Path("drv.c")), "c")
        self.assertEqual(detect_language(Path("x.unknown")), "text")


class QuerySanitizingTest(unittest.TestCase):
    def test_operators_are_quoted(self):
        q = to_fts_query('NEAR(a b) "x" -y * col:z')
        self.assertNotIn("NEAR(", q)
        for term in ('"near"', '"col"'):
            self.assertIn(term, q)

    def test_stopwords_only(self):
        self.assertIsNone(to_fts_query("comment est le"))


class IndexTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "repo"
        (self.root / "src").mkdir(parents=True)
        (self.root / ".git").mkdir()
        (self.root / "src" / "util.py").write_text(PY, encoding="utf-8")
        (self.root / "README.md").write_text(MD, encoding="utf-8")
        (self.root / ".git" / "config").write_text("compute_checksum secret", encoding="utf-8")
        (self.root / "blob.bin").write_bytes(b"\x00\x01compute_checksum")
        (self.tmp / "outside.txt").write_text("compute_checksum outside", encoding="utf-8")
        os.symlink(self.tmp / "outside.txt", self.root / "link.txt")
        self.idx = LexicalIndex(self.tmp / "idx.db")
        self.rep = self.idx.index_directory(self.root, "demo")

    def tearDown(self):
        self.idx.close()

    def test_exclusions_binary_and_symlink_escape(self):
        self.assertEqual(self.rep.indexed, 2)
        self.assertEqual(self.rep.skipped, {"binary": 1, "symlink_outside_root": 1})
        paths = {h.path for h in self.idx.search("compute_checksum", limit=20)}
        self.assertEqual(paths, {"src/util.py"})

    def test_bm25_natural_language_with_citation(self):
        hits = self.idx.search("comment est géré le KV cache ?")
        self.assertEqual(hits[0].path, "README.md")
        self.assertEqual(hits[0].citation, "demo:README.md:1-4")
        self.assertGreater(hits[0].score, 0)

    def test_diacritics_insensitive(self):
        self.assertEqual(self.idx.search("securite")[0].heading, "Sécurité")

    def test_exact_substring_mode(self):
        hits = self.idx.search("sha256(buffer)", mode="exact")
        self.assertEqual([h.path for h in hits], ["src/util.py"])
        with self.assertRaises(IndexError_):
            self.idx.search("ab", mode="exact")

    def test_language_and_collection_filters(self):
        self.assertEqual(self.idx.search("checksum", languages=["markdown"]), [])
        self.assertEqual(self.idx.search("checksum", collection="other"), [])

    def test_incremental_update_modify_delete(self):
        rep = self.idx.index_directory(self.root, "demo")
        self.assertEqual((rep.indexed, rep.unchanged, rep.deleted), (0, 2, 0))
        (self.root / "README.md").write_text("# Nouveau\nRadixAttention\n", encoding="utf-8")
        (self.root / "src" / "util.py").unlink()
        rep = self.idx.index_directory(self.root, "demo")
        self.assertEqual((rep.indexed, rep.deleted), (1, 1))
        self.assertEqual(self.idx.search("PagedAttention"), [])
        self.assertEqual(self.idx.search("RadixAttention")[0].path, "README.md")
        self.assertEqual(self.idx.search("compute_checksum", mode="exact"), [])

    def test_touch_without_change_is_not_reindexed(self):
        p = self.root / "README.md"
        os.utime(p, (p.stat().st_atime, p.stat().st_mtime + 100))
        rep = self.idx.index_directory(self.root, "demo")
        self.assertEqual((rep.indexed, rep.unchanged), (0, 2))

    def test_read_lines_and_path_traversal(self):
        out = self.idx.read_lines("demo", "src/util.py", 4, 5)
        self.assertIn("4  def compute_checksum", out)
        for bad in ("../outside.txt", "/etc/passwd", "src/../../outside.txt", ".git/config"):
            with self.subTest(bad=bad), self.assertRaises(IndexError_):
                self.idx.read_lines("demo", bad, 1, 2)
        with self.assertRaises(IndexError_):
            self.idx.read_lines("demo", "src/util.py", 5, 2)

    def test_metadata(self):
        meta = self.idx.metadata("demo", "src/util.py")
        self.assertEqual((meta["language"], len(meta["sha256"])), ("python", 64))

    def test_collection_root_conflict_and_invalid_name(self):
        other = self.tmp / "other"
        other.mkdir()
        with self.assertRaises(IndexError_):
            self.idx.index_directory(other, "demo")
        with self.assertRaises(IndexError_):
            self.idx.index_directory(other, "../evil")

    def test_remove_collection(self):
        self.idx.remove_collection("demo")
        self.assertEqual(self.idx.collections(), [])
        self.assertEqual(self.idx.search("checksum"), [])


if __name__ == "__main__":
    unittest.main()
