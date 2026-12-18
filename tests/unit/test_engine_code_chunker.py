"""AST chunking of source code (src/local_rag/code_chunker.py).

The shared algorithm is tested through the stdlib ``ast`` parser (Python) and through
hand-built definitions; the tree-sitter path is tested only when a grammar is already
present in the local cache (no download during tests).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import test_engine_fakes  # noqa: F401  (src path)

from local_rag.code_chunker import (CodeChunker, Definition, GrammarUnavailable, cached_grammars,
                                    chunks_from_definitions, load_ts_language, make_chunker,
                                    python_definitions)
from local_rag.index import LexicalIndex, chunk_text

PY = '''"""Module."""
import os

CONST = 1


# Compute a sum.
def add(a: int,
        b: int) -> int:
    return a + b


class Ring:
    """Ring buffer."""

    size = 8

    def push(self, item):
        self.items.append(item)

    @property
    def full(self) -> bool:
        return len(self.items) >= self.size
'''


def covered(chunks, text):
    lines = text.splitlines()
    cov = set()
    for c in chunks:
        cov.update(range(c.start_line, c.end_line + 1))
        assert c.content == "\n".join(lines[c.start_line - 1:c.end_line]), c
    return {i + 1 for i, line in enumerate(lines) if line.strip()} - cov


class PythonAstTest(unittest.TestCase):
    def test_definitions(self):
        defs = python_definitions(PY)
        self.assertEqual([(d.kind, d.name, d.start, d.end) for d in defs],
                         [("function", "add", 8, 10), ("class", "Ring", 13, 23)])
        self.assertEqual(defs[0].signature, "def add(a: int, b: int) -> int")
        self.assertEqual([(c.name, c.start) for c in defs[1].children], [("push", 18), ("full", 21)])
        self.assertIsNone(python_definitions("def broken(:\n"))

    def test_small_file_one_chunk_per_definition_with_context(self):
        chunks = CodeChunker(max_lines=120, min_lines=1)(PY, "python", "pkg/ring.py")
        self.assertEqual(covered(chunks, PY), set())
        heads = [c.heading for c in chunks]
        self.assertIn("pkg/ring.py › def add(a: int, b: int) -> int", heads)
        add = next(c for c in chunks if "def add" in c.heading)
        self.assertEqual(add.start_line, 7)                       # attached comment
        self.assertTrue(any(h.startswith("pkg/ring.py › class Ring") for h in heads))

    def test_large_class_split_into_methods_with_parent(self):
        chunks = CodeChunker(max_lines=8, min_lines=1)(PY, "python", "ring.py")
        self.assertEqual(covered(chunks, PY), set())
        push = next(c for c in chunks if "def push" in c.heading)
        self.assertEqual(push.heading, "ring.py › class Ring › def push(self, item)")
        full = next(c for c in chunks if "def full" in c.heading)
        self.assertEqual(full.start_line, 21)                     # decorator included
        self.assertTrue(all(c.end_line - c.start_line + 1 <= 8 for c in chunks))

    def test_large_function_is_resplit(self):
        body = "\n".join(f"    x{i} = {i}" for i in range(300))
        text = f"def big():\n{body}\n    return 0\n"
        chunks = CodeChunker(max_lines=100)(text, "python", "b.py")
        self.assertEqual(covered(chunks, text), set())
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all("def big()" in c.heading and "(part " in c.heading for c in chunks))
        self.assertTrue(all(c.end_line - c.start_line + 1 <= 100 for c in chunks))


class GenericAlgorithmTest(unittest.TestCase):
    def test_hand_built_definitions_and_merge_of_tiny_units(self):
        text = "\n".join(["#include <x.h>", "", "int a(void) { return 1; }", "",
                          "int b(void) { return 2; }", "", "struct s {", "  int f;", "};"])
        defs = [Definition("function", "a", "int a(void)", 3, 3), Definition("function", "b", "int b(void)", 5, 5),
                Definition("class", "s", "struct s", 7, 9)]
        chunks = chunks_from_definitions(text, defs, "x.c", max_lines=50, min_lines=6)
        self.assertEqual(covered(chunks, text), set())
        self.assertLess(len(chunks), 4)                           # small neighboring units merged

    def test_overlapping_definition_ignored_and_empty(self):
        text = "a\nb\nc\n"
        defs = [Definition("function", "f", "f", 1, 2), Definition("function", "g", "g", 2, 3)]
        self.assertEqual(covered(chunks_from_definitions(text, defs, "p"), text), set())
        self.assertEqual(chunks_from_definitions("", [], "p"), [])


class FallbackAndConfigTest(unittest.TestCase):
    def test_non_code_and_lines_mode_use_windows(self):
        md = "# T\ntexte\n"
        self.assertEqual(CodeChunker()(md, "markdown", "a.md"), chunk_text(md, "markdown"))
        self.assertEqual(CodeChunker(mode="lines")(PY, "python", "a.py"), chunk_text(PY, "python"))
        self.assertIsNone(make_chunker({"code_chunker": "lines"}))
        with self.assertRaises(ValueError):
            make_chunker({"code_chunker": "magic"})
        c = make_chunker({"code_chunker": "ast", "code_max_lines": 50})
        self.assertEqual((c.max_lines, c.allow_download), (50, False))

    def test_language_without_grammar_falls_back_to_lines(self):
        src = "\n".join(f"fn f{i}() {{}}" for i in range(80))
        c = CodeChunker()
        with mock.patch("local_rag.code_chunker.load_ts_language", side_effect=GrammarUnavailable("absent")):
            self.assertEqual(c(src, "rust", "a.rs"), chunk_text(src, "rust"))
        self.assertEqual(c.stats.get("lines_fallback"), 1)

    def test_runtime_never_downloads_by_default(self):
        fake_pack = mock.Mock()
        fake_pack.language_cache_only.side_effect = RuntimeError("Cache miss")
        fake_ts = mock.Mock()
        fake_ts.Language = type("Language", (), {"__init__": lambda self, raw: None})
        with mock.patch("local_rag.code_chunker._pack", return_value=fake_pack), \
                mock.patch.dict(sys.modules, {"tree_sitter": fake_ts}):
            with self.assertRaises(GrammarUnavailable):
                load_ts_language("rust")
            fake_pack.language.assert_not_called()
            fake_pack.language_cache_only.assert_called_once_with("rust")
            fake_pack.language.return_value = object()
            load_ts_language("rust", allow_download=True)          # only when explicitly allowed
            fake_pack.language.assert_called_once_with("rust")
        with self.assertRaises(GrammarUnavailable):
            load_ts_language("cobol-inconnu")

    def test_index_integration(self):
        tmp = Path(tempfile.mkdtemp())
        (tmp / "src").mkdir()
        (tmp / "src" / "ring.py").write_text(PY, encoding="utf-8")
        with LexicalIndex(tmp / "i.db") as idx:
            idx.index_directory(tmp / "src", "c", chunker=CodeChunker(max_lines=8, min_lines=1))
            hit = idx.search("push", mode="bm25")[0]
            self.assertEqual(hit.heading, "ring.py › class Ring › def push(self, item)")
            self.assertEqual(hit.citation, "c:ring.py:18-19")


@unittest.skipUnless("python" in cached_grammars(), "grammaire tree-sitter Python absente du cache local")
class TreeSitterTest(unittest.TestCase):
    def test_tree_sitter_matches_ast_boundaries(self):
        c = CodeChunker(max_lines=8, min_lines=1)
        chunks = c(PY, "python", "ring.py")
        self.assertEqual(c.stats.get("tree_sitter"), 1)
        self.assertEqual(covered(chunks, PY), set())
        self.assertTrue(any("push" in ch.heading for ch in chunks))


if __name__ == "__main__":
    unittest.main()
