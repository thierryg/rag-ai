"""LexicalIndex.index_paths: targeted incremental updates with the rules of index_directory."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from local_rag.index import LexicalIndex  # noqa: E402
from local_rag.vectors import SQLiteVectorStore  # noqa: E402


def files_of(idx: LexicalIndex, coll: str) -> dict[str, tuple[str, int]]:
    """path -> (sha256, number of chunks)."""
    rows = idx.conn.execute(
        "SELECT f.path, f.sha256, COUNT(c.id) n FROM files f LEFT JOIN chunks c ON c.file_id = f.id "
        "WHERE f.collection = ? GROUP BY f.id", (coll,)).fetchall()
    return {r["path"]: (r["sha256"], r["n"]) for r in rows}


class IndexPathsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.root = self.tmp / "src"
        (self.root / "a" / "b").mkdir(parents=True)
        (self.root / "top.md").write_text("# Top\nalpha\n")
        (self.root / "a" / "one.py").write_text("def one():\n    return 1\n")
        (self.root / "a" / "b" / "two.txt").write_text("two words\n")
        self.idx = LexicalIndex(self.tmp / "idx.db")
        self.addCleanup(self.idx.close)
        self.idx.index_directory(self.root, "c")

    def paths(self, *rels: str) -> list[Path]:
        return [self.root / r for r in rels]

    def assert_matches_full_run(self, **kw):
        """The incremental state equals what a fresh full run produces."""
        ref = LexicalIndex(":memory:")
        ref.index_directory(self.root, "c", **kw)
        self.assertEqual(files_of(self.idx, "c"), files_of(ref, "c"))
        ref.close()

    def test_create_modify_delete(self):
        (self.root / "new.md").write_text("# New\nbeta\n")
        rep = self.idx.index_paths(self.root, "c", self.paths("new.md"))
        self.assertEqual((rep.indexed, rep.deleted), (1, 0))
        self.assertIn("new.md", files_of(self.idx, "c"))
        (self.root / "new.md").write_text("# New\ngamma gamma\n")
        rep = self.idx.index_paths(self.root, "c", self.paths("new.md"))
        self.assertEqual(rep.indexed, 1)
        self.assertEqual(self.idx.search("gamma", collection="c")[0].path, "new.md")
        self.assertEqual(self.idx.search("beta", collection="c"), [])
        rep = self.idx.index_paths(self.root, "c", self.paths("new.md"))
        self.assertEqual((rep.indexed, rep.unchanged), (0, 1))           # size+mtime skip
        (self.root / "new.md").unlink()
        rep = self.idx.index_paths(self.root, "c", self.paths("new.md"))
        self.assertEqual(rep.deleted, 1)
        self.assert_matches_full_run()

    def test_touched_identical_content_is_unchanged(self):
        p = self.root / "top.md"
        os.utime(p, (1, 1))
        rep = self.idx.index_paths(self.root, "c", [p])
        self.assertEqual((rep.indexed, rep.unchanged), (0, 1))

    def test_relative_paths_and_outside_root(self):
        (self.root / "rel.md").write_text("relative\n")
        rep = self.idx.index_paths(self.root, "c", ["rel.md", self.tmp / "elsewhere.md", "../x.md"])
        self.assertEqual(rep.indexed, 1)
        self.assertEqual(rep.skipped.get("outside_root"), 2)

    def test_directory_deleted_or_moved(self):
        shutil.move(self.root / "a", self.tmp / "a-moved")
        rep = self.idx.index_paths(self.root, "c", self.paths("a"))
        self.assertEqual(rep.deleted, 2)
        self.assertEqual(set(files_of(self.idx, "c")), {"top.md"})
        shutil.move(self.tmp / "a-moved", self.root / "z")           # moved back, populated
        rep = self.idx.index_paths(self.root, "c", self.paths("z"))
        self.assertEqual(rep.indexed, 2)
        self.assert_matches_full_run()

    def test_move_within_root(self):
        os.rename(self.root / "a" / "b", self.root / "bb")
        rep = self.idx.index_paths(self.root, "c", self.paths("a/b", "bb"))
        self.assertEqual((rep.indexed, rep.deleted), (1, 1))
        self.assert_matches_full_run()

    def test_prefix_does_not_match_siblings(self):
        (self.root / "a_b").mkdir()
        (self.root / "a_b" / "x.md").write_text("sibling\n")
        (self.root / "ab.md").write_text("ab\n")
        self.idx.index_paths(self.root, "c", self.paths("a_b", "ab.md"))
        shutil.rmtree(self.root / "a")
        self.idx.index_paths(self.root, "c", self.paths("a"))
        self.assertEqual(set(files_of(self.idx, "c")), {"top.md", "a_b/x.md", "ab.md"})

    def test_file_replaced_by_directory_and_back(self):
        (self.root / "top.md").unlink()
        (self.root / "top.md").mkdir()
        (self.root / "top.md" / "in.md").write_text("inner\n")
        self.idx.index_paths(self.root, "c", self.paths("top.md"))
        self.assertIn("top.md/in.md", files_of(self.idx, "c"))
        self.assertNotIn("top.md", files_of(self.idx, "c"))
        shutil.rmtree(self.root / "top.md")
        (self.root / "top.md").write_text("file again\n")
        self.idx.index_paths(self.root, "c", self.paths("top.md"))
        self.assert_matches_full_run()

    def test_rules_filters_size_binary_excluded_dirs(self):
        (self.root / "node_modules").mkdir()
        (self.root / "node_modules" / "m.js").write_text("module\n")
        (self.root / "a" / ".git").mkdir()
        (self.root / "a" / ".git" / "HEAD").write_text("ref\n")
        (self.root / "bin.dat").write_bytes(b"\x00\x01binary")
        (self.root / "big.txt").write_text("x" * 5000)
        (self.root / "skip.log").write_text("log\n")
        changed = self.paths("node_modules", "node_modules/m.js", "a/.git/HEAD", "bin.dat", "big.txt", "skip.log")
        rep = self.idx.index_paths(self.root, "c", changed, max_file_bytes=4096, exclude=["*.log"])
        self.assertEqual(rep.indexed, 0)
        self.assertEqual(rep.skipped, {"excluded_dir": 2, "binary": 1, "too_large": 1, "filtered": 1})
        self.assert_matches_full_run(max_file_bytes=4096, exclude=["*.log"])

    def test_file_becoming_ineligible_is_dropped(self):
        (self.root / "top.md").write_bytes(b"\x00binary now")
        rep = self.idx.index_paths(self.root, "c", self.paths("top.md"))
        self.assertEqual(rep.deleted, 1)
        rep = self.idx.index_paths(self.root, "c", self.paths("a/one.py"), include=["*.md"])
        self.assertEqual(rep.deleted, 1)

    def test_symlinks_resolved_inside_root_only(self):
        outside = self.tmp / "outside.md"
        outside.write_text("secret outside\n")
        (self.root / "in-link.md").symlink_to(self.root / "top.md")
        (self.root / "out-link.md").symlink_to(outside)
        (self.root / "broken.md").symlink_to(self.root / "nope")
        (self.root / "dirlink").symlink_to(self.root / "a", target_is_directory=True)
        rep = self.idx.index_paths(self.root, "c", self.paths("in-link.md", "out-link.md", "broken.md",
                                                               "dirlink", "dirlink/one.py"))
        self.assertEqual(rep.indexed, 1)
        self.assertEqual(rep.skipped.get("symlink_outside_root"), 1)
        self.assertEqual(rep.skipped.get("broken_symlink"), 1)
        self.assertIn("in-link.md", files_of(self.idx, "c"))
        self.assertNotIn("dirlink/one.py", files_of(self.idx, "c"))
        self.assert_matches_full_run()

    def test_root_itself_is_a_full_run(self):
        (self.root / "a" / "one.py").unlink()
        (self.root / "fresh.md").write_text("fresh\n")
        rep = self.idx.index_paths(self.root, "c", [self.root])
        self.assertEqual((rep.indexed, rep.deleted), (1, 1))

    def test_collection_root_must_match(self):
        other = self.tmp / "other"
        other.mkdir()
        from local_rag.index import IndexError_
        with self.assertRaises(IndexError_):
            self.idx.index_paths(other, "c", [other / "x"])

    def test_vectors_of_changed_and_deleted_files_are_invalidated(self):
        store = SQLiteVectorStore(self.idx.conn, self.idx._lock)
        ids = [r[0] for r in self.idx.conn.execute(
            "SELECT c.id FROM chunks c JOIN files f ON f.id = c.file_id WHERE f.collection = 'c'")]
        store.put("c", "m", [(i, [1.0, 0.0]) for i in ids])
        self.assertEqual(store.count("c"), 3)
        (self.root / "top.md").write_text("# Top\nchanged\n")
        (self.root / "a" / "b" / "two.txt").unlink()
        self.idx.index_paths(self.root, "c", self.paths("top.md", "a/b/two.txt"))
        self.assertEqual(store.count("c"), 1)                     # only a/one.py keeps its vector
        self.assertEqual(len(store.pending("c")), 1)              # the new chunk of top.md


if __name__ == "__main__":
    unittest.main()
