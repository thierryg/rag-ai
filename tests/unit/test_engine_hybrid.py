"""RRF fusion (src/local_rag/hybrid.py) — reproduces the worked example of chapter 05."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from local_rag.hybrid import fuse_hits, rrf  # noqa: E402
from local_rag.index import SearchHit  # noqa: E402


def hit(path: str, start: int = 1, score: float = 1.0, snippet: str = "") -> SearchHit:
    return SearchHit("c", path, start, start + 9, "", "text", score, snippet)


class RRFChapter05Test(unittest.TestCase):
    def test_exact_example_of_chapter_05(self):
        # BM25: d1, d3, d2; dense: d2, d1, d4; k = 60 (docs/chapters/05-retrieval.md).
        fused = rrf([["d1", "d3", "d2"], ["d2", "d1", "d4"]], k=60)
        self.assertEqual([d for d, _ in fused], ["d1", "d2", "d3", "d4"])
        self.assertEqual([round(s, 6) for _, s in fused], [0.032522, 0.032266, 0.016129, 0.015873])
        self.assertAlmostEqual(dict(fused)["d1"], 1 / 61 + 1 / 62, places=15)

    def test_weights_and_duplicates_inside_a_list(self):
        fused = dict(rrf([["a", "a", "b"]], k=60))
        self.assertAlmostEqual(fused["a"], 1 / 61)          # counted once, at its best rank
        self.assertAlmostEqual(fused["b"], 1 / 63)          # the rank stays the position in the list
        w = dict(rrf([["a"], ["b"]], k=60, weights=[2.0, 1.0]))
        self.assertAlmostEqual(w["a"], 2 / 61)
        with self.assertRaises(ValueError):
            rrf([["a"]], weights=[1.0, 2.0])

    def test_tie_keeps_first_appearance_order(self):
        self.assertEqual([d for d, _ in rrf([["x"], ["y"]])], ["x", "y"])


class FuseHitsTest(unittest.TestCase):
    def test_dedup_by_chunk_and_lexical_snippet_preferred(self):
        lex = [hit("d1", snippet="»surligné«", score=12.0), hit("d3"), hit("d2")]
        vec = [hit("d2", score=0.9), hit("d1", score=0.8, snippet="brut"), hit("d4")]
        out = fuse_hits(lex, vec, k=60)
        self.assertEqual([h.path for h in out], ["d1", "d2", "d3", "d4"])
        self.assertEqual(len({h.citation for h in out}), 4)
        self.assertEqual(out[0].snippet, "»surligné«")
        self.assertEqual(out[0].score, 0.032522)
        self.assertEqual(len(fuse_hits(lex, vec, limit=2)), 2)

    def test_same_path_different_lines_are_distinct_chunks(self):
        out = fuse_hits([hit("f", 1)], [hit("f", 50)])
        self.assertEqual(len(out), 2)


if __name__ == "__main__":
    unittest.main()
