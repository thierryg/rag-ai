"""Tests de tools/build_documentation.py (fonctions pures, sans Pandoc ni WeasyPrint)."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_documentation", ROOT / "tools" / "build_documentation.py")
bd = importlib.util.module_from_spec(_spec)
sys.modules["build_documentation"] = bd
_spec.loader.exec_module(bd)

BIB = {"lewis2020": {"type": "article", "title": "RAG", "authors": ["P. Lewis", "E. Perez"], "year": 2020,
                     "arxiv": "2005.11401", "url": "https://arxiv.org/abs/2005.11401"},
       "mcp": {"type": "web", "title": "MCP", "authors": ["MCP"], "year": 2026, "url": "https://modelcontextprotocol.io"}}


def chapter(text: str, name: str = "01-x.md") -> bd.Chapter:
    return bd.Chapter(ROOT / "docs" / "chapters" / name, text)


class CitationTest(unittest.TestCase):
    def test_order_of_first_use_and_unknown_keys(self):
        rep = bd.Report()
        order = bd.resolve_citations([chapter("# T\nA [@mcp] puis [@lewis2020; @mcp] et [@nope].")], BIB, rep)
        self.assertEqual(order, ["mcp", "lewis2020"])
        self.assertEqual(len(rep.errors), 1)
        self.assertIn("@nope", rep.errors[0])

    def test_citations_in_code_blocks_are_ignored(self):
        rep = bd.Report()
        order = bd.resolve_citations([chapter("# T\n```python\nx = '[@nope]'\n```\n")], BIB, rep)
        self.assertEqual((order, rep.errors), ([], []))

    def test_metric_names_are_not_citations(self):
        rep = bd.Report()
        bd.resolve_citations([chapter("# T\nRecall@k et nDCG@10 mesurent le rang.")], BIB, rep)
        self.assertEqual(rep.errors, [])

    def test_replace_with_numbered_links(self):
        out = bd.replace_citations("Voir [@lewis2020; @mcp].\n```\n[@lewis2020]\n```", {"lewis2020": 1, "mcp": 2})
        self.assertIn("[[1](#ref-lewis2020), [2](#ref-mcp)]", out)
        self.assertIn("```\n[@lewis2020]\n```", out)


class FiguresTablesTest(unittest.TestCase):
    def test_numbering_captions_and_svg_lookup(self):
        code = "flowchart LR\n A --> B\n"
        digest = hashlib.sha256(code.encode()).hexdigest()[:16]
        md = (f"```mermaid\n{code}```\n*Figure: First diagram.*\n\n*Table: Comparison.*\n\n| a |\n|---|\n"
              "```mermaid\nflowchart TB\n X --> Y\n```\n")
        counters, rep = bd.Counters(), bd.Report()
        out = bd.prepare_for_html(md, {digest: Path("/tmp/f.svg")}, counters, rep, render_mermaid=True)
        self.assertEqual([c for _, c in counters.figures], ["First diagram.", "Diagram"])
        self.assertEqual(counters.tables, [("tab-1", "Comparison.")])
        self.assertIn('id="fig-1"><img src="file:///tmp/f.svg"', out)
        self.assertIn("Figure 2", out)
        self.assertEqual(len(rep.errors), 1)      # le second diagramme n'a pas de SVG
        self.assertEqual(len(rep.warnings), 1)    # ni de légende


class StructureTest(unittest.TestCase):
    HTML = ('<section id="s1" class="level1" data-number="1"><h1 data-number="1"><span class="header-section-number">1</span> Recherche</h1>'
            '<p>Le BM25 et la Reciprocal Rank Fusion.</p>'
            '<section id="s1-1" class="level2" data-number="1.1"><h2 data-number="1.1"><span class="header-section-number">1.1</span> Fusion</h2>'
            '<p>La RRF combine des rangs. <a href="#s1">retour</a> <a href="#absent">x</a></p></section></section>')

    def test_toc_has_page_targets(self):
        toc, h2 = bd.build_toc(self.HTML)
        self.assertIn('href="#s1"', toc)
        self.assertIn('class="toc-l2"', toc)
        self.assertEqual([n for _, n, _ in h2], ["1", "1.1"])

    def test_index_matches_terms_and_aliases_by_section(self):
        terms = {"rrf": {"name": "Reciprocal Rank Fusion", "aliases": ["RRF"], "definition": "d", "see_also": []},
                 "x": {"name": "Inexistant", "aliases": [], "definition": "d", "see_also": []}}
        html, n = bd.build_index(self.HTML, terms)
        self.assertEqual(n, 1)
        self.assertIn('href="#s1">§1</a>, <a class="idx" href="#s1-1">§1.1', html)

    def test_broken_internal_links_are_errors(self):
        rep = bd.Report()
        self.assertEqual(bd.check_links(self.HTML, rep), 1)
        self.assertIn("#absent", rep.errors[0])


class GlossaryMarkdownTest(unittest.TestCase):
    def test_alphabetical_sections_with_accents_folded(self):
        terms = {"ecart": {"name": "Écart", "aliases": [], "definition": "d1", "see_also": []},
                 "bm25": {"name": "BM25", "aliases": ["Okapi"], "definition": "d2", "see_also": ["TF-IDF"]}}
        md = bd.build_glossary_md(terms)
        self.assertLess(md.index("## B"), md.index("## E"))
        self.assertIn("**BM25** (Okapi) — d2 *See also: TF-IDF.*", md)

    def test_bibliography_split_papers_and_web(self):
        md = bd.build_bibliography_md(["lewis2020", "mcp"], BIB)
        self.assertLess(md.index('id="ref-lewis2020"'), md.index("# Web References"))
        self.assertGreater(md.index('id="ref-mcp"'), md.index("# Web References"))
        self.assertIn("arXiv:2005.11401", md)


if __name__ == "__main__":
    unittest.main()
