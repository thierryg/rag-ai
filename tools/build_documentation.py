#!/usr/bin/env python3
"""Builds the reference documentation: master Markdown + A4 PDF.

Production pipeline (fully local, no remote service) ::

    docs/chapters/NN-*.md ─┐
    docs/glossary/*.toml ──┼─► assembly + validation ─► docs/LOCAL_RAG_PLATFORM.md (master source)
    docs/bibliography/     ┘            │
                                         ├─► Mermaid → SVG (mermaid-cli + local Chrome)
                                         ├─► Pandoc: Markdown → HTML5 (numbering, highlighting)
                                         ├─► post-processing: figures, tables, TOC, index, glossary
                                         └─► WeasyPrint: HTML + paged CSS → dist/LOCAL_RAG_PLATFORM.pdf

Technical choices (compared in the "Preface and Reading Guide" chapter):

* **Pandoc** for Markdown (GFM tables, code blocks, anchor identifiers);
* **WeasyPrint** rather than LaTeX: CSS Paged Media (headers, footers, page numbers
  via ``target-counter`` for the table of contents and the index), selectable
  vector text, PDF bookmarks, no multi-GB TeX distribution to install;
* **mermaid-cli** to convert diagrams to vector SVG.

Usage ::

    python3 tools/build_documentation.py                # builds master MD + PDF
    python3 tools/build_documentation.py --check        # validates without producing the PDF
    python3 tools/build_documentation.py --clean        # removes generated build/ and dist/ files
    python3 tools/build_documentation.py --verbose --output dist/

Reproducibility: the build date comes from ``SOURCE_DATE_EPOCH`` when set,
otherwise from the current date; diagrams are cached by content hash.

Exit codes: 0 success, 1 validation errors, 2 missing dependency, 3 rendering failure.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "docs"))

CHAPTERS = ROOT / "docs" / "chapters"
GLOSSARY = ROOT / "docs" / "glossary"
BIBLIO = ROOT / "docs" / "bibliography" / "references.toml"
VERSIONS = ROOT / "docs" / "VERSIONS.toml"
MASTER = ROOT / "docs" / "LOCAL_RAG_PLATFORM.md"
BUILD = ROOT / "build" / "docs"
TITLE = "Local RAG Platform"
SUBTITLE = "Technical reference: RAG architectures, local platform, and client integration"

CITE = re.compile(r"\[(@[^\]]+)\]")
CITE_KEY = re.compile(r"@([A-Za-z0-9_\-]+)")
FIG_CAPTION = re.compile(r"^\*Figure\s*:\s*(.+?)\*\s*$")
TAB_CAPTION = re.compile(r"^\*Table\s*:\s*(.+?)\*\s*$")
MERMAID = re.compile(r"^```mermaid[ \t]*\n(.*?)^```[ \t]*\n(?:[ \t]*\n)?(\*Figure\s*:.*?\*[ \t]*\n)?", re.S | re.M)
FENCE = re.compile(r"^(```|~~~)")

log = logging.getLogger("build_documentation")


class BuildError(Exception):
    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Report:
    started: float = field(default_factory=time.time)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, object] = field(default_factory=dict)

    def error(self, msg: str) -> None:
        log.error(msg)
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        log.warning(msg)
        self.warnings.append(msg)


# ============================================================= 1. dependencies


def check_dependencies(need_pdf: bool, need_mermaid: bool, report: Report) -> dict[str, str]:
    found: dict[str, str] = {"python": sys.version.split()[0]}
    if sys.version_info < (3, 11):
        raise BuildError("Python >= 3.11 required", 2)
    pandoc = shutil.which("pandoc")
    if not pandoc:
        raise BuildError("pandoc not found (apt install pandoc / dnf install pandoc)", 2)
    found["pandoc"] = subprocess.run([pandoc, "--version"], capture_output=True, text=True).stdout.split("\n")[0]
    if need_pdf:
        try:
            import weasyprint  # noqa: F401
            found["weasyprint"] = weasyprint.__version__
        except ImportError as exc:
            raise BuildError("WeasyPrint not found: pip install weasyprint (and pango)", 2) from exc
    if need_mermaid:
        from mermaid import find_mmdc
        try:
            found["mermaid-cli"] = " ".join(find_mmdc())
        except SystemExit as exc:
            raise BuildError(str(exc), 2) from exc
    for tool in ("pdftotext", "pdfinfo"):
        if shutil.which(tool):
            found[tool] = shutil.which(tool)
        elif need_pdf:
            report.warn(f"{tool} not found: reduced PDF checks (install poppler-utils)")
    return found


# ============================================================= 2. sources


@dataclass
class Chapter:
    path: Path
    text: str

    @property
    def title(self) -> str:
        return self.text.split("\n", 1)[0].lstrip("# ").strip()


def load_chapters(report: Report) -> list[Chapter]:
    files = sorted(CHAPTERS.glob("[0-9][0-9]-*.md"))
    if not files:
        raise BuildError(f"no chapters in {CHAPTERS}")
    chapters = []
    for f in files:
        text = f.read_text(encoding="utf-8").replace("\r\n", "\n")
        rel = f.relative_to(ROOT)
        if not text.startswith("# "):
            report.error(f"{rel}: the first line must be a level-1 heading")
        in_fence, h1 = False, 0
        for line in text.splitlines():
            if FENCE.match(line):
                in_fence = not in_fence
            elif not in_fence and line.startswith("# "):
                h1 += 1
        if in_fence:
            report.error(f"{rel}: unclosed code fence")
        if h1 != 1:
            report.error(f"{rel}: {h1} level-1 headings (1 expected)")
        if re.search(r"^#{1,6}\s+\d+(\.\d+)*\.?\s", text, re.M):
            report.warn(f"{rel}: manually numbered heading (numbering is automatic)")
        chapters.append(Chapter(f, text))
    return chapters


def load_bibliography() -> dict[str, dict]:
    with BIBLIO.open("rb") as fh:
        return tomllib.load(fh)


def load_glossary(report: Report) -> dict[str, dict]:
    terms: dict[str, dict] = {}
    for f in sorted(GLOSSARY.glob("*.toml")):
        try:
            data = tomllib.loads(f.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            report.error(f"{f.relative_to(ROOT)}: invalid TOML ({exc})")
            continue
        for t in data.get("term", []):
            name = (t.get("name") or "").strip()
            if not name or not t.get("definition"):
                report.warn(f"{f.relative_to(ROOT)}: term without name or definition ignored")
                continue
            key = _fold(name)
            if key in terms:  # duplicate across chapters: keep the first definition
                terms[key]["aliases"] = sorted(set(terms[key]["aliases"]) | set(t.get("aliases", [])))
                continue
            terms[key] = {"name": name, "definition": t["definition"].strip(),
                          "aliases": list(t.get("aliases", [])), "see_also": list(t.get("see_also", [])),
                          "source": f.stem}
    return terms


def _fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().strip()


def load_versions() -> list[dict]:
    if not VERSIONS.exists():
        return []
    with VERSIONS.open("rb") as fh:
        return tomllib.load(fh).get("version", [])


# ======================================================= 3. citations


def resolve_citations(chapters: list[Chapter], bib: dict[str, dict], report: Report) -> list[str]:
    """Numbers references in order of first citation; reports unknown keys."""
    order: list[str] = []
    for ch in chapters:
        in_fence = False
        for n, line in enumerate(ch.text.splitlines(), 1):
            if FENCE.match(line):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for group in CITE.findall(line):
                for key in CITE_KEY.findall(group):
                    if key not in bib:
                        report.error(f"{ch.path.relative_to(ROOT)}:{n}: unknown reference @{key}")
                    elif key not in order:
                        order.append(key)
    return order


def replace_citations(text: str, numbers: dict[str, int]) -> str:
    def repl(m: re.Match) -> str:
        keys = CITE_KEY.findall(m.group(1))
        if not keys or any(k not in numbers for k in keys):
            return m.group(0)
        links = ", ".join(f"[{numbers[k]}](#ref-{k})" for k in keys)
        return f"[{links}]"
    out, in_fence = [], False
    for line in text.split("\n"):
        if FENCE.match(line):
            in_fence = not in_fence
        out.append(line if in_fence else CITE.sub(repl, line))
    return "\n".join(out)


# ============================================ 4. master Markdown assembly


def build_glossary_md(terms: dict[str, dict]) -> str:
    lines = ["# Glossary", "",
             "Definitions of the technical terms used in this document, in alphabetical order. "
             "Acronyms are listed with their expanded form.", ""]
    current = ""
    for key in sorted(terms, key=lambda k: _fold(terms[k]["name"])):
        t = terms[key]
        letter = _fold(t["name"])[:1].upper() or "#"
        if not letter.isalpha():
            letter = "#"
        if letter != current:
            lines += [f"## {letter}", ""]
            current = letter
        alias = f" ({', '.join(t['aliases'])})" if t["aliases"] else ""
        see = f" *See also: {', '.join(t['see_also'])}.*" if t["see_also"] else ""
        lines += [f"**{t['name']}**{alias} — {t['definition']}{see}", ""]
    return "\n".join(lines)


def _authors(a: list[str]) -> str:
    return ", ".join(a[:4]) + (" et al." if len(a) > 4 and "et al." not in a[:4] else "")


def build_bibliography_md(order: list[str], bib: dict[str, dict]) -> str:
    def entry(n: int, k: str) -> str:
        e = bib[k]
        venue = e.get("venue") or (f"arXiv:{e['arxiv']}" if e.get("arxiv") else "")
        date = e.get("date") or e["year"]
        return (f'<p class="ref" id="ref-{k}">[{n}] {html.escape(_authors(e["authors"]))}, '
                f'"{html.escape(e["title"])}," {html.escape(venue + ", " if venue else "")}{date}. '
                f'<a href="{html.escape(e["url"])}">{html.escape(e["url"])}</a>'
                f'<span class="verified"> — verified: {html.escape(e.get("verified", "n/a"))}</span></p>')
    papers = [(i, k) for i, k in enumerate(order, 1) if bib[k].get("type") != "web"]
    webs = [(i, k) for i, k in enumerate(order, 1) if bib[k].get("type") == "web"]
    out = ["# Bibliography", "",
           "Cited publications, numbered in order of first citation. arXiv entries "
           "(title, authors, first-version date) were verified against the arXiv API.", ""]
    out += [entry(i, k) + "\n" for i, k in papers]
    out += ["# Web References", "",
            "Official documentation, vendor blog posts, and other online resources cited.", ""]
    out += [entry(i, k) + "\n" for i, k in webs]
    return "\n".join(out)


def assemble_master(chapters: list[Chapter], order: list[str], bib: dict, terms: dict,
                    versions: list[dict], when: dt.datetime) -> str:
    """Self-contained master document: readable as is (GitHub, editor) and source of the PDF."""
    numbers = {k: i for i, k in enumerate(order, 1)}
    head = [f"# {TITLE}", "", f"*{SUBTITLE}*", "",
            f"> This document is **generated** by `tools/build_documentation.py` on {when:%Y-%m-%d} from "
            "`docs/chapters/`, `docs/glossary/`, and `docs/bibliography/`. Edit those sources, "
            "not this file.", ""]
    if versions:
        head += ["## Revision History", "", "| Version | Date | Author | Changes |",
                 "|---|---|---|---|"]
        head += [f"| {v['version']} | {v['date']} | {v.get('author', '')} | {v['changes']} |" for v in versions]
        head.append("")
    head += ["## Table of Contents", ""]
    for ch in chapters:
        head.append(f"- {ch.title}")
    head += ["- Glossary", "- Bibliography", "- Web References", "- Index", ""]
    body = [replace_citations(ch.text.rstrip() + "\n", numbers) for ch in chapters]
    return "\n".join(head) + "\n" + "\n\n".join(body) + "\n\n" + build_glossary_md(terms) + "\n\n" + \
        build_bibliography_md(order, bib) + "\n"


# ============================================ 5. Markdown → HTML (for the PDF)


@dataclass
class Counters:
    figures: list[tuple[str, str]] = field(default_factory=list)   # (id, caption)
    tables: list[tuple[str, str]] = field(default_factory=list)


def prepare_for_html(md: str, svgs: dict[str, Path], counters: Counters, report: Report,
                     render_mermaid: bool) -> str:
    """Replaces diagrams with numbered figures and tags table captions."""
    def fig(m: re.Match) -> str:
        code, cap_line = m.group(1), m.group(2)
        n = len(counters.figures) + 1
        caption = FIG_CAPTION.match(cap_line.strip()).group(1) if cap_line else "Diagram"
        if not cap_line:
            report.warn(f"figure {n} has no caption: {code.strip().splitlines()[0][:60]}")
        fid = f"fig-{n}"
        counters.figures.append((fid, caption))
        digest = hashlib.sha256(code.encode()).hexdigest()[:16]
        svg = svgs.get(digest)
        if svg is not None:
            inner = f'<img src="{svg.as_uri()}" alt="{html.escape(caption)}"/>'
        else:
            inner = f'<pre class="mermaid-source">{html.escape(code)}</pre>'
            if render_mermaid:
                report.error(f"diagram not rendered (figure {n}): {caption}")
        return (f'\n<figure class="diagram" id="{fid}">{inner}<figcaption><span class="fignum">'
                f'Figure {n}</span> — {html.escape(caption)}</figcaption></figure>\n\n')
    md = MERMAID.sub(fig, md)

    out, in_fence = [], False
    for line in md.split("\n"):
        if FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else TAB_CAPTION.match(line.strip())
        if m:
            n = len(counters.tables) + 1
            tid = f"tab-{n}"
            counters.tables.append((tid, m.group(1)))
            out.append(f'<p class="table-caption" id="{tid}"><span class="tabnum">Table {n}</span> — '
                       f'{html.escape(m.group(1))}</p>\n')
            continue
        out.append(line)
    return "\n".join(out)


def pandoc_html(md: str, report: Report) -> str:
    r = subprocess.run(
        ["pandoc", "-f", "markdown+pipe_tables+backtick_code_blocks+fenced_code_attributes+raw_html"
         "-implicit_figures-tex_math_dollars-citations",
         "-t", "html5", "--number-sections", "--section-divs", "--wrap=none"],
        input=md, capture_output=True, text=True)
    if r.returncode != 0:
        raise BuildError(f"pandoc: {r.stderr.strip()[:500]}", 3)
    for w in r.stderr.strip().splitlines():
        report.warn(f"pandoc: {w}")
    return r.stdout


HEADING = re.compile(r'<h([1-3]) data-number="([\d.]+)"><span class="header-section-number">[\d.]+</span>\s*(.*?)</h\1>',
                     re.S)
SECTION_ID = re.compile(r'<section id="([^"]+)" class="level([1-6])"')
TAG = re.compile(r"<[^>]+>")


def build_toc(body: str) -> tuple[str, list[tuple[str, str, str]]]:
    """Table of contents with page numbers (target-counter) built from the Pandoc sections."""
    entries: list[tuple[int, str, str, str]] = []
    sections = [(m.start(), m.group(1), int(m.group(2))) for m in SECTION_ID.finditer(body)]
    for pos, sid, level in sections:
        if level > 3:
            continue
        h = HEADING.search(body, pos)
        if not h:
            continue
        entries.append((level, h.group(2), TAG.sub("", h.group(3)).strip(), sid))
    rows = [f'<li class="toc-l{lvl}"><a href="#{sid}"><span class="toc-num">{num}</span> '
            f'{html.escape(html.unescape(title))}</a></li>' for lvl, num, title, sid in entries]
    h2 = [(sid, num, title) for lvl, num, title, sid in entries if lvl <= 2]
    return '<ul class="toc">' + "\n".join(rows) + "</ul>", h2


def build_index(body: str, terms: dict[str, dict], max_refs: int = 8) -> tuple[str, int]:
    """Alphabetical index: each term or alias points to the sections (level ≤ 3) that mention it."""
    spans: list[tuple[int, str, str]] = []
    for m in SECTION_ID.finditer(body):
        if int(m.group(2)) <= 3:
            h = HEADING.search(body, m.start())
            num = h.group(2) if h else ""
            spans.append((m.start(), m.group(1), num))
    texts = []
    for i, (pos, sid, num) in enumerate(spans):
        end = spans[i + 1][0] if i + 1 < len(spans) else len(body)
        texts.append((sid, num, _fold(html.unescape(TAG.sub(" ", body[pos:end])))))
    entries = []
    for key in sorted(terms, key=lambda k: _fold(terms[k]["name"])):
        t = terms[key]
        labels = [t["name"], *t["aliases"]]
        pats = [re.compile(r"(?<![\w-])" + re.escape(_fold(lbl)) + r"(?![\w-])") for lbl in labels if len(lbl) >= 2]
        hits = [(sid, num) for sid, num, txt in texts if any(p.search(txt) for p in pats)]
        if not hits:
            continue
        more = " …" if len(hits) > max_refs else ""
        refs = ", ".join(f'<a class="idx" href="#{sid}">§{num}</a>' for sid, num in hits[:max_refs])
        alias = f' <span class="idx-alias">({html.escape(", ".join(t["aliases"]))})</span>' if t["aliases"] else ""
        entries.append(f'<li><span class="idx-term">{html.escape(t["name"])}</span>{alias} {refs}{more}</li>')
    return '<ul class="index">' + "\n".join(entries) + "</ul>", len(entries)


def build_html(body: str, toc: str, index_html: str, counters: Counters, versions: list[dict],
               when: dt.datetime, deps: dict[str, str]) -> str:
    css = (ROOT / "tools" / "docs" / "print.css").read_text(encoding="utf-8")
    lof = "\n".join(f'<li><a href="#{i}">{html.escape(c)}</a></li>' for i, c in counters.figures)
    lot = "\n".join(f'<li><a href="#{i}">{html.escape(c)}</a></li>' for i, c in counters.tables)
    vrows = "\n".join(f"<tr><td>{html.escape(v['version'])}</td><td>{html.escape(str(v['date']))}</td>"
                      f"<td>{html.escape(v.get('author', ''))}</td><td>{html.escape(v['changes'])}</td></tr>"
                      for v in versions) or "<tr><td colspan='4'>—</td></tr>"
    version = versions[-1]["version"] if versions else "0.0"
    return f"""<!DOCTYPE html>
<html lang="en-US"><head><meta charset="utf-8"/>
<title>{TITLE}</title>
<meta name="author" content="Local RAG Platform"/>
<meta name="description" content="{html.escape(SUBTITLE)}"/>
<meta name="dcterms.created" content="{when.isoformat()}"/>
<meta name="dcterms.modified" content="{when.isoformat()}"/>
<meta name="generator" content="tools/build_documentation.py"/>
<style>{css}</style></head><body>
<section class="cover">
  <img class="cover-logo" src="{(ROOT / 'src' / 'local_rag' / 'api' / 'static' / 'brand' / 'mark.svg').as_uri()}" alt="local-rag logo"/>
  <p class="cover-kicker">Reference Documentation</p>
  <h1 class="cover-title">{TITLE}</h1>
  <p class="cover-subtitle">{html.escape(SUBTITLE)}</p>
  <table class="cover-meta">
    <tr><th>Version</th><td>{html.escape(version)}</td></tr>
    <tr><th>Generated</th><td>{when:%Y-%m-%d %H:%M} UTC</td></tr>
    <tr><th>Format</th><td>A4 — selectable text, live links</td></tr>
    <tr><th>Toolchain</th><td>{html.escape(deps.get('pandoc', ''))} · WeasyPrint {html.escape(deps.get('weasyprint', ''))}</td></tr>
  </table>
</section>
<section class="frontmatter"><h1 class="fm">Revision History</h1>
<table class="versions"><thead><tr><th>Version</th><th>Date</th><th>Author</th><th>Changes</th></tr></thead>
<tbody>{vrows}</tbody></table></section>
<section class="frontmatter"><h1 class="fm">Table of Contents</h1>{toc}</section>
<section class="frontmatter"><h1 class="fm">List of Figures</h1><ul class="lof">{lof}</ul></section>
<section class="frontmatter"><h1 class="fm">List of Tables</h1><ul class="lot">{lot}</ul></section>
<main>
{body}
</main>
<section class="backmatter" id="index"><h1 class="fm">Index</h1>
<p class="idx-intro">References give the section number and the page.</p>{index_html}</section>
</body></html>"""


# ================================================================= 6. checks


def check_links(page: str, report: Report) -> int:
    ids = set(re.findall(r'\sid="([^"]+)"', page))
    bad = sorted({h for h in re.findall(r'href="#([^"]+)"', page) if h not in ids})
    for h in bad:
        report.error(f"broken internal link: #{h}")
    ext = set(re.findall(r'href="(https?://[^"]+)"', page))
    for url in ext:
        if " " in url or not re.match(r"https?://[\w.-]+\.[a-z]{2,}", url):
            report.warn(f"suspicious URL: {url}")
    report.stats["internal_links"] = len(re.findall(r'href="#', page))
    report.stats["external_links"] = len(ext)
    return len(bad)


def verify_pdf(pdf: Path, report: Report) -> None:
    if not pdf.exists() or pdf.stat().st_size == 0:
        report.error("PDF missing or empty")
        return
    report.stats["pdf_bytes"] = pdf.stat().st_size
    report.stats["pdf_sha256"] = hashlib.sha256(pdf.read_bytes()).hexdigest()
    if shutil.which("pdfinfo"):
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
        m = re.search(r"Pages:\s+(\d+)", info)
        report.stats["pages"] = int(m.group(1)) if m else None
        report.stats["format"] = (re.search(r"Page size:\s+(.+)", info) or [None, "?"])[1].strip()
    if shutil.which("pdftotext"):
        text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout
        pages = text.split("\f")
        if pages and not pages[-1].strip():
            pages = pages[:-1]
        blank = [i + 1 for i, p in enumerate(pages) if len(p.strip()) < 20]
        report.stats["blank_pages"] = blank
        if blank:
            report.warn(f"nearly blank pages: {blank[:20]}")
        if len(text.strip()) < 1000:
            report.error("the PDF contains almost no extractable text (image-only PDF?)")
        report.stats["extractable_chars"] = len(text)


# ================================================================== 7. main


def build(args: argparse.Namespace) -> Report:
    report = Report()
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    when = (dt.datetime.fromtimestamp(int(epoch), dt.UTC) if epoch else dt.datetime.now(dt.UTC)).replace(microsecond=0)
    need_pdf = not args.check
    deps = check_dependencies(need_pdf, not args.no_mermaid, report)
    report.stats["dependencies"] = deps

    chapters = load_chapters(report)
    bib = load_bibliography()
    terms = load_glossary(report)
    versions = load_versions()
    order = resolve_citations(chapters, bib, report)
    report.stats.update(chapters=len(chapters), references_cited=len(order),
                        references_available=len(bib), glossary_terms=len(terms))
    unused = sorted(set(bib) - set(order))
    if unused:
        log.info("%d bibliography entries are not cited", len(unused))

    master = assemble_master(chapters, order, bib, terms, versions, when)
    if not args.check:
        MASTER.write_text(master, encoding="utf-8")
        log.info("master document: %s", MASTER.relative_to(ROOT))

    # Diagrams
    svgs: dict[str, Path] = {}
    if not args.no_mermaid:
        from mermaid import run as render_all
        fig_dir = BUILD / "figures"
        svgs, errs = render_all([c.path for c in chapters], fig_dir, args.jobs)
        for e in errs:
            report.error(f"mermaid: {e}")
        report.stats["diagrams_rendered"] = len(svgs)

    counters = Counters()
    html_md = prepare_for_html(_body_only(master), svgs, counters, report, not args.no_mermaid)
    body = pandoc_html(html_md, report)
    toc, _ = build_toc(body)
    index_html, n_index = build_index(body, terms)
    page = build_html(body, toc, index_html, counters, versions, when, deps)
    report.stats.update(figures=len(counters.figures), tables=len(counters.tables), index_entries=n_index)
    check_links(page, report)

    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "LOCAL_RAG_PLATFORM.html").write_text(page, encoding="utf-8")
    if report.errors and not args.force:
        report.stats["pdf"] = "not produced (validation errors; use --force to override)"
        return report
    if args.check:
        return report

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pdf = out / "LOCAL_RAG_PLATFORM.pdf"
    log.info("rendering PDF (WeasyPrint)…")
    from weasyprint import HTML
    t0 = time.time()
    try:
        HTML(string=page, base_url=str(BUILD)).write_pdf(str(pdf))
    except Exception as exc:  # noqa: BLE001 - any rendering error is fatal and reported
        raise BuildError(f"WeasyPrint: {exc}", 3) from exc
    report.stats["pdf_render_s"] = round(time.time() - t0, 1)
    report.stats["pdf"] = str(pdf.relative_to(ROOT) if pdf.is_relative_to(ROOT) else pdf)
    verify_pdf(pdf, report)
    return report


def _body_only(master: str) -> str:
    """Document body for the PDF: the Markdown header, revision history, and TOC are
    replaced by the HTML cover and front-matter pages."""
    first_chapter = re.search(r"^# (?!" + re.escape(TITLE) + r")", master, re.M)
    return master[first_chapter.start():] if first_chapter else master


def write_report(report: Report, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    data = {"generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "duration_s": round(time.time() - report.started, 1), "status": "error" if report.errors else "ok",
            "errors": report.errors, "warnings": report.warnings, "stats": report.stats}
    (out / "build-report.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n",
                                           encoding="utf-8")
    lines = [f"# Build report — {data['generated_at']}", "", f"Status: **{data['status']}** "
             f"({data['duration_s']} s)", "", "## Statistics", ""]
    lines += [f"- {k}: {v}" for k, v in report.stats.items() if k != "dependencies"]
    lines += ["", "## Dependencies", ""] + [f"- {k}: {v}" for k, v in report.stats.get("dependencies", {}).items()]
    lines += ["", f"## Errors ({len(report.errors)})", ""] + [f"- {e}" for e in report.errors]
    lines += ["", f"## Warnings ({len(report.warnings)})", ""] + [f"- {w}" for w in report.warnings]
    (out / "build-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def clean() -> None:
    for p in (ROOT / "build" / "docs", ROOT / "dist" / "LOCAL_RAG_PLATFORM.pdf",
              ROOT / "dist" / "build-report.json", ROOT / "dist" / "build-report.md"):
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
        print(f"removed: {p.relative_to(ROOT)}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build docs/LOCAL_RAG_PLATFORM.md and dist/LOCAL_RAG_PLATFORM.pdf")
    p.add_argument("--check", action="store_true", help="validate sources without producing the PDF")
    p.add_argument("--clean", action="store_true", help="remove generated artifacts")
    p.add_argument("--output", type=Path, default=ROOT / "dist", help="PDF output directory (default: dist/)")
    p.add_argument("--no-mermaid", action="store_true", help="do not render diagrams (show code)")
    p.add_argument("--force", action="store_true", help="build the PDF despite validation errors")
    p.add_argument("-j", "--jobs", type=int, default=4, help="parallel Mermaid renders")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)-7s %(message)s")
    for noisy in ("weasyprint", "fontTools"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    if args.clean:
        clean()
        return 0
    try:
        report = build(args)
    except BuildError as exc:
        log.error("%s", exc)
        return exc.code
    write_report(report, args.output.resolve() if not args.check else BUILD)
    for k, v in report.stats.items():
        if k != "dependencies":
            log.info("%-24s %s", k, v)
    log.info("%d error(s), %d warning(s)", len(report.errors), len(report.warnings))
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
