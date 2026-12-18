# Preface and Reading Guide

## Purpose of this document

This document is the technical reference for the **Local RAG Platform**, a fully local and sovereign *Retrieval-Augmented Generation* (RAG) platform for GNU/Linux. It has three goals:

1. **Explain** RAG architecture families in depth: scientific origin, operation, algorithms, costs, limitations, and use cases. The text distinguishes academic concepts from engineering patterns and marketing names.
2. **Decide**: it provides the comparisons, selection matrices, and reference architectures needed to choose an approach based on the problem to solve, not on trends.
3. **Implement**: it describes the reference implementation shipped in the repository and how to connect it to command-line coding assistants (OpenCode, Claude Code, Gemini CLI, Google Antigravity, Codex CLI, Qwen Code, Continue, Cline, Goose, Aider), with verified configurations.

## Audience and prerequisites

The document targets AI engineers, GNU/Linux systems engineers, DevOps/MLOps engineers, and software architects. It assumes familiarity with Python, Linux administration, HTTP/JSON, and machine learning basics. The first chapter nevertheless reviews the fundamentals (embeddings, approximate search, BM25, context window) so that the vocabulary is shared.

## Organization

*Table: recommended reading paths by profile.*

| Profile | Priority chapters |
|---|---|
| New to the field | Fundamentals, History, Paradigms, Comparisons |
| AI / NLP engineer | Query-side optimization, Retrieval, Chunking, Graph, Self-correction, Agentic, Evaluation |
| Code RAG engineer | Retrieval, Chunking, Code RAG, Agentic (MCP), CLI clients |
| Administrator / DevOps | Security, CLI clients, Reference implementation, state of the art (repository appendix) |
| Architect | Paradigms, Comparisons and selection matrix, Security, Complementary architectures |

Every RAG technique follows the same template: definition, origin and publication, problem addressed, detailed operation, architecture, query walkthrough, algorithm, cost, advantages, limitations, implementations, and when to use it.

## Conventions

- **References.** Numbers in square brackets, such as [1], refer to the bibliography or the webography at the end of the document. arXiv references were verified through the arXiv API: title, authors, and year of first version.
- **Numeric results.** A published figure is always presented as a result *reported by the authors* of a cited publication. No in-house benchmark is published in this document yet, because measurements on the target hardware are planned for the validation phase.
- **Software versions.** The text cites none: they are verified and timestamped by the `tools/research/survey.py` tool, which produces `docs/research/SURVEY_MATRIX.md`.
- **Pseudocode.** It is written in readable Python. The functions it calls (`retrieve`, `rerank`, `llm`…) are abstractions and are declared as such.
- **English terms.** English technical terms are kept as is. The **glossary** defines them, and the **index** points to the sections that use them.

## Building the document

The source of truth is a set of Markdown files (`docs/chapters/`), glossaries (`docs/glossary/`), and a single bibliography (`docs/bibliography/references.toml`). The command

```bash
python3 tools/build_documentation.py
```

checks the sources (structure, citations, internal links, diagrams), assembles the master document `docs/LOCAL_RAG_PLATFORM.md`, converts the Mermaid diagrams to SVG with a local browser, and then produces `dist/LOCAL_RAG_PLATFORM.pdf` with Pandoc and WeasyPrint. It then writes a build report to `dist/build-report.md`. No online service is involved in the pipeline.

*Table: comparison of the PDF toolchains evaluated.*

| Toolchain | Advantages | Drawbacks | Decision |
|---|---|---|---|
| Pandoc + XeLaTeX / LuaLaTeX | Reference-grade typography, native LaTeX index | Multi-GB TeX distribution, wide tables hard to lay out, diagrams must be converted to PDF | Rejected |
| ReportLab | Full control, pure Python | All Markdown rendering, pagination, and table of contents must be written by hand | Rejected |
| Markdown-it / Pandoc + **WeasyPrint** | CSS Paged Media: headers, footers, `target-counter` for the table of contents and index, PDF bookmarks, vector text, native SVG | Typography slightly less refined than TeX | **Selected** |
| Pygments | Syntax highlighting | Does not produce a document | Highlighting handled by Pandoc |
