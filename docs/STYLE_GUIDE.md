# Documentation Style Guide

This guide applies to every file in `docs/chapters/`. The `tools/build_documentation.py` script assembles the chapters into the master document `docs/LOCAL_RAG_PLATFORM.md`, then produces `dist/LOCAL_RAG_PLATFORM.pdf`.

## 1. Language and tone

- Write in **US technical English** for a senior engineering audience: American spelling (*optimize*, *behavior*, *catalog*), serial (Oxford) comma, sentence-case headings.
- Be precise and factual; no marketing language. Every significant claim is **sourced** or explicitly presented as analysis.
- Prefer the active voice and short sentences. Define an acronym at its first use in each chapter.
- Explicitly distinguish:
  - **academic concepts**, which have a founding publication;
  - **engineering patterns** that come from frameworks or blogs;
  - **marketing names**.

  If a "family" has no identified founding publication, say so.

## 2. File structure

- One file per chapter, named `NN-slug.md` with an English slug.
- Exactly one level-1 heading (`# Chapter title`), on the first line.
- **Do not number headings**: numbering is automatic.
- Levels: `##` for a family or section, `###` for a subsection, `####` at most.
- Anchors are generated from headings. Do not insert HTML, except `<br/>` inside diagrams.

## 3. Mandatory template for each RAG technique or family

```markdown
## Technique name

### Definition
### Origin and publication
(authors, year, venue or arXiv, citation [@key]; state when no founding publication exists)
### Problem addressed
### How it works
(numbered steps, formulas when relevant, in text notation or code blocks)
### Architecture
(Mermaid flowchart + caption)
### Query walkthrough
(Mermaid sequenceDiagram when relevant)
### Algorithm
(Python-style pseudocode, commented, readable)
### Cost and complexity
(LLM calls per query, retrieval calls, relative latency, storage, GPU)
### Advantages
### Limitations and risks
### Open-source implementations
(project names; no version numbers)
### When to use it / when to avoid it
```

Each section may be short when the topic warrants it, but none may be omitted.

## 4. Mermaid diagrams

- Use ` ```mermaid ` blocks. Recommended types: `flowchart`, `sequenceDiagram`, `classDiagram`, `stateDiagram-v2`, `timeline`.
- **Quote** every label that contains parentheses, colons, brackets, or special characters: `A["Retriever (BM25)"]`.
- No HTML in labels except `<br/>`. No custom styles or icons.
- Keep diagrams readable on A4, with about twenty nodes at most.
- **Validate** before finishing: `python3 tools/docs/mermaid.py check docs/chapters/<file>.md` must report `0 error(s)`.
- Figure caption: on the line immediately **after** the block, as `*Figure: caption.*`

## 5. Tables

- Use GFM Markdown tables with at most seven columns and short cells.
- Table caption: on the line **before** the table, as `*Table: caption.*`, followed by a blank line.

## 6. Code

- Always tag the block language: `python`, `bash`, `json`, `toml`, `yaml`, or `text`.
- Pseudocode is readable Python, never fake Python presented as a real library. Called functions such as `retrieve`, `llm`, or `rerank` are declared as abstractions at the top of the block.

## 7. Citations and bibliography

- Cite with `[@key]` or `[@key1; @key2]`. **Only keys listed in `docs/bibliography/KEYS.txt` are allowed.**
- **Never invent** an author, a date, an arXiv identifier, a numeric result, or a version number.
- When a source is missing from the list, either:
  - do not make the claim; or
  - state it without precise figures and add `(source needed)`.
- Experimental results ("+x points") are reported only with a citation of the paper that publishes them, and as results **reported by the authors**.

## 8. Glossary and index

Each chapter provides `docs/glossary/NN-slug.toml`, which feeds the glossary and the alphabetical index:

```toml
[[term]]
name = "Reciprocal Rank Fusion"
aliases = ["RRF"]
definition = "Rank-fusion method: score(d) = Σ 1/(k + rank_i(d)), with k = 60 by default."
see_also = ["Hybrid Search"]
```

- Provide 10 to 40 terms per chapter.
- A definition is one to three self-contained sentences.
- Aliases feed the index: acronyms and spelling variants.
