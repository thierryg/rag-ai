# Global Comparisons and Architecture Selection

This chapter brings together the families described in the previous chapters. It compares them against the same criteria, proposes a selection matrix based on the **problem to fix**, and then describes seven reference architectures.

The qualitative ratings below ("low," "medium," "high") are **relative orders of magnitude** based on the number of LLM and retrieval calls per query and on indexing cost. They do not replace a measurement on the target corpus and hardware (chapter "Evaluating a RAG System").

## How to read the tables

- **Complexity**: implementation and operations effort (components, tuning, possible training).
- **Latency**: number of sequential LLM/retrieval round trips per query.
- **Precision**: expected gain in context relevance or answer faithfulness compared with a Naive RAG, when the use case lends itself to it.
- **GPU**: compute needs beyond the generator LLM (LLM-based indexing, reranker, vision model).
- **Strict RAG**: does the technique condition generation on a retrieval performed at inference time?

## Global comparison table

*Table: paradigms and retrieval techniques.*

| Family | Architecture | Complexity | Latency | Precision | GPU | Use case |
|---|---|---|---|---|---|---|
| Naive RAG | retrieve → prompt → generate | Low | Low (1 LLM) | Baseline | No | Prototype, FAQ, homogeneous corpus |
| Advanced RAG | pre- and post-retrieval around the pipeline | Medium | Medium | High | Reranker | Production document search |
| Modular RAG | interchangeable modules, routing, loops | High | Variable | High | Variable | Multi-use-case platforms |
| Dense Retrieval | bi-encoder + ANN | Low | Low | Good on paraphrase | Embeddings | Natural-language questions |
| Sparse / BM25 RAG | inverted index | Low | Very low | Good on exact terms | No | Identifiers, codes, logs |
| Hybrid RAG | BM25 + dense + fusion | Medium | Low | High | Embeddings | Recommended default |
| RAG-Fusion / Multi-Query | N queries + RRF | Medium | Medium (+1 LLM, N retrievals) | Higher recall | No | Ambiguous questions |
| HyDE | hypothetical answer → embedding | Low | Medium (+1 LLM) | Variable | No | Short queries, zero-shot |
| Query Decomposition | sub-questions | Medium | High | High on multi-hop | No | Compound questions |
| Re-Ranking RAG | retrieve top-k → cross-encoder | Medium | Low to medium | **High** | Yes (recommended) | Almost always |
| Contextual Retrieval | LLM context added to each chunk | Medium | None at query time | High | At indexing | Long documents, ambiguous chunks |
| Parent-Doc / Sentence-Window / Auto-Merging | small chunks indexed, large context returned | Low | Low | Good | No | Structured documents |
| Late Interaction (ColBERT) | multi-vector + MaxSim | High | Low | High | Yes | Specialized corpora |

*Table: structured, multimodal, self-correcting, and agentic families.*

| Family | Architecture | Complexity | Latency | Precision | GPU | Use case |
|---|---|---|---|---|---|---|
| GraphRAG | entity graph + communities + summaries | High | Medium (local) to high (global) | High on global synthesis | **LLM-based indexing** | "What are the themes of the corpus?" |
| LazyGraphRAG | NLP graph, deferred summaries | Medium | Medium | Good | Low at indexing | GraphRAG with reduced indexing cost |
| RAPTOR / Hierarchical | tree of recursive summaries | Medium | Low | High on high-level questions | LLM-based indexing | Long documents, reports |
| Knowledge Graph RAG | triples + graph queries | High | Medium | High on factual multi-hop | Variable | Relational data, reference data |
| Multimodal / Visual RAG (ColPali) | page-image embeddings | High | Low | High on visual documents | **Yes** | Scanned PDFs, diagrams, tables |
| OCR / Layout RAG | OCR + layout → structured text | Medium | Low | Good | Optional | Digitized archives |
| Audio / Video RAG | timestamped transcription (+ keyframes) | Medium | Low | Good | ASR | Meetings, training sessions |
| CRAG | evaluator → correct, reject, supplement | Medium | Medium | High on robustness | Lightweight evaluator | Incomplete corpus |
| Self-RAG | reflection tokens | High (trained model) | Medium | High | Dedicated model | Critical factuality |
| Adaptive-RAG | complexity classifier → strategy | Medium | Adapted | High at controlled cost | Classifier | Heterogeneous traffic |
| FLARE / Active RAG | retrieval during generation | High | High | High on long-form generation | No | Long reports |
| Speculative RAG | parallel drafts + verifier | High | Medium | High | 2 models | Latency and quality |
| Agentic RAG | LLM + retrieval tools in a loop (ReAct, MCP) | High | High and variable | High | Model capable of tool calling | **Code, investigation** |
| Multi-hop / Iterative | successive retrievals | Medium | High | High | No | Multi-hop questions |
| Conversational RAG | history → standalone query | Low | Low (+1 LLM) | Required in dialogue | No | Chat |

*Table: complementary techniques.*

| Technique | Strict RAG? | Complexity | Latency | GPU | Use case |
|---|---|---|---|---|---|
| RAFT | No (training to make better use of RAG) | High | Neutral | Fine-tuning | Closed, stable domain |
| CAG | No (preloading into the KV cache) | Low | **Very low** | KV memory | Small, stable knowledge base that fits in the context |
| Fine-tuning + RAG | Combination | High | Neutral | Fine-tuning | Domain style and format + up-to-date facts |
| Memory-Augmented | Partially | Medium | Low | No | Persistent assistants |
| Semantic cache | No (optimization) | Low | Very low on a hit | No | Repeated questions |
| Federated RAG | Yes (governed multi-source) | High | Medium | No | Regulated silos |
| Domain-specific RAG | Yes (specialization) | Variable | Variable | Variable | Medical, legal, industrial |

## Selection matrix by problem

The recurring advice from field experience is to start from the **observed defect**, measured on an evaluation set, and then add the technique that fixes it, and only that one.

*Table: which problem, which technique.*

| Measured symptom | Likely cause | Technique to add first | Alternative |
|---|---|---|---|
| The right passages exist but are not in the top-k | Poorly phrased query, different vocabulary | Hybrid (BM25 + dense) | Query rewriting, HyDE, Multi-Query |
| Relevant passages present but poorly ranked | Imprecise bi-encoder | **Cross-encoder reranker** | Late interaction |
| Identifiers, error codes, function names not found | Embeddings weak on rare terms | BM25 / exact search (trigrams) | Symbol index (SCIP) |
| Chunks out of context ("it," "this module") | Chunking that cuts the context | Contextual Retrieval | Parent-Document, Sentence-Window |
| Correct but incomplete answer on a long document | Fragmented context | Auto-Merging, Parent-Document | RAPTOR |
| Global synthesis questions ("main themes") | Local top-k does not cover the corpus | GraphRAG (global search) | RAPTOR, LazyGraphRAG |
| Multi-hop questions (A → B → C) | A single retrieval is not enough | Query Decomposition, Iterative RAG | KG-RAG, Agentic RAG |
| Hallucinations when nothing is found | No relevance check | CRAG (rejection or "I don't know") | Self-RAG, score thresholds |
| Cost or latency too high for simple questions | Uniform pipeline | Adaptive-RAG (routing) | Semantic cache, CAG |
| Scanned PDFs, diagrams, tables | Poorly extracted text | Layout-aware (Docling) + OCR | ColPali / ColQwen |
| Code: "who calls this function?" | Relationships are not in the text | Code graph (SCIP) + Agentic RAG | Exact search + file reading |
| Dialogue: follow-up questions misunderstood | Non-standalone query | Conversational RAG (condensation) | — |
| Leakage between users | ACLs applied after the fact | ACL filtering **inside** retrieval | Separate collections |

```mermaid
flowchart TD
    Q["New RAG need"] --> D{"Corpus type?"}
    D -- "Source code" --> CODE["Code RAG:<br/>symbols + exact + BM25 + dense<br/>+ graph + Agentic via MCP"]
    D -- "Text documents" --> T{"Global synthesis questions?"}
    D -- "Scans, diagrams, visual PDFs" --> MM["Layout + OCR<br/>then ColPali if insufficient"]
    T -- "Yes" --> G["GraphRAG / RAPTOR<br/>on top of the hybrid pipeline"]
    T -- "No" --> H["Hybrid + reranker<br/>+ Contextual Retrieval"]
    H --> R{"Incomplete or noisy corpus?"}
    R -- "Yes" --> C["Add CRAG or relevance thresholds"]
    R -- "No" --> V{"Multi-hop questions?"}
    V -- "Yes" --> A["Decomposition / Iterative / Agentic"]
    V -- "No" --> F["Advanced RAG pipeline is sufficient"]
    G --> H
    MM --> H
```
*Figure: simplified decision tree for choosing an architecture.*

## Reference architectures

Each of the seven architectures below is a **starting point** to validate through evaluation, not a prescription.

### Simple document RAG

**Use case.** Homogeneous document base (procedures, FAQ), low volume, CPU hardware.

**Components.**
- Docling for ingestion;
- structural chunking (headings) with overlap;
- BM25 (SQLite FTS5 or Tantivy) and lightweight embeddings;
- RRF fusion;
- quantized local LLM (llama.cpp);
- mandatory citations.

This is the level of the reference implementation provided, extended with embeddings.

```mermaid
flowchart LR
    D["Documents"] --> P["Docling"] --> C["Chunks + metadata"]
    C --> B[("BM25")]
    C --> E[("Vectors")]
    Q["Question"] --> B & E --> F["RRF"] --> L["Local LLM"] --> R["Cited answer"]
```
*Figure: "simple document RAG" reference architecture.*

### Advanced technical RAG

**Use case.** Large technical documentation (standards, manuals, reports).

**Additions to the previous architecture.**
- *Contextual Retrieval* at indexing time;
- cross-encoder reranker;
- Parent-Document to reconstruct the context;
- conversational query rewriting;
- relevance thresholds with refusal to answer (simplified CRAG, without web search).

### Source code RAG

**Use case.** Multi-language software repositories, the Linux kernel, vulnerability research.

**Components.**
- per-symbol chunking (Tree-sitter);
- cross-reference index (SCIP) loaded into a graph;
- exact trigram search (Zoekt or SQLite trigram);
- BM25 on split identifiers;
- code embeddings;
- caller/callee expansion;
- tools exposed through **MCP** to a coding agent (Agentic RAG);
- `file:line` citations.

```mermaid
flowchart LR
    G["Git repositories"] --> TS["Tree-sitter:<br/>symbols, chunks"]
    G --> SC["SCIP indexers:<br/>references"]
    G --> TR["Trigram index"]
    TS --> V[("Vectors + BM25")]
    SC --> GR[("Code graph")]
    TR --> EX[("Exact / regex")]
    AG["CLI agent<br/>OpenCode, Claude Code…"] -- MCP --> S["MCP server"]
    S --> V & GR & EX
```
*Figure: "source code RAG" reference architecture.*

### Multimodal RAG

**Use case.** Scanned PDFs, plans, presentations, audio and video recordings.

**Components.**
- layout analysis and OCR (Docling + Tesseract or PaddleOCR);
- ColPali/ColQwen visual index for figure-heavy pages;
- timestamped transcription (faster-whisper);
- fusion of text and visual results;
- optional local vision LLM to read the selected pages.

### GraphRAG

**Use case.** Narrative or analytical corpora where questions concern themes, actors, and their relationships.

**Components.**
- entity and relationship extraction (LLM, or NLP for LazyGraphRAG);
- community detection;
- hierarchical summaries;
- local search (entity neighborhood) and global search (map-reduce over the summaries), in addition to the hybrid pipeline.

**Prerequisite.** Budget for LLM-based indexing.

### Agentic RAG

**Use case.** Open-ended, multi-source investigations with tools (search, file reading, SQL query, graph).

**Components.**
- an LLM that is reliable at tool calling;
- read-only tools exposed through MCP;
- ReAct loop with an iteration budget;
- logging of every tool call;
- human approval for any action with side effects.

### Full hybrid RAG (platform target)

A modular combination of the previous building blocks, selected through **adaptive routing**:
- simple questions go through the Advanced pipeline (hybrid + reranker);
- code questions go through the code tools and the graph;
- synthesis questions go through GraphRAG or RAPTOR;
- questions without a reliable answer receive an explicit refusal.

Every answer carries its citations and an OpenTelemetry trace.

```mermaid
flowchart TB
    Q["Query + identity"] --> ACL["Access control"] --> RT{"Adaptive router"}
    RT -- "simple" --> ADV["Hybrid + rerank"]
    RT -- "code" --> CODE["Symbols, exact, code graph"]
    RT -- "synthesis" --> GR["GraphRAG / RAPTOR"]
    RT -- "multi-hop" --> AG["Agentic loop"]
    ADV & CODE & GR & AG --> EV{"Relevance evaluator"}
    EV -- "sufficient" --> GEN["Cited generation"]
    EV -- "insufficient" --> NO["Explicit refusal / rephrasing"]
    GEN --> OBS["Traces, metrics, audit"]
```
*Figure: "full hybrid RAG" target architecture of the platform.*
