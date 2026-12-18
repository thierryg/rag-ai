# Phase 1 — State of the art and comparison of existing solutions

| Field | Value |
|---|---|
| Project | Local RAG Platform |
| Document | `docs/research/01-STATE_OF_THE_ART.md` |
| Phase | 1 — Research and state of the art |
| Research date | 2026-12-18 |
| Status | Working draft, to be reviewed before phase 2 |
| Verified data | `docs/research/SURVEY_MATRIX.md` (generated), `docs/research/data/survey.json` |
| Verification script | `tools/research/survey.py`, inventory `tools/research/projects.toml` |

---

## 0. Method and level of evidence

### 0.1 Principle

The requirements specification forbids developing any component when an existing project meets the need, and requires that every version or release statement be verified at the research date. Phase 1 therefore separates two kinds of information:

1. **Automatically verifiable facts**: declared SPDX license, latest release or tag, latest PyPI version, date of the last push, repository archiving, renaming. They are collected by `tools/research/survey.py` from the GitHub API, the GitHub release Atom feeds, and the PyPI JSON API, with a timestamp per entry. **This document copies no version number**: the generated matrix is authoritative and can be regenerated at any time.
2. **Architecture and design facts**: algorithms, execution model, protocols, limitations. They come from the official documentation, the source code, or the original publications, cited in §14.

### 0.2 Confidence markers

| Marker | Meaning |
|---|---|
| **[V]** | Verified on 2026-12-18 in a primary source (README, LICENSE, or code of the official repository) |
| **[M]** | Provided by the generated matrix (`SURVEY_MATRIX.md`) |
| **[D]** | Official documentation or cited publication, not re-verified line by line during this phase |
| **[TO VERIFY]** | Plausible but unconfirmed information: validate it before any decision that depends on it |

### 0.3 What this phase does not do

- **No performance benchmark has been run yet.** The orders of magnitude below are qualitative. The requirements specification asks for a performance comparison: that requires the target hardware and a test bench, planned for phase 5 (`tools/benchmark.py`). For this reason, this document puts forward no throughput or latency figures.
- The model catalog (§9 of the requirements specification) is covered in a separate phase 2 document, with its own Hugging Face collector.

---

## 1. Executive summary

### 1.1 Preliminary choices

These recommendations are inputs to phase 2 (architecture and ADRs). They are not decisions yet.

| Layer | Primary choice | Supported alternative(s) | Short rationale |
|---|---|---|---|
| LLM inference, NVIDIA/AMD GPU, multi-user | **vLLM** | SGLang | Continuous batching, PagedAttention, tensor parallelism, native Prometheus metrics, OpenAI-compatible API |
| LLM inference on CPU, ARM64, consumer Intel/AMD, hybrid | **llama.cpp (`llama-server`)** | Ollama (Developer profile) | C/C++ binary with no Python dependency, quantized GGUF, CUDA/ROCm/Vulkan/SYCL/Metal backends, OpenAI **and** Anthropic endpoints **[V]** |
| Embeddings and reranking | **Text Embeddings Inference (TEI)** | Infinity, in-process sentence-transformers | Dedicated Rust server; embeddings, sparse, and rerankers behind a single API |
| RAG orchestration | **Thin in-house core + Haystack 2.x** | LlamaIndex | Explicit, typed pipelines. The domain model (Document, Chunk, Citation, ACL) stays ours, so the framework remains replaceable |
| Agentic loops (CRAG, Self-RAG) | Haystack Agent | LangGraph (optional) | Avoids a second orchestration framework until one is needed |
| Vector database | **Qdrant** | pgvector, Milvus (large scale) | Payload filtering during HNSW search (essential for ACLs), sparse vectors, native RRF fusion, snapshots |
| Lexical search for documents | **Tantivy** (embedded) | OpenSearch (Enterprise profile), PostgreSQL FTS | BM25 in Rust without a JVM, file-based index per collection |
| Lexical search for code (exact, regex) | **Zoekt** | On-the-fly ripgrep | Trigram index designed for code, regex search |
| System of record (metadata, ACLs, jobs, audit) | **PostgreSQL** | — | Transactions, constraints, proven backup |
| Code graph and knowledge graph | **Relational PostgreSQL** (edges + recursive CTEs) | Apache AGE, Neo4j | No additional database at first. Kùzu is archived **[V]** |
| Document parsing | **Docling** | Apache Tika (legacy formats), headless LibreOffice (conversion) | Layout, tables, page and bbox provenance for citations, MIT license |
| OCR | **Tesseract** (via Docling) | PaddleOCR (GPU profile), RapidOCR | Apache-2.0, CPU, mature. Surya and Marker excluded by default (weights license **[V]**) |
| Audio / video | **faster-whisper** | whisper.cpp | Timestamped, and therefore citable, transcription. FFmpeg for extraction |
| Syntactic code analysis | **Tree-sitter** | Universal Ctags (languages not covered) | Incremental multi-language AST, per-symbol chunking |
| Semantic code analysis | **SCIP indexers** (scip-clang, scip-python, scip-typescript, scip-java, scip-go, `rust-analyzer scip`) | On-demand LSP | Precise cross-references, computed offline |
| Code security | **Semgrep CE** | Joern (CPG) | Multi-language rules. Joern for in-depth CFG/DFG analysis |
| Monitoring | **Prometheus + node_exporter + Grafana + Loki + Alloy** | VictoriaMetrics | De facto standard. Promtail replaced by Alloy |
| GPU | DCGM Exporter (NVIDIA), AMD Device Metrics Exporter, Intel XPU Manager | — | Official vendor exporters |
| Traces | OpenTelemetry SDK + Collector | — | End-to-end tracing of a RAG request |
| Evaluation | RAGAS + in-house IR metrics (MRR, nDCG) | DeepEval, Arize Phoenix | Phoenix can be self-hosted for trace inspection |
| Client access | OpenAI-compatible API + **MCP server** | Anthropic-compatible gateway (for Claude Code) | See §10 |
| Installer CLI | **Typer + Rich** | Textual (optional TUI) | No in-house CLI framework |

### 1.2 Components to develop, for lack of a satisfactory existing solution

Specific development justified after study:

1. **Domain core**: the Document/Chunk/Symbol/Citation/ACL model, interfaces (ports), and adapters to the components above.
2. **Code RAG pipeline**: Tree-sitter symbol extraction, SCIP import into the PostgreSQL graph, per-symbol chunking, and the `search_symbols` and `get_source_lines` tools. No maintained open-source project combines all three **[TO VERIFY in phase 2: re-evaluate recent "code graph RAG" projects]**.
3. **Access control at retrieval time**: propagation of ACLs down to the Qdrant, Tantivy, and Zoekt filters.
4. **Prometheus exporter for business RAG metrics** (§12.6 of the requirements specification) and an **Ollama exporter**, since Ollama does not expose native Prometheus metrics **[TO VERIFY]**.
5. **Multi-distribution installer, hardware detection, and sizing calculator.**
6. **MCP server** exposing the document base, built on the official MCP SDK.
7. **Model catalog collector** (Hugging Face Hub API, ModelScope).

### 1.3 Major identified risks

| Risk | Impact | Mitigation |
|---|---|---|
| Restrictive licenses (AGPL, SSPL, modified OpenRAIL-M weights, Dify terms, CodeQL) | Blocking for commercial or multi-tenant use | License register (§11), components excluded by default |
| Project maintenance (TGI, Kùzu, stack-graphs, and Roo Code archived; Promtail replaced) | Technical debt | Activity matrix regenerated in CI, interchangeable adapters |
| API churn in RAG frameworks (LangChain, LlamaIndex) | Frequent rewrites | The domain never depends directly on the framework |
| Data leakage through a cloud client (Claude Code, Cursor) | Breach of data sovereignty | MCP mode documented as outbound, can be disabled by policy (§10) |
| Prompt injection through indexed documents | Hijacking of answers or tools | Retrieved content flagged as untrusted, read-only MCP tools |

---

## 2. LLM inference engines (requirements specification §3.1)

### 2.1 Comparison table

| Criterion | Ollama | llama.cpp | vLLM | SGLang | HF TGI | LocalAI | MLX / MLX-LM |
|---|---|---|---|---|---|---|---|
| Main language | Go (+ C/C++ engines) | C/C++ | Python + CUDA/Triton | Python + CUDA/Triton | Rust + Python | Go | C++/Python |
| Weight format | GGUF (+ imported formats) | GGUF | HF safetensors, AWQ, GPTQ, FP8… | HF safetensors, AWQ, GPTQ, FP8… | HF safetensors | Depends on backend | MLX (safetensors) |
| OpenAI-compatible API | Yes | Yes (`llama-server`) | Yes | Yes | Yes (Messages API) | Yes | Via `mlx_lm.server` |
| Anthropic Messages API | Yes (subset) **[V]** | Yes, `/v1/messages` **[V]** | **[TO VERIFY]** | **[TO VERIFY]** | Not known | **[TO VERIFY]** | No |
| Continuous batching | Limited (parallel slots) | Yes (parallel slots) | Yes (core design) | Yes | Yes | Depends on backend | Not server-oriented |
| KV cache management | Managed by the engine | Per-slot cache, KV quantization possible | **PagedAttention** [8], prefix caching | **RadixAttention** [9], prefix reuse | Paged attention | Depends on backend | Simple |
| Tensor parallelism / multi-GPU | Layer splitting | Split by layer or row | TP, PP, expert parallelism | TP, DP, EP | TP | Depends on backend | No |
| CPU-only | Yes | **Excellent** (AVX2/AVX-512, ARM NEON) | Possible, not a priority | Not a priority | No | Yes | Apple only |
| AMD / Intel GPU | ROCm, Vulkan | ROCm/HIP, Vulkan, SYCL | Official ROCm, Intel XPU | ROCm | Partial | Depends on backend | — |
| Structured outputs | JSON schema | GBNF grammars, JSON schema | Guided decoding (xgrammar, outlines) | Native constraints (xgrammar) | Grammars | Yes | Limited |
| Tool / function calling | Yes (model-dependent) | Yes (Jinja templates) | Yes (parsers per model family) | Yes | Yes | Yes | Partial |
| Prometheus metrics | Not native **[TO VERIFY]** | `--metrics` | Native | Native | Native | **[TO VERIFY]** | No |
| License | MIT | MIT | Apache-2.0 | Apache-2.0 | Apache-2.0 | MIT | MIT |
| Status | Active **[M]** | Active **[M]** | Active **[M]** | Active **[M]** | **Archived** (after entering maintenance) **[M][V]** | **[M]** | Active **[M]** |

### 2.2 Analysis

**vLLM** introduced PagedAttention [8]: the KV cache is split into fixed-size blocks, allocated on demand like virtual memory pages. Fragmentation disappears, which allows many more concurrent sequences on the same GPU. Combined with continuous batching (requests enter and leave the batch at each decoding iteration), it is the reference for serving **multiple users** on GPU. The trade-offs: a strong dependency on PyTorch and CUDA/ROCm, long startup time (compilation, CUDA graph capture), preallocated GPU memory (`--gpu-memory-utilization`), and CPU support that is not a priority.

**SGLang** [9] brings RadixAttention, a radix tree of prefixes that maximizes KV cache reuse across requests that share a prefix. This is highly relevant for RAG, where the system prompt and the citation instructions are identical from one request to the next. Performance comparable to vLLM, smaller community. **A first-rank alternative**, to be decided by benchmark in phase 5.

**llama.cpp** is the only engine that covers the full hardware matrix of the requirements specification (x86_64, ARM64, NVIDIA, AMD, Intel, CPU-only, hybrid CPU/GPU through partial layer offloading with `-ngl`) with a single binary and no Python. The GGUF format embeds the tokenizer, the chat template, and the quantization (Q4_K_M, Q5_K_M, Q8_0, IQ…). `llama-server` exposes `/v1/chat/completions`, `/v1/embeddings`, `/v1/rerank` (depending on the model), and `/v1/messages` (Anthropic API) **[V]**. Limitation: lower multi-user throughput than vLLM on high-end GPUs.

**Ollama** offers the best ergonomics (model registry, `ollama pull`, automatic VRAM management, unloading when idle) and now exposes a subset of the Anthropic Messages API, documented for Claude Code **[V]**. Limitations for production: reduced fine-grained control (batching, GPU placement), no native Prometheus metrics, its own registry (models pulled from `ollama.com` by default). Selected for the **Developer profile** only. The remote registry will have to be disabled or replaced by a local mirror in sovereign mode.

**Hugging Face TGI**: the official README announced the move to *maintenance mode* **[V]**, and the GitHub repository is now **archived** (read-only) according to the matrix **[M]**. **Excluded** from any new deployment.

**LocalAI** aggregates several backends (llama.cpp, whisper, diffusers…) behind an OpenAI API. Useful as an all-in-one entry point, but it adds a layer of indirection that hides the settings of the underlying engines. Not selected: the multi-engine abstraction is part of our own design.

**MLX** is outside the GNU/Linux scope (Apple Silicon). It is mentioned for macOS development workstations only.

### 2.3 Recommendation

An internal `LLMBackend` interface that speaks the OpenAI-compatible protocol (chat, SSE streaming, tools, `response_format`), with **vLLM**, **SGLang**, **llama.cpp**, and **Ollama** adapters. The installation profile selects the engine based on hardware detection:

```mermaid
flowchart TD
    A["Hardware detection"] --> B{"Datacenter NVIDIA/AMD GPU<br/>with enough VRAM?"}
    B -- yes --> C{"Multi-user<br/>or high throughput?"}
    C -- yes --> D["vLLM<br/>alternative: SGLang"]
    C -- no --> E["llama.cpp<br/>full GPU"]
    B -- no --> F{"Consumer GPU,<br/>Intel, or partial VRAM?"}
    F -- yes --> G["llama.cpp<br/>partial offload -ngl, Vulkan/SYCL/ROCm"]
    F -- no --> H["llama.cpp CPU<br/>GGUF Q4_K_M / Q5_K_M"]
    I["Developer profile"] --> J["Ollama"]
```

---

## 3. Embedding and reranking servers

The requirements specification requires the LLM, the embedding model, and the reranker to be separate.

| Criterion | Text Embeddings Inference | Infinity | sentence-transformers (in-process) | llama.cpp (`--embedding`, `--reranking`) |
|---|---|---|---|---|
| Language | Rust (candle, ONNX, Flash Attention) | Python (PyTorch, ONNX, CTranslate2) | Python | C/C++ |
| Dense embeddings | Yes | Yes | Yes | Yes (GGUF) |
| Sparse (SPLADE) | Yes | **[TO VERIFY]** | Yes (SparseEncoder) | No |
| Rerankers (cross-encoder) | Yes | Yes | Yes (CrossEncoder) | Yes (model-dependent) |
| Dynamic batching | Yes | Yes | Manual | Yes |
| CPU / GPU | Separate CPU and GPU images | Both | Both | Both |
| License | Apache-2.0 **[M]** | MIT **[M]** | Apache-2.0 **[M]** | MIT |

**Recommendation**: TEI as a systemd service or container for the GPU profiles, and in-process sentence-transformers for the Minimal and CI profiles. The candidate models (BGE-M3 [14], multilingual-E5, Qwen3-Embedding, Jina, Nomic, Snowflake Arctic Embed, BGE rerankers) are studied in phase 2 in the catalog. Each one must be checked for its license (some Jina variants are CC-BY-NC) and its quality in French (MTEB-French, MMTEB).

---

## 4. RAG frameworks (requirements specification §3.2)

### 4.1 Typology

The projects studied fall into three different categories, which must not be compared as equivalents:

1. **Orchestration libraries**: Haystack, LlamaIndex, LangChain, LangGraph, txtai, DSPy.
2. **Complete RAG applications**, with a web interface, user management, and ingestion: RAGFlow, Kotaemon, Dify, AnythingLLM.
3. **Specialized indexing methods**: GraphRAG, LightRAG, ColBERT/RAGatouille, ColPali.

### 4.2 Orchestration libraries

| Criterion | Haystack 2.x | LlamaIndex | LangChain | LangGraph | txtai | DSPy |
|---|---|---|---|---|---|---|
| Execution model | DAG of typed components (declared inputs/outputs), loops allowed | Indexes, retrievers, query engines, event-driven workflows | LCEL chains (Runnable) | State graph with cycles, checkpoints, human-in-the-loop | Pipelines + built-in embedding database | Declarative programs (signatures) whose prompts are **optimized** |
| Serialization | YAML pipelines | Partial | Partial | Checkpointers (SQLite, Postgres) | YAML | Compiled programs |
| Connectors | Many (Qdrant, OpenSearch, pgvector, Weaviate, TEI, Ollama, vLLM, Docling…) | The most (LlamaHub) | Very many | Via LangChain | Moderate | Few (not a goal) |
| API stability | Good since 2.0 | Medium | Historically poor, better since 1.0 **[TO VERIFY]** | Good | Good | Medium |
| Agentic | Agent component, tool calling | Agents, workflows | Agents (delegated to LangGraph) | **Reference** | Agents | ReAct modules |
| Observability | OpenTelemetry tracing | Callbacks, OTel | LangSmith (cloud) or OTel | Same | Basic | MLflow |
| License | Apache-2.0 | MIT | MIT | MIT | Apache-2.0 | MIT |

**Analysis.** Haystack 2.x favors explicit components with typed inputs and outputs, assembled into a serializable graph. This matches the interchangeability requirement: changing the vector database amounts to changing a `DocumentStore`/`Retriever` component. LlamaIndex has the broadest connector catalog, but its abstractions (Index, Node, ServiceContext, then Settings) have changed often. LangChain has the largest community but a history of API breaks, and its reference observability tool (LangSmith) is a cloud service. LangGraph is the best fit for stateful agentic loops (CRAG, Self-RAG), but it adds a second paradigm. DSPy does not replace a RAG framework: it is a prompt and program optimizer, of interest during the evaluation phase for tuning query rewriting.

**Proposed decision.** The **domain and the interfaces belong to the project** (Ports & Adapters). Haystack serves as the default pipeline implementation. No Haystack type crosses the domain boundary, so a LlamaIndex adapter or a pure Python pipeline remains possible. LangGraph is added only if an agentic use case exceeds what Haystack loops allow (a criterion to be made objective in phase 2).

### 4.3 Complete RAG applications

| Application | Strengths | Limitations for this project | License |
|---|---|---|---|
| RAGFlow | Advanced document parsing (DeepDoc: layout, tables), template-based chunking, built-in GraphRAG | Heavy stack (Elasticsearch or Infinity, MySQL, MinIO, Redis), little Code RAG, deep customization is difficult | Apache-2.0 **[M]** |
| Dify | Visual workflow and agent builder, multi-model | **Modified Apache-2.0 license: operating a multi-tenant service is forbidden without written authorization, and the frontend logo and copyright must be kept** **[V]** | Modified Apache-2.0 |
| AnythingLLM | Simple installation, desktop and server, multi-user | Designed for end users; no structural code indexing | MIT **[M]** |
| Kotaemon | Polished Gradio interface, highlighted citations in PDFs, optional GraphRAG | Smaller community; activity to monitor **[M]** | Apache-2.0 **[M]** |

**Proposed decision.** None of these applications meets the priority requirement of the requirements specification (§7, structural Code RAG), nor retrieval-time access control with strict per-user data separation. They serve as **functional references** and as **evaluation baselines**: same corpus, same question set. RAGFlow is the most relevant one for comparing document parsing quality.

### 4.4 Specialized indexing methods

| Project | Principle | Cost | Selected use |
|---|---|---|---|
| Microsoft GraphRAG [10] | LLM extraction of entities and relations, community detection (Leiden), hierarchical summaries; *local* or *global* search. The *fast* / LazyGraphRAG mode replaces LLM extraction with NLP | **Very expensive indexing** in LLM calls (standard mode) | GraphRAG profile, document corpora of controlled size |
| LightRAG [11] | Entity-relation graph + dual-level retrieval (low/high-level), incremental insertion | Lower than GraphRAG, but still LLM-dependent at indexing | Lighter GraphRAG alternative |
| ColBERT / RAGatouille [6][7] (RAGatouille inactive since May 2025 **[M]**) | *Late interaction*: one vector per token, MaxSim score | Large index (multi-vector), compressed in v2 (PLAID) | Reranking or second-pass retrieval, to be evaluated |
| ColPali [12] | Multi-vector embeddings of page images through a VLM (PaliGemma), without OCR | GPU required, large index | Multimodal profile: visually rich documents |

An important point for **Code RAG**: the code graph must **not** be extracted by an LLM. It is determined by static analysis (Tree-sitter, SCIP), which is exact, reproducible, and free in terms of inference. GraphRAG and LightRAG apply only to natural-language corpora.

---

## 5. Vector databases (requirements specification §3.3)

### 5.1 Algorithmic background

- **HNSW** [3]: hierarchical navigable small-world proximity graph. Search with empirically logarithmic complexity, excellent recall. Expensive in RAM, which must hold the graph and usually the vectors. Parameters `M` and `ef_construction` at build time, `ef` at search time.
- **IVF** (Inverted File): k-means partitioning into `nlist` cells; only `nprobe` cells are explored. Fast build, recall sensitive to `nprobe`.
- **Product Quantization** [4]: each vector is split into `m` subvectors quantized over 256 centroids, that is, 1 byte per subvector. Compression of 8 to 64×, at the price of a precision loss compensated by re-scoring on the original vectors.
- **DiskANN** [5]: a Vamana graph stored on SSD, with PQ-compressed vectors in RAM. Enables billion-vector indexes on a single machine.
- **Filtering**: with naive *pre-filtering*, HNSW loses connectivity when the filter is very selective. With *post-filtering*, too few results are returned. Modern engines filter **during** graph traversal. For this project the point is **critical**, because the ACL filter is applied to every query.

### 5.2 Comparison table

| Criterion | Qdrant | Milvus | Weaviate | ChromaDB | FAISS | LanceDB | pgvector | Vespa |
|---|---|---|---|---|---|---|---|---|
| Nature | Server | Distributed server | Server | Embedded / server | **Library** | Embedded (Lance format) | PostgreSQL extension | Server platform |
| Language | Rust | Go + C++ | Go | Rust + Python | C++ (+CUDA) | Rust | C | Java + C++ |
| Index | HNSW, scalar/binary/PQ quantization, on-disk | HNSW, IVF_*, DiskANN, GPU (CAGRA) | HNSW, flat, dynamic | HNSW | Flat, IVF, PQ, HNSW, GPU | IVF_PQ, HNSW (sub-index) | HNSW, IVFFlat | HNSW + tensor indexes |
| Filtering during search | **Yes (payload index)** | Yes | Yes | Basic | No (left to the caller) | Yes (prefilter) | `WHERE` clause (HNSW iterations to tune) | **Yes (native)** |
| Sparse / hybrid | Sparse vectors, native **RRF/DBSF fusion** | Sparse + native BM25, hybrid search | **Native BM25 + vector** | Limited | No | FTS (Tantivy) + vector | With `tsvector` (no native BM25) | **The most complete** (BM25, WAND, tensors) |
| Multi-vector (ColBERT) | Yes | Yes | Yes | No | No | Yes | No | Yes |
| Multi-tenant | Partitioned payload, *tiered multitenancy* | Partitions, databases | **Native multi-tenancy** | Collections | — | Tables | PostgreSQL schemas / RLS | Yes |
| Distribution | Sharding + Raft replication | Separate components (coordinators, nodes, object storage) | Sharding + replication | Limited | No | Object storage | PostgreSQL replication | Yes |
| Backup | **Snapshots** per collection / full | milvus-backup tool | Backup modules | File copy | Index serialization | Format versioning | **pg_dump / PITR** | Vespa tools |
| Operational footprint | Low (a single binary) | **High** (etcd, object storage, message queue depending on version) | Medium | Very low | None | Very low | None if PostgreSQL is already present | **High** (JVM) |
| License | Apache-2.0 | Apache-2.0 | BSD-3-Clause | Apache-2.0 | MIT | Apache-2.0 | PostgreSQL | Apache-2.0 |

### 5.3 Recommendation

- **Qdrant by default**. A single Rust binary, payload filtering built into HNSW traversal (and therefore compatible with ACLs), dense + sparse + multi-vector vectors in the same collection, a Query API with RRF fusion, snapshots for consistent backups, and native Prometheus metrics.
- **pgvector as an alternative** for small deployments (Minimal profile). Major advantage: vectors, metadata, and ACLs in **a single transaction** and a single backup.
- **Milvus** only beyond the capacity of a Qdrant node (hundreds of millions of vectors), justified by benchmark.
- **FAISS** serves as the reference library for evaluation tests. It is not a storage layer.
- **Chroma** is ruled out: filtering and operations (backup, replication) are insufficient for industrial use.

---

## 6. Full-text search (requirements specification §3.4)

### 6.1 Background

- **Inverted index**: term → list of postings (document, positions, frequencies). Delta + varint or bit-packing compression, traversal accelerated by skip lists, WAND / Block-Max WAND for the top-k.
- **TF-IDF**: `w(t,d) = tf(t,d) · log(N / df(t))`. No frequency saturation, no satisfactory length normalization.
- **BM25** [2]: `score(d,q) = Σ IDF(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))`, usually with `k1 ∈ [1.2, 2.0]` and `b = 0.75`. The saturation of `tf` and the length normalization make it the lexical reference. In RAG it complements embeddings on **rare and exact terms**: identifiers, error codes, symbol names, CVE numbers.

### 6.2 Comparison table

| Criterion | Elasticsearch | OpenSearch | Apache Solr | PostgreSQL FTS | SQLite FTS5 | Tantivy | Zoekt |
|---|---|---|---|---|---|---|---|
| Nature | JVM server | JVM server | JVM server | Built into the DBMS | Built into an embedded DBMS | **Rust library** (Python: `tantivy-py`) | Go server specialized for code |
| Engine | Lucene | Lucene | Lucene | `tsvector`, GIN | SQLite inverted index | Inspired by Lucene | **Trigrams** |
| Scoring | BM25 | BM25 | BM25 | `ts_rank` (**not BM25**) | **BM25** (`bm25()`) | BM25 | Custom score (symbols, positions) |
| Vectors | Yes (HNSW) | Yes (k-NN) | Yes (HNSW) | Via pgvector | No | No | No |
| Regex | Limited | Limited | Limited | `~` operator, unindexed (except with `pg_trgm`) | No | Limited | **Yes, accelerated** |
| Footprint | High | High | High | None (PG present) | None | **Very low** | Low |
| License | **AGPLv3 / SSPL / ELv2 (user's choice)** | Apache-2.0 | Apache-2.0 | PostgreSQL | Public domain | MIT | Apache-2.0 |

ParadeDB `pg_search` adds true BM25 (based on Tantivy) to PostgreSQL, under the **AGPL-3.0** license **[M, to be confirmed]**. Avoid it if the platform must be redistributed under a permissive license.

### 6.3 Recommendation

- **Embedded Tantivy** for document lexical search in the standard profiles: no JVM, a file-based index per collection, BM25.
- **Zoekt** for exact and regex search in code: it is Sourcegraph's code search engine, released under Apache-2.0. It answers questions such as "find all references to this API across several repositories".
- **OpenSearch adapter** for the Full Enterprise profile, when a cluster already exists or the data volume requires it.
- Elasticsearch is ruled out in favor of OpenSearch (Apache-2.0 license, compatible API for the relevant scope).
- Qdrant sparse vectors (BM25 or SPLADE) offer a hybrid path **without** a separate lexical engine. Both approaches will be compared in phase 5 (BEIR + code corpus).

---

## 7. Document processing (requirements specification §3.5)

### 7.1 Comparison table

| Tool | Formats | Structure preserved | OCR | License | Note |
|---|---|---|---|---|---|
| **Docling** [13] | PDF, DOCX, PPTX, XLSX, HTML, Markdown, AsciiDoc, images, audio (ASR), CSV… | **Yes**: layout, reading order, tables (TableFormer), headings, lists, formulas, code; page + bbox provenance | Interchangeable engines (EasyOCR, Tesseract, RapidOCR…) | MIT | `DoclingDocument` pivot format (JSON), built-in hierarchical chunkers |
| Apache Tika | More than a thousand MIME types (DOC, PPT, XLS, RTF, EPUB, ODF, email, archives…) | Low (text + XHTML metadata) | Via Tesseract | Apache-2.0 | **Universal fallback** and MIME detection; JVM server |
| Unstructured | Very broad | Medium (typed elements) | Tesseract, layout models | Apache-2.0 | Heavy dependencies; advanced features in the commercial offering |
| Marker | PDF, images, DOCX, PPTX, EPUB… → Markdown/JSON | Good | Surya | **Apache-2.0 code, weights under a modified OpenRAIL-M license** (free for research, personal use, and organizations with < $5M in funding or revenue) **[V]** | **Excluded by default** (license) |
| PyMuPDF | PDF, XPS, EPUB | Text, blocks, images, tables | Via Tesseract | **AGPL-3.0** or commercial | Very fast, but restrictive license → prefer pypdfium2 |
| pdfplumber | PDF | Positioned characters, **table extraction** | No | MIT | Diagnostic and fallback tool for tables |
| Apache POI | Binary Office formats and OOXML (Java) | Good | — | Apache-2.0 | Used indirectly by Tika |
| Pandoc | Markdown, RST, LaTeX, DOCX, ODT, EPUB, HTML… | **Excellent for text formats** (Pandoc AST) | — | GPL-2.0+ | Called as an external binary (no linking) |
| Headless LibreOffice | DOC, XLS, PPT, RTF, ODF → OOXML/PDF | Conversion | — | MPL-2.0 | Normalizes legacy formats before Docling; must be sandboxed |
| Tesseract | Images | Lines and words (hOCR, TSV) | **Yes**, more than 100 languages | Apache-2.0 | CPU, mature, weak on complex layouts |
| PaddleOCR | Images, PDF | Layout + tables (PP-Structure) | Yes, very good accuracy | Apache-2.0 | Depends on PaddlePaddle; best on NVIDIA GPUs |
| Surya | Images, PDF | Layout, reading order, tables | Yes, 90+ languages | Permissive code, **weights under a restricted license, like Marker** **[V]** | **Excluded by default** |
| faster-whisper / whisper.cpp | Audio (and video via FFmpeg) | Timestamped segments | ASR | MIT | Timestamps serve as citations |

### 7.2 Selected strategy

```mermaid
flowchart LR
    F["File"] --> M["MIME detection<br/>libmagic + Tika"]
    M -->|"PDF, DOCX, PPTX, XLSX, HTML, images"| D["Docling"]
    M -->|"DOC, XLS, PPT, RTF, ODF"| L["Headless LibreOffice<br/>sandboxed conversion"] --> D
    M -->|"EPUB, rare formats"| T["Apache Tika"]
    M -->|"MD, RST, LaTeX"| P["Pandoc → AST"]
    M -->|"Source code"| C["Code RAG pipeline<br/>Tree-sitter + SCIP"]
    M -->|"Audio / video"| W["FFmpeg → faster-whisper"]
    M -->|"CSV, TSV, JSON, YAML, TOML"| S["Native structured parsers"]
    D --> N["Normalized model<br/>Document / Section / Table / Figure + provenance"]
    L --> N
    T --> N
    P --> N
    C --> N
    W --> N
    S --> N
```

In line with the requirements specification, each connector will declare its **actual support level**, for example "text only" or "structure + tables + provenance". No format will be advertised as fully supported if only its text is extracted.

---

## 8. Code intelligence (requirements specification §3.6)

### 8.1 Comparison table

| Tool | Analysis level | Languages | Mode | License | Status / note |
|---|---|---|---|---|---|
| **Tree-sitter** | **Concrete AST**, pattern queries, `tags.scm` (approximate definitions and references) | More than 100 community grammars, of variable quality | Library, incremental, error-tolerant | MIT | Basis of per-symbol chunking |
| Universal Ctags | Symbol definitions (no references) | More than 150, including **Pascal/Delphi, Ada, Fortran, VHDL, Verilog** | Binary | GPL-2.0 | Complement for languages poorly covered by Tree-sitter; invoked as a subprocess |
| **SCIP** (repository transferred to the `scip-code` organization) **[M]** | **Precise cross-references** (definitions, references, implementations, hover documentation) | Via indexers: scip-clang, scip-java (Java/Scala/Kotlin), scip-python, scip-typescript, scip-go, scip-ruby, scip-dotnet, `rust-analyzer scip` | Offline index (Protobuf) | Apache-2.0 | Successor to LSIF |
| LSIF | Same, JSON-lines format | Legacy indexers | Offline | MIT | **Replaced by SCIP**; do not adopt |
| Sourcegraph | Complete platform | — | Server | — | **Code made private in 2024**; only a frozen public snapshot remains **[M]**. Zoekt and SCIP remain open |
| stack-graphs | Incremental name resolution | Python, JS/TS, Java (partial) | Rust library | MIT/Apache | **"no longer supported or updated by GitHub"** **[V]** → excluded |
| Semgrep CE | Syntactic and semantic patterns, intra-file taint | More than 30 | CLI | LGPL-2.1 (CE engine); **registry rules under a non-OSI license**, proprietary Pro engine | Vulnerability search; in-house rules or rules under a compatible license |
| Joern | **Code Property Graph** (AST + CFG + PDG) [16], Scala queries | C/C++, Java, JS, Python, Go, PHP, Kotlin, binaries (Ghidra)… | JVM server / CLI | Apache-2.0 | In-depth DFG/CFG analysis, expensive |
| CodeQL | Relational database of the code, QL queries, data flow | More than 10 | CLI | **MIT queries, but the CLI is under the "GitHub CodeQL Terms"**: use limited to academic research and open-source projects | **Excluded** for use on proprietary code, unless licensed through GitHub Advanced Security |
| clangd | Full C/C++ semantics (types, resolved macros) | C, C++, ObjC | LSP server; **requires `compile_commands.json`** | Apache-2.0 WITH LLVM-exception | Used indirectly through scip-clang |
| rust-analyzer | Rust semantics | Rust | LSP + `scip` | MIT/Apache-2.0 | Native SCIP indexing |
| gopls | Go semantics | Go | LSP | BSD-3 | scip-go for the offline index |
| Pyright / Jedi | Python type inference | Python | LSP / library | MIT | scip-python is based on Pyright |
| cscope | Symbols, calls, includes | C (lexical) | cscope database | BSD | Legacy; useful for the Linux kernel (`make cscope`) |

### 8.2 Conceptual distinctions

| Representation | Content | Source in the platform | Limitation |
|---|---|---|---|
| **AST** | Syntactic structure of a file | Tree-sitter | No cross-file name resolution |
| **Symbol table / xrefs** | Definition ↔ references, cross-file resolution | SCIP | Requires a build or a configured environment (C/C++: compilation flags) |
| **Call graph** | Caller → callee | SCIP (function references) + heuristics | Indirect calls (function pointers, virtual calls, reflection) over- or under-approximated |
| **CFG** | Basic blocks and branches of a function | Joern (security profile) | Intra-procedural; expensive at scale |
| **DFG / PDG** | Data and control dependencies | Joern | High cost; imprecise aliasing |

Consequence for §7 of the requirements specification: the **Code RAG** profile will combine

1. Tree-sitter, always, for per-symbol chunking and metadata (signature, lines, parent);
2. SCIP, when the project can be indexed, for an exact reference graph;
3. Ctags as a fallback for languages without a reliable Tree-sitter grammar;
4. Zoekt for exact search;
5. Joern and Semgrep on demand for security analysis.

The **Linux kernel** is a case study: `scripts/clang-tools/gen_compile_commands.py` produces the `compile_commands.json` that scip-clang needs. Macros and Kconfig-conditioned sections are exact only for **a given configuration**. Answers must state this.

---

## 9. Observability (requirements specification §3.7)

### 9.1 Coverage by existing tools

| Need (requirements specification §12) | Existing tool | Coverage | Specific development |
|---|---|---|---|
| CPU (cores, load, context switches, iowait, frequencies, throttling, temperatures, interrupts) | node_exporter (`cpu`, `cpufreq`, `stat`, `hwmon`, `thermal_zone`, `interrupts` collectors) | Complete | No |
| NUMA | node_exporter (`meminfo_numa`), PCP | Complete | No |
| RAM, swap, page faults, PSI (memory pressure), OOM kills | node_exporter (`meminfo`, `vmstat`, `pressure`) | Complete | No |
| Memory fragmentation | `/proc/buddyinfo` (node_exporter `buddyinfo` collector, disabled by default) | Partial | Enablement only |
| RSS/VSZ per service | process-exporter **[TO VERIFY: maintenance]** or cAdvisor (cgroups) | Complete | No |
| NVIDIA GPU | DCGM Exporter (NVML/DCGM): utilization, VRAM, temperature, power, clocks, throttling, memory bandwidth, processes | Complete | No |
| AMD GPU | AMD Device Metrics Exporter (AMD SMI) | Good **[M]** | No |
| Intel GPU | Intel XPU Manager (`xpumd`, Prometheus export) | Medium, depending on supported GPUs **[TO VERIFY]** | Possible Level Zero exporter if consumer GPUs are not covered |
| Disks, IOPS, latency, queue depth | node_exporter (`diskstats`) | Complete | No |
| SMART / NVMe health | smartctl_exporter | Complete | No |
| Filesystems, inodes | node_exporter (`filesystem`) | Complete | No |
| Network, errors, drops, TCP retransmissions | node_exporter (`netdev`, `netstat`) | Complete | No |
| Containers | cAdvisor | Complete | No |
| Inference engines | Native metrics from vLLM, SGLang, llama.cpp (`--metrics`), TEI, Qdrant | Good | **Ollama exporter** |
| **Business RAG metrics** (indexed documents, queues, retrieval / rerank / LLM latencies, TTFT, tokens/s, cache hits, relevance) | — | **None** | **Yes**: `prometheus_client` + OpenTelemetry instrumentation in the application |
| Logs | Loki + **Grafana Alloy** | Complete | No |
| Traces | OpenTelemetry Collector (+ Tempo or Jaeger) | Complete | Application instrumentation |

### 9.2 Tool choices

- **Prometheus** as the time-series database; **VictoriaMetrics** as a PromQL-compatible alternative for long retention (better compression).
- **Promtail**: Grafana announced its deprecation in favor of **Grafana Alloy** **[TO VERIFY: end-of-support date]**. Alloy will be used directly.
- **Netdata**: the agent is under GPL-3.0+, but **the interface (Netdata UI) falls under a separate non-free license** **[V]**. It is reserved for ad hoc diagnostics and is not part of the reference stack.
- **Glances, btop, nvtop, iotop-c, sysstat (sar), and PCP** are installed as an administration toolbox, with usage documentation. They are not part of the collection pipeline.

---

## 10. Clients, protocols, and gateways (preparation for §13–14)

### 10.1 Claude Code compatibility with local models

Claude Code speaks the **Anthropic Messages API** protocol. It can be pointed at another endpoint (variables `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL`) **[D, to be re-verified on the version studied in phase 2]**. An **OpenAI-compatible endpoint is not enough**. The options are:

| Option | Mechanism | Data | Status |
|---|---|---|---|
| A. Local model via a native Anthropic endpoint | `llama-server` (`/v1/messages`) **[V]** or Ollama (Anthropic subset) **[V]** | **Stay local** | Functional; quality limited by the local model (demanding agentic tool use) |
| B. Local model via a translation gateway | LiteLLM Proxy (Anthropic → OpenAI → vLLM) | Stay local | To be tested; depends on the fidelity of tool-calling translation |
| C. Claude model (cloud) + local MCP server | Claude Code queries the local RAG base through MCP | **Retrieved excerpts are sent to the cloud provider** | Outside sovereign mode; enable only by explicit policy |

The Claude Code features that depend on Anthropic services (account authentication, server-side features such as web search) will be inventoried in phase 2. Nothing untested may be asserted.

### 10.2 MCP

The **Model Context Protocol** [W9] defines a JSON-RPC 2.0 protocol between clients (LLM hosts) and servers that expose *tools*, *resources*, and *prompts*. It offers two standard transports: **stdio** (local process) and **Streamable HTTP** (which replaces the former HTTP+SSE transport), with OAuth 2.1-based authorization for the HTTP transport. The platform's MCP server will be built on the **official Python SDK**. It will expose only **read-only** tools (`search_documents`, `search_code`, `search_symbols`, `get_source_lines`…), filtered by the caller's identity.

### 10.3 Other clients

OpenCode (repository now `anomalyco/opencode`), Aider, Continue, Cline, OpenHands, Goose, and Zed accept OpenAI-compatible providers and, for the most part, MCP servers **[M for activity; configuration to be verified client by client in phase 2]**. Roo Code is **archived** **[M]** and no longer recommended. Cursor is excluded from sovereign mode: its main features go through its own servers **[TO VERIFY]**.

---

## 11. License register: points of attention

| Component | License | Constraint | Decision |
|---|---|---|---|
| Elasticsearch | AGPLv3 / SSPL / ELv2 | Network copyleft or non-OSI licenses | Replaced by OpenSearch |
| ParadeDB pg_search | AGPL-3.0 **[TO VERIFY]** | Network copyleft | Not selected |
| PyMuPDF | AGPL-3.0 / commercial | Network copyleft | Replaced by pypdfium2 / Docling |
| Marker, Surya | Apache-2.0 code / modified OpenRAIL-M weights | Commercial restriction on the weights **[V]** | Optional, disabled by default, warning at installation |
| Dify | Modified Apache-2.0 | Multi-tenant use forbidden without agreement, mandatory logo **[V]** | Not selected |
| CodeQL CLI | GitHub CodeQL Terms | Restricted use | Not selected |
| Semgrep registry rules | Semgrep Rules License | Non-OSI | In-house rules or rules under a compatible license |
| Netdata UI | Separate proprietary license | Non-free UI **[V]** | Outside the reference stack |
| Pandoc, Universal Ctags | GPL | No linking: invoked as a subprocess | Accepted |
| Models (LLMs, embeddings, rerankers) | Various (Apache-2.0, MIT, Llama/Gemma "community" licenses, CC-BY-NC…) | Case by case | Mandatory `license` field in the catalog, policy-based filtering |

License of the project itself: **to be decided in phase 2** (ADR). Apache-2.0 is compatible with all the selected components.

---

## 12. Preliminary target architecture

This diagram is the **input** to phase 2, which will detail it according to the ten requested views (physical, logical, network, storage, security…).

```mermaid
flowchart TB
    subgraph Clients
        CLI["CLI / Installer"]
        WEB["Web interface"]
        OAI["OpenAI-compatible clients<br/>OpenCode, Aider, Continue…"]
        MCPC["MCP clients"]
    end
    subgraph API["API Gateway (FastAPI)"]
        AUTH["AuthN / RBAC / ABAC<br/>audit, rate limiting"]
        REST["REST /api/v1 + SSE"]
        OAIEP[/v1/chat/completions/]
        MCPS["MCP server<br/>stdio + Streamable HTTP"]
    end
    subgraph Core["RAG orchestrator (domain + Haystack)"]
        QR["Query rewriting / decomposition"]
        HR["Hybrid retrieval + RRF"]
        RR["Reranking"]
        CB["Context builder + citations"]
    end
    subgraph Ingest["Ingestion (workers)"]
        DISC["Discovery / inotify / git"]
        PARSE["Docling, Tika, Pandoc, Whisper"]
        CODE["Tree-sitter, SCIP, Ctags"]
        CHUNK["Chunking"]
        EMB["Embeddings"]
    end
    subgraph Data
        PG[("PostgreSQL<br/>metadata, ACLs, graph, jobs, audit")]
        QD[("Qdrant<br/>dense + sparse")]
        TV[("Tantivy<br/>BM25")]
        ZK[("Zoekt<br/>code")]
        FS[("Object storage<br/>normalized sources")]
    end
    subgraph Inference
        LLM["vLLM / SGLang / llama.cpp / Ollama"]
        TEI["TEI: embeddings + reranker"]
    end
    subgraph Obs["Observability"]
        PROM["Prometheus"] --> GRAF["Grafana"]
        LOKI["Loki ← Alloy"] --> GRAF
        OTEL["OTel Collector"]
    end
    Clients --> AUTH --> REST & OAIEP & MCPS --> Core
    HR --> QD & TV & ZK & PG
    RR --> TEI
    CB --> LLM
    DISC --> PARSE & CODE --> CHUNK --> EMB --> TEI
    EMB --> QD
    CHUNK --> TV & PG
    CODE --> ZK & PG
    Core -. metrics .-> PROM
    Ingest -. metrics .-> PROM
```

---

## 13. Open items for phase 2

1. Verify support for the Anthropic Messages API in vLLM and SGLang, and LiteLLM's fidelity on Anthropic tool calling.
2. Verify the Claude Code environment variables and cloud-dependent features on the installed version.
3. Confirm the Promtail end-of-support date and the maintenance status of process-exporter.
4. Tie-breaking benchmark of vLLM / SGLang / llama.cpp on the target hardware (TTFT, tokens/s, concurrency).
5. Lexical benchmark: Tantivy vs. Qdrant sparse vs. OpenSearch (BEIR-fr, code corpus).
6. Tree-sitter coverage of the languages in §6.1 of the requirements specification (Pascal/Delphi, Ada, VHDL, Fortran, Device Tree, Kconfig): grammar availability, quality, maintenance.
7. Re-evaluate recent "code graph RAG" projects before developing the Code RAG pipeline.
8. Model catalog: data schema, Hugging Face Hub API collector, rules against inventing dates.
9. Project license (ADR-0001).

---

## 14. References

### 14.1 Bibliography (publications)

1. P. Lewis *et al.*, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020. arXiv:2005.11401.
2. S. Robertson, H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", *Foundations and Trends in Information Retrieval*, 3(4), 2009.
3. Y. A. Malkov, D. A. Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", IEEE TPAMI, 2018. arXiv:1603.09320.
4. H. Jégou, M. Douze, C. Schmid, "Product Quantization for Nearest Neighbor Search", IEEE TPAMI, 33(1), 2011.
5. S. J. Subramanya *et al.*, "DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node", NeurIPS 2019.
6. O. Khattab, M. Zaharia, "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT", SIGIR 2020. arXiv:2004.12832.
7. K. Santhanam *et al.*, "ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction", NAACL 2022. arXiv:2112.01488.
8. W. Kwon *et al.*, "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023. arXiv:2309.06180.
9. L. Zheng *et al.*, "SGLang: Efficient Execution of Structured Language Model Programs", NeurIPS 2024. arXiv:2312.07104.
10. D. Edge *et al.*, "From Local to Global: A Graph RAG Approach to Query-Focused Summarization", 2024. arXiv:2404.16130.
11. Z. Guo *et al.*, "LightRAG: Simple and Fast Retrieval-Augmented Generation", 2024. arXiv:2410.05779.
12. M. Faysse *et al.*, "ColPali: Efficient Document Retrieval with Vision Language Models", ICLR 2025. arXiv:2407.01449.
13. C. Auer *et al.*, "Docling Technical Report", 2024. arXiv:2408.09869.
14. J. Chen *et al.*, "BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation", 2024. arXiv:2402.03216.
15. G. V. Cormack, C. L. A. Clarke, S. Büttcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods", SIGIR 2009.
16. F. Yamaguchi *et al.*, "Modeling and Discovering Vulnerabilities with Code Property Graphs", IEEE S&P 2014.
17. Y. Gao *et al.*, "Retrieval-Augmented Generation for Large Language Models: A Survey", 2023. arXiv:2312.10997.
18. M. Douze *et al.*, "The Faiss library", 2024. arXiv:2401.08281.

### 14.2 Web references (primary sources consulted on 2026-12-18)

- W1. TGI, README ("maintenance mode" notice): https://github.com/huggingface/text-generation-inference
- W2. llama.cpp, `tools/server/README.md` (`/v1/messages` endpoint): https://github.com/ggml-org/llama.cpp/tree/master/tools/server
- W3. Ollama, Anthropic compatibility: https://github.com/ollama/ollama/blob/main/docs/api/anthropic-compatibility.mdx
- W4. Marker, "Commercial usage" section: https://github.com/datalab-to/marker
- W5. Dify, LICENSE: https://github.com/langgenius/dify/blob/main/LICENSE
- W6. Kùzu, README (archiving): https://github.com/kuzudb/kuzu
- W7. stack-graphs, README: https://github.com/github/stack-graphs
- W8. Netdata, README (license table): https://github.com/netdata/netdata
- W9. Model Context Protocol, specification: https://modelcontextprotocol.io/specification
- W10. SCIP: https://github.com/scip-code/scip (former location sourcegraph/scip, redirected)
- W11. Tree-sitter: https://tree-sitter.github.io/tree-sitter/
- W12. Generated matrix: [`SURVEY_MATRIX.md`](SURVEY_MATRIX.md) (all repository URLs)
