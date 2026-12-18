# Reference implementation

The repository contains a **working, tested** retrieval engine that connects a local document base to a local LLM and to CLI clients. This chapter describes what the engine does, how to use it, what was measured, and what it does **not** do yet. Every figure in this chapter was measured on the development workstation on 2026-12-18; nothing is extrapolated from papers.

## Scope

*Table: functional scope of the reference engine.*

| Function | Status | Module |
|---|---|---|
| Incremental indexing (SHA-256, mtime, deletions, include/exclude globs) | Implemented, tested | `index` |
| BM25 lexical search and exact substring search (SQLite FTS5) | Implemented, tested | `index` |
| OpenAI-compatible embeddings client (batches, prefixes, dimension check) | Implemented, tested with Ollama | `embeddings` |
| Vector store in the same SQLite file, exact cosine search | Implemented, tested, benchmarked | `vectors` |
| Hybrid search with Reciprocal Rank Fusion (RRF) | Implemented, tested, evaluated | `hybrid` |
| Reranking through llama-server `--reranking` | Implemented, tested against a fake server only | `rerank` |
| AST chunking of source code | Implemented, tested (stdlib `ast` path); tree-sitter path untested here | `code_chunker` |
| Collection ACLs and local principal | Implemented, tested | `acl`, `service` |
| Observability events (§3.1 of the contracts) | Implemented, tested | `service` |
| CLI and MCP server through the `RagService` facade | Implemented, tested | `cli`, `mcp_server` |
| Approximate nearest neighbor (ANN) index, sqlite-vec or Qdrant backend | **Not implemented**: protocol only | — |
| Office formats (PDF, DOCX) | **Not implemented**: only text files are indexed | — |

## Engine architecture

Every presentation layer (CLI, MCP server, HTTP API, webchat) calls the `RagService` facade. The facade applies access control, selects the retrieval mode, calls the stores and remote model servers, and emits observability events. No layer touches the index or a model server directly.

```mermaid
flowchart LR
    CLI["CLI local-rag"] --> SVC["RagService facade"]
    MCP["MCP server"] --> SVC
    API["HTTP API and webchat"] --> SVC
    SVC --> ACL["ACL: principal and groups"]
    SVC --> LEX["LexicalIndex: FTS5 BM25 and trigram"]
    SVC --> VEC["SQLiteVectorStore: float32 BLOB"]
    SVC --> EMB["EmbeddingClient: /v1/embeddings"]
    SVC --> RRF["RRF fusion k = 60"]
    SVC --> RR["RerankClient: /v1/rerank"]
    SVC --> LLM["LLM: /v1/chat/completions"]
    LEX --> DB[("index.db: one SQLite file")]
    VEC --> DB
    SVC --> EVT["Events to listeners: metrics, audit"]
```
*Figure: modules of the engine and their single entry point.*

```mermaid
classDiagram
    class RagService {
        +search(query, principal, collections, k, mode) SearchHit[]
        +ask(question, principal) Answer
        +ask_stream(question, principal) events
        +index_collection(name, path, principal, reembed) IndexReport
        +index_all(principal, reembed) dict
        +status() dict
        +emit(event, data)
    }
    class LexicalIndex {
        +index_directory(root, collection, chunker) IndexReport
        +search(query, collection, limit, mode) SearchHit[]
        +hits_for_chunks(scored) SearchHit[]
    }
    class VectorStore {
        <<protocol>>
        +pending(collection)
        +put(collection, model, items)
        +reset(collection)
        +search(query, collections, k)
    }
    class SQLiteVectorStore
    class EmbeddingClient
    class RerankClient
    class CodeChunker
    RagService --> LexicalIndex
    RagService --> VectorStore
    SQLiteVectorStore ..|> VectorStore
    RagService --> EmbeddingClient
    RagService --> RerankClient
    LexicalIndex --> CodeChunker
```
*Figure: main classes of the engine.*

### Data model and migration

The index is a single SQLite database in WAL mode. Its schema is versioned with `PRAGMA user_version`.

- **v1 (lexical).** Tables `collections`, `files` (path, SHA-256, size, mtime, language), and `chunks` (start line, end line, heading, content), plus two FTS5 indexes kept in sync by triggers: `chunks_fts` (`unicode61` tokenizer without diacritics, `_` as a word character) and `chunks_tri` (`trigram` tokenizer, used for exact substrings).
- **v2 (vectors).** Adds `chunk_vectors` (one normalized float32 vector per chunk, stored as a little-endian BLOB with its model name and dimension), `vector_collections` (the model and dimension bound to each collection), and `vector_generation` (a counter that triggers increment on every vector insert or delete).

The v1 to v2 migration only creates tables. It runs in a transaction, and an existing v1 index keeps all its data. A database newer than the code is refused with an explicit error.

*Table: invariants of the vector store.*

| Invariant | Mechanism |
|---|---|
| A modified file gets fresh vectors | Re-indexing deletes its chunks; `ON DELETE CASCADE` deletes their vectors; `pending()` lists chunks without a vector |
| Unchanged chunks are never re-embedded | Only chunks without a vector are sent to the embeddings server |
| One collection uses one embedding model | `vector_collections` stores (model, dimension); a mismatch raises `ModelMismatch`; `--reembed` clears and recomputes |
| The in-memory search matrix is never stale | The matrix is rebuilt when `vector_generation` changes |
| Removing a collection removes its vectors | Foreign-key cascades from `collections` and `chunks` |

### Retrieval modes

*Table: retrieval modes accepted by `RagService.search` and the CLI `--mode` option.*

| Mode | Candidates | Ranking | Needs embeddings |
|---|---|---|---|
| `bm25` | FTS5 `unicode61` | BM25, heading weight 2 [@robertson2009] | No |
| `exact` | FTS5 `trigram` | substring match, BM25 order | No |
| `vector` | all vectors of the visible collections | exact cosine | Yes |
| `hybrid` | `lexical_candidates` BM25 hits and `vector_candidates` vector hits | RRF, k = 60 [@cormack2009] | Yes, else BM25 only |

`hybrid` falls back to BM25 only when `embeddings.enabled = false`. The fallback is reported: the `retrieval` event carries `fallback = "lexical_only"` and `reason = "embeddings_disabled"`, and the CLI prints a warning. Any other failure is an error: an unreachable embeddings server raises `EmbeddingError`, and a model mismatch raises `ModelMismatch`. A silent degradation would distort both evaluation results and users' trust.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as RagService
    participant B as BM25 index
    participant E as Embeddings server
    participant V as Vector store
    participant R as Reranker
    C->>S: search(query, mode = hybrid)
    S->>S: resolve visible collections
    S->>B: top 40 BM25 per collection
    S->>E: embed(query_prefix + query)
    E-->>S: query vector
    S->>V: exact cosine top 40
    S->>S: RRF fusion and dedup by chunk
    opt rerank.enabled
        S->>R: POST /v1/rerank with candidates
        R-->>S: relevance scores, or error
        Note over S,R: on error, keep RRF order and emit rerank_error
    end
    S-->>C: top-k hits with citations
```
*Figure: hybrid query with optional reranking.*

### Embeddings client

`embeddings.py` speaks the OpenAI `POST /v1/embeddings` protocol with the standard library only (`urllib`). Ollama, llama-server, vLLM, and TEI implement it.

- Texts are sent in batches of `batch_size`. The order is restored from the `index` field of each response item.
- `query_prefix` and `document_prefix` support asymmetric models. For example, nomic-embed-text expects `search_query: ` and `search_document: `, and E5 expects `query: ` and `passage: ` [@wang2022].
- The dimension is detected from the first response. A non-zero `dimensions` setting is a **check**, not a request parameter, because not every server accepts it.
- Errors carry a `kind` (`unreachable`, `timeout`, `http`, `format`, `dimension`). Every request has a timeout.
- A chunk is embedded as `path › heading`, a newline, then its content, truncated to `max_chars`.

### Vector store and alternative backends

`SQLiteVectorStore` performs an **exact** brute-force search. Vectors are stored normalized, so cosine similarity is a dot product. On the first query, the vectors of a collection are loaded into one contiguous `array('f')` buffer (4 bytes per component). numpy is used when it is importable; otherwise the standard library computes the dot products with `math.sumprod` (Python 3.12 or later) or `sum(map(mul))`. The environment variable `LOCAL_RAG_NO_NUMPY=1` forces the stdlib path.

The `VectorStore` protocol isolates the backend. Two backends are planned but **not implemented**:

- **sqlite-vec**: a loadable SQLite extension. It keeps a single file, a single transaction, and the cascading deletes. Its search is also brute force, so it mainly improves the constant factor.
- **Qdrant**: a separate service with an HNSW index [@malkov2016], payload filters, and quantization. It needs `collection` and `chunk_id` in the payload, and deletions must be replayed because there is no cascade.

### Reranking

`rerank.py` calls llama-server started with `--reranking` (or `--embedding --pooling rank`). The request and response format follows the llama.cpp server documentation (<https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md>, section "POST /reranking"):

- request in Jina format: `{"model", "query", "documents", "top_n"}`;
- response: `{"model", "object", "usage", "results": [{"index", "relevance_score"}]}`, sorted by decreasing score;
- the client also reads the TEI format (a bare `[{"index", "score"}]` array) and retries `/rerank` when `/v1/rerank` returns 404.

Cross-encoder reranking was introduced for passage ranking by Nogueira and Cho [@nogueira2019]. When the reranker fails, the engine keeps the RRF order, emits `rerank_error` with the error kind, and still answers.

### AST chunking of source code

`code_chunker.py` splits source code along its syntax tree, following the AST-based chunking pattern described in the chunking chapter:

1. A parser yields the **definitions**: classes and functions with their exact lines and signature.
2. A definition that fits in `code_max_lines` (default 120) becomes one chunk. A larger class is split into its header and one unit per method. A larger function is split into line windows.
3. Code outside definitions (imports, constants) forms "module" chunks. Comments directly above a definition are attached to it. Units smaller than six lines are merged with adjacent ones.
4. Each chunk gets a **context header** in its `heading` field, for example `src/ring.py › class Ring › def push(self, item)`. BM25 indexes the header with weight 2, and the embedder prepends it. The chunk content stays an exact copy of the lines, so `collection:path:start-end` citations remain correct.

Parsers are tried in this order: tree-sitter through `tree-sitter-language-pack` (optional, imported lazily), then the standard-library `ast` module for Python, then the existing line windows.

**Sovereignty finding.** `tree-sitter-language-pack` 2.2.0 ships **no grammar**. On first use of a language, it downloads a native library from the project's GitHub releases into `~/.cache/tree-sitter-language-pack/v2.2.0/libs`. We verified this in an isolated network namespace: `get_language("python")` raised `DownloadError` while fetching `parsers.json`. Three consequences follow:

- At run time the engine calls only `Pack.language_cache_only()` and never downloads. `code_grammar_download = true` lifts this rule; it is not recommended in production.
- The download is an explicit installation step: `local-rag grammars download python c rust`, run on a connected host. The cache directory can then be copied to an offline host and selected with `code_grammar_dir`.
- Without a cached grammar, Python files still use the stdlib `ast` path and other languages use line windows. A test runs the chunker inside a network namespace without any interface to prove it.

A downloaded grammar is native code loaded into the indexing process. It belongs to the software supply chain and must be reviewed like any binary dependency.

### Access control and principal

- A local process (CLI, MCP stdio) runs as the operating-system user. Its groups come from `security.users.<name>.groups`, or from `security.default_groups` when the user has no entry.
- A collection is visible when its `groups` (default `["public"]`) intersect the principal's groups.
- Indexing and removal require `admin = true`. When `security.users` is empty (single-user install), the local user is an administrator for CLI administration commands. The MCP server is never an administrator.
- A refused access raises `AccessDenied` and emits `access_denied`.

### Observability events

*Table: events emitted by `RagService.emit` (contract §3.1, plus engine extensions).*

| Event | When | Main data |
|---|---|---|
| `retrieval` | each search | `mode`, `seconds`, `hits`, `collections`, `effective_mode`, optional `fallback`, `reranked` |
| `llm` | end of `ask` and `ask_stream` | `model`, `seconds`, `prompt_tokens`, `completion_tokens` |
| `llm_error` | LLM call failure | `model`, `kind` |
| `truncation_suspected` | `prompt_tokens` is 2048, 4096, or 8192, or reaches `llm.context_window` | `model`, `prompt_tokens` |
| `no_sources` | a question retrieves nothing | `question_chars` |
| `index` | end of `index_collection` | `collection`, `seconds`, `files`, `chunks`, `ok`, `indexed`, `embedded` |
| `access_denied` | ACL refusal | `principal`, `collections` |
| `rerank_error` | reranker unavailable (extension) | `model`, `kind` |

The streamed answer requests `stream_options.include_usage`. Ollama 0.6.2 honors it, so the final `done` event (fields `prompt_tokens` and `completion_tokens`) and the `llm` event carry the real token counts.

## Usage

### Configuration

The engine reads the keys below from `config.toml`. Keys marked "new" are read with a default value and must be added to `DEFAULTS` by the coordination team.

*Table: engine configuration keys.*

| Key | Default | Role |
|---|---|---|
| `retrieval.mode` | `hybrid` | default mode |
| `retrieval.rrf_k` | 60 | RRF constant |
| `retrieval.lexical_candidates`, `vector_candidates` | 40, 40 | candidates per retriever before fusion |
| `retrieval.code_chunker` (new) | `ast` | `ast` or `lines` |
| `retrieval.code_max_lines` (new) | 120 | largest code chunk |
| `retrieval.code_grammar_dir` (new) | empty | grammar cache; empty means the pack default |
| `retrieval.code_grammar_download` (new) | `false` | allow run-time grammar downloads |
| `embeddings.enabled`, `model`, `base_url` | `false`, `nomic-embed-text`, Ollama | embeddings server |
| `embeddings.query_prefix`, `document_prefix` | empty | asymmetric prefixes |
| `embeddings.timeout_s`, `max_chars` (new) | 120, 6000 | request timeout, input truncation |
| `rerank.enabled`, `base_url`, `candidates` | `false`, port 9932, 40 | reranker |
| `rerank.timeout_s`, `max_chars` (new) | 30, 4000 | request timeout, document truncation |

```toml
[embeddings]
enabled = true
model = "nomic-embed-text"
query_prefix = "search_query: "
document_prefix = "search_document: "

[retrieval]
mode = "hybrid"
code_chunker = "ast"

[collections.kernel]
path = "/srv/src/linux"
groups = ["dev"]
exclude = ["Documentation/*"]
```

### Command line

```bash
local-rag index ~/src/project -c project             # incremental, plus embeddings when enabled
local-rag index --all                                # every [collections.<name>] path; exit 1 on any failure
local-rag index ~/src/project -c project --reembed   # after an embedding model change
local-rag search "ring buffer allocation" --mode hybrid -c project
local-rag search "kmalloc_array" --exact
local-rag ask "How is the ring buffer allocated?" -c project --stream
local-rag status                                     # schema, vectors per collection, grammars; no network call
local-rag grammars download python c rust            # explicit network step (installation only)
local-rag mcp                                        # MCP stdio server
```

*Table: CLI exit codes.*

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | functional error, including any failed collection with `index --all` |
| 2 | usage error or missing confirmation |
| 3 | LLM unreachable |
| 4 | embeddings server error or embedding model mismatch |
| 5 | access denied |

The MCP tool `search_documents` accepts an optional `mode` (`bm25`, `vector`, `hybrid`, `exact`). The five tools remain read-only, and the existing MCP clients keep working.

## Measured results

Environment: GNU/Linux, kernel 6.8, Intel Core i7-1360P (16 logical CPUs), Python 3.14.5, numpy 2.5.3 (system interpreter only; the project virtualenv has no numpy), Ollama 0.6.2.

### Automated tests

- Unit tests (`python3 -m unittest discover -s tests/unit`, stdlib only, no network): the engine adds 50 tests in `tests/unit/test_engine_*.py`. They cover the RRF example of the "Retrieval" chapter, migration, invalidation, model mixing, both search backends, the HTTP clients against a local fake server, every event, ACLs, and AST chunking.
- Integration tests (`tests/integration/test_engine_ollama.py`): five tests against Ollama with nomic-embed-text, including `index --all` exit codes and an offline AST-chunker run inside a network namespace.
- The RRF unit test reproduces the worked example exactly: d1 0.032522, d2 0.032266, d3 0.016129, d4 0.015873.

### Brute-force vector search

Synthetic normalized float32 vectors of dimension 768, top 40, median of five queries (`tests/eval/bench_vectors.py`). Ollama was downloading a model during the run, so the numbers include some background load; an earlier run under a different load gave stdlib times 10 to 20 % lower.

*Table: exact search latency per query, dimension 768.*

| Vectors | Matrix size | stdlib | numpy |
|---|---|---|---|
| 10,000 | 29 MiB | 257 ms | 0.4 ms |
| 50,000 | 146 MiB | 1,283 ms | 5.3 ms |
| 200,000 | 586 MiB | 5,653 ms | 14.6 ms |

End to end through SQLite with numpy: 10,000 vectors take 1.3 s to insert, 0.06 s for the first query (which loads the matrix), and 3.0 ms per cached query, in a 60 MiB database. 50,000 vectors take 6.7 s, 0.19 s, and 4.8 ms, in 220 MiB. Without numpy, 10,000 vectors take 274 ms per cached query.

**When an ANN index becomes necessary.** The stdlib cost is about 25 µs per vector, linear in the collection size. The numpy cost is under 0.1 µs per vector, and memory then becomes the limit: about 3 KiB of RAM per 768-dimension vector, held by each process.

- Stdlib only: brute force stays under 100 ms up to about **4,000 vectors**. That is enough for one project's documentation, not for a source tree.
- With numpy: latency stays under about 15 ms at 200,000 vectors. The bound becomes memory (about 0.6 GiB per 200,000 vectors per process) and the first-query load time.
- Analysis, not a measurement: beyond a few hundred thousand chunks, or when several processes each hold the matrix, an ANN index such as HNSW [@malkov2016] in Qdrant is required. sqlite-vec does not remove this limit because its search is also exhaustive.

### Retrieval quality

Gold set: `tests/eval/gold.jsonl`, 27 French questions about chapters 00 to 16 of this document, frozen as their French version in `tests/eval/corpus/` (17 files, 1,276 markdown chunks). Each question lists one to three passages with hand-checked line ranges and graded relevance (format of the "Evaluation" chapter). A hit counts as relevant when it is in the same file and overlaps a gold line range. Six questions are paraphrases that share few words with their passage; the other 21 reuse the passage's vocabulary. Command: `python3 tests/eval/run_eval.py --db <file> --embed-model <model> ...`; raw results, including per-question top-3 citations, are in `tests/eval/results/`.

Two embedding models were compared, both served by Ollama: nomic-embed-text (768 dimensions, prefixes `search_query: ` and `search_document: `) and bge-m3, a multilingual model (1,024 dimensions, no prefix) [@chen2024]. BM25 does not depend on the embedding model.

*Table: retrieval quality on the 27-question gold set.*

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Median latency |
|---|---|---|---|---|---|---|
| bm25 | 0.741 | 0.846 | 0.846 | 0.835 | 0.814 | 1.6 ms |
| vector, nomic-embed-text | 0.290 | 0.414 | 0.525 | 0.390 | 0.406 | 26 ms |
| hybrid, nomic-embed-text | 0.352 | 0.636 | 0.840 | 0.511 | 0.586 | 34 ms |
| vector, bge-m3 | 0.549 | 0.753 | 0.765 | 0.704 | 0.695 | 97 ms |
| hybrid, bge-m3 | 0.630 | 0.790 | 0.877 | 0.748 | 0.754 | 100 ms |

*Table: Recall@10 and MRR@10 by question type (6 paraphrase, 21 lexical questions).*

| Mode | Paraphrase R@10 | Paraphrase MRR | Lexical R@10 | Lexical MRR |
|---|---|---|---|---|
| bm25 | 0.750 | 0.639 | 0.873 | 0.890 |
| vector, nomic-embed-text | 0.167 | 0.028 | 0.627 | 0.494 |
| hybrid, nomic-embed-text | 0.917 | 0.164 | 0.817 | 0.610 |
| vector, bge-m3 | 0.833 | 0.750 | 0.746 | 0.690 |
| hybrid, bge-m3 | 0.833 | 0.708 | 0.889 | 0.759 |

Embedding the 1,276 chunks took 30.6 s with nomic-embed-text and 63.7 s with bge-m3. Latencies include the query embedding call to Ollama, which dominates the vector and hybrid times.

Interpretation:

- **The embedding model decides whether hybrid helps.** nomic-embed-text is weak on this French corpus: alone, it finds one paraphrase passage in six. With equal-weight RRF, its noise reaches the top ranks, and hybrid loses 0.32 MRR against BM25. With the multilingual bge-m3, hybrid has the best Recall@10 of all modes (0.877) and loses only 0.09 MRR against BM25.
- **Paraphrases need dense retrieval.** On paraphrase questions, bge-m3 raises MRR from 0.639 (BM25) to 0.750 (vector) and 0.708 (hybrid).
- **BM25 keeps the best top rank on this set.** BM25 has the best Recall@1 and MRR@10. The gold set favors it: 21 of the 27 questions were written while reading the passage and reuse its words. The set is small, so one question moves Recall@10 by about 0.04; these differences show trends, not significant results.
- **Practical consequence.** For a French or mixed corpus, use a multilingual embedding model; nomic-embed-text should not be the default there. `hybrid` with bge-m3 is the best compromise measured here, at about 0.1 s per query on this CPU.
- `hybrid+rerank` was not measured: no reranking server is installed on the workstation. The run script adds this mode with `--rerank-url`.

## Earlier validation

The first lexical-only version was validated on the same workstation with `qwen2.5:0.5b`. Two observations from that run still drive the design:

1. With six passages, `prompt_tokens` was exactly 2048: Ollama had silently truncated the context, and the answer was hallucinated. This observation led to the `truncation_suspected` event.
2. For the short question "Why is TGI excluded?", BM25 ranked first a short passage that only contained "excluded". Length normalization explains it; reranking and hybrid search are the remedies.

## Limitations

- **Evaluation.** The gold set is small, written by the engine team, and lexically biased. No reranker was evaluated, and the corpus is French only.
- **Equal-weight RRF.** With a weak embedding model, hybrid lowers MRR. The weights are not configurable yet, and the embedding model must be chosen for the corpus language.
- **Brute-force search.** Linear cost and one matrix per process. No ANN backend is implemented.
- **Tree-sitter path.** No grammar could be downloaded in this environment, so tree-sitter chunking ran only against mocks. The stdlib `ast` path covers Python.
- **Chunker changes.** Switching `code_chunker` does not re-chunk unchanged files. Remove the collection and index it again.
- **MCP over HTTP.** The principal is the operating-system user of the server process, not the remote caller identified by its token.
- **Formats.** Only text files are indexed.

## Roadmap

1. Configurable RRF weights and a per-language embedding model choice, backed by the evaluation script.
2. A reranker on the evaluation workstation, and `hybrid+rerank` figures.
3. An sqlite-vec backend, then Qdrant, behind the `VectorStore` protocol.
4. Signed or checksummed grammar bundles for offline installation.
5. Document converters (PDF, DOCX).
