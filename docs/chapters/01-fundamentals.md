# Fundamentals

This chapter lays the groundwork needed to read the rest of the book. It covers, in order, the language model (LLM) and its limitations, vector representations (*embeddings*) and similarity, approximate nearest neighbor (ANN) search, lexical retrieval (BM25) and learned retrieval (SPLADE), and then the generic RAG pipeline. The chapter ends with a shared vocabulary and a reference object model.

The RAG families themselves (Naive, Advanced, Modular, Graph, Agentic…) are covered in the following chapters. This chapter only describes the building blocks they all share.

## The language model and its limitations

### Tokens and vocabulary

An LLM does not operate on characters or words but on **tokens**: subword units produced by a *tokenizer* (BPE, WordPiece, Unigram…). A frequent word often fits in a single token, while a code identifier or a rare word takes several. Every operational quantity of a RAG system is expressed in tokens: *chunk* size, context budget, inference cost, and throughput.

Practical consequences:

- the character-to-token ratio depends on the language and the domain. Source code, system logs, and technical identifiers "cost" more tokens than English prose;
- a chunk sized in characters has no fixed size in tokens. You must therefore measure with the tokenizer of the embedding model (for indexing) **and** with that of the LLM (for the context budget);
- two different models generally do not share the same tokenizer. A "512-token" limit for the encoder and an "N-token" window for the generator are not directly comparable.

### Context window

The **context window** is the maximum number of tokens the model can take into account in a single pass: system instructions, conversation history, retrieved passages, question, **and** generated tokens. In RAG, it is the scarce resource that the *retriever* must fill as well as possible. The budget breaks down as follows:

```text
context_budget = system_prompt + history + Σ injected_passages + question + max_response_tokens
```

Exceeding it causes truncation (often silent on the inference server side) or an error. Sizing `top_k × chunk_size` is therefore a hard constraint, not just a quality knob.

### Autoregressive decoding

A *decoder-only* LLM is **autoregressive**: it models `P(x_t | x_1, …, x_{t-1})` and generates one token at a time. Each generated token is fed back as input to produce the next one. Inference breaks down into two phases with very different profiles:

1. **Prefill**: the full prompt (including the RAG passages) is processed in parallel. This phase is *compute-bound*, and its cost grows with prompt length (quadratically for standard attention).
2. **Decode**: output tokens are produced one by one. This phase is *memory-bound*, because the weights and the KV cache are reread at every step.

For a RAG system, this means that **every injected passage increases the time to first token** (TTFT). Injecting twenty chunks "just in case" is not free.

The sampling strategy (greedy, temperature, *top-p*, sampling *top-k*—not to be confused with the retriever's *top-k*) affects faithfulness to the context. For grounded answers, a low temperature is common practice (analysis, no quantitative source).

### KV cache

To avoid recomputing the attention key/value projections at each decoding step, the server keeps a **KV cache**. Its size for one sequence is on the order of:

```text
KV_size ≈ 2 × n_layers × n_kv_heads × head_dim × bytes_per_value × sequence_length
```

The factor 2 accounts for keys and values. The GQA/MQA variants (*grouped/multi-query attention*) reduce `n_kv_heads`. This memory comes on top of the model weights and grows **linearly** with context length and the number of concurrent requests. It is often this memory, not the weights, that limits the concurrency of a long-context RAG server. The paged KV cache management introduced by vLLM (*PagedAttention*) reduces fragmentation of this memory [@kwon2023]. Sharing prompt prefixes across requests (*prefix caching*, *RadixAttention* [@zheng2023]) is especially useful in RAG, because the system prompt and instructions are identical from one request to the next. The KV cache is also the basis of *Cache-Augmented Generation* (CAG) [@chan2024], which precomputes the cache for an entire corpus instead of running a search.

### Why LLMs hallucinate

A **hallucination** is the production of a plausible but unfounded statement, whether with respect to facts or to the provided context. The following causes are analysis, not a quantitative result:

- **training objective**: the model is trained to produce the most likely continuation, not the most truthful one. There is no native "I don't know" signal;
- **knowledge compression**: facts are stored diffusely in the weights. Rare, recent, or private facts, or facts after the data cutoff date (*knowledge cutoff*), are poorly represented or not represented at all;
- **decoding**: sampling can pick an unlikely token, and the model then stays consistent with that error (autoregressive propagation);
- **faulty context**: in RAG, an off-topic, contradictory, or poorly placed passage in the prompt can mislead the model. A relevant passage can also be ignored (see the section on *lost in the middle*).

RAG does not eliminate hallucinations. It changes their nature: the main risk becomes **unfaithfulness** to the context, which can be measured with dedicated metrics [@es2023].

### Parametric and non-parametric memory

The founding RAG paper [@lewis2020] distinguishes two memories:

- **parametric memory**: the knowledge encoded in the generator's weights (a pretrained seq2seq model in the original paper). It is implicit, expensive to update (retraining or *fine-tuning*), and not attributable;
- **non-parametric memory**: a dense index of passages (Wikipedia in the paper), queried by a neural *retriever*. It is explicit, can be modified without retraining, and makes it possible to cite the source.

RAG combines the two: the retriever selects documents from the non-parametric memory, and the generator conditions its output on these documents and on its parametric memory. Lewis et al. propose two variants: *RAG-Sequence*, which uses the same set of documents for the whole generated sequence, and *RAG-Token*, which can marginalize over different documents at each token [@lewis2020]. The history chapter traces the lineage of this idea.

*Table: comparison of the two memories of a RAG system.*

| Property | Parametric memory | Non-parametric memory |
|---|---|---|
| Medium | LLM weights | Index (vectors, text) |
| Update | Training, *fine-tuning* | Adding or deleting documents |
| Traceability | None | Citation of the source passage |
| Access control | Impossible per document | Metadata filtering (ACL) |
| Marginal cost | Zero at inference | Search + context tokens |
| Typical failure | Hallucination | Missing or irrelevant passage |

The comparison between *fine-tuning* and retrieval for injecting knowledge was studied by Ovadia et al., who report an advantage for RAG both for new knowledge and for knowledge already seen during training [@ovadia2023].

## Embeddings and vector similarity

### Definition

An **embedding** is a function `f : text → ℝ^d` that maps a text to a dense vector of dimension `d` (from a few hundred to a few thousand), such that semantically similar texts yield nearby vectors. In RAG, chunks are encoded once at indexing time and the query is encoded at each request; the system then searches for the chunk vectors closest to the query vector.

### Similarity measures

Let `q` and `d` be two vectors of dimension `n`:

```text
dot product         : dot(q, d)   = Σ_i q_i · d_i
L2 norm             : ‖q‖         = sqrt(Σ_i q_i²)
cosine              : cos(q, d)   = dot(q, d) / (‖q‖ · ‖d‖)        ∈ [-1, 1]
L2 distance         : L2(q, d)    = sqrt(Σ_i (q_i − d_i)²)
relation (unit)     : L2(q, d)²   = 2 − 2 · cos(q, d)    if ‖q‖ = ‖d‖ = 1
```

An important consequence: **if the vectors are normalized to unit norm**, the dot product, the cosine, and the L2 distance produce **the same ranking**. Embeddings are therefore almost always normalized at indexing time, and the dot product, the cheapest operation, is used. The choice of metric is not free, however: it must match the one used to train the model. Some models are trained for the unnormalized dot product (DPR is one [@karpukhin2020]). Normalizing them then changes the ranking.

*Table: similarity metrics and usage.*

| Metric | Range | Direction | Common use |
|---|---|---|---|
| Dot product | ℝ | Higher = closer | Normalized vectors, MIPS |
| Cosine | [-1, 1] | Higher = closer | Sentence models |
| L2 distance | [0, +∞[ | Lower = closer | IVF/PQ indexes, FAISS |
| Hamming | [0, n] | Lower = closer | Binarized vectors |

### Bi-encoders

A **bi-encoder** encodes the query and the document **separately**, with the same network or two distinct networks, and then compares the two vectors. This is what makes offline precomputation of corpus vectors and sublinear search possible. Key milestones:

- **Sentence-BERT**: a siamese BERT network fine-tuned to produce sentence embeddings comparable by cosine. The authors show that moving from a BERT cross-encoder to a bi-encoder makes searching for similar pairs in a sentence collection practical, with a reduction in computation time of several orders of magnitude [@reimers2019].
- **DPR** (*Dense Passage Retrieval*): two BERT encoders (question and passage), trained contrastively with *in-batch* negatives and hard negatives drawn from BM25, compared by dot product. The authors report a clear gain in top-20 accuracy over BM25 on open-domain question answering [@karpukhin2020].
- **E5**: weakly supervised contrastive pretraining on large amounts of text pairs, with `query: ` and `passage: ` instruction prefixes that distinguish the two roles [@wang2022].
- **M3-Embedding (BGE-M3)**: a single multilingual model that simultaneously produces a dense vector, *sparse* lexical weights, and a multi-vector representation, on long inputs [@chen2024].

Typical contrastive training minimizes an InfoNCE loss:

```text
L = − log( exp(sim(q, d⁺)/τ) / ( exp(sim(q, d⁺)/τ) + Σ_j exp(sim(q, d⁻_j)/τ) ) )
```

where `d⁺` is the positive passage, `d⁻_j` are negatives (*in-batch* or hard), and `τ` is a temperature. The quality of hard negatives is decisive [@karpukhin2020].

Embedding models are compared on heterogeneous benchmarks such as BEIR (*zero-shot* retrieval) [@thakur2021] and MTEB (multiple embedding tasks) [@muennighoff2022]. The concrete choice of models is covered in the chapter on the model catalog.

### Encoding best practices

- Use the **instruction prefix** the model expects (query or passage). Omitting it degrades retrieval without any visible error.
- Respect the encoder's **maximum length**. Beyond it, the text is silently truncated.
- **Version** the embedding model together with the index: changing models requires reindexing the whole corpus, because two vector spaces are not comparable.
- Encode in batches (*batching*) at indexing time, and one at a time with low latency at query time.

## Approximate nearest neighbor search

### Exact search

Exact search (*flat*, *brute force*) compares the query with every vector:

```text
time_cost    = O(N · d)     per query
memory_cost  = N · d · b    bytes  (b = 4 for float32, 2 for float16)
```

Worked example: 10 million vectors of dimension 1024 in float32 take 10⁷ × 1024 × 4 ≈ 41 GB, before any index. Exact search is the **reference recall** (*ground truth*) for measuring an approximate index. It remains perfectly suitable up to a few hundred thousand vectors, especially on GPU [@johnson2017].

### ANN principle

An **ANN** (*Approximate Nearest Neighbor*) index accepts missing some true neighbors in exchange for sublinear search time. It is characterized by the **recall@k / latency / memory / build time** trade-off. Three main families coexist: graphs (HNSW, Vamana/DiskANN), partitioning (IVF), and compression (PQ, scalar or binary quantization), often combined.

### HNSW

**HNSW** (*Hierarchical Navigable Small World*) builds a multilayer proximity graph [@malkov2016]:

1. each vector receives a maximum level drawn from an exponentially decaying distribution, so the upper layers are very sparse;
2. on insertion, the algorithm descends greedily from the entry point of the top layer, then connects the new node to its `M` best neighbors at each layer (a selection heuristic that favors diversity);
3. on search, it descends the same way, then explores layer 0 with a candidate list of size `ef` (`ef ≥ k`).

The authors report logarithmic-like search complexity in `N` [@malkov2016]. Parameters:

- `M`: graph degree (layer 0 typically uses `2·M`). The larger `M`, the better the recall and robustness, but the higher the memory;
- `ef_construction`: search width at insertion (graph quality versus build time);
- `ef_search`: search width at query time, the main lever of the recall/latency trade-off, adjustable at runtime.

Memory order of magnitude (uncompressed vectors):

```text
HNSW_memory ≈ N · d · b  +  N · 2M · 4 bytes (layer-0 links)  +  upper-layer overhead
```

HNSW delivers excellent recall but requires keeping the graph **and** the vectors in RAM, and it handles mass deletions poorly (you must rebuild or mark nodes as deleted).

### IVF

**IVF** (*Inverted File*) partitions the space with k-means into `nlist` cells. Each vector is stored in the list of its nearest centroid. At query time, only the `nprobe` closest cells are scanned:

```text
search_cost ≈ nlist · d  (cell selection)  +  (nprobe / nlist) · N · d  (scan)
```

The trade-off is tuned with `nprobe`. The IVF + PQ combination (IVFADC) is described in the founding product quantization paper [@jegou2011].

### Product Quantization

**PQ** (*Product Quantization*) splits each vector of dimension `d` into `m` subvectors of dimension `d/m`. Each subspace is quantized by a k-means with `k*` centroids, usually 256, which gives 1 byte per subvector [@jegou2011]:

```text
code_size          = m · log2(k*) / 8  bytes    (m bytes if k* = 256)
compression_ratio  = (d · 4) / m                 (relative to float32)
asymmetric distance (ADC): ‖q − c(x)‖² ≈ Σ_j ‖q_j − c_j(x_j)‖²  (tables precomputed per query)
```

Example: `d = 1024`, `m = 64` gives a 64-byte code versus 4096 bytes in float32, a 64× compression. The loss of precision is offset by *re-scoring* the best candidates on the full vectors, stored on disk if necessary.

### DiskANN

**DiskANN** builds a neighborhood graph (the *Vamana* algorithm) stored on SSD and keeps only compressed PQ codes in RAM to guide the search. The authors report indexing and searching one billion points on a single memory-constrained node [@subramanya2019]. It is the reference option when the corpus exceeds the available RAM.

### FAISS

**FAISS** is Meta's reference library for similarity search. It implements *flat*, IVF, PQ, and HNSW indexes and their combinations, on CPU and GPU [@johnson2017; @douze2024]. Its factory strings (`"IVF4096,PQ64"`, `"HNSW32"`) have become a common notation for describing an index. FAISS is a library, not a database: persistence, metadata filtering, and concurrency remain the caller's responsibility.

*Table: comparison of vector index families.*

| Index | Search | Memory | Build | Recall | Use case |
|---|---|---|---|---|---|
| Flat | O(N·d) | N·d·b | None | Exact | Small corpus, ground truth |
| HNSW | ~log N | High | Slow | Very good | General case in RAM |
| IVF-Flat | ∝ nprobe/nlist | N·d·b | k-means | Good | Large corpus, GPU |
| IVF-PQ | ∝ nprobe/nlist | N·m bytes | k-means ×2 | Medium | Very large corpus in RAM |
| DiskANN | ~log N + I/O | PQ in RAM | Slow | Very good | Corpus > RAM, SSD |

### Metadata filtering

In enterprise RAG, every search carries a filter (ACL, project, file type, date). Three strategies exist: **pre-filtering** (restrict then search, at the risk of disconnecting the HNSW graph when the filter is highly selective), **post-filtering** (search then filter, at the risk of returning fewer than `k` results), and **filtering during traversal**, adopted by modern engines. The engine comparison is in the project's state-of-the-art survey.

## Lexical retrieval

### Inverted index

An **inverted index** maps each vocabulary term to the list of documents that contain it (*postings list*), with frequencies and positions. A query of `|q|` terms scans only `|q|` lists. The lists are compressed (delta encoding, bit-packing) and traversed with pruning algorithms (WAND, Block-Max WAND) to obtain the top-k without scoring everything. Text analysis (tokenization, lowercasing, stemming, stop words) directly determines quality: for code, for example, `getUserById` must be split into `get`, `user`, `by`, `id`.

### TF-IDF

```text
w(t, d) = tf(t, d) · log( N / df(t) )
```

`tf` is the term frequency in the document, `df` the number of documents containing the term, and `N` the corpus size. TF-IDF weights rare terms, but it does not saturate `tf` (a term repeated a hundred times weighs a hundred times more) and normalizes document length poorly.

### BM25

**BM25** (*Okapi BM25*) comes from the probabilistic relevance framework of Robertson and Spärck Jones [@robertson2009]:

```text
score(q, d) = Σ_{t ∈ q}  IDF(t) · ( tf(t,d) · (k1 + 1) ) / ( tf(t,d) + k1 · (1 − b + b · |d| / avgdl) )

IDF(t)      = log( (N − n(t) + 0.5) / (n(t) + 0.5) )            (Robertson–Spärck Jones form)
IDF_lucene  = log( 1 + (N − n(t) + 0.5) / (n(t) + 0.5) )        (always-positive variant, common in practice)
```

where:

- `tf(t,d)`: frequency of term `t` in `d`;
- `|d|`: length of `d` in terms, `avgdl`: average length in the collection;
- `n(t)`: number of documents containing `t`, `N`: total number of documents;
- `k1`: term frequency **saturation**. With `k1 = 0`, only presence counts; the larger `k1`, the longer the contribution of `tf` stays nearly linear. Typical values range from 1.2 to 2.0 [@robertson2009];
- `b`: **length normalization**, from 0 (none) to 1 (full). Typical value 0.75 [@robertson2009].

`tf` saturation and length normalization make BM25 a solid baseline that is hard to beat *zero-shot* out of domain: this is one of the findings of BEIR [@thakur2021]. In RAG, BM25 complements embeddings on **exact and rare terms** (identifiers, error codes, function names, CVE numbers) that dense models represent poorly.

*Table: effect of BM25 parameters.*

| Parameter | Low value | High value | Tuning for code |
|---|---|---|---|
| `k1` | Binary presence | Nearly linear `tf` | Rather low (frequent repetitions) |
| `b` | No normalization | Penalizes long documents | Adjust according to chunk size |

The tuning for code is analysis: it must be validated on an evaluation set specific to the corpus.

### Learned sparse retrieval: SPLADE

**SPLADE** uses the *masked language modeling* head of a BERT encoder to produce, for each text, a weight vector **over the whole vocabulary**, made sparse through regularization [@formal2021]:

```text
w_j = Σ_{i ∈ tokens}  log( 1 + ReLU( logit_{i,j} ) )        for each vocabulary term j
FLOPS regularization: penalizes Σ_j ( batch_mean(w_j) )²  to enforce sparsity
```

The model learns both the **weighting** of terms that are present and the **expansion** to terms that are absent but relevant (synonyms, related terms). The result is stored in a classic inverted index: you keep the efficiency and interpretability of lexical retrieval, with part of the semantic robustness of dense retrieval. BGE-M3 also produces a sparse output of this kind [@chen2024].

## Bi-encoders, cross-encoders, and late interaction

Three architectures share the ranking work. The chapter on retrieval and reranking covers them in detail. This section gives the principle.

- **Bi-encoder**: `score = sim(f(q), g(d))`. Documents are encoded offline and search is sublinear, but the query and document never interact at the token level. This is **first-stage retrieval**.
- **Cross-encoder**: `score = h([q ; d])`. The query and document are concatenated and passed together through the transformer, hence full cross-attention. It is much more accurate, but it requires one pass per (query, document) pair: it is reserved for **reranking** a few dozen candidates. monoBERT is the founding example [@nogueira2019], followed by seq2seq rerankers [@nogueira2020] and then LLMs used as rerankers [@sun2023].
- **Late interaction**: ColBERT keeps one embedding **per token** and computes `score = Σ_{i∈q} max_{j∈d} sim(q_i, d_j)` (the *MaxSim* operator) [@khattab2020]. The result sits between the two previous approaches in both quality and cost. ColBERTv2 compresses these residual representations [@santhanam2021], and ColPali applies the principle to page images [@faysse2024].

*Table: comparison of scoring architectures.*

| Architecture | Corpus encoding | Query cost | Storage | Precision | Role |
|---|---|---|---|---|---|
| Bi-encoder | Offline | 1 encoding + ANN | 1 vector/chunk | Good | First stage |
| Late interaction | Offline | Encoding + MaxSim | 1 vector/token | Very good | First stage or rerank |
| Cross-encoder | None | 1 pass per pair | None | Excellent | Reranking |
| Lexical (BM25) | Inverted index | Postings | Low | Good on exact terms | First stage |

```mermaid
flowchart LR
    Q["Query"] --> BE["Bi-encoder"]
    Q --> LEX["BM25 or SPLADE"]
    BE --> ANN["ANN index"]
    LEX --> INV["Inverted index"]
    ANN --> F["List fusion"]
    INV --> F
    F --> CE["Cross-encoder (rerank top-50)"]
    CE --> TOP["Final top-k"]
    TOP --> LLM["LLM generator"]
```
*Figure: two-stage retrieval pipeline, broad recall followed by precision through reranking.*

## Long context or RAG

Ever-larger context windows raise a recurring question: do you still need to retrieve passages, or can you put everything in the prompt? Three published results frame the answer.

- **Lost in the middle**: Liu et al. show that LLM performance on multi-document question answering depends on the position of the relevant information. It is better when the information is at the beginning or the end of the context and degraded when it is in the middle (a U-shaped curve), including for models designed for long context [@liu2023].
- **Retrieval and long context are complementary**: Xu et al. report that a short-window LLM augmented with retrieval can reach performance comparable to a model whose window has been extended, and that retrieval also improves long-context models [@xu2023b].
- **Cache-Augmented Generation**: when the corpus is small and stable, you can preload all of it into the KV cache and remove the search step [@chan2024]. This is an edge case of the trade-off, not a generalization.

Engineering consequences:

1. **order** the injected passages so the most relevant ones are at the beginning and end of the context;
2. **compress** the context (sentence selection, summarization) rather than lengthening it [@xu2023; @jiang2023];
3. account for **cost**: prefill grows with length, and so does the KV cache;
4. on a multi-gigabyte corpus, the question does not arise: you need an index.

*Table: long context, RAG, and CAG.*

| Criterion | Long context alone | RAG | CAG |
|---|---|---|---|
| Corpus size | Fits in the window | Unlimited | Fits in the window |
| Freshness | Full reload | Incremental indexing | Cache recomputation |
| Latency per query | Long prefill | Search + short prefill | Prefill avoided if cache reused |
| Citation | Possible | Native | Possible |
| Per-document ACL | Difficult | Native filtering | Difficult |
| Main risk | Lost in the middle | Missing passage | Large cache |

## The generic RAG pipeline

Every RAG system, whatever its family, breaks down into two decoupled phases.

### Indexing phase (offline)

1. **Acquisition**: source discovery (file systems, git repositories, wikis) and change detection.
2. **Extraction**: conversion of formats (PDF, Office, HTML, code) into structured text, preserving headings, tables, and metadata. Docling is an example of a dedicated tool [@auer2024].
3. **Chunking**: segmentation into retrievable units, by fixed size, by structure, or by semantics. Advanced variants (*late chunking* [@gunther2024], *contextual retrieval* [@anthropic2024contextual]) are covered in a dedicated chapter.
4. **Enrichment**: metadata (path, language, author, ACL, date), and optionally a summary or context added to the chunk.
5. **Encoding**: computing dense embeddings and, if needed, sparse ones.
6. **Writing** to the vector index and the lexical index, with a stable identifier that enables updates and deletions.

### Query phase (online)

1. **Preprocessing** of the query (rewriting, decomposition, expansion—optional depending on the family).
2. **Retrieval**: one or more retrievers (dense, lexical) with filters.
3. **Fusion** of the lists, for example with *Reciprocal Rank Fusion* [@cormack2009].
4. **Reranking** of the candidates with a cross-encoder.
5. **Prompt construction**: instructions, numbered passages, question, and citation instructions.
6. **Generation** by the LLM, with citations.
7. **Post-processing**: citation verification, filtering, and logging for evaluation.

```mermaid
flowchart TB
    subgraph IDX["Indexing phase (offline)"]
        S["Sources"] --> EX["Extraction"]
        EX --> CH["Chunking"]
        CH --> EN["Metadata enrichment"]
        EN --> EMB["Embedding encoding"]
        EMB --> VI[("Vector index")]
        EN --> LI[("Lexical index")]
    end
    subgraph QRY["Query phase (online)"]
        U["User question"] --> RW["Optional rewriting"]
        RW --> R1["Dense retrieval"]
        RW --> R2["Lexical retrieval"]
        R1 --> FU["RRF fusion"]
        R2 --> FU
        FU --> RR["Reranking"]
        RR --> PR["Prompt construction"]
        PR --> G["LLM generation"]
        G --> A["Answer with citations"]
    end
    VI -.-> R1
    LI -.-> R2
```
*Figure: generic RAG pipeline, offline indexing and online query.*

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant O as Orchestrator
    participant E as "Embedding model"
    participant V as "Vector index"
    participant B as "BM25 index"
    participant R as Reranker
    participant L as LLM
    U->>O: Question
    O->>E: Encode the query
    E-->>O: Vector q
    par Hybrid search
        O->>V: Top-50 by similarity with ACL filter
        V-->>O: Dense candidates
    and
        O->>B: Lexical top-50 with ACL filter
        B-->>O: Lexical candidates
    end
    O->>O: RRF fusion and deduplication
    O->>R: Score question-passage pairs
    R-->>O: Reranked top-8
    O->>L: Prompt with numbered passages
    L-->>O: Answer and references
    O->>O: Verify citations
    O-->>U: Sourced answer
```
*Figure: query walkthrough in a hybrid RAG with reranking.*

### Reference pseudocode

```python
# Assumed abstractions (not provided by a real library):
#   embed(text) -> vector, vector_search(vector, k, filter) -> list[Chunk]
#   bm25_search(text, k, filter) -> list[Chunk], rerank(question, chunks) -> list[(Chunk, score)]
#   llm(prompt) -> str

def rrf(lists, k=60):
    """Reciprocal Rank Fusion: score(d) = sum of 1 / (k + rank)."""
    scores = {}
    for lst in lists:
        for rank, chunk in enumerate(lst, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
    by_id = {c.id: c for lst in lists for c in lst}
    return [by_id[i] for i in sorted(scores, key=scores.get, reverse=True)]

def answer(question, user, top_k=8):
    filter = {"acl": user.groups}                        # access control on every query
    dense = vector_search(embed(question), k=50, filter=filter)
    lexical = bm25_search(question, k=50, filter=filter)
    candidates = rrf([dense, lexical])[:50]
    best = [c for c, _ in rerank(question, candidates)[:top_k]]
    context = "\n\n".join(f"[{i+1}] ({c.source}) {c.text}" for i, c in enumerate(best))
    prompt = (
        "Answer only from the numbered passages below. "
        "Cite every claim with [n]. If the information is missing, say so.\n\n"
        f"{context}\n\nQuestion: {question}"
    )
    return llm(prompt), best
```

## Reference object model

The following diagram fixes the object vocabulary used throughout the book and in the platform implementation.

```mermaid
classDiagram
    class Document {
        +str id
        +str uri
        +str mime_type
        +str checksum
        +dict metadata
        +list acl
        +chunks() list
    }
    class Chunk {
        +str id
        +str document_id
        +str text
        +int start_offset
        +int end_offset
        +dict metadata
    }
    class Embedding {
        +str chunk_id
        +str model_id
        +int dimension
        +list vector
        +bool normalized
    }
    class Index {
        <<interface>>
        +upsert(chunks)
        +delete(ids)
        +search(query, k, filters) list
    }
    class VectorIndex
    class LexicalIndex
    class Retriever {
        <<interface>>
        +retrieve(query, k, filters) list
    }
    class Reranker {
        +str model_id
        +rerank(query, chunks) list
    }
    class Generator {
        +str model_id
        +generate(prompt) Answer
    }
    class Citation {
        +int number
        +str chunk_id
        +str uri
        +float score
    }
    class Answer {
        +str text
        +list citations
    }
    Document "1" *-- "many" Chunk : split into
    Chunk "1" -- "1..*" Embedding : encoded by
    Index <|.. VectorIndex
    Index <|.. LexicalIndex
    VectorIndex o-- Embedding
    LexicalIndex o-- Chunk
    Retriever --> Index : queries
    Retriever ..> Reranker : candidates
    Reranker ..> Generator : top-k
    Generator --> Answer : produces
    Answer "1" *-- "many" Citation
    Citation --> Chunk : references
```
*Figure: class diagram of the core objects of a RAG system.*

Design notes:

- a `Chunk` can have **several** `Embedding` objects, one per model, which enables a model migration without downtime;
- `Index` is an interface: a vector index and a lexical index implement it, and a hybrid `Retriever` can compose several of them;
- the ACL is carried by the `Document` and copied into the `Chunk` metadata to enable filtering in the index;
- the `Citation` references a `Chunk`, not a `Document`, which makes it possible to point to the exact passage (offsets).

```mermaid
stateDiagram-v2
    [*] --> Discovered
    Discovered --> Extracted : parsing succeeded
    Discovered --> Failed : unsupported format
    Extracted --> Chunked
    Chunked --> Encoded
    Encoded --> Indexed
    Indexed --> Stale : file modified
    Stale --> Extracted : reindexing
    Indexed --> Deleted : file deleted
    Failed --> Discovered : retry
    Deleted --> [*]
```
*Figure: lifecycle of a document in the index.*

## Evaluation basics

The metrics are detailed in the chapter on evaluation. You should, however, know the following ones now:

- **recall@k**: proportion of relevant passages present in the first `k` results. It is the key metric of the first stage, because a missing passage cannot be cited;
- **precision@k**: proportion of relevant results among the first `k`;
- **MRR** (*Mean Reciprocal Rank*): mean of `1 / rank` of the first relevant result;
- **nDCG@k**: normalized discounted cumulative gain, which accounts for graded relevance and position. It is the main BEIR metric [@thakur2021];
- **faithfulness** and **answer relevance**: generation-side metrics that can be evaluated by an LLM judge [@es2023].

```text
recall@k    = |relevant ∩ top_k| / |relevant|
precision@k = |relevant ∩ top_k| / k
MRR         = mean_q ( 1 / rank_first_relevant(q) )
DCG@k       = Σ_{i=1..k} (2^{rel_i} − 1) / log2(i + 1)        nDCG@k = DCG@k / IDCG@k
```

## Vocabulary

*Table: basic vocabulary used in the book.*

| Term | Short definition |
|---|---|
| Corpus | Set of source documents to index |
| Collection | Logical subset of the index (a project, a tenant) |
| Document | Source unit (file, page, ticket) with metadata |
| Chunk | Document fragment, the unit of indexing and retrieval |
| Passage | Chunk returned by the retriever and injected into the prompt |
| Top-k | Number of results kept at a given stage |
| Recall@k | Share of relevant passages found in the top-k |
| Grounding | Anchoring of the answer in the provided passages |
| Citation | Explicit reference from a claim to a passage |
| Retriever | Component that selects passages for a query |
| Reranker | Component that finely reorders a list of candidates |
| Generator | LLM that produces the answer from the augmented prompt |

## Key takeaways

- The LLM is an autoregressive generator bounded by its context window. Its KV cache and prefill make every context token expensive.
- RAG adds an explicit, modifiable, and citable non-parametric memory to the model's parametric memory [@lewis2020].
- The first stage ideally combines dense (semantic) and lexical (exact terms) retrieval. Reranking provides precision.
- Choosing an ANN index is a recall/latency/memory trade-off: HNSW in RAM, IVF-PQ to compress, DiskANN beyond RAM.
- A longer context does not replace good retrieval: the position and selection of passages matter [@liu2023; @xu2023b].
