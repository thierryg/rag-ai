# Retrieval: Dense, Sparse, Hybrid, Reranking, and Late Interaction

This chapter describes the *retrieval* stage of a RAG system: the function that takes a query and returns an ordered list of candidate passages. The quality of generation depends entirely on it: a passage missing from the top-k cannot be cited, however good the LLM is.

There are four broad families of relevance models, which are not mutually exclusive:

- **lexical** or *sparse* retrieval (BM25, SPLADE), based on an inverted index;
- **dense** retrieval (DPR, E5, BGE-M3), based on vector similarity;
- **late interaction** (ColBERT), which compares token vectors;
- **full interaction** (*cross-encoder*), reserved for reranking because it is too expensive as a first stage.

The engines that host these indexes (Qdrant, pgvector, Tantivy, OpenSearch, Zoekt…) and the approximate index algorithms (HNSW [@malkov2016], IVF, Product Quantization [@jegou2011], DiskANN [@subramanya2019]) are compared in the state-of-the-art review (`docs/research/01-STATE_OF_THE_ART.md`, sections "Vector databases" and "Full-text search"). This chapter does not repeat those comparisons; it focuses on **relevance models** and their **composition**.

```mermaid
flowchart LR
    Q["User query"] --> S["Sparse: BM25 / SPLADE"]
    Q --> D["Dense: bi-encoder"]
    Q --> L["Late interaction: ColBERT"]
    S --> F["Fusion: RRF or linear combination"]
    D --> F
    L --> F
    F --> R["Reranking: cross-encoder or LLM"]
    R --> C["Top-n context for the LLM"]
```
*Figure: Overview of the retrieval stages covered in this chapter.*

## Vocabulary and notation

- `q`: query; `d`: document or passage (*chunk*); `D`: corpus of `N` passages.
- **First stage** (*first-stage retrieval*, *candidate generation*): search over the whole corpus; it must be sublinear thanks to an index.
- **Second stage** (*reranking*): precise rescoring of `k` candidates, with cost linear in `k`.
- **Bi-encoder**: query and passage are encoded **separately**; passage vectors are precomputed at indexing time.
- **Cross-encoder**: the `(q, d)` pair is encoded **jointly**; nothing can be precomputed.
- Common metrics: `Recall@k` (fraction of relevant passages present in the top-k), `MRR@k` (reciprocal rank of the first relevant passage), `nDCG@k` (normalized discounted cumulative gain, sensitive to graded relevance).

## Dense Retrieval

### Definition

Dense retrieval represents the query and the passage as fixed-size continuous vectors (a few hundred to a few thousand components) produced by a neural encoder. Relevance is approximated by a dot product or cosine similarity, and the top-k is obtained through nearest-neighbor search (*k-NN*, approximate in practice: *ANN*).

### Origin and publication

- **Sentence-BERT** (Reimers and Gurevych, 2019) [@reimers2019]: a siamese network on top of BERT, with *mean pooling*, trained to produce sentence embeddings comparable by cosine. It makes bi-encoders practical for semantic similarity.
- **ORQA** (Lee et al., 2019) [@lee2019] and **REALM** (Guu et al., 2020) [@guu2020]: dense retrievers learned jointly with a reader.
- **DPR** (Karpukhin et al., 2020) [@karpukhin2020]: a BERT dual encoder for open-domain question answering, trained contrastively with *in-batch* negatives and hard negatives mined from BM25. It is the reference publication for modern dense retrieval.
- **E5** (Wang et al., 2022) [@wang2022]: weakly supervised contrastive pre-training on large amounts of text pairs, followed by fine-tuning; introduces the systematic use of asymmetric `query:` / `passage:` prefixes.
- **BGE-M3** (Chen et al., 2024) [@chen2024]: a single multilingual model that produces three representations (dense, lexical sparse, multi-vector) over long inputs.

### Problem addressed

Lexical retrieval fails when the query and the passage do not use the same words (*vocabulary mismatch*): synonyms, paraphrases, questions phrased in a different language from the document. A learned encoder projects semantically close phrasings into neighboring regions of the vector space.

### How it works

1. **Offline encoding**: each passage `d` is encoded as `E_P(d) ∈ R^h`, optionally normalized (L2 norm = 1), then inserted into an ANN index.
2. **Online encoding**: the query is encoded as `E_Q(q)`. With an asymmetric model, the text is prefixed (for example `query: ` for the query and `passage: ` for the document with E5 [@wang2022]); omitting the prefix degrades quality without any visible error.
3. **Score**: `s(q, d) = E_Q(q) · E_P(d)` (dot product), or cosine if the vectors are normalized.
4. **Search**: the ANN index returns the `k` highest-scoring vectors, with metadata filtering (ACL, collection) during traversal.

**Contrastive training.** For a batch of `B` pairs `(q_i, d_i^+)`, the InfoNCE loss is:

```text
L = - (1/B) Σ_i log [ exp(s(q_i, d_i+)/τ) / ( exp(s(q_i, d_i+)/τ) + Σ_{d- ∈ N_i} exp(s(q_i, d-)/τ) ) ]
```

- `τ` is a temperature;
- `N_i` contains the **in-batch negatives** (the positive passages of the other queries in the batch, free to compute) and optionally **hard negatives**: passages that are lexically close but not relevant, typically drawn from BM25 in DPR [@karpukhin2020].
- The larger the batch, the more negatives there are: this is why these models are trained with very large batches or negative queues.

**Pooling.** The passage vector is either the state of the `[CLS]` token (DPR), the mean of the token states (*mean pooling*, Sentence-BERT, E5), or the state of the last token for encoders derived from decoder LLMs.

**Asymmetry.** A short query and a long passage do not follow the same distribution. Prefixes (or task instructions) tell the model which side it is encoding. Apply the model's convention **exactly**, as documented in its model card.

### Architecture

```mermaid
flowchart LR
    subgraph Indexing
        P["Passages"] --> EP["Passage encoder"]
        EP --> N["L2 normalization"]
        N --> IDX["ANN index: HNSW, IVF-PQ"]
    end
    subgraph Query
        Q["Query + prefix"] --> EQ["Query encoder"]
        EQ --> NQ["L2 normalization"]
    end
    NQ --> SEARCH["k-NN search + ACL filter"]
    IDX --> SEARCH
    SEARCH --> TOPK["Top-k passages and scores"]
```
*Figure: Bi-encoder architecture; passage vectors are computed once at indexing time.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as Client
    participant API as Search service
    participant ENC as Embedding server
    participant VDB as Vector database
    U->>API: text query and filters
    API->>ENC: encode "query: text"
    ENC-->>API: vector of dimension h
    API->>VDB: search k, ACL filter
    VDB-->>API: identifiers, scores, payload
    API-->>U: top-k passages
```
*Figure: Dense retrieval sequence; a single call to the embedding model per query.*

### Algorithm

```python
# Assumed abstractions:
#   embed(texts: list[str]) -> list[list[float]]   # encoder of the chosen model
#   ann_index.add(ids, vectors, payloads) ; ann_index.search(vector, k, filter)
#   normalize(v) -> v / ||v||
QUERY_PREFIX, PASSAGE_PREFIX = "query: ", "passage: "   # E5 convention, adapt to the model

def index_passages(passages):
    vectors = embed([PASSAGE_PREFIX + p.text for p in passages])
    ann_index.add([p.id for p in passages],
                  [normalize(v) for v in vectors],
                  [p.metadata for p in passages])

def dense_search(query, k, acl_filter):
    qv = normalize(embed([QUERY_PREFIX + query])[0])
    return ann_index.search(qv, k=k, filter=acl_filter)   # [(id, cosine), ...]
```

### Cost and complexity

- **Indexing**: one forward pass per passage; the dominant GPU cost of ingestion. Storage: `N × h × bytes`, for example 1 million passages at dimension 1024 in float32 = 4.1 GB raw (direct computation), before quantization.
- **Query**: one encoder call (a few milliseconds on GPU), followed by a sublinear ANN search.
- **LLM calls**: none.
- **Model change**: a full reindex is mandatory, since the vector spaces of two models are not comparable.

### Advantages

- Robust to paraphrases, synonyms, and, with a multilingual model, cross-language queries.
- Low and predictable latency; passages are encoded only once.
- A wide range of open models, comparable on MTEB [@muennighoff2022].

### Limitations and risks

- Weak on **rare and exact terms**: identifiers, error codes, function names, regulatory references.
- Variable out-of-domain generalization: on BEIR, dense retrievers did not consistently beat BM25 zero-shot, according to the benchmark's authors [@thakur2021].
- Limited input window: text beyond it is silently truncated.
- Opacity: a bad result is hard to explain.
- Silent configuration errors (prefixes, normalization, cosine vs. dot-product metric).

### Open-source implementations

sentence-transformers, FlagEmbedding (BGE), Text Embeddings Inference, Infinity, llama.cpp in embedding mode; indexes: FAISS [@douze2024], Qdrant, pgvector, LanceDB, Milvus.

### When to use it / when to avoid it

- **Use it** for natural-language questions over prose, documentation, tickets, and multilingual exchanges.
- **Avoid it on its own** for code, logs, or identifier catalogs: combine it with a lexical stage (see Hybrid RAG).

## Sparse Retrieval

### Definition

*Sparse* retrieval represents a text as a vocabulary-sized vector in which almost every component is zero. The score is a dot product computed efficiently through an **inverted index** (term → list of documents). There are two sub-families: **statistical** models (TF-IDF, BM25) and **learned** models (SPLADE).

### Origin and publication

- **BM25** is the culmination of the *Probabilistic Relevance Framework*; the reference synthesis is Robertson and Zaragoza (2009) [@robertson2009].
- **SPLADE** (Formal et al., 2021) [@formal2021]: a learned sparse model that uses BERT's *masked language modeling* head to weight terms and to **expand** the query and the document with terms absent from the text.

### Problem addressed

BM25 provides robust lexical relevance with no training; it is interpretable and very fast. SPLADE keeps the inverted-index infrastructure while reducing *vocabulary mismatch* through learned expansion.

### How it works

**BM25.** For a query made of terms `t`:

```text
score(d, q) = Σ_{t ∈ q} IDF(t) · tf(t,d) · (k1 + 1) / ( tf(t,d) + k1 · (1 − b + b · |d| / avgdl) )
IDF(t)      = log( (N − df(t) + 0.5) / (df(t) + 0.5) + 1 )
```

- `tf(t,d)`: frequency of the term in the passage; `df(t)`: number of passages that contain it;
- `k1` controls frequency **saturation** (beyond a few occurrences, a term adds almost nothing);
- `b` controls **length normalization** (`b = 0`: none; `b = 1`: full);
- the usual values (`k1` between 1.2 and 2.0, `b = 0.75`) are listed in the state-of-the-art review. Several variants of the IDF formula coexist across engines, which is why scores differ between Lucene, Tantivy, and Python libraries.

BM25 quality depends as much on the **analyzer** as on the formula: tokenization, lowercasing, per-language *stemming*, stop words, and splitting of `camelCase` and `snake_case` for code.

**SPLADE.** For each token `i` of the input and each vocabulary term `j`, the MLM head produces a logit `w_ij`. The weight of term `j` is:

```text
w_j = aggregation_i  log(1 + ReLU(w_ij))
```

The aggregation over tokens is a sum in the initial version [@formal2021]; SPLADE v2 uses a max [@formal2021b]. A sparsity regularizer (a FLOPS-style penalty) forces most `w_j` to zero so that the inverted index stays efficient. The resulting vector contains terms **absent** from the text (expansion).

### Architecture

```mermaid
flowchart LR
    subgraph Indexing
        T["Passages"] --> A["Analyzer: tokenization, stemming"]
        A --> II["Inverted index: term to postings"]
        T --> SP["Optional SPLADE encoder"]
        SP --> II
    end
    Q["Query"] --> AQ["Same analyzer or encoder"]
    AQ --> W["WAND / Block-Max WAND traversal"]
    II --> W
    W --> K["Top-k BM25 or SPLADE scores"]
```
*Figure: Sparse retrieval over an inverted index, statistical or learned.*

### Query walkthrough

Identical to dense retrieval, with the encoder replaced by the analyzer (BM25, no model call) or by the SPLADE encoder (one forward pass). The engine traverses the posting lists of the query terms and maintains a heap of the `k` best scores.

### Algorithm

```python
# Assumed abstractions:
#   analyze(text) -> list[str]                   # same tokenization + normalization as at indexing
#   postings(term) -> list[(doc_id, tf)]         # inverted index lookup
#   df(term), doc_len(doc_id), N, avgdl          # collection statistics
import math, heapq
from collections import defaultdict

def bm25_search(query, k, k1=1.2, b=0.75):
    scores = defaultdict(float)
    for t in set(analyze(query)):
        idf = math.log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
        for doc_id, tf in postings(t):
            norm = k1 * (1 - b + b * doc_len(doc_id) / avgdl)
            scores[doc_id] += idf * tf * (k1 + 1) / (tf + norm)
    return heapq.nlargest(k, scores.items(), key=lambda x: x[1])
```

Real engines avoid traversing every list by using WAND / Block-Max WAND, which skip documents that cannot enter the top-k.

### Cost and complexity

- **BM25**: no GPU; a compact index (often a fraction of the text size); latency on the order of a millisecond on one node for medium-sized corpora; native incremental updates.
- **SPLADE**: one encoder forward pass per passage at indexing time and per query; a larger index than BM25 because of expansion; traversal latency depends on the sparsity achieved.
- **LLM calls**: none.

### Advantages

- **Exact** matching of rare terms, identifiers, codes, versions, and proper nouns.
- Explainable: the terms that contributed to the score can be displayed.
- Robust zero-shot: BM25 remains a hard-to-beat out-of-domain baseline according to BEIR [@thakur2021].
- Small footprint; no reindexing when the embedding model changes.

### Limitations and risks

- BM25 ignores synonyms and paraphrases and is sensitive to typos.
- The analyzer must be tuned per language and per content type; poor code splitting ruins symbol search.
- SPLADE is tied to a training vocabulary and language; its expansion weights are less readable than BM25.

### Open-source implementations

Lucene (through OpenSearch, Solr), Tantivy, SQLite FTS5, Pyserini, rank_bm25, bm25s; SPLADE: the naver/splade repository, sentence-transformers (`SparseEncoder`), Qdrant sparse vectors; BGE-M3 also provides lexical weights [@chen2024].

### When to use it / when to avoid it

- **Always** as a component of a hybrid system, and as a baseline in evaluation.
- **Avoid it on its own** for heavily rephrased or multilingual conversational queries.

## BM25 RAG

### Definition

A "BM25 RAG" is a RAG pipeline whose only retriever is lexical: the passages returned by BM25 are injected as is into the prompt. It is the simplest form of RAG after dense *Naive RAG*, and the oldest: open-domain question-answering systems used a TF-IDF/bigram retriever before dense retrievers arrived, as DrQA did [@chen2017].

### Origin and publication

This is not a technique published under this name, but an **engineering pattern** that combines BM25 [@robertson2009] with a generative reader. DrQA [@chen2017] is an ancestor (lexical retriever + extractive reader). The name "BM25 RAG" appears in popular-science classifications [@rajacsp-rag20].

### Problem addressed

Provide a working RAG **without an embedding model** or GPU, with explainable results, or serve needs dominated by exact matching.

### How it works

1. Analyze and index the passages in an inverted index.
2. Optionally, have the LLM rewrite the query into **keywords** (natural-language questions contain many weakly discriminative terms).
3. Retrieve the BM25 top-k.
4. Build the prompt with the passages and their references, then generate.

**Cases where BM25 beats dense retrieval** (a common engineering observation, consistent with the BEIR zero-shot results [@thakur2021]):

- identifiers: `ERR_CONN_RESET`, `CVE-…`, ticket numbers, article references;
- code symbols: function, class, and configuration variable names;
- rare terms or neologisms absent from the encoder's training corpus;
- numbers, versions, product codes, IP addresses;
- highly specialized domains (legal, biomedical) where a general-purpose encoder has not learned the vocabulary.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> RW["Optional keyword rewriting"]
    RW --> BM["BM25 index"]
    BM --> P["Prompt with top-k passages"]
    Q --> P
    P --> LLM["LLM"]
    LLM --> A["Cited answer"]
```
*Figure: Purely lexical RAG pipeline.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant L as LLM
    participant B as BM25 engine
    U->>O: question
    O->>L: extract keywords, optional
    L-->>O: keywords
    O->>B: top-k search
    B-->>O: passages and scores
    O->>L: prompt with context
    L-->>O: answer
    O-->>U: answer and citations
```
*Figure: BM25 RAG sequence with optional keyword rewriting.*

### Algorithm

```python
# Assumed abstractions: llm(prompt) -> str ; bm25_search(query, k) -> [(doc, score)]
def bm25_rag(question, k=8, rewrite=True):
    query = llm(f"List the search keywords for: {question}") if rewrite else question
    hits = bm25_search(query, k)
    context = "\n\n".join(f"[{i+1}] {d.text}" for i, (d, _) in enumerate(hits))
    return llm(f"Answer, citing [n].\nContext:\n{context}\nQuestion: {question}")
```

### Cost and complexity

Zero or one LLM call before retrieval, one generation call; no GPU for retrieval; a small index; continuous updates.

### Advantages

Simplicity, minimal cost, explainability, excellent on identifiers and code, no dependency on an embedding model.

### Limitations and risks

Low recall on paraphrased questions; strong dependency on the language analyzer; LLM rewriting can add wrong terms.

### Open-source implementations

Any full-text engine (Tantivy, Lucene/OpenSearch, SQLite FTS5); LangChain `BM25Retriever`, LlamaIndex `BM25Retriever`, Haystack `InMemoryBM25Retriever`.

### When to use it / when to avoid it

- **Use it** as the minimal profile (a machine without a GPU), for identifier or log corpora, or as a fallback when the embedding service is unavailable.
- **Avoid it** as the only retriever for a prose knowledge base queried in natural language.

## Hybrid RAG

### Definition

*Hybrid RAG* runs at least two retrievers of different kinds, typically lexical (BM25 or SPLADE) and dense, then **fuses** their lists into a single ranking before generation.

### Origin and publication

Fusing the results of several systems (*data fusion*, *rank fusion*) is a long-standing topic in information retrieval; RRF [@cormack2009] is the reference method. Combining BM25 and dense retrieval is a widespread engineering practice, with no single founding publication under the name "Hybrid RAG"; the survey by Gao et al. classifies it among Advanced RAG optimizations [@gao2023].

### Problem addressed

The errors of lexical retrieval (paraphrases) and dense retrieval (exact terms) are **weakly correlated**: fusion raises recall above that of each component taken alone.

### How it works

1. Run retrievers `R_1 … R_m` in parallel, each with its own `k_i` (often larger than the final `k`, for example a few dozen).
2. Fuse:

**a) Linear combination of normalized scores**

```text
s(d) = α · norm(s_dense(d)) + (1 − α) · norm(s_bm25(d))
min-max : norm(x) = (x − min) / (max − min)       over the returned list
z-score : norm(x) = (x − μ) / σ                   over the returned list
```

A document absent from a list receives a default value (0 with min-max), which is itself an arbitrary choice.

**b) Rank fusion (RRF)**: see the next section; only position matters.

**Problems with score normalization**:

- the distributions are not comparable: BM25 is unbounded and depends on query length; the cosine of a given model often lives in a narrow interval;
- min-max depends on the **min and max of the truncated list**, and therefore on `k` and on the query; a tiny gap between cosines is stretched over `[0, 1]`;
- z-score assumes a roughly normal distribution and becomes unstable for small `k`;
- `α` must be learned on an annotated set and drifts when the corpus or the model changes.

*Illustrative example (values made up for the computation)*: BM25 returns 18.2 / 12.1 / 3.0 and dense returns 0.82 / 0.80 / 0.79. After min-max, BM25 gives 1 / 0.40 / 0 and dense gives 1 / 0.33 / 0: a cosine gap of 0.02 becomes a gap of 0.67, as influential as the BM25 gap of 6.1.

### Architecture

```mermaid
flowchart LR
    Q["Query"] --> BM["BM25 top-k1"]
    Q --> DE["Dense top-k2"]
    Q --> SP["SPLADE top-k3, optional"]
    BM --> FU["RRF or linear fusion"]
    DE --> FU
    SP --> FU
    FU --> DD["Deduplication by chunk identifier"]
    DD --> RR["Optional reranking"]
    RR --> G["Generation"]
```
*Figure: Hybrid RAG fusing several retrievers.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant E as Embedding server
    participant V as Vector index
    participant B as BM25 index
    O->>E: encode the query
    par parallel retrieval
        O->>B: BM25 top-k1
        B-->>O: lexical list
    and
        E-->>O: query vector
        O->>V: k-NN top-k2
        V-->>O: dense list
    end
    O->>O: fusion and deduplication
```
*Figure: The retrievers are queried in parallel; latency is that of the slowest one.*

### Algorithm

```python
# Assumed abstractions: bm25_search(q, k), dense_search(q, k) -> [(doc_id, score)] sorted
def minmax(hits):
    if not hits: return {}
    lo, hi = min(s for _, s in hits), max(s for _, s in hits)
    return {d: (s - lo) / (hi - lo) if hi > lo else 1.0 for d, s in hits}

def hybrid_linear(query, k=10, alpha=0.5, k_each=50):
    a = minmax(dense_search(query, k_each))
    b = minmax(bm25_search(query, k_each))
    fused = {d: alpha * a.get(d, 0.0) + (1 - alpha) * b.get(d, 0.0) for d in a.keys() | b.keys()}
    return sorted(fused.items(), key=lambda x: -x[1])[:k]
```

### Cost and complexity

The sum of the retrievers' costs in compute, the maximum in latency if they run in parallel; fusion in `O(k1 + k2)`; double storage (inverted index + vector index) unless the engine is unified (sparse and dense vectors in the same collection).

### Advantages

Robust recall gain, little tuning with RRF, graceful degradation if one retriever goes down.

### Limitations and risks

Two indexes to keep consistent (same chunks, same ACLs, same deletions); the linear combination requires per-corpus tuning; fusion increases the number of candidates to rerank.

### Open-source implementations

Qdrant (Query API, RRF and DBSF fusion), Weaviate (native hybrid), OpenSearch (normalization and RRF pipelines), Milvus, Vespa, LanceDB; LangChain `EnsembleRetriever`, LlamaIndex `QueryFusionRetriever`, Haystack.

### When to use it / when to avoid it

- **Use it by default** on any mixed corpus (documentation + code + tickets).
- **Avoid it** only under extreme resource constraints (BM25 alone is then preferable) or if an evaluation shows that one component adds nothing.

## Reciprocal Rank Fusion

### Definition

*Reciprocal Rank Fusion* (RRF) fuses several rankings by assigning each document the sum of the reciprocals of its ranks, offset by a constant `k`. It ignores score values.

### Origin and publication

Cormack, Clarke, and Büttcher, SIGIR 2009 [@cormack2009]. The authors compare RRF with Condorcet and with learning-to-rank methods, and use `k = 60`, the value most engines adopt as their default.

### Problem addressed

Fuse lists whose scores are not comparable, **without normalization or training**.

### How it works

```text
RRF(d) = Σ_{r ∈ R}  1 / (k + rank_r(d))        rank starting at 1
```

- A document absent from a list receives nothing from that list.
- `k` dampens the gap between the top ranks: with `k = 60`, rank 1 is worth 1/61 ≈ 0.0164 and rank 10 is worth 1/70 ≈ 0.0143. A small `k` favors list heads; a large `k` mostly rewards presence in several lists.
- Weighted variant: `Σ w_r / (k + rank_r(d))`, to favor one retriever.

**Worked example** (computed for this document, `k = 60`):

*Table: Input lists for the RRF example.*

| Rank | BM25 | Dense |
|---|---|---|
| 1 | d1 | d2 |
| 2 | d3 | d1 |
| 3 | d2 | d4 |

*Table: RRF score computation with k = 60.*

| Doc | BM25 contribution | Dense contribution | RRF | Final rank |
|---|---|---|---|---|
| d1 | 1/61 = 0.016393 | 1/62 = 0.016129 | 0.032522 | 1 |
| d2 | 1/63 = 0.015873 | 1/61 = 0.016393 | 0.032266 | 2 |
| d3 | 1/62 = 0.016129 | — | 0.016129 | 3 |
| d4 | — | 1/63 = 0.015873 | 0.015873 | 4 |

Reading: d1 (1st and 2nd) beats d2 (3rd and 1st) because `1/61 + 1/62 > 1/63 + 1/61`. Documents present in both lists far outrank those that appear only once, even at the top of a list.

### Architecture

```mermaid
flowchart LR
    L1["List 1: ranks"] --> ACC["Accumulator: sum of 1 / (k + rank)"]
    L2["List 2: ranks"] --> ACC
    L3["List m: ranks"] --> ACC
    ACC --> SORT["Descending sort"]
    SORT --> TOP["Fused top-k"]
```
*Figure: RRF uses only the ranks from each list.*

### Query walkthrough

No external interaction: RRF is a local computation run by the orchestrator or by the search engine (see the Hybrid RAG sequence).

### Algorithm

```python
from collections import defaultdict

def rrf(ranked_lists, k=60, weights=None, top=10):
    """ranked_lists: list[list[doc_id]], each list sorted from best to worst."""
    weights = weights or [1.0] * len(ranked_lists)
    scores = defaultdict(float)
    for w, lst in zip(weights, ranked_lists):
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] += w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])[:top]

# rrf([["d1", "d3", "d2"], ["d2", "d1", "d4"]]) -> d1, d2, d3, d4 (see table)
```

### Cost and complexity

`O(Σ k_i)` in time, negligible; no model call; no training data.

### Advantages

No parameter to learn (apart from `k`), robust to score scales, easy to explain and test, natively available in several engines.

### Limitations and risks

Loses confidence information: a document far ahead at the top of one list is not distinguished from a first place "by default"; sensitive to the depth `k_i` of each list; a mediocre retriever adds noise with the same weight.

### Open-source implementations

Qdrant, OpenSearch, Weaviate, Elasticsearch, Milvus, LangChain `EnsembleRetriever`, LlamaIndex; RAG-Fusion uses it to fuse several reformulations [@raudaschl2023ragfusion; @rackauckas2024].

### When to use it / when to avoid it

- **Use it** as the default fusion for heterogeneous retrievers.
- **Prefer a linear combination** only if an annotated set is available to tune `α` and evaluation shows a gain.

## Re-Ranking RAG

### Definition

*Re-Ranking RAG* adds a **second stage** that reorders the `k` first-stage candidates with a more precise and more expensive model, then passes only the `n` best to the LLM (`n < k`).

### Origin and publication

- **monoBERT** (Nogueira and Cho, 2019) [@nogueira2019]: a BERT cross-encoder that classifies the `[CLS] q [SEP] d` pair as relevant or not, applied to BM25 candidates.
- **monoT5** (Nogueira et al., 2020) [@nogueira2020]: a T5 sequence-to-sequence model asked to generate "true" or "false" for a query-document template; the probability of "true" serves as the score.
- **RankGPT** (Sun et al., 2023) [@sun2023]: a general-purpose LLM directly produces a **permutation** of a list of passages (a *listwise* approach), with a sliding window to handle more candidates than fit in the context.
- The survey by Gao et al. classifies reranking among the post-retrieval optimizations of Advanced RAG [@gao2023].

### Problem addressed

Bi-encoders compress a passage into a single vector **without seeing the query**. The cross-encoder applies attention across all query and passage tokens, which captures negations, constraints, and fine-grained relations. It cannot be applied to the whole corpus, but it can be applied to a few dozen candidates.

### How it works

1. First stage (preferably hybrid): `k` candidates, typically a few dozen.
2. Second stage, one of:
   - **pointwise** (monoBERT, monoT5, BGE rerankers): one score per `(q, d_i)` pair, then sort;
   - **pairwise** (duoBERT, duoT5): comparison of document pairs, quadratic cost;
   - **listwise** (RankGPT): the LLM receives `q` and a window of numbered passages and answers with an ordering; the window slides from the end of the list toward the beginning.
3. Optional threshold: keep only passages whose score exceeds a calibrated value (avoids injecting noise when nothing is relevant).
4. Keep the `n` best for the prompt.

**Cost model.** With a cross-encoder, `k` forward passes per query (batchable): `latency ≈ ceil(k / batch) × t_forward(length q + d)`. Cost grows **linearly in k** and quadratically in sequence length (attention). A listwise LLM reranker costs one or more generation calls per window, which is significantly more expensive and slower.

### Architecture

```mermaid
flowchart LR
    Q["Query"] --> S1["Hybrid first stage, top-k"]
    S1 --> CE["Cross-encoder: k forward passes"]
    Q --> CE
    CE --> TH["Sort and score threshold"]
    TH --> N["Top-n to the prompt"]
    S1 -. "alternative" .-> LW["Listwise LLM reranker"]
    LW --> TH
```
*Figure: Two-stage retrieve-then-rerank pipeline.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant R as Hybrid retriever
    participant X as Reranker
    participant L as LLM
    O->>R: top-k search
    R-->>O: k candidates
    O->>X: batched query-passage pairs
    X-->>O: k scores
    O->>O: sort, threshold, top-n
    O->>L: prompt with n passages
    L-->>O: answer
```
*Figure: The reranker sits between retrieval and generation.*

### Algorithm

```python
# Assumed abstractions:
#   hybrid_search(q, k) -> [doc]
#   cross_encoder(pairs: list[(str, str)]) -> list[float]   # relevance score per pair
#   llm(prompt) -> str
def rerank_rag(question, k=50, n=6, min_score=None, batch=16):
    candidates = hybrid_search(question, k)
    scores = []
    for i in range(0, len(candidates), batch):
        chunk = candidates[i:i + batch]
        scores += cross_encoder([(question, d.text) for d in chunk])
    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
    if min_score is not None:
        ranked = [(d, s) for d, s in ranked if s >= min_score]
    context = "\n\n".join(f"[{i+1}] {d.text}" for i, (d, _) in enumerate(ranked[:n]))
    return llm(f"Context:\n{context}\n\nQuestion: {question}")
```

### Cost and complexity

- Cross-encoder: `O(k)` forward passes, GPU strongly recommended; often the longest stage of a pipeline without an agentic LLM.
- Listwise LLM: `O(k / step)` generation calls; high token cost.
- Storage: no additional index.

### Advantages

Higher precision at the top of the list; a shorter context, so generation is cheaper and less prone to *lost in the middle* [@liu2023]; independent of the first stage, so it can be added without reindexing.

### Limitations and risks

Latency and GPU cost; bounded by first-stage recall (a document that was not retrieved cannot be promoted); long passages truncated to the reranker's window; reranker scores poorly calibrated across queries, hence brittle thresholds; LLM rerankers are sensitive to the initial order and nondeterministic.

### Open-source implementations

sentence-transformers `CrossEncoder`, FlagEmbedding (BGE rerankers), Text Embeddings Inference, Infinity, llama.cpp in reranking mode, the rerankers library, RankLLM, PyGaggle (monoBERT/monoT5); integrations in LangChain, LlamaIndex, and Haystack.

### When to use it / when to avoid it

- **Use it** whenever a GPU is available and precision matters most; essential when the LLM has a small context window.
- **Avoid it** or reduce `k` under tight CPU latency constraints; prefer late interaction or a well-tuned hybrid in that case.

## Late Interaction Retrieval and ColBERT

### Definition

Late interaction encodes the query and the passage **separately** (like a bi-encoder) but keeps **one vector per token**. Relevance is computed with the MaxSim operator: for each query token, find the most similar passage token, then sum.

### Origin and publication

- **ColBERT** (Khattab and Zaharia, SIGIR 2020) [@khattab2020]: introduces late interaction and MaxSim, with token vectors projected to a low dimension.
- **ColBERTv2** (Santhanam et al., 2021) [@santhanam2021]: supervision through distillation from a cross-encoder and **residual compression** of token vectors.
- **PLAID**: a search engine by the same authors for ColBERTv2, based on centroid pruning [@santhanam2022].
- The principle has been extended to page images by ColPali [@faysse2024] and ColQwen2 [@colqwen2024], and BGE-M3 provides a multi-vector mode [@chen2024].

### Problem addressed

Approach the fine granularity of a cross-encoder (contextualized term-to-term matching) while keeping passage representations **precomputable**, and therefore usable as a first stage or as an inexpensive reranker.

### How it works

```text
s(q, d) = Σ_{i ∈ tokens(q)}  max_{j ∈ tokens(d)}  E_q[i] · E_d[j]
```

1. **Indexing**: each passage yields a `|d| × h'` matrix of normalized vectors (ColBERT projects to a low dimension, on the order of a hundred).
2. **Query**: the query is encoded into `|q|` vectors; ColBERT pads the query with `[MASK]` tokens up to a fixed length (*query augmentation*) [@khattab2020].
3. **Candidate search**: for each query vector, an ANN search over all token vectors yields candidate passages.
4. **Exact scoring**: full MaxSim over the candidates.

**Residual compression (ColBERTv2)** [@santhanam2021]: each token vector is represented by the identifier of its nearest centroid plus a **quantized residual** of 1 or 2 bits per dimension. Decompression reconstructs an approximation good enough for MaxSim.

**Storage cost (illustrative computation)**: `bytes ≈ N × L_avg × h' × bytes_per_component`. For 1 million passages of 100 tokens at dimension 128:

- float16: 10^6 × 100 × 128 × 2 = 25.6 GB;
- 2-bit residuals + a 4-byte centroid identifier: 128 × 2 / 8 + 4 = 36 bytes per token, or 3.6 GB;
- compared with a single-vector dense index at 1024 × float32: 4.1 GB, or 128 × float16: 0.26 GB.

### Architecture

```mermaid
flowchart LR
    subgraph Indexing
        P["Passage"] --> EP["Encoder: one vector per token"]
        EP --> CMP["Compression: centroid + residual"]
        CMP --> IX["Multi-vector index"]
    end
    Q["Query"] --> EQ["Encoder: token vectors"]
    EQ --> CAND["Centroid-based candidate generation"]
    IX --> CAND
    CAND --> MS["Exact MaxSim scoring"]
    MS --> TOP["Top-k"]
```
*Figure: ColBERTv2-style late interaction.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant E as ColBERT encoder
    participant I as Multi-vector index
    O->>E: encode the query
    E-->>O: matrix of token vectors
    O->>I: candidates per query vector
    I-->>O: passage identifiers
    O->>I: load and decompress the vectors
    I-->>O: candidate matrices
    O->>O: MaxSim and sort
```
*Figure: Late interaction retrieval sequence.*

### Algorithm

```python
# Assumed abstractions:
#   encode_tokens(text, is_query) -> array[n_tokens, dim]   (normalized rows)
#   candidate_ids(query_matrix, ncand) -> set[doc_id]       (ANN over token vectors)
#   load_matrix(doc_id) -> array[n_tokens, dim]             (decompressed)
import numpy as np

def maxsim(Q, D):
    return float(np.max(Q @ D.T, axis=1).sum())   # max per query token, then sum

def colbert_search(query, k=10, ncand=1000):
    Q = encode_tokens(query, is_query=True)
    scored = [(d, maxsim(Q, load_matrix(d))) for d in candidate_ids(Q, ncand)]
    return sorted(scored, key=lambda x: -x[1])[:k]
```

### Cost and complexity

- Indexing: one forward pass per passage (as with dense retrieval), but storage is multiplied by the number of tokens, then reduced by compression.
- Query: one encoding, `|q|` candidate searches, then `O(ncand × |q| × |d| × h')` for MaxSim; slower than single-vector dense retrieval, much faster than a cross-encoder on the same number of candidates.
- No LLM call.

### Advantages

Good zero-shot quality as reported by the authors [@santhanam2021], interpretability (you can see which tokens matched), reusable as a reranker without reindexing the first stage, natural extension to visual retrieval (ColPali).

### Limitations and risks

High storage and RAM usage; less standard infrastructure (not every vector database supports multi-vectors, see the state-of-the-art review); incremental updates are trickier with compression based on learned centroids; few multilingual models.

### Open-source implementations

Stanford's ColBERT repository (stanford-futuredata), RAGatouille, PyLate, FlagEmbedding (BGE-M3 multi-vector mode), Qdrant, Vespa, Weaviate, LanceDB, Milvus (multi-vectors), byaldi (ColPali).

### When to use it / when to avoid it

- **Use it** when cross-encoder reranking is too slow but single-vector dense retrieval lacks granularity, or for visual page retrieval.
- **Avoid it** on very large corpora with limited RAM, or if the chosen vector database does not support multi-vectors.

## Evaluating a retrieval stage

- **BEIR** [@thakur2021]: a heterogeneous **zero-shot** retrieval benchmark (question answering, fact checking, biomedical, argument retrieval…), with nDCG@10 as the main metric. It shows that the performance of a retriever trained on one domain does not transfer automatically; according to the authors, BM25 is a robust baseline on it.
- **MTEB** [@muennighoff2022]: a multi-task embedding benchmark (retrieval, classification, clustering, STS, reranking…) with a public leaderboard. The average score aggregates heterogeneous tasks: look at the **retrieval column** and at the languages of the target corpus.
- **Internal evaluation**: a set of a few hundred annotated queries on the real corpus is worth more than any public leaderboard. Measure first-stage `Recall@k` (the upper bound of any reranking), then `nDCG@n` after reranking. End-to-end evaluation (faithfulness, answer relevance) is covered with RAGAS [@es2023] in the "Evaluating a RAG System" chapter.
- **Specific domains**: CodeRAG-Bench [@wang2024b] for code, MIRAGE [@xiong2024] for medicine.

## Approach comparison

*Table: Comparison of retrieval families.*

| Approach | Stage | Storage | Query GPU | Exact terms | Paraphrases | Explainability |
|---|---|---|---|---|---|---|
| BM25 | 1st | Low | No | Excellent | Weak | High |
| SPLADE | 1st | Medium | Useful | Good | Good | Medium |
| Dense bi-encoder | 1st | Medium | Useful | Weak | Excellent | Low |
| Hybrid + RRF | 1st | Sum | Useful | Good | Good | Medium |
| ColBERT | 1st or 2nd | High | Useful | Good | Good | Medium |
| Cross-encoder | 2nd | None | Recommended | Good | Excellent | Low |
| Listwise LLM | 2nd | None | Required | Good | Excellent | Low |

*Table: Marginal cost per query (qualitative orders of magnitude).*

| Approach | Model calls | LLM calls | Relative latency |
|---|---|---|---|
| BM25 | 0 | 0 | Very low |
| Dense | 1 encoding | 0 | Low |
| Hybrid + RRF | 1 encoding | 0 | Low |
| ColBERT | 1 encoding + MaxSim | 0 | Medium |
| Cross-encoder top-k | k forward passes | 0 | Medium to high |
| Listwise LLM | — | Several | High |

## Recommended default pipeline

The platform's default pipeline combines the strengths of the previous families. This is an engineering recommendation from this document, to be confirmed by evaluation on the target corpus.

1. Metadata and ACL filters applied **inside** each retriever.
2. BM25 (analyzer suited to the language and to code) and dense retrieval (multilingual model) in parallel, a few dozen candidates each.
3. RRF fusion with `k = 60` [@cormack2009], deduplication by chunk identifier.
4. Cross-encoder reranking of the fused candidates, batched on GPU; fallback without a reranker on the minimal CPU profile.
5. Score threshold and top-n (a few passages); a presentation order that places the best passages at the beginning and end of the context [@liu2023].

```mermaid
flowchart TB
    Q["Query + user identity"] --> F["ACL and metadata filters"]
    F --> BM["BM25 top-k1"]
    F --> DE["Dense top-k2"]
    BM --> RRF["RRF, k = 60"]
    DE --> RRF
    RRF --> DD["Deduplication"]
    DD --> CE["Cross-encoder"]
    CE --> TH["Score threshold"]
    TH --> TN["Ordered top-n"]
    TN --> P["Prompt with citations"]
    P --> LLM["LLM"]
```
*Figure: Recommended default retrieval pipeline: BM25 + dense, RRF, cross-encoder, top-n.*
