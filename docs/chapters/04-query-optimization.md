# Query-Side Optimization

A RAG system is only as good as its retrieval, and retrieval is only as good as the query it receives. Yet a user's question is rarely a good search query: it can be conversational ("and for the previous version?"), ambiguous, too short, phrased in vocabulary that differs from the corpus, or made of several sub-questions. The techniques in this chapter form the **pre-retrieval** module of Advanced RAG and Modular RAG [@gao2023; @gao2024]: they transform the question **before** the retriever is called.

There are four categories of transformation:

- **rewrite**: one output query of better quality (*query rewriting*, *step-back* abstraction);
- **enrich**: a richer query, or a pseudo-document (*query expansion*, Query2doc, HyDE);
- **multiply**: several queries whose results are fused or chained (*multi-query*, RAG-Fusion, decomposition);
- **route**: choose the source or the strategy (*query routing*).

```mermaid
flowchart LR
    Q["User question"] --> T{"Transformation"}
    T -->|"rewrite"| RW["Query Rewriting<br/>Step-back"]
    T -->|"enrich"| EX["Query Expansion<br/>Query2doc, HyDE"]
    T -->|"multiply"| MQ["Multi-Query<br/>RAG-Fusion<br/>Decomposition"]
    T -->|"route"| RO["Query Routing"]
    RW --> R["Retriever"]
    EX --> R
    MQ --> R
    RO --> R
    R --> C["Context for generation"]
```
*Figure: The four categories of query transformation before retrieval.*

## Query Rewriting

### Definition

**Query rewriting** transforms the user's question into a search query that is **self-contained, explicit, and suited to the retriever**, usually with an LLM. The output is a single query that replaces the question for the retrieval step; the original question is still used for generation.

### Origin and publication

- Query reformulation is a long-standing problem in information retrieval.
- In the LLM context, inserting an explicit *rewrite* step before the *retrieve-then-read* scheme, known as **Rewrite-Retrieve-Read**, is the subject of a dedicated publication, which also proposes training a small rewriter model [@ma2023].
- In conversational settings, reformulating the question into a self-contained query has been studied notably in open-domain conversational QA [@qu2020].
- The **step-back** variant, which reformulates the question into a more general, abstract question before searching, was proposed as *step-back prompting* [@zheng2023stepback]. It is treated here as a rewriting pattern.

### Problem addressed

1. **Dialogue dependence**: pronouns and ellipses ("and that one?") make the question unusable on its own.
2. **Noise**: politeness formulas, personal context, and formatting instructions pollute the embedding.
3. **Style gap**: a casual question against a technical corpus.
4. **Overly specific questions**: the step-back variant looks for general principles when the question concerns a specific case that is absent from the corpus.

### How it works

1. Collect the question and, in conversational mode, the last `h` dialogue turns.
2. Call an LLM with a rewriting instruction: resolve references, remove noise, keep exact identifiers (function names, error codes, paths).
3. Optionally, also produce a more general *step-back* version.
4. Run retrieval with the rewritten query or queries.
5. Generate the answer with the **original question** and the retrieved context.

### Architecture

```mermaid
flowchart LR
    H["Dialogue history"] --> RW["Rewriter LLM"]
    Q["Question"] --> RW
    RW --> Q1["Self-contained query"]
    RW -. "step-back option" .-> Q2["Abstract query"]
    Q1 --> R["Retriever"]
    Q2 --> R
    R --> G["Generator LLM"]
    Q --> G
    G --> A["Answer"]
```
*Figure: Rewrite-Retrieve-Read architecture, with the step-back option.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant L as LLM
    participant R as Retriever
    U->>O: and for version 2?
    O->>L: rewrite using the history
    L-->>O: migration procedure to version 2 of module X
    O->>R: search with the rewritten query
    R-->>O: passages
    O->>L: original question and passages
    L-->>O: answer
    O-->>U: answer
```
*Figure: Sequence of a conversational rewrite before retrieval.*

### Algorithm

```python
# Assumed abstractions:
#   llm(prompt) -> str
#   retrieve(query, k) -> list[Doc]
#   generate(question, docs) -> str

REWRITE = """You turn a question into a self-contained search query.
- Resolve pronouns using the history.
- Remove noise (politeness, formatting instructions).
- Keep technical identifiers verbatim (functions, paths, error codes).
History:
{history}
Question: {question}
Query:"""

STEP_BACK = "Write a more general question whose answer would help answer: {question}"

def rewrite_retrieve_read(question, history, k=8, step_back=False):
    query = llm(REWRITE.format(history="\n".join(history[-6:]), question=question)).strip()
    docs = retrieve(query, k=k)
    if step_back:
        docs += retrieve(llm(STEP_BACK.format(question=question)), k=k // 2)
    return generate(question, docs)          # generation sees the original question
```

### Cost and complexity

- Additional LLM calls: 1 (2 with step-back).
- Retrieval calls: 1 (2 with step-back).
- Latency: one extra short LLM call, usually modest if the rewriter is a small local model.
- No additional storage.

### Advantages

- Direct gain on multi-turn conversations.
- Easy to add to an existing pipeline.
- A small model is often enough for this task.

### Limitations and risks

- **Semantic drift**: the rewriter can change the meaning or add an assumption.
- **Identifier loss**: an LLM can "correct" a symbol name or its casing, which ruins a lexical search.
- Systematic latency, even when the question was already good.

### Open-source implementations

LangChain (question-condensing chains for conversation), LlamaIndex (*CondenseQuestionChatEngine*, query transformations), Haystack (prompt components for rewriting).

### When to use it / when to avoid it

- **Use it**: multi-turn chat, long and noisy questions, corpora with highly technical vocabulary.
- **Avoid it**: queries already phrased as searches (exact identifier, file path); very tight latency budgets.

## Query Expansion

### Definition

**Query expansion** enriches the query with additional terms or text to increase **recall** by closing the lexical gap between the question and the relevant documents. There are two families: **classical** expansion through relevance feedback, and **generative** expansion through an LLM, with Query2doc as the reference representative [@wang2023].

### Origin and publication

- **Pseudo-relevance feedback (PRF)**: a classical information retrieval concept. The top documents of a first search are assumed relevant, discriminative terms are extracted from them, and an enriched search is run. The Rocchio algorithm and relevance models are historical forms of it (source needed).
- **Query2doc**: Wang, Yang, and Wei [@wang2023] have an LLM generate, *few-shot*, a pseudo-document that answers the question, then concatenate it to the query. The authors report gains on both lexical (BM25) and dense retrievers, without fine-tuning [@wang2023].

### Problem addressed

- **Vocabulary mismatch**: the user says "crash", the documentation says "segmentation fault".
- **Very short queries**: two or three words provide too little signal, especially to BM25 [@robertson2009].

### How it works

#### Expansion through pseudo-relevance feedback

1. Initial search with query `q`; the top-`m` documents are assumed relevant.
2. Extract the most discriminative terms from these documents (TF-IDF-style weighting).
3. Build `q' = q + added terms`, optionally weighted.
4. Run a second search with `q'`.

#### Generative expansion (Query2doc)

1. Few-shot prompt: a few (query, passage) pairs, then the new query.
2. The LLM generates a pseudo-document `d'`.
3. For a lexical retriever, the query is **repeated** several times before concatenation so that its terms are not drowned out by those of the pseudo-document: `q+ = concat(q × n, d')` [@wang2023].
4. For a dense retriever, `q` and `d'` are simply concatenated with a separator [@wang2023].
5. Search with `q+`.

### Architecture

```mermaid
flowchart LR
    Q["Query q"] --> L["Few-shot LLM"]
    L --> D["Pseudo-document d'"]
    Q --> CAT["Concatenation"]
    D --> CAT
    CAT --> R["BM25 or dense retriever"]
    Q -. "PRF variant" .-> R0["Initial search"]
    R0 -. "extracted terms" .-> CAT
    R --> OUT["Documents"]
```
*Figure: Query2doc-style generative expansion and the pseudo-relevance feedback variant.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant L as LLM
    participant R as Retriever
    O->>L: few-shot examples and query q
    L-->>O: pseudo-document d'
    O->>O: build q+ = repeated q and d'
    O->>R: search with q+
    R-->>O: documents
```
*Figure: Query2doc expansion sequence.*

### Algorithm

```python
# Assumed abstractions:
#   llm(prompt) -> str
#   bm25_search(text, k) -> list[Doc]
#   top_terms(docs, n) -> list[str]   : discriminative terms (e.g., TF-IDF)

FEW_SHOT = "Write a passage that answers the query.\n{examples}\nQuery: {q}\nPassage:"

def query2doc(q, examples, n_repeat=5, k=20):
    pseudo = llm(FEW_SHOT.format(examples=examples, q=q))
    expanded = " ".join([q] * n_repeat) + " " + pseudo   # implicit weighting of q for BM25
    return bm25_search(expanded, k=k)

def prf_expansion(q, m=5, n_terms=10, k=20):
    feedback = bm25_search(q, k=m)                          # documents assumed relevant
    return bm25_search(q + " " + " ".join(top_terms(feedback, n_terms)), k=k)
```

### Cost and complexity

- Query2doc: 1 generative LLM call (longer than a rewrite, since it produces a passage) and 1 search.
- PRF: 0 LLM calls, 2 searches.
- The expanded query is longer: the cost of a BM25 search grows with the number of distinct terms.

### Advantages

- Recall gain, particularly for lexical retrievers.
- PRF: no LLM, very cheap.
- Query2doc: leverages the LLM's parametric knowledge to bring in domain vocabulary.

### Limitations and risks

- **Query drift**: if the top results (PRF) or the pseudo-document (Query2doc) are off topic, expansion amplifies the error.
- Pseudo-document hallucinations: no direct effect on the answer, but they can attract misleading documents.
- On a highly specific private corpus (internal code), the LLM does not know the vocabulary and the benefit shrinks.

### Open-source implementations

Pyserini and Anserini (RM3, a classical form of PRF), Elasticsearch and OpenSearch ("more like this" queries), query transformation modules in LlamaIndex and Haystack.

### When to use it / when to avoid it

- **Use it**: BM25 or hybrid search, short queries, domains covered by the LLM's general knowledge.
- **Avoid it**: exact identifier search; proprietary corpora with jargon unknown to the LLM.

## HyDE

### Definition

**HyDE** (*Hypothetical Document Embeddings*) replaces the embedding of the question with the embedding of a **hypothetical document** generated by an LLM: the search looks for real documents close to this fictitious document, not to the question [@gao2022].

### Origin and publication

Gao, Ma, Lin, and Callan, *Precise Zero-Shot Dense Retrieval without Relevance Labels* [@gao2022]. The paper targets **zero-shot dense retrieval** without annotated relevance data: an instruction-following LLM generates the document, and an unsupervised contrastive encoder encodes it. The authors report performance competitive with retrievers fine-tuned on relevance data, across several tasks and languages [@gao2022].

### Problem addressed

- **Question-document asymmetry**: a short question and a documentation paragraph do not occupy the same region of the embedding space. A hypothetical document has the **shape** of a document and therefore lands closer to the target documents.
- **No training data** to adapt the retriever to the domain.

### How it works

1. Prompt: "Write a passage that answers the question".
2. Generate `N` hypothetical documents `d'_1 … d'_N` (sampling at nonzero temperature).
3. Encode each document: `v_i = E(d'_i)`.
4. Average them, optionally including the question: `v = (E(q) + Σ v_i) / (N + 1)` [@gao2022].
5. Search for the nearest neighbors of `v` in the index of **real documents**.

The key idea is that the encoder acts as a **bottleneck**: the false details of the hypothetical document are partly filtered out, and only its "semantic direction" is kept [@gao2022].

### Architecture

```mermaid
flowchart LR
    Q["Question q"] --> L["LLM"]
    L --> H1["Hypothetical document 1"]
    L --> H2["Hypothetical document N"]
    H1 --> E["Encoder"]
    H2 --> E
    Q --> E
    E --> AVG["Vector average"]
    AVG --> ANN["ANN search"]
    IDX[("Index of real documents")] --> ANN
    ANN --> DOCS["Real documents"]
```
*Figure: HyDE architecture, searching with the average embedding of hypothetical documents.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant L as LLM
    participant E as Encoder
    participant V as Vector index
    O->>L: write N passages answering q
    L-->>O: N hypothetical documents
    O->>E: encode q and the N documents
    E-->>O: N+1 vectors
    O->>O: average v
    O->>V: top-k for v
    V-->>O: real documents
```
*Figure: HyDE search sequence.*

### Algorithm

```python
# Assumed abstractions:
#   llm(prompt, temperature) -> str
#   embed(text) -> numpy.ndarray
#   index.search(vector, k) -> list[Doc]
import numpy as np

HYDE = "Write a short technical passage that answers the question.\nQuestion: {q}\nPassage:"

def hyde(q, index, n=4, k=10, include_query=True):
    hypotheticals = [llm(HYDE.format(q=q), temperature=0.7) for _ in range(n)]  # parallelizable
    vectors = [embed(h) for h in hypotheticals]
    if include_query:
        vectors.append(embed(q))
    v = np.mean(vectors, axis=0)
    return index.search(v / np.linalg.norm(v), k=k)
```

### Cost and complexity

- LLM calls: `N` generations (or one call with `N` samples), each producing a full passage; this is the dominant cost.
- Embeddings: `N + 1`.
- Retrieval: 1.
- Latency: significantly higher than direct retrieval; use it only when the recall gain has been measured.

### Advantages

- No training and no annotation.
- Compatible with any existing dense index.
- Effective when questions and documents have very different shapes.

### Limitations and risks

- If the LLM does not know the topic (internal code, in-house terminology), the hypothetical document steers the search in the wrong direction.
- Generation cost and latency.
- Recent embedding models trained on question-passage pairs reduce the asymmetry that HyDE corrects; the gain must therefore be measured again on each corpus.

### Open-source implementations

The authors' code (HyDE repository), LangChain's *HypotheticalDocumentEmbedder*, LlamaIndex's *HyDEQueryTransform*, Haystack's HyDE components.

### When to use it / when to avoid it

- **Use it**: general-purpose dense retriever without fine-tuning, short questions over written documentation, domains known to the LLM.
- **Avoid it**: code search by identifier, confidential corpora with their own vocabulary, latency-critical paths.

## Query Decomposition

### Definition

**Query decomposition** splits a complex question into simpler **sub-questions**, runs a search for each, and then combines the intermediate answers. It addresses **multi-hop** questions, whose answer requires several facts located in different documents.

### Origin and publication

Decomposition in RAG draws on two *prompting* works:

- **Least-to-Most prompting** by Zhou et al. [@zhou2022]: a first phase decomposes the problem into sub-problems ordered from easiest to hardest, and a second phase solves them sequentially, each answer feeding the next ones.
- **Self-Ask** by Press et al. [@press2022]: the model explicitly asks itself follow-up questions ("Follow up:") before the final answer; the authors show that these follow-up questions can be delegated to a **search engine**. They also introduce the *compositionality gap*: a model can know each fact without being able to compose them [@press2022].

Related work interleaves reasoning and retrieval at each step (IRCoT [@trivedi2022], ReAct [@yao2022]); these are looping flows and are covered with iterative and agentic approaches.

### Problem addressed

- A single search for "Which library used by the authentication module changed its license?" returns neither the dependency list nor the license history.
- The embedding of a composite question is an average of several intents and is not close to any single document.

### How it works

Two modes:

1. **Parallel**: the sub-questions are independent ("compare A and B"); they are searched in parallel and the contexts are merged.
2. **Sequential**: each sub-question depends on the previous answer (multi-hop):
   1. decompose `q` into `[q1, q2, …]` (or generate one follow-up question at a time, as in Self-Ask);
   2. for each `qi`, substitute the previous answers, search, and answer briefly;
   3. accumulate the (sub-question, answer) pairs;
   4. generate the final answer from the initial question and the intermediate answers.

### Architecture

```mermaid
flowchart TD
    Q["Complex question"] --> D["Decomposer LLM"]
    D --> S1["Sub-question 1"]
    D --> S2["Sub-question 2"]
    D --> S3["Sub-question 3"]
    S1 --> R1["Retrieve and answer"]
    R1 -->|"injected answer"| S2
    S2 --> R2["Retrieve and answer"]
    R2 -->|"injected answer"| S3
    S3 --> R3["Retrieve and answer"]
    R1 --> AGG["Final synthesis"]
    R2 --> AGG
    R3 --> AGG
    Q --> AGG
    AGG --> A["Answer"]
```
*Figure: Least-to-most sequential decomposition, where each intermediate answer feeds the next sub-question.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant L as LLM
    participant R as Retriever
    O->>L: complex question, is a follow-up question needed?
    L-->>O: Follow up, sub-question 1
    O->>R: search sub-question 1
    R-->>O: passages
    O->>L: intermediate answer 1?
    L-->>O: answer 1
    O->>L: next follow-up question?
    L-->>O: Follow up, sub-question 2
    O->>R: search sub-question 2
    R-->>O: passages
    O->>L: intermediate answer 2?
    L-->>O: answer 2
    O->>L: any more follow-up questions?
    L-->>O: So the final answer is ...
```
*Figure: Self-Ask-style sequence, where each follow-up question is delegated to the retriever.*

### Algorithm

```python
# Assumed abstractions:
#   llm(prompt) -> str
#   retrieve(query, k) -> list[Doc]
#   parse_list(text) -> list[str]
from concurrent.futures import ThreadPoolExecutor

def decompose(q):
    return parse_list(llm(f"Split into minimal sub-questions, from easiest to hardest:\n{q}"))

def answer_with(q, docs, facts=()):
    ctx = "\n".join(d.text for d in docs)
    return llm(f"Established facts: {list(facts)}\nContext: {ctx}\nQuestion: {q}\nShort answer:")

def decomposition_sequential(q, k=5, max_steps=4):
    facts = []
    for sub in decompose(q)[:max_steps]:
        sub = llm(f"Rewrite the question by substituting the known facts {facts}: {sub}")
        facts.append((sub, answer_with(sub, retrieve(sub, k), facts)))
    return llm(f"Question: {q}\nIntermediate answers: {facts}\nFinal answer:")

def decomposition_parallel(q, k=5):
    subs = decompose(q)
    with ThreadPoolExecutor() as pool:
        contexts = list(pool.map(lambda s: retrieve(s, k), subs))
    docs = [d for ctx in contexts for d in ctx]
    return answer_with(q, docs)
```

### Cost and complexity

- Sequential: about `1 + 2s + 1` LLM calls for `s` sub-questions (decomposition, substitution and answer per step, synthesis) and `s` searches; latency is **proportional** to `s`.
- Parallel: `2` LLM calls and `s` parallel searches; latency close to a single search plus two LLM calls.

### Advantages

- Makes multi-hop and comparative questions possible.
- Each sub-query has a "pure" embedding, which is better for retrieval.
- The intermediate answers form an explainable trace.

### Limitations and risks

- Error propagation: one wrong intermediate answer skews the whole chain.
- Over-decomposition of simple questions, which adds cost and noise.
- Requires an LLM capable of planning; small local models decompose less well.

### Open-source implementations

LlamaIndex's *SubQuestionQueryEngine* and *MultiStepQueryEngine*, LangChain decomposition prompts, the Self-Ask authors' code, DSPy (multi-hop programs).

### When to use it / when to avoid it

- **Use it**: comparative and multi-hop questions, impact analysis in a code repository ("who calls X and which tests cover it").
- **Avoid it**: simple factual questions; combine it with a router that enables decomposition only for questions detected as complex, as Adaptive-RAG proposes [@jeong2024].

## Multi-Query Retrieval

### Definition

**Multi-Query Retrieval** generates several **reformulations** of the same question (same intent, different wording), runs one search per reformulation, and takes the deduplicated **union** of the results.

### Origin and publication

This is an **engineering pattern** popularized by orchestration frameworks (notably LangChain's *MultiQueryRetriever*). **No founding publication** has been identified for this pattern; it is related to classical query-variation techniques. Its variant with rank fusion through RRF is RAG-Fusion (next section).

### Problem addressed

Dense retrieval is sensitive to wording: two paraphrases can return very different top-k results. Multiplying the phrasings makes recall more **robust** to this variance.

### How it works

1. Ask the LLM for `n` reformulations (typically 3 to 5) covering different angles.
2. Run `n` searches in parallel (plus the original question).
3. Take the union of the results and deduplicate by chunk identifier.
4. Optionally, rerank the union.

The difference from **decomposition**: here every query targets the **same** information; in decomposition, each sub-question targets **different** information.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> L["Paraphraser LLM"]
    L --> Q1["Variant 1"]
    L --> Q2["Variant 2"]
    L --> Q3["Variant 3"]
    Q --> R0["Search"]
    Q1 --> R1["Search"]
    Q2 --> R2["Search"]
    Q3 --> R3["Search"]
    R0 --> U["Deduplicated union"]
    R1 --> U
    R2 --> U
    R3 --> U
    U --> RR["Optional reranking"]
```
*Figure: Multi-Query Retrieval, parallel searches over paraphrases followed by a union.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant L as LLM
    participant R as Retriever
    O->>L: generate n reformulations
    L-->>O: n variants
    par Parallel searches
        O->>R: variant 1
        R-->>O: results 1
    and
        O->>R: variant n
        R-->>O: results n
    end
    O->>O: union and deduplication
```
*Figure: Multi-Query Retrieval sequence.*

### Algorithm

```python
# Assumed abstractions:
#   llm(prompt) -> str ; parse_list(text) -> list[str]
#   retrieve(query, k) -> list[Doc]   (unique Doc.id)
from concurrent.futures import ThreadPoolExecutor

def multi_query(q, n=4, k=10):
    variants = [q] + parse_list(llm(f"Give {n} varied reformulations of: {q}"))[:n]
    with ThreadPoolExecutor() as pool:
        results = pool.map(lambda v: retrieve(v, k), variants)
    seen, union = set(), []
    for docs in results:
        for d in docs:
            if d.id not in seen:
                seen.add(d.id)
                union.append(d)
    return union          # rerank it: union order is not a reliable ranking
```

### Cost and complexity

- 1 LLM call, `n + 1` parallel searches.
- The union reaches up to `(n + 1) × k` documents; a reranker or truncation is required before generation.

### Advantages

- Robust recall gain, simple to implement.
- Parallelizable: the added latency is mostly that of the LLM call.

### Limitations and risks

- Without fusion or reranking, the union loses ranking information.
- LLM paraphrases can be too similar to each other (low diversity) or drift.
- Multiplied load on the vector database.

### Open-source implementations

LangChain's *MultiQueryRetriever*, LlamaIndex multi-step transformations, Haystack pipelines with parallel branches.

### When to use it / when to avoid it

- **Use it**: open-ended questions, recall as the priority, a reranker downstream.
- **Avoid it**: an already saturated vector database, exact identifier queries.

## RAG-Fusion

### Definition

**RAG-Fusion** combines multiple query generation with rank fusion through **Reciprocal Rank Fusion** (RRF) [@cormack2009], then generates the answer from the fused ranking [@raudaschl2023ragfusion; @rackauckas2024].

### Origin and publication

- The pattern was proposed by Adrian Raudaschl as a code repository and a blog post titled "Forget RAG, the Future is RAG-Fusion" [@raudaschl2023ragfusion]: it is an **engineering pattern**.
- Zackary Rackauckas published an evaluation of it in an industrial setting (a product support assistant) in *RAG-Fusion: a New Take on Retrieval-Augmented Generation* [@rackauckas2024]. The author reports answers judged more complete, but also answers that were sometimes off topic when the generated queries strayed from the initial question [@rackauckas2024].
- The RRF fusion method comes from information retrieval: Cormack, Clarke, and Büttcher [@cormack2009].

### Problem addressed

Multi-Query Retrieval produces several ranked lists, but the union flattens them. RAG-Fusion keeps a **global ranking** that favors documents ranked well by **several** queries, a sign of robust relevance.

### How it works

1. Generate `n` queries from the question.
2. For each query `i`, obtain a ranked list `L_i`.
3. Compute the RRF score of each document `d`.
4. Sort by descending score and keep the top-`k`.
5. Generate the answer with the original question and the fused documents.

#### Reciprocal Rank Fusion

For a set of rankings `R = {L_1, …, L_n}`:

```text
score_RRF(d) = Σ_{i : d ∈ L_i}  1 / (k + rank_i(d))
```

- `rank_i(d)` is the rank of `d` in list `L_i`, starting at 1;
- a document absent from a list receives **no** contribution from that list;
- `k` is a smoothing constant, set to **60** in the original paper [@cormack2009].

Useful properties:

1. **Insensitive to score scale**: only position matters. This is what makes it possible to fuse heterogeneous scores (dense cosine, BM25 score, scores from different queries) without normalization. RRF is in fact the most common fusion method for hybrid dense + lexical search.
2. **Role of `k`**: it dampens the gap between the very top ranks. With `k = 60`, rank 1 is worth `1/61 ≈ 0.0164` and rank 10 `1/70 ≈ 0.0143`: a document ranked 10th by three lists (`≈ 0.0429`) beats a document ranked 1st by a single list (`≈ 0.0164`). **Consensus** wins over an isolated peak.
3. **Maximum score**: `n / (k + 1)` for a document ranked first in every list.

Example with two lists and `k = 60`:

*Table: Example RRF computation over two rankings, k = 60.*

| Document | Rank in list A | Rank in list B | RRF score |
|---|---|---|---|
| d1 | 1 | 3 | 1/61 + 1/63 ≈ 0.0323 |
| d2 | 2 | absent | 1/62 ≈ 0.0161 |
| d3 | 3 | 1 | 1/63 + 1/61 ≈ 0.0323 |
| d4 | absent | 2 | 1/62 ≈ 0.0161 |

`d1` and `d3`, present in both lists, dominate the documents present in only one list. The "Retrieval: Dense, Sparse, Hybrid, Reranking, and Late Interaction" chapter revisits RRF for dense + BM25 fusion.

A weighted variant assigns a weight `w_i` to each list: `score(d) = Σ w_i / (k + rank_i(d))`, for example to give more weight to the original question. This is an engineering extension, not part of the original paper.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> L["Query generator LLM"]
    L --> Q1["Query 1"]
    L --> Q2["Query 2"]
    L --> Q3["Query n"]
    Q1 --> R1["Ranked list 1"]
    Q2 --> R2["Ranked list 2"]
    Q3 --> R3["Ranked list n"]
    R1 --> F["Reciprocal Rank Fusion<br/>k = 60"]
    R2 --> F
    R3 --> F
    F --> TOP["Fused top-k"]
    TOP --> G["Generator LLM"]
    Q --> G
    G --> A["Answer"]
```
*Figure: RAG-Fusion architecture: multiple queries, RRF fusion, and generation.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant L as LLM
    participant R as Retriever
    U->>O: question
    O->>L: generate n queries
    L-->>O: n queries
    par Parallel searches
        O->>R: query 1
        R-->>O: list 1
    and
        O->>R: query n
        R-->>O: list n
    end
    O->>O: RRF score and sort
    O->>L: original question and fused top-k
    L-->>O: answer
    O-->>U: answer
```
*Figure: RAG-Fusion query sequence.*

### Algorithm

```python
# Assumed abstractions:
#   llm(prompt) -> str ; parse_list(text) -> list[str]
#   retrieve(query, k) -> list[Doc]   (sorted list, unique Doc.id)
#   generate(question, docs) -> str
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

def rrf(rankings, k=60, weights=None):
    """Reciprocal Rank Fusion: score(d) = Σ w_i / (k + rank_i(d)), rank starting at 1."""
    weights = weights or [1.0] * len(rankings)
    scores, by_id = defaultdict(float), {}
    for w, ranking in zip(weights, rankings):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc.id] += w / (k + rank)
            by_id[doc.id] = doc
    return [by_id[i] for i in sorted(scores, key=scores.get, reverse=True)]

def rag_fusion(question, n=4, k_retrieve=20, k_final=8):
    queries = [question] + parse_list(llm(f"Generate {n} search queries related to: {question}"))[:n]
    with ThreadPoolExecutor() as pool:
        rankings = list(pool.map(lambda q: retrieve(q, k_retrieve), queries))
    fused = rrf(rankings, k=60)[:k_final]
    return generate(question, fused)
```

### Cost and complexity

- LLM calls: 2 (query generation, answer).
- Searches: `n + 1`, in parallel.
- RRF fusion: `O(Σ |L_i|)` for accumulation, plus an `O(m log m)` sort over the `m` distinct documents; negligible compared with the rest.
- Latency: about one more LLM call than Naive RAG, plus the slowest search.

### Advantages

- Robust consensus ranking, without score normalization.
- Fusion with no learned parameter (`k = 60` works as a default).
- Combines with hybrid retrieval: each query can produce a dense list and a BM25 list, all fused through RRF.

### Limitations and risks

- Generated queries can drift away from the intent, as Rackauckas's evaluation notes [@rackauckas2024].
- Multiplied cost on the vector database side.
- RRF ignores score magnitude: a document far ahead in a single list can be overtaken by a mediocre document that appears everywhere.

### Open-source implementations

The author's RAG-Fusion repository [@raudaschl2023ragfusion], LangChain's *EnsembleRetriever* (weighted RRF fusion), LlamaIndex's *QueryFusionRetriever* (reciprocal rerank mode), native RRF fusion in Elasticsearch, OpenSearch, Qdrant, Weaviate, and Milvus for hybrid search.

### When to use it / when to avoid it

- **Use it**: open-ended questions, a need for robust recall, combining several heterogeneous retrievers.
- **Avoid it**: precise questions with a single answer, where extra queries mostly add noise; tight latency budgets.

## Query Routing

### Definition

**Query routing** sends each query to the most suitable **collection**, **index**, **retriever**, or **pipeline strategy**. It is the central mechanism of the **conditional** flow in Modular RAG [@gao2024].

### Origin and publication

- Routing is a Modular RAG **architecture pattern** described by Gao et al. [@gao2024].
- Adaptive-RAG [@jeong2024] proposes a learned form of complexity-based routing: a small classifier estimates the complexity of the question and chooses between no retrieval, a single retrieval, and a multi-step strategy.
- The rule-based, embedding-based, and LLM-based routers implemented in frameworks are **engineering patterns** with no single founding publication.

### Problem addressed

- **Heterogeneous sources**: code, documentation, tickets, and structured data require different indexes and retrievers.
- **Cost**: querying every source for every query is needlessly expensive and injects noise.
- **Variable complexity**: a simple question does not need decomposition.

### How it works

The router takes the query and returns one or more routes. There are four implementation families:

1. **Rules**: regular expressions and heuristics (a file path or symbol name → code index; a ticket number → ticket database). Deterministic, free, brittle.
2. **Embedding-based semantic routing**: each route is described by a few examples; the similarity between the query embedding and the centroid of each route's examples is computed: `route = argmax_r cos(E(q), c_r)`, with a minimum threshold below which a default route is chosen.
3. **Trained classifier**: a small model (as in Adaptive-RAG [@jeong2024]) trained on labeled queries.
4. **Router LLM**: the LLM receives the route descriptions and produces a structured choice (JSON, tool call). It can return **several** routes, which triggers a branching flow followed by RRF fusion.

Routing can target:

- the **source**: code collection, documentation, tickets;
- the **method**: dense, BM25, hybrid, graph search;
- the **strategy**: no retrieval, Naive, decomposition, iterative loop;
- the **filters**: metadata extracted from the query (language, time period, repository) for pre-filtering, often called *self-query*.

### Architecture

```mermaid
flowchart TD
    Q["Query"] --> RU{"Rules"}
    RU -->|"identifier detected"| CODE[("Code index<br/>BM25 and symbols")]
    RU -->|"no rule"| SEM{"Semantic router<br/>or LLM"}
    SEM -->|"documentation"| DOC[("Document index<br/>dense")]
    SEM -->|"tickets"| TIC[("Ticket database")]
    SEM -->|"several sources"| MULTI["Parallel branches"]
    SEM -->|"general knowledge"| NONE["No retrieval"]
    MULTI --> CODE
    MULTI --> DOC
    CODE --> FU["RRF fusion"]
    DOC --> FU
    TIC --> FU
    FU --> G["Generation"]
    NONE --> G
```
*Figure: Cascading routing: deterministic rules, then a semantic or LLM router, with branches and fusion.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant RT as Router
    participant C as Code index
    participant D as Docs index
    participant L as LLM
    O->>RT: query
    RT->>RT: rules, then similarity to routes
    RT-->>O: code and docs routes, language filter python
    par
        O->>C: filtered search
        C-->>O: code list
    and
        O->>D: search
        D-->>O: docs list
    end
    O->>O: RRF fusion
    O->>L: generation
    L-->>O: answer
```
*Figure: Sequence of a query routed to two sources with a metadata filter.*

### Algorithm

```python
# Assumed abstractions:
#   embed(text) -> numpy.ndarray (normalized)
#   llm_json(prompt) -> dict                 : structured output
#   SOURCES: dict name -> object with search(query, k, filters)
#   rrf(rankings, k=60) -> list[Doc]
import re
import numpy as np

SYMBOL = re.compile(r"\b[\w.]+\(\)|\b\w+\.(py|go|rs|ts|java)\b|\b[A-Z][a-z]+[A-Z]\w+\b")

class SemanticRouter:
    def __init__(self, examples, threshold=0.45, default="docs"):
        # examples: dict route -> list of representative queries
        self.centroids = {r: np.mean([embed(e) for e in ex], axis=0) for r, ex in examples.items()}
        self.threshold, self.default = threshold, default

    def route(self, q):
        v = embed(q)
        scores = {r: float(v @ c / np.linalg.norm(c)) for r, c in self.centroids.items()}
        best = max(scores, key=scores.get)
        return best if scores[best] >= self.threshold else self.default

def route_query(q, semantic_router, use_llm=False):
    if SYMBOL.search(q):                                   # 1. deterministic rules
        return {"routes": ["code"], "filters": {}}
    if use_llm:                                            # 4. LLM router, multiple routes possible
        return llm_json(f"Choose among {list(SOURCES)} and extract filters for: {q}")
    return {"routes": [semantic_router.route(q)], "filters": {}}   # 2. semantic routing

def routed_retrieve(q, semantic_router, k=10):
    decision = route_query(q, semantic_router)
    rankings = [SOURCES[r].search(q, k=k, filters=decision["filters"])
                for r in decision["routes"] if r in SOURCES]
    if not rankings:
        return []                                          # "no retrieval" route
    return rrf(rankings, k=60) if len(rankings) > 1 else rankings[0]
```

### Cost and complexity

*Table: Cost of the router families.*

| Router | LLM calls | Added latency | Training | Robustness |
|---|---|---|---|---|
| Rules | 0 | negligible | no | brittle outside anticipated cases |
| Semantic | 0 | one embedding | examples per route | good if routes are distinct |
| Classifier | 0 | one light inference | labeled data | good on the learned distribution |
| LLM | 1 | one short LLM call | no | high, but nondeterministic |

### Advantages

- Reduces average cost and noise by querying only the useful sources.
- Makes it possible to specialize indexes, embeddings, and chunking per content type (code and documents).
- A natural extension point for adding a source without changing the rest.

### Limitations and risks

- A routing error rules out the right source from the start: it is a single point of failure.
- Routes must be semantically distinct; overlapping descriptions make the router unstable.
- The router must be evaluated separately (route confusion matrix).
- Common mitigation: a multi-source *fallback* route when confidence is low.

### Open-source implementations

LlamaIndex's *RouterQueryEngine* and selectors, routing through *RunnableBranch* and structured output in LangChain, Haystack's *ConditionalRouter* and routers, the semantic-router library (embedding-based routing), LangChain's *SelfQueryRetriever* for filter extraction.

### When to use it / when to avoid it

- **Use it**: several heterogeneous collections (for example, a platform that indexes code and documents), a highly variable complexity distribution, cost constraints.
- **Avoid it**: a single homogeneous corpus, where the router only adds another source of error.

## Technique comparison

*Table: Comparison of query-side optimization techniques.*

| Technique | Additional LLM calls | Latency | Target gain | Risk |
|---|---|---|---|---|
| Query Rewriting | 1 (2 with step-back) | low | precision, conversation | semantic drift |
| Query Expansion PRF | 0 | low | lexical recall | query drift |
| Query2doc | 1, long generation | medium | recall | misleading pseudo-document |
| HyDE | N generations | high | zero-shot dense recall | domain unknown to the LLM |
| Decomposition | 2 to 2s+2 | high if sequential | multi-hop questions | error propagation |
| Multi-Query | 1 | medium | recall robustness | unranked union |
| RAG-Fusion | 1 | medium | recall and ranking | off-topic queries |
| Query Routing | 0 or 1 | low | precision, cost | wrong route |

*Table: Techniques and the Naive RAG failures they target.*

| Technique | Low recall | Low precision | Multi-hop | Conversation |
|---|---|---|---|---|
| Query Rewriting | partial | yes | no | yes |
| Query Expansion | yes | no | no | no |
| HyDE | yes | partial | no | no |
| Decomposition | partial | partial | yes | no |
| Multi-Query | yes | no | no | no |
| RAG-Fusion | yes | partial | no | no |
| Query Routing | partial | yes | via strategy | no |

These techniques **compose**: a common pipeline chains conversational rewriting, routing, and then RAG-Fusion over the selected source or sources, before reranking. Each step must be justified by a measurement (recall@k, precision, p95 latency) on a representative evaluation set, not added on principle.

## Choosing a technique

```mermaid
flowchart TD
    S["New query"] --> C1{"Depends on the history?"}
    C1 -->|"yes"| RW["Query Rewriting"]
    C1 -->|"no"| C2{"Several heterogeneous sources?"}
    RW --> C2
    C2 -->|"yes"| RO["Query Routing"]
    C2 -->|"no"| C3{"Multi-hop or comparative question?"}
    RO --> C3
    C3 -->|"yes"| DEC["Decomposition"]
    C3 -->|"no"| C4{"Exact identifier?"}
    C4 -->|"yes"| LEX["Direct lexical search"]
    C4 -->|"no"| C5{"Measured recall insufficient?"}
    C5 -->|"no"| DIR["Direct query"]
    C5 -->|"yes"| C6{"Latency budget?"}
    C6 -->|"tight"| EXP["PRF expansion or Multi-Query"]
    C6 -->|"comfortable"| C7{"Domain known to the LLM?"}
    C7 -->|"yes"| HY["HyDE or Query2doc"]
    C7 -->|"no"| RF["RAG-Fusion"]
```
*Figure: Decision tree for choosing a query optimization technique.*

Points to watch on a local platform:

- the transformation LLM calls can be delegated to a **small local model** separate from the main generator, which greatly reduces their cost;
- code identifiers must be **protected** from any rewriting: extract the symbols before transformation and reinject them verbatim;
- every generated query must be **logged** with the routing trace so that drift can be diagnosed.
