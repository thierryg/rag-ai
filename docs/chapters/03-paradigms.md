# Core Paradigms: Naive, Advanced, and Modular RAG

This chapter sets out the analytical framework used throughout the rest of this documentation. The reference survey by Gao et al. [@gao2023] organizes the evolution of *Retrieval-Augmented Generation* (RAG) into three paradigms of increasing maturity: **Naive RAG**, **Advanced RAG**, and **Modular RAG**. The third paradigm was later formalized in a dedicated paper that describes RAG systems as reconfigurable assemblies of modules and operators, in the manner of LEGO bricks [@gao2024].

It is important to be clear about the nature of this taxonomy:

- it is an **academic analytical framework**, proposed by a survey, not a standard or a specification;
- the three paradigms are not mutually exclusive: a production system is often an *Advanced RAG* implemented with a *Modular RAG* architecture;
- the term "RAG" itself comes from Lewis et al. [@lewis2020], whose model couples a differentiable dense *retriever* and a seq2seq generator trained jointly. Today's "Naive RAG", built on a frozen LLM and an augmented prompt, is an engineering simplification of that original idea.

## Evolution of the paradigms

The following figure summarizes the lineage between approaches. Dates correspond to the cited publications; the "Naive" and "Advanced" paradigms are retrospective categories from the survey [@gao2023], not dated founding papers.

```mermaid
timeline
    title Lineage of RAG paradigms
    2017 : DrQA, retriever plus reader for open-domain QA
    2020 : REALM, retrieval-augmented pre-training
         : RAG by Lewis et al., dense retriever and seq2seq generator
    2022-2023 : Frozen LLMs and augmented prompts, a practice labeled Naive RAG
              : Pre- and post-retrieval optimizations, Advanced RAG
    2023 : Survey by Gao et al., Naive, Advanced, Modular taxonomy
    2024 : Modular RAG, reconfigurable modules, operators, and flows
```
*Figure: Historical lineage of RAG paradigms, from open-domain QA to Modular RAG.*

The 2017 and 2020 milestones refer to DrQA [@chen2017], REALM [@guu2020], and RAG [@lewis2020], respectively. The 2022–2023 period covers a diffuse engineering practice with no single founding paper.

```mermaid
flowchart LR
    N["Naive RAG<br/>index, retrieve, generate"] --> A["Advanced RAG<br/>pre- and post-retrieval"]
    A --> M["Modular RAG<br/>modules and operators"]
    N -. "precision and recall limits" .-> A
    A -. "rigidity of the linear pipeline" .-> M
    M --> P1["Linear flow"]
    M --> P2["Conditional flow"]
    M --> P3["Branching flow"]
    M --> P4["Loop flow"]
```
*Figure: Evolution of the three paradigms and the motivation for each transition.*

## Naive RAG

### Definition

**Naive RAG** is the minimal form of RAG: a linear three-step pipeline (*indexing*, *retrieval*, and *generation*) with no intermediate optimization step. Gao et al. describe it as a *Retrieve-Read* framework [@gao2023].

### Origin and publication

- **Concept**: coupling retrieval with generation was introduced by Lewis et al. [@lewis2020], who jointly train a dense retriever (DPR [@karpukhin2020]) and a BART generator.
- **The "Naive RAG" label**: introduced retrospectively by the survey of Gao et al. [@gao2023] to describe the practice, which became common with general-purpose LLMs, of injecting retrieved passages into the prompt of a **frozen** model.
- There is therefore **no single founding publication** for Naive RAG as practiced today: it is an engineering pattern named after the fact.

### Problem addressed

An LLM only knows what it saw during training. Naive RAG addresses three needs:

1. **Private knowledge**: internal documents, source code, and tickets the model has never seen.
2. **Freshness**: information that postdates the model's knowledge cutoff.
3. **Traceability**: the ability to cite the passages that support the answer.

It does so without retraining, which distinguishes it from *fine-tuning*; Ovadia et al. compare these two ways of injecting knowledge [@ovadia2023].

### How it works

1. **Loading and cleaning**: extract text from the source formats (PDF, HTML, Markdown, code, and so on).
2. **Chunking**: split into fixed-size *chunks*, often with an *overlap*.
3. **Encoding**: an *embedding* model, for example a bi-encoder [@reimers2019], turns each chunk into a dense vector `v = E(chunk)`.
4. **Indexing**: vectors are stored in an approximate nearest neighbor (ANN) index, for example HNSW [@malkov2016] or a FAISS index [@douze2024].
5. **Query encoding**: `q = E(question)` with the same model.
6. **Top-k retrieval**: select the `k` chunks that maximize a similarity measure, typically cosine `sim(q, v) = (q · v) / (‖q‖ ‖v‖)`.
7. **Augmentation**: concatenate the chunks into a prompt template (`context + question + instructions`).
8. **Generation**: the LLM produces the answer from the augmented prompt.

### Architecture

```mermaid
flowchart LR
    subgraph Indexation["Offline indexing"]
        D["Documents"] --> L["Loading and cleaning"]
        L --> C["Fixed-size chunking"]
        C --> E1["Embedding model"]
        E1 --> V[("Vector index")]
    end
    subgraph Requete["Online query path"]
        Q["Question"] --> E2["Embedding model"]
        E2 --> R["Top-k retrieval"]
        V --> R
        R --> P["Augmented prompt"]
        Q --> P
        P --> G["Generator LLM"]
        G --> A["Answer"]
    end
```
*Figure: Naive RAG architecture, with an offline indexing phase and a linear query path.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant E as Embedder
    participant V as Vector index
    participant L as LLM
    U->>O: question
    O->>E: encode the question
    E-->>O: vector q
    O->>V: top-k search for q
    V-->>O: k chunks and scores
    O->>O: build the augmented prompt
    O->>L: prompt
    L-->>O: generated answer
    O-->>U: answer and sources
```
*Figure: Naive RAG query sequence, with a single retrieval call and a single LLM call.*

### Algorithm

```python
# Assumed abstractions:
#   embed(text) -> list[float]               : embedding model
#   index.search(vector, k) -> list[Chunk]   : ANN index (HNSW, IVF...)
#   llm(prompt) -> str                       : frozen LLM
#   split_fixed(text, size, overlap) -> list[str]

def build_index(documents, index, size=512, overlap=64):
    for doc in documents:
        for chunk in split_fixed(doc.text, size, overlap):
            index.add(vector=embed(chunk), payload={"text": chunk, "source": doc.uri})

PROMPT = """Answer the question using only the context.
Context:
{context}
Question: {question}
Answer:"""

def naive_rag(question, index, k=5):
    hits = index.search(embed(question), k=k)          # 1 retrieval call
    context = "\n\n".join(h.payload["text"] for h in hits)
    answer = llm(PROMPT.format(context=context, question=question))  # 1 LLM call
    return answer, [h.payload["source"] for h in hits]
```

### Cost and complexity

*Table: Per-query cost of Naive RAG.*

| Item | Value | Comment |
|---|---|---|
| LLM calls | 1 | generation only |
| Embedding calls | 1 | question encoding |
| Retrieval calls | 1 | top-k ANN, sublinear in N with HNSW |
| Relative latency | baseline (1×) | dominated by generation |
| Storage | N × d × 4 bytes | float32 vectors, excluding index and metadata |
| GPU | optional | useful for embedding and the LLM |

### Advantages

- Simplicity: a few dozen lines, few components, easy to debug.
- Minimal latency and cost.
- No training required.
- An essential *baseline* for measuring the gains of advanced variants.

### Limitations and risks

Gao et al. group Naive RAG failures into three categories [@gao2023], detailed in the "Naive RAG failure modes" section below. In short: imprecise or incomplete retrieval, hallucinated or off-topic generation, and redundant or incoherent augmentation.

### Open-source implementations

LangChain, LlamaIndex, Haystack, txtai, and most vector databases (Qdrant, Chroma, Weaviate, Milvus, pgvector) ship an example "retrieve-then-read" pipeline that corresponds to Naive RAG.

### When to use it / when to avoid it

- **Use it** for prototypes, small and homogeneous corpora, short factual questions, and evaluation baselines.
- **Avoid it** for heterogeneous corpora (code + documents), multi-step questions, strict precision or citation requirements, and ambiguous user queries.

## Naive RAG failure modes

This section details the failure categories described by Gao et al. [@gao2023]. It serves as a "symptom map": each technique presented in the following chapters targets one or more of these symptoms.

```mermaid
flowchart TD
    F["Naive RAG failures"] --> R["Retrieval"]
    F --> G["Generation"]
    F --> A["Augmentation"]
    R --> R1["Low precision"]
    R --> R2["Low recall"]
    R --> R3["Outdated information"]
    G --> G1["Hallucination"]
    G --> G2["Off-topic answer"]
    G --> G3["Toxicity or bias"]
    A --> A1["Redundancy"]
    A --> A2["Incoherence"]
    A --> A3["Over-reliance on context"]
```
*Figure: Tree of Naive RAG failure modes, grouped by pipeline stage.*

### Retrieval failures

- **Low precision**: some of the returned chunks are not relevant. Typical causes: overly long chunks that mix several topics, a general-purpose embedding poorly suited to the domain (code, legal), or an ambiguous query. Consequence: noise in the context, which can mislead the generator.
- **Low recall**: relevant passages exist in the corpus but are not returned. Causes: lexical gap between question and document (*vocabulary mismatch*), exact identifiers (function names, error codes) poorly captured by the dense embedding, `k` too small, or information spread across several chunks.
- **Outdated information**: the index is not resynchronized with the sources, or several versions of the same document coexist without date metadata. The system then answers confidently from a stale state.

### Generation failures

- **Hallucination**: the model produces a claim not supported by the context, either because the context is insufficient or because its parametric knowledge takes over.
- **Off-topic answer** (*irrelevance*): the answer is correct in itself but does not address the question asked, often because the retrieved context covered a neighboring topic.
- **Toxicity or bias**: the retrieved content or the model's knowledge introduces inappropriate content; Naive RAG has no guardrails.

### Augmentation failures

- **Redundancy**: several near-identical chunks (duplicates, successive versions) take up the context window without adding information.
- **Incoherence**: contradictory passages, or passages in different styles, are juxtaposed; the model must arbitrate without criteria.
- **Over-reliance on context**: the model copies the context instead of synthesizing it, or follows it even when it is wrong.
- **Position in the context**: Liu et al. show that LLMs make less effective use of information placed in the middle of a long context than at its beginning or end, a phenomenon named *lost in the middle* [@liu2023]. Naive concatenation order (by descending score) does not account for it.

*Table: Mapping between symptoms and families of remedies.*

| Symptom | Stage | Typical remedies | Chapter |
|---|---|---|---|
| Low precision | Retrieval | reranking, metadata filtering | Advanced RAG |
| Low recall | Retrieval | hybrid search, query expansion, HyDE | Query-Side Optimization |
| Staleness | Indexing | incremental indexing, date metadata | Advanced RAG |
| Hallucination | Generation | compressed context, citation instructions | Advanced RAG |
| Off-topic | Generation | query rewriting, routing | Query-Side Optimization |
| Redundancy | Augmentation | deduplication, compression | Advanced RAG |
| Lost in the middle | Augmentation | context reordering | Advanced RAG |

## Advanced RAG

### Definition

**Advanced RAG** keeps the linear *retrieve-then-read* structure but adds optimization steps **before** retrieval (*pre-retrieval*) and **after** retrieval (*post-retrieval*), along with a better indexing strategy [@gao2023].

### Origin and publication

As with Naive RAG, the label comes from the survey by Gao et al. [@gao2023]. Each optimization grouped under this term, however, has its own publication: for example HyDE [@gao2022] and Query2doc [@wang2023] on the query side, and cross-encoder reranking [@nogueira2019], RECOMP compression [@xu2023], and LongLLMLingua [@jiang2023] on the context side. Advanced RAG is therefore an **umbrella category**, not a single method.

### Problem addressed

It directly targets the failures of Naive RAG: improving retrieval precision and recall, reducing the noise and redundancy injected into the prompt, and limiting the *lost in the middle* effect [@liu2023].

### How it works

Advanced RAG acts at three levels.

#### Indexing optimization

1. **Data granularity**: choose chunk size according to content type (function or class for code, section for a structured document).
2. **Structural chunking**: split along the structure (headings, code AST) rather than by fixed size.
3. **Metadata enrichment**: file path, language, date, author, and version, enabling pre-filtering.
4. **Hierarchical index structures**: small chunks for retrieval, parent chunks for context (see the *Parent Document Retriever* [@langchain-parentdoc] and the *Sentence Window Retriever* [@llamaindex-sentencewindow]).
5. **Alignment**: index hypothetical questions or summaries alongside the raw text.

#### Pre-retrieval (query) optimization

1. **Query rewriting**: reformulate a conversational or ambiguous question.
2. **Expansion**: enrich the query, for example with a generated pseudo-document (Query2doc [@wang2023], HyDE [@gao2022]).
3. **Decomposition**: split a complex question into sub-questions.
4. **Routing**: choose the appropriate index or strategy.

These techniques are detailed in the "Query-Side Optimization" chapter.

#### Post-retrieval (context) optimization

1. **Reranking**: a more expensive model (cross-encoder [@nogueira2019], seq2seq model [@nogueira2020], or LLM [@sun2023]) rescores the `k` candidates and keeps only the best `k' < k`.
2. **Context compression**:
   - *extractive*: select the useful sentences (RECOMP extractive compressor [@xu2023]);
   - *abstractive*: summarize the documents with respect to the question (RECOMP abstractive compressor [@xu2023]);
   - *token-level*: remove low-information tokens according to a question-aware perplexity measure (LongLLMLingua [@jiang2023]).
3. **Deduplication and filtering**: remove near-identical chunks (similarity above a threshold) and those below a minimum score.
4. **Context reordering**: place the most relevant passages at the ends of the prompt to counter the *lost in the middle* effect [@liu2023]. For a sorted list `d1 > d2 > … > dn`, a common order is `d1, d3, d5, …, d6, d4, d2`: the best at the edges, the weakest in the middle. This heuristic is an **engineering pattern** derived from the observation of Liu et al., not a method published by those authors.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> PR["Pre-retrieval<br/>rewriting, expansion, routing"]
    PR --> RET["Top-k retrieval<br/>dense or hybrid"]
    IDX[("Enriched index<br/>metadata, hierarchy")] --> RET
    RET --> RR["Reranking<br/>cross-encoder"]
    RR --> DD["Deduplication and filtering"]
    DD --> CP["Compression<br/>extractive or abstractive"]
    CP --> OR["Reordering<br/>anti lost-in-the-middle"]
    OR --> P["Augmented prompt"]
    P --> G["LLM"]
    G --> A["Cited answer"]
```
*Figure: Advanced RAG architecture, a linear pipeline enriched with pre- and post-retrieval steps.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant L as LLM
    participant R as Retriever
    participant K as Reranker
    participant C as Compressor
    U->>O: question
    O->>L: rewrite the question
    L-->>O: optimized query
    O->>R: top-k search (large k)
    R-->>O: k candidates
    O->>K: rescore (question, candidate)
    K-->>O: best k'
    O->>C: compress with respect to the question
    C-->>O: reduced context
    O->>O: reorder the context
    O->>L: final prompt
    L-->>O: answer
    O-->>U: answer and citations
```
*Figure: Advanced RAG query sequence with rewriting, reranking, compression, and reordering.*

### Algorithm

```python
# Assumed abstractions:
#   llm(prompt) -> str
#   retrieve(query, k) -> list[Doc]          : dense or hybrid, Doc has .text and .score
#   rerank(question, docs) -> list[Doc]      : cross-encoder, returns sorted docs
#   compress(question, docs) -> list[Doc]    : extractive or abstractive
#   near_duplicate(a, b) -> bool             : similarity above a threshold

def rewrite(question, history=()):
    return llm(f"Rewrite as a standalone search query.\nHistory: {history}\nQuestion: {question}")

def dedup(docs):
    kept = []
    for d in docs:
        if not any(near_duplicate(d, k) for k in kept):
            kept.append(d)
    return kept

def edges_first(docs):
    """Best passages at the ends, weakest in the middle."""
    head, tail = [], []
    for i, d in enumerate(docs):              # docs sorted by descending relevance
        (head if i % 2 == 0 else tail).append(d)
    return head + tail[::-1]

def advanced_rag(question, history=(), k=50, k_final=6, min_score=0.0):
    query = rewrite(question, history)                     # +1 LLM call
    candidates = retrieve(query, k=k)                      # large k: favors recall
    ranked = rerank(question, candidates)[:k_final]        # small k': favors precision
    ranked = [d for d in dedup(ranked) if d.score >= min_score]
    context = edges_first(compress(question, ranked))
    prompt = "Context:\n" + "\n---\n".join(d.text for d in context) + f"\nQuestion: {question}\nCite your sources."
    return llm(prompt)                                     # 1 final LLM call
```

### Cost and complexity

*Table: Per-query cost of Advanced RAG compared with Naive RAG.*

| Item | Naive RAG | Advanced RAG |
|---|---|---|
| LLM calls | 1 | 1 to 3 (rewriting, abstractive compression, generation) |
| Retrieval calls | 1 | 1 (or more with multiple expansions) |
| Reranker inferences | 0 | k (one per question-candidate pair) |
| Relative latency | 1× | noticeably higher, driven mostly by the reranker and LLM calls |
| Final prompt tokens | k chunks | reduced by compression |
| GPU | optional | recommended for the reranker |

Cross-encoder reranking costs `O(k)` transformer inferences on the concatenated pair; it is therefore applied to a few dozen candidates, never to the entire corpus.

### Advantages

- Precision and recall gains without changing the generative model.
- Fewer injected tokens thanks to compression, and therefore lower generation cost.
- Each step can be measured separately (recall@k before and after reranking).

### Limitations and risks

- Additional latency accumulates at each step.
- Rewriting can drift from the original meaning of the question.
- Compression can remove a decisive piece of information.
- The pipeline remains **linear and fixed**: a simple question pays the cost of every step, and a complex question gets no additional iteration. This is the main motivation for Modular RAG.

### Open-source implementations

- Rerankers: cross-encoder models from the Sentence-Transformers family, BGE rerankers, and LangChain, LlamaIndex, and Haystack integrations.
- Compression: LLMLingua and LongLLMLingua (Microsoft repository), RECOMP (authors' code).
- Hierarchical retrievers: LangChain's *ParentDocumentRetriever* [@langchain-parentdoc], and LlamaIndex's *SentenceWindowNodeParser* and *AutoMergingRetriever* [@llamaindex-sentencewindow].

### When to use it / when to avoid it

- **Use it** for production systems with quality requirements, large or noisy corpora, and varied questions that are mostly single-step.
- **Avoid it** under very tight latency constraints (inline code completion), or for multi-step reasoning needs that require loops (prefer an iterative Modular or agentic flow).

## Modular RAG

### Definition

**Modular RAG** treats a RAG system as a graph of interchangeable **modules**, themselves composed of **operators**, orchestrated by **routing**, **scheduling**, and **fusion** mechanisms [@gao2024]. Naive and Advanced RAG become special cases: linear flows with a fixed composition.

### Origin and publication

- The paradigm is sketched in the survey by Gao et al. [@gao2023].
- It is formalized by Gao, Xiong, Wang, and Wang in *Modular RAG: Transforming RAG Systems into LEGO-like Reconfigurable Frameworks* [@gao2024], which proposes a three-level organization (modules, sub-modules, operators) and identifies typical **flow patterns**.

### Problem addressed

1. **Rigidity**: the linear pipeline can neither skip retrieval for a trivial question nor iterate for a complex one.
2. **Coupling**: changing the retriever or reranker requires rewriting the orchestration.
3. **Heterogeneity**: the same system must query code, documentation, and structured databases with different strategies.
4. **Integration of recent variants**: adaptive, iterative, or self-reflective methods (Self-RAG [@asai2023], FLARE [@jiang2023b], Adaptive-RAG [@jeong2024]) are naturally expressed as conditional or loop flows.

### How it works

#### Three levels of decomposition

According to Gao et al. [@gao2024]:

1. **Modules**: the major stages of the process, for example indexing, pre-retrieval, retrieval, post-retrieval, generation, and orchestration.
2. **Sub-modules**: functional refinements within a module (in retrieval: retriever selection, retriever fine-tuning, and so on).
3. **Operators**: elementary functional units (a splitter, a query rewriter, a reranker, a compressor).

#### Orchestration

- **Routing**: choose, for a given query, the execution path or the source (code index, document index, no retrieval). The router can be rule-based, use embedding similarity against route descriptions, use a classifier (such as the complexity classifier in Adaptive-RAG [@jeong2024]), or use an LLM.
- **Scheduling**: decide **when** to trigger retrieval and **when** to stop. Examples: a confidence threshold on generated tokens (FLARE [@jiang2023b]), reflection tokens produced by the model (Self-RAG [@asai2023]), LLM judgment, or a maximum number of iterations.
- **Fusion**: combine the results of several branches, either at the **ranking** level (Reciprocal Rank Fusion [@cormack2009]), at the **answer** level (LLM selection or synthesis), or at the level of output **probabilities**.

#### Flow patterns

Gao et al. [@gao2024] identify several recurring patterns:

1. **Linear**: a fixed sequence of modules; this is Advanced RAG.
2. **Conditional**: a router picks one pipeline among several according to the query.
3. **Branching**: several pipelines run in parallel, and their outputs are then fused. Branching can occur before retrieval (multiple queries) or after it (multiple generations).
4. **Loop**: retrieval and generation are repeated. Three subfamilies: **iterative** (fixed or bounded number of iterations, for example ITER-RETGEN [@shao2023]), **recursive** (progressive deepening or decomposition, for example IRCoT [@trivedi2022]), and **adaptive** (the system decides on its own when to retrieve, for example FLARE [@jiang2023b] or Self-RAG [@asai2023]).

A fifth pattern, **tuning**, covers joint or separate training of the retriever and the generator [@gao2024]; it belongs more to training than to online orchestration.

### Architecture

The following class diagram shows a minimal Modular RAG architecture in which each module implements a common interface and can be replaced without modifying the orchestrator.

```mermaid
classDiagram
    class Operator {
        <<interface>>
        +name str
        +run(state) State
    }
    class State {
        +question str
        +queries list
        +documents list
        +answer str
        +trace list
    }
    class QueryRewriter {
        +run(state) State
    }
    class Retriever {
        <<interface>>
        +run(state) State
    }
    class DenseRetriever
    class BM25Retriever
    class Reranker {
        +top_k int
        +run(state) State
    }
    class Compressor {
        +run(state) State
    }
    class Generator {
        +run(state) State
    }
    class Router {
        +routes dict
        +choose(state) str
    }
    class Fusion {
        +k int
        +merge(rankings) list
    }
    class Scheduler {
        +max_iter int
        +should_continue(state) bool
    }
    class Flow {
        +nodes dict
        +execute(question) State
    }
    Operator <|.. QueryRewriter
    Operator <|.. Retriever
    Operator <|.. Reranker
    Operator <|.. Compressor
    Operator <|.. Generator
    Retriever <|.. DenseRetriever
    Retriever <|.. BM25Retriever
    Flow o-- Operator
    Flow --> Router
    Flow --> Scheduler
    Flow --> Fusion
    Operator ..> State
```
*Figure: Class diagram of a Modular RAG: interchangeable operators orchestrated by a flow, a router, a scheduler, and a fusion module.*

```mermaid
flowchart TD
    Q["Query"] --> RT{"Router"}
    RT -->|"trivial"| G0["Direct generation"]
    RT -->|"documentation"| B1["Dense branch"]
    RT -->|"code"| B2["Lexical and AST branch"]
    RT -->|"complex"| B1
    RT -->|"complex"| B2
    B1 --> F["RRF fusion"]
    B2 --> F
    F --> RR["Reranking"]
    RR --> G["Generation"]
    G --> J{"Judge or scheduler"}
    J -->|"sufficient"| OUT["Answer"]
    J -->|"insufficient"| RW["Rewriting"]
    RW --> RT
    G0 --> OUT
```
*Figure: Modular RAG flow combining conditional routing, parallel branches, fusion, and a correction loop.*

### Query walkthrough

The following state diagram describes the execution of a flow that combines routing and a loop. Each state corresponds to a module; the router and the scheduler decide the transitions.

```mermaid
stateDiagram-v2
    [*] --> Routage
    state "Routing" as Routage
    state "Direct generation" as Direct
    state "Simple retrieval" as Simple
    state "Multi-branch retrieval" as Multi
    state "Ranking fusion" as Fusion
    state "Post-processing" as Post
    state "Generation" as Gen
    state "Evaluation" as Eval
    state "Query rewriting" as Rewrite
    Routage --> Direct : no retrieval
    Routage --> Simple : factual question
    Routage --> Multi : complex question
    Multi --> Fusion
    Fusion --> Post
    Simple --> Post
    Post --> Gen
    Gen --> Eval
    Eval --> [*] : grounded answer
    Eval --> Rewrite : insufficient context and budget left
    Eval --> [*] : budget exhausted
    Rewrite --> Routage
    Direct --> [*]
```
*Figure: State diagram of Modular RAG routing and looping, with a stop condition based on an iteration budget.*

```mermaid
sequenceDiagram
    participant U as User
    participant F as Flow
    participant RT as Router
    participant D as Dense retriever
    participant S as BM25 retriever
    participant FU as Fusion
    participant G as Generator
    participant SC as Scheduler
    U->>F: question
    F->>RT: choose a route
    RT-->>F: multi-branch route
    par Parallel branches
        F->>D: dense search
        D-->>F: ranking A
    and
        F->>S: lexical search
        S-->>F: ranking B
    end
    F->>FU: fuse A and B
    FU-->>F: fused ranking
    F->>G: generate with the context
    G-->>F: draft
    F->>SC: continue?
    SC-->>F: stop
    F-->>U: answer
```
*Figure: Modular RAG query sequence with parallel branches, fusion, and a stop decision.*

### Algorithm

```python
# Assumed abstractions:
#   State : mutable dataclass (question, queries, documents, answer, trace, iteration)
#   Operator : object with run(state) -> state
#   router.choose(state) -> str              : route name
#   scheduler.should_continue(state) -> bool : loop decision
#   rrf(rankings, k=60) -> list[Doc]         : Reciprocal Rank Fusion
from concurrent.futures import ThreadPoolExecutor

class Flow:
    def __init__(self, routes, router, scheduler, post, generator, rewriter, max_iter=3):
        self.routes = routes          # dict: name -> list of branches (each branch = list of operators)
        self.router, self.scheduler = router, scheduler
        self.post, self.generator, self.rewriter = post, generator, rewriter
        self.max_iter = max_iter

    def _run_branch(self, ops, state):
        s = state.copy()
        for op in ops:
            s = op.run(s)
        return s.documents

    def execute(self, question):
        state = State(question=question, iteration=0)
        while True:
            route = self.router.choose(state)                    # conditional flow
            state.trace.append(route)
            branches = self.routes[route]
            if not branches:                                     # "no retrieval" route
                return self.generator.run(state)
            with ThreadPoolExecutor() as pool:                   # branching flow
                rankings = list(pool.map(lambda b: self._run_branch(b, state), branches))
            state.documents = rrf(rankings, k=60) if len(rankings) > 1 else rankings[0]
            for op in self.post:                                 # reranking, compression...
                state = op.run(state)
            state = self.generator.run(state)
            state.iteration += 1
            if state.iteration >= self.max_iter or not self.scheduler.should_continue(state):
                return state                                     # stop condition of the loop flow
            state = self.rewriter.run(state)                     # new query for the next iteration
```

### Cost and complexity

*Table: Modular RAG cost by flow pattern.*

| Pattern | LLM calls | Retrieval calls | Relative latency |
|---|---|---|---|
| Linear | same as Advanced RAG | 1 | Advanced baseline |
| Conditional | +1 with an LLM router, 0 with rules or a classifier | 0 or 1 | can be lower (direct route) |
| Branching | +b with per-branch generation | b in parallel | close to the slowest branch |
| Loop | ×n iterations | ×n | proportional to n |

Here `b` is the number of branches and `n` the number of iterations. Average cost depends heavily on the query distribution: a router that sends simple questions to the direct route can **reduce** the average cost compared with a uniform Advanced RAG, which is the central argument of Adaptive-RAG [@jeong2024].

### Advantages

- Components that can be replaced and tested in isolation (unit tests per operator).
- Cost adapted to query difficulty.
- A unified way to express iterative, adaptive, and agentic variants.
- Traceability: the state and the routing trace can be logged at every step.

### Limitations and risks

- Greater orchestration and debugging complexity (multiple paths, nondeterminism of an LLM router).
- Risk of expensive loops without an explicit iteration or token budget.
- Routing errors: a wrong route degrades quality more than a uniform pipeline does.
- Harder evaluation: each route and the router itself must be measured (see the "Evaluating a RAG System" chapter, for example Ragas [@es2023]).

### Open-source implementations

LangGraph (state graphs), LlamaIndex (*Query Pipelines*, *Workflows*, *RouterQueryEngine*), Haystack (component pipelines with branches), DSPy (composable modules), and FlashRAG (a research toolkit that implements several flows).

### When to use it / when to avoid it

- **Use it** for multi-corpus platforms (code + documents), queries of highly variable complexity, the need to experiment with and compare strategies, and exposure through MCP to different clients.
- **Avoid it** for a single, stable use case where a linear Advanced RAG is enough, or for a team without the observability capacity to track routes.

## Comparison of the three paradigms

*Table: Summary comparison of the Naive, Advanced, and Modular RAG paradigms.*

| Criterion | Naive RAG | Advanced RAG | Modular RAG |
|---|---|---|---|
| Structure | fixed linear | enriched linear | reconfigurable graph |
| Added steps | none | pre- and post-retrieval | routing, scheduling, fusion |
| LLM calls | 1 | 1 to 3 | variable, from 1 to n |
| Query adaptation | none | low | high |
| Implementation complexity | low | medium | high |
| Required observability | low | medium | high |
| Source | practice named by [@gao2023] | category from [@gao2023] | formalized by [@gao2024] |

*Table: Mapping between paradigms and the failures they address.*

| Failure | Naive RAG | Advanced RAG | Modular RAG |
|---|---|---|---|
| Low precision | not addressed | reranking | reranking and routing |
| Low recall | not addressed | expansion, hybrid | branches and fusion |
| Multi-step question | not addressed | partially (decomposition) | iterative loops |
| Overpriced trivial question | not applicable | yes, fixed cost | direct route |
| Context redundancy | not addressed | deduplication, compression | same, per operator |
| Lost in the middle | not addressed | reordering | same, per operator |

## Relationship to the rest of the documentation

- The "Query-Side Optimization" chapter details the operators of the pre-retrieval module.
- The chapters on retrieval, reranking, and adaptive variants (Self-RAG, CRAG, FLARE, Adaptive-RAG) can be read as instantiations of Modular RAG modules and flow patterns.
- The local platform architecture described in this documentation follows the Modular paradigm: each operator is a configurable component, and the MCP server exposes routes as tools.
