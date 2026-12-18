# Hierarchical and Structured RAG

The families in the previous chapters treat the corpus as a **flat set of passages** (*chunks*): each passage is encoded, the nearest neighbors of the query are retrieved, and they are injected into the prompt. This model reaches its limits in two situations:

1. **Global questions** (*query-focused summarization*): "What are the main themes of this corpus?", "Which risks recur across all the incident reports?". No single passage contains the answer. It emerges from aggregating the whole corpus.
2. **Relational and multi-hop questions**: "Which supplier of component X also delivered to customer Y?". The answer requires following relations between entities scattered across different documents.

This chapter presents the approaches that add an **explicit structure** to the corpus: a graph of entities and relations (GraphRAG, LightRAG, HippoRAG, Knowledge Graph RAG) or a tree of summaries (RAPTOR, Hierarchical RAG). The survey by Peng et al. proposes a common framework for the "Graph RAG" family, in three stages: graph-based indexing (*G-Indexing*), graph-guided retrieval (*G-Retrieval*), and graph-enhanced generation (*G-Generation*) [@peng2024].

For tooling choices (graph storage in PostgreSQL, Apache AGE, or Neo4j, the status of Kùzu, the indexing cost of GraphRAG in the platform), see the project's state of the art (`docs/research/01-STATE_OF_THE_ART.md`, sections "Specialized indexing methods" and "Code graph"). The **code graph** (calls, imports, inheritance), extracted by static analysis rather than by an LLM, is covered in the Code RAG chapter.

```mermaid
flowchart TB
    R["Structured RAG"] --> G["Graph family"]
    R --> H["Hierarchical family"]
    G --> G1["GraphRAG (Microsoft)"]
    G --> G2["LazyGraphRAG"]
    G --> G3["LightRAG"]
    G --> G4["HippoRAG"]
    G --> G5["Knowledge Graph RAG"]
    G5 --> G6["Think-on-Graph"]
    G5 --> G7["G-Retriever"]
    H --> H1["RAPTOR"]
    H --> H2["Hierarchical RAG and Tree-based Retrieval"]
    X["Cross-cutting patterns"] --> X1["Entity-centric Retrieval"]
    X --> X2["Multi-hop Retrieval over a graph"]
```
*Figure: Map of the structured approaches presented in this chapter.*

## Vector vs. relational vs. graph retrieval

Before detailing the techniques, three **retrieval models** must be distinguished. They are not mutually exclusive: most Graph RAG systems use vector retrieval as the **entry point** into the graph (entities close to the query are found by embedding similarity), then graph navigation for expansion.

- **Vector retrieval**: each object is a point in an embedding space. The query is encoded in the same space and the *k* nearest neighbors are returned (ANN, *Approximate Nearest Neighbors*, for example HNSW [@malkov2016]). It captures **semantic similarity** but ignores explicit relations.
- **Relational retrieval**: the data are typed tables linked by keys. The SQL query expresses **exact filters, joins, and aggregations**. Relations are exact, but the schema must be known, and semantic similarity is absent (except with a vector extension such as pgvector).
- **Graph retrieval**: the data are nodes and typed edges. Queries express **traversals** (*n*-hop neighborhood, shortest path, patterns) or global algorithms (PageRank, community detection). Two models coexist: the **property graph** (nodes and edges carrying properties, queried with Cypher, openCypher, or GQL) and **RDF** (subject-predicate-object triples, queried with SPARQL).

*Table: Comparison of the three retrieval models.*

| Criterion | Vector | Relational | Graph |
|---|---|---|---|
| Data model | Dense vectors + metadata | Tables, foreign keys | Nodes, typed edges, properties or triples |
| Typical queries | "Passages about X" | Filters, joins, `GROUP BY` | Neighborhood, paths, patterns, PageRank |
| Strengths | Fuzzy semantics, synonyms, multilingual | Exactness, transactions, aggregates | Multi-hop, explicit relations, explainability |
| Weaknesses | No relations, myopic *top-k* | Rigid schema, no semantics | Costly construction, extraction quality |
| Example engines | Qdrant, Milvus, pgvector, FAISS | PostgreSQL, SQLite | Neo4j, Apache AGE, Memgraph, RDF engines |
| Use in RAG | First-level retrieval | ACL filters, metadata, code | Expansion, multi-hop, global summaries |

```mermaid
flowchart LR
    Q["User query"] --> V["Vector retrieval (ANN)"]
    Q --> S["Relational retrieval (SQL)"]
    V --> E["Entry entities and passages"]
    S --> F["Exact filters (ACL, dates, types)"]
    E --> T["Graph traversal (n hops, PPR)"]
    F --> T
    T --> C["Subgraph + source passages"]
    C --> L["Generator LLM"]
    L --> A["Cited answer"]
```
*Figure: Typical combination of the three models: vector retrieval finds the entry points, relational retrieval filters, and the graph expands.*

**Analysis.** In a local RAG intended for engineers, PostgreSQL can carry all three models: pgvector for ANN, tables for filters, and edge tables queried with recursive CTEs (`WITH RECURSIVE`) for shallow traversals. A graph database is justified only if traversals become deep, frequent, or algorithmic (personalized PageRank, Leiden at scale). This is the position taken in the project's state of the art.

## GraphRAG (Microsoft)

### Definition

GraphRAG is a Microsoft Research method that uses an **LLM** to build a graph of entities and relations from a text corpus, partitions it into **hierarchical communities**, and pre-generates a **summary per community**. These summaries are used to answer global questions through *map-reduce* aggregation [@edge2024].

### Origin and publication

Edge et al., "From Local to Global: A Graph RAG Approach to Query-Focused Summarization", Microsoft Research, arXiv, 2024 [@edge2024]. The reference implementation is Microsoft's open-source `graphrag` project. The **local search** mode described below comes from that implementation and its documentation, not from the paper, which focuses on global search.

### Problem addressed

Classic vector RAG fails on **global synthesis** (*sensemaking*) questions: the query "what are the main themes?" is semantically similar to no passage, and even if it were, *k* passages do not cover an entire corpus. Conversely, injecting the whole corpus exceeds the context window. GraphRAG precomputes, at indexing time, a hierarchical synthesis of the corpus that the query can exploit at different levels of granularity [@edge2024].

### How it works

**Indexing** (offline, expensive):

1. **Chunking**: the source documents are split into *text units* (chunks). Chunk size is a trade-off: longer chunks reduce the number of LLM calls but lower extraction recall, as the authors observe [@edge2024].
2. **Element extraction**: for each chunk, an LLM extracts the **entities** (name, type, description), the **relations** between entities (source, target, description) and, optionally, **claims** (factual statements: subject, object, type, status, period, description). The prompts are adapted to the domain with a few examples (*few-shot*).
3. **Gleanings**: the LLM is prompted again one or more times to ask whether it missed any entities, which increases recall without enlarging the chunks [@edge2024].
4. **Element summarization**: the same entity is extracted from many chunks. Its descriptions are merged and then summarized by the LLM into a single description. The same applies to relations.
5. **Graph construction**: entities become nodes, and relations become weighted edges (for example, by number of occurrences).
6. **Community detection**: the **Leiden** algorithm partitions the graph **hierarchically**, recursively, until small communities are obtained. This yields levels C0 (root, a few large communities) to Cn (leaves, many small communities) [@edge2024].
7. **Community reports**: for each community at each level, the LLM writes a **community report** (title, summary, key findings, importance rating). For leaf communities, it relies on the descriptions of entities, relations, and claims, sorted by degree. For higher levels, when the content exceeds the window, it replaces the raw elements with the sub-community reports.
8. **Embeddings**: entity descriptions, text units and, depending on the configuration, reports are encoded for local search.

**Global search** (map-reduce over the reports):

1. Choose a **community level** (the lower the level, the more numerous and fine-grained the reports, and the more expensive the query).
2. The reports of that level are shuffled and then grouped into fixed-size batches (in tokens).
3. **Map**: for each batch, in parallel, the LLM produces an intermediate answer and a **helpfulness score** (from 0 to 100 in the paper). Answers with a score of zero are discarded [@edge2024].
4. **Reduce**: the intermediate answers are sorted by decreasing score and added to the context up to the token limit. The LLM then writes the global answer.

**Local search** (reference implementation):

1. The LLM or an encoder identifies the relevant **entities**: the query embedding is compared with the embeddings of the entity descriptions.
2. From these entities, collect the associated **text units**, the outgoing and incoming **relations**, the **claims** (*covariates*), and the **reports** of the communities they belong to.
3. Each source receives a share of the token budget. Candidates are ranked (for example, by number of relations), then truncated to fit in the window.
4. The LLM generates the answer from this mixed context, citing the element identifiers.

### Architecture

```mermaid
flowchart TB
    D["Source documents"] --> C["Text units (chunks)"]
    C --> X["LLM extraction: entities, relations, claims"]
    X --> GL["Gleanings (re-prompts)"]
    GL --> SU["Description summarization"]
    SU --> G["Entity-relation graph"]
    G --> LE["Hierarchical Leiden"]
    LE --> CR["Community reports C0..Cn"]
    SU --> EM["Entity embeddings"]
    C --> EMT["Text-unit embeddings"]
    CR --> GS["Global search (map-reduce)"]
    EM --> LS["Local search"]
    EMT --> LS
    CR --> LS
    G --> LS
```
*Figure: GraphRAG indexing pipeline and its two search modes.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant S as Report store
    participant M as LLM (map)
    participant R as LLM (reduce)
    U->>O: Global question
    O->>S: Load the reports of the chosen level
    S-->>O: Community reports
    O->>O: Shuffle and split into batches
    par Batches in parallel
        O->>M: Batch 1 + question
        M-->>O: Partial answer + helpfulness score
    and
        O->>M: Batch N + question
        M-->>O: Partial answer + helpfulness score
    end
    O->>O: Drop zero scores, sort, truncate to budget
    O->>R: Sorted partial answers + question
    R-->>O: Global answer
    O-->>U: Answer with references to the reports
```
*Figure: GraphRAG global search: parallel map over batches of community reports, then reduce.*

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant V as Vector index
    participant G as Graph
    participant L as LLM
    U->>O: Question about a specific entity
    O->>V: Question embedding vs. entity descriptions
    V-->>O: Closest entities
    O->>G: Neighborhood of the entities
    G-->>O: Relations, claims, communities
    O->>V: Text units linked to the entities
    V-->>O: Source passages
    O->>O: Rank, allocate the token budget, truncate
    O->>L: Mixed context + question
    L-->>O: Answer citing entities and passages
    O-->>U: Answer
```
*Figure: GraphRAG local search: vector anchoring on entities, then expansion in the graph.*

### Algorithm

```python
# Assumed abstractions:
#   llm(prompt) -> str; llm_json(prompt) -> dict
#   embed(text) -> vector; leiden_hierarchical(graph) -> {level: [community]}
#   chunk(doc, size) -> [str]; count_tokens(text) -> int

def index_graphrag(documents, chunk_size, max_gleanings):
    graph = Graph()
    for doc in documents:
        for unit in chunk(doc, chunk_size):
            elements = llm_json(EXTRACT_PROMPT.format(text=unit))
            for _ in range(max_gleanings):  # re-prompts to improve recall
                more = llm_json(GLEAN_PROMPT.format(text=unit, already=elements))
                if not more["entities"] and not more["relations"]:
                    break
                elements = merge(elements, more)
            graph.add(elements, source=unit)
    for node in graph.nodes():  # merge multiple descriptions
        node.description = llm(SUMMARIZE_PROMPT.format(items=node.descriptions))
        node.vector = embed(node.description)
    levels = leiden_hierarchical(graph)
    reports = {}
    for level in sorted(levels, reverse=True):  # from the leaves to the root
        for community in levels[level]:
            context = community_context(community, reports)  # sub-reports if too long
            reports[community.id] = llm_json(REPORT_PROMPT.format(context=context))
    return graph, levels, reports

def global_search(question, reports_at_level, batch_tokens, final_budget):
    batches = pack_shuffled(reports_at_level, batch_tokens)
    partials = parallel_map(
        lambda b: llm_json(MAP_PROMPT.format(q=question, reports=b)), batches)
    useful = sorted((p for p in partials if p["score"] > 0),
                    key=lambda p: p["score"], reverse=True)
    context, used = [], 0
    for p in useful:
        if used + count_tokens(p["answer"]) > final_budget:
            break
        context.append(p["answer"]); used += count_tokens(p["answer"])
    return llm(REDUCE_PROMPT.format(q=question, partials=context))
```

### Cost and complexity

- **Indexing**: at least one LLM call per chunk, multiplied by (1 + number of gleanings), plus one call per entity or relation to merge, plus one call per community and per level. This is **the** dominant cost item. The project's state of the art describes it as "very expensive" in standard mode.
- **Global search**: one *map* call per batch of reports, plus one *reduce* call. The cost grows with the number of communities at the chosen level. The *map* calls can be parallelized, but latency remains higher than that of a vector RAG.
- **Local search**: one vector search, a few graph reads, and a single LLM call. The cost is close to that of an advanced RAG.
- **Storage**: graph, reports, entity and text-unit embeddings; modest compared with the compute cost.
- **Updates**: adding documents can change the community partition and require regenerating reports. Incremental updates are harder than in a vector index.

### Advantages

- Answers **global synthesis** questions, which are out of reach for vector RAG. The authors report more comprehensive (*comprehensiveness*) and more diverse answers than those of a naive RAG, on two corpora of about one million tokens, evaluated by an LLM judge [@edge2024].
- The community reports form a **navigable map** of the corpus, reusable outside RAG (exploration, audit).
- The community level offers an explicit **tuning knob** between cost and granularity.

### Limitations and risks

- High **indexing cost** that depends on the LLM: changing the model or the prompt requires reindexing.
- **Extraction hallucinations**: wrong entities or relations propagate into the summaries, then into the answers, with no direct link to a source passage at the global level.
- Fragile **entity merging**: homonyms wrongly merged, aliases left unmerged.
- **Evaluation**: LLM-judge evaluation on qualitative criteria does not guarantee factual accuracy.
- Ill-suited to one-off factual questions, for which global search is expensive and less precise than a vector RAG.

### Open-source implementations

`graphrag` (Microsoft, reference implementation), integrations in RAGFlow and Kotaemon, adapters in LlamaIndex. Lightweight reimplementations exist (nano-graphrag). Graph storage can target Neo4j, Parquet files, or PostgreSQL.

### When to use it / when to avoid it

**Use it** for narrative or document corpora of controlled size (reports, transcripts, technology watch) whose users ask **synthesis** questions, and when an LLM indexing budget is available. **Avoid it** for code (a graph extracted by static analysis is more reliable), for highly volatile corpora, and for purely factual needs.

## LazyGraphRAG

### Definition

LazyGraphRAG is a GraphRAG variant presented by Microsoft Research that **defers LLM use** from indexing to query time. The index is built with lightweight NLP techniques. The LLM only comes into play when answering, on the part of the corpus deemed relevant [@microsoft2024lazygraphrag].

### Origin and publication

Microsoft Research blog post, "LazyGraphRAG: Setting a new standard for quality and cost", 2024 [@microsoft2024lazygraphrag]. There is **no peer-reviewed paper**: it is an engineering announcement. The mechanisms were later integrated into the `graphrag` library (the so-called *fast* or NLP indexing mode).

### Problem addressed

GraphRAG's indexing cost rules it out for large corpora, volatile corpora, or one-off queries. LazyGraphRAG targets an indexing cost comparable to that of a vector RAG while retaining the ability to answer global questions [@microsoft2024lazygraphrag].

### How it works

1. **Indexing without an LLM**: classic NLP extracts **noun phrases**, which become concepts. Co-occurrences between concepts form a graph.
2. **Structure**: the concept graph is optimized with graph statistics, then a **hierarchical community** structure is extracted from it, as in GraphRAG but without LLM summaries.
3. **At query time**:
   - the LLM decomposes the question into subqueries;
   - text units are ranked by relevance (vector similarity), then the associated communities are explored by mixing *best-first* and *breadth-first* traversal, with iterative deepening;
   - a lightweight LLM tests the **relevance** of the chunks encountered, within a **relevance-test budget** set by the user;
   - the relevant chunks are used to extract **claims** restricted to the source text, which are then grouped and synthesized into the answer [@microsoft2024lazygraphrag].

The key point is that the statements used in the answer come **only from the source passages** tested at query time, not from pre-generated summaries.

### Architecture

```mermaid
flowchart TB
    D["Documents"] --> C["Chunks"]
    C --> NP["NLP noun-phrase extraction"]
    NP --> CG["Concept co-occurrence graph"]
    CG --> HC["Hierarchical communities (no LLM)"]
    C --> VE["Chunk vector index"]
    Q["Question"] --> SQ["LLM: subqueries"]
    SQ --> EX["Best-first and breadth-first exploration"]
    VE --> EX
    HC --> EX
    EX --> RT["Relevance tests (budget)"]
    RT --> CL["Claim extraction from chunks"]
    CL --> SY["LLM answer synthesis"]
```
*Figure: LazyGraphRAG: a cheap NLP index, with the LLM reserved for query time.*

### Query walkthrough

The sequence follows the previous figure: decomposition, structure-guided exploration, relevance tests until the budget is exhausted, claim extraction, and synthesis. The sequence diagram of GraphRAG local search applies, with the pre-generated reports replaced by relevance tests.

### Algorithm

```python
# Abstractions: noun_phrases(text) -> [str]; vector_rank(q, chunks) -> [chunk]
#   small_llm_is_relevant(q, chunk) -> bool; llm(prompt) -> str
#   communities_of(chunk) -> [community]

def lazy_query(question, index, relevance_budget):
    subqueries = llm(DECOMPOSE_PROMPT.format(q=question)).splitlines()
    claims, tested = [], 0
    for sq in subqueries:
        frontier = vector_rank(sq, index.chunks)     # best-first
        while frontier and tested < relevance_budget:
            chunk = frontier.pop(0)
            tested += 1
            if small_llm_is_relevant(sq, chunk):
                claims += llm(CLAIMS_PROMPT.format(q=sq, text=chunk)).splitlines()
                for comm in communities_of(chunk):     # broadening
                    frontier += [c for c in comm.chunks if c not in frontier]
    return llm(SYNTH_PROMPT.format(q=question, claims=claims))
```

### Cost and complexity

- **Indexing**: NLP and embeddings only. The blog post reports an indexing cost identical to that of a vector RAG and on the order of 0.1% of that of full GraphRAG [@microsoft2024lazygraphrag].
- **Query**: proportional to the **relevance-test budget**, which becomes the main cost/quality trade-off parameter.
- **Storage**: concept graph and vector index, both lightweight.

### Advantages

- Cheap and **reproducible** indexing (no dependency on the LLM).
- Suited to evolving corpora and to *one-off* queries.
- A single budget parameter sets the trade-off. The blog post reports quality competitive with other methods on local and global questions [@microsoft2024lazygraphrag].

### Limitations and risks

- An engineering announcement without peer review: the results are those **reported by Microsoft**.
- Higher query latency than a vector RAG, because the work is moved to query time.
- The co-occurrence graph is noisier than an LLM-extracted graph, and the relations are untyped.

### Open-source implementations

Mechanisms integrated into Microsoft's `graphrag` library (NLP indexing). Third-party reimplementations must be evaluated case by case.

### When to use it / when to avoid it

**Use it** as a first "graph" experiment on a document corpus, or when the corpus changes often. **Avoid it** when low query latency is mandatory, or when typed, explicit relations are required (prefer a Knowledge Graph RAG).

## RAPTOR

### Definition

RAPTOR (*Recursive Abstractive Processing for Tree-Organized Retrieval*) builds a **tree of summaries** on top of the chunks: chunks are clustered by similarity, each cluster is summarized, and the process is repeated on the summaries up to the root. Retrieval runs over all levels of the tree [@sarthi2024].

### Origin and publication

Sarthi et al., "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval", Stanford, ICLR 2024 [@sarthi2024].

### Problem addressed

Short chunks contain only local context. Questions that require integrating several parts of a long document ("what is the character's narrative arc?") find no single passage. RAPTOR provides nodes at **several levels of abstraction**, which can be retrieved together with fine-grained details [@sarthi2024].

### How it works

1. **Leaves**: the text is split into short chunks that respect sentence boundaries, then each chunk is encoded (the authors use an SBERT-style encoder [@reimers2019]).
2. **Dimensionality reduction**: the embeddings are projected into a low dimension with **UMAP**, with a varying number of neighbors to capture first the global structure, then the local structure [@sarthi2024].
3. **Soft clustering**: a **Gaussian mixture model** (GMM) clusters the nodes. A node can belong to several clusters (*soft clustering*), which suits text that covers several topics. The number of clusters is chosen with the **Bayesian information criterion** (BIC).
4. **Re-clustering**: if a cluster exceeds the window of the summarization model, it is split again recursively.
5. **Summarization**: an LLM summarizes the content of each cluster. The summary becomes a parent node, which is encoded in turn.
6. **Recursion**: the process restarts on the nodes of the upper level until clustering is no longer possible (too few nodes).

**Two retrieval modes**:

- **Tree traversal**: start from the root, keep the *k* nodes most similar to the query at each level, then descend to their children. The balance between abstraction and detail is set by the depth and by *k*.
- **Collapsed tree**: flatten the tree and treat all nodes, from all levels, as a single set. Select the most similar ones up to a **token budget**. Granularity then adapts to the question. The authors report better results with this mode [@sarthi2024].

### Architecture

```mermaid
flowchart BT
    C1["Chunk 1"] --> S1["Cluster A summary"]
    C2["Chunk 2"] --> S1
    C3["Chunk 3"] --> S1
    C3 --> S2["Cluster B summary"]
    C4["Chunk 4"] --> S2
    C5["Chunk 5"] --> S3["Cluster C summary"]
    C6["Chunk 6"] --> S3
    S1 --> T1["Level 2 summary (A+B)"]
    S2 --> T1
    S3 --> T2["Level 2 summary (C)"]
    T1 --> R["Root"]
    T2 --> R
```
*Figure: RAPTOR tree; chunk 3 belongs to two clusters (GMM soft clustering).*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant I as Index of all nodes
    participant L as LLM
    U->>O: Question
    O->>I: Search over the flattened tree (collapsed tree)
    I-->>O: Sorted nodes, leaves and summaries mixed
    O->>O: Add nodes up to the token budget
    O->>L: Question + selected nodes
    L-->>O: Answer
    O-->>U: Answer
```
*Figure: RAPTOR query in collapsed-tree mode.*

### Algorithm

```python
# Abstractions: embed(text) -> vector; umap(vectors, n_neighbors, dim) -> vectors
#   gmm_fit_bic(vectors, max_k) -> model (k chosen by BIC)
#   llm_summarize(texts) -> str; count_tokens(text) -> int; cosine(a, b) -> float

def build_raptor(chunks, threshold, max_levels):
    level = [Node(text=c, vector=embed(c), level=0) for c in chunks]
    all_nodes = list(level)
    for depth in range(1, max_levels + 1):
        if len(level) <= 2:  # not enough nodes left to cluster
            break
        low = umap([n.vector for n in level], n_neighbors=..., dim=...)
        model = gmm_fit_bic(low, max_k=len(level) // 2)
        probs = model.predict_proba(low)
        clusters = {}
        for node, p in zip(level, probs):  # multiple membership
            for k, pk in enumerate(p):
                if pk > threshold:
                    clusters.setdefault(k, []).append(node)
        parents = []
        for members in clusters.values():
            summary = llm_summarize([m.text for m in members])
            parents.append(Node(text=summary, vector=embed(summary),
                                level=depth, children=members))
        all_nodes += parents
        level = parents
    return all_nodes

def collapsed_tree_retrieve(question, all_nodes, token_budget):
    q = embed(question)
    ranked = sorted(all_nodes, key=lambda n: cosine(q, n.vector), reverse=True)
    selected, used = [], 0
    for n in ranked:
        if used + count_tokens(n.text) > token_budget:
            break
        selected.append(n); used += count_tokens(n.text)
    return selected
```

### Cost and complexity

- **Indexing**: one LLM call per cluster and per level. Since the number of nodes decreases at each level, the total remains on the order of a fraction of the number of chunks. This is far less than GraphRAG, which makes one call per chunk, plus the gleanings.
- **Query**: one vector search over all nodes (leaves + summaries) and one LLM call.
- **Storage**: the summary nodes are added to the leaves, a moderate overhead.

### Advantages

- Multi-granularity answers without changing the retrieval interface (a single vector search in collapsed mode).
- Cheaper indexing than GraphRAG.
- The authors report gains on long-document question benchmarks (NarrativeQA, QASPER, QuALITY) compared with flat retrieval [@sarthi2024].

### Limitations and risks

- Summaries can **hallucinate** or lose details. Traceability to the sources goes through the node's children.
- The tree is hard to rebuild incrementally: new documents change the clusters.
- Clustering (UMAP + GMM) is stochastic and sensitive to hyperparameters.
- No explicit relations: RAPTOR does not answer relational multi-hop questions better than a vector RAG.

### Open-source implementations

The authors' official repository (`raptor`), RAPTOR packs in LlamaIndex, recipes in LangChain, and the RAPTOR option in RAGFlow.

### When to use it / when to avoid it

**Use it** for long documents (reports, books, specifications) queried at varied levels of abstraction. **Avoid it** for highly volatile corpora and for short, purely factual questions.

## Hierarchical RAG and tree-based retrieval

### Definition

**Hierarchical RAG** refers to a set of **engineering patterns** that exploit the **native structure** of documents (document → chapter → section → chunk) or a constructed structure (per-level summaries) for multi-stage, *coarse-to-fine* retrieval. **Tree-based Retrieval** is the form in which retrieval descends a tree.

### Origin and publication

**No single founding publication** has been identified: it is an engineering pattern widespread in frameworks. Its elements have distinct sources:

- RAPTOR [@sarthi2024] for the summary tree **built** by clustering;
- LangChain's *Parent Document Retriever* [@langchain-parentdoc] and LlamaIndex's *Auto-Merging Retriever* [@llamaindex-sentencewindow] for moving up from a child to its parent;
- layout-based hierarchical chunking (headings, sections), provided for example by the Docling chunkers [@auer2024].

The name "Hierarchical RAG" also covers heterogeneous marketing uses.

### Problem addressed

On a large corpus, flat retrieval over millions of chunks mixes unrelated documents and loses the document context. Hierarchical retrieval **first narrows the space** (the right documents, the right sections), then searches at a fine grain, which improves precision and yields structured citations (document › section › passage).

### How it works

1. **Multi-level indexing**: for each document, store:
   - a **document summary** (LLM-generated or extracted: title, abstract, keywords);
   - a **summary per section** (or simply the heading and the first paragraph);
   - the **chunks** of each section, with their hierarchical path as metadata (`doc_id`, `section_path`).
2. **Level-1 retrieval**: search (vector or hybrid) over the document summaries, top-*k₁*.
3. **Level-2 retrieval**: search over the sections of the selected documents, top-*k₂*.
4. **Level-3 retrieval**: search over the chunks of the selected sections, top-*k₃*, optionally followed by reranking.
5. **Assembly**: each chunk is presented with its *breadcrumb* and, if needed, merged with its neighbors or replaced by its parent section (*auto-merging*) when several children of the same section are selected.

One variant **prefixes** each chunk with its hierarchical path or with a document summary before encoding, which brings this pattern close to *Contextual Retrieval* [@anthropic2024contextual].

### Architecture

```mermaid
flowchart TB
    Q["Query"] --> L1["Level 1: document summaries"]
    L1 -->|"top-k1 documents"| L2["Level 2: section summaries"]
    L2 -->|"top-k2 sections"| L3["Level 3: chunks"]
    L3 -->|"top-k3 chunks"| RR["Reranker"]
    RR --> AM["Auto-merging to the parent section"]
    AM --> CTX["Context with breadcrumb"]
    CTX --> LLM["Generator LLM"]
```
*Figure: Three-level coarse-to-fine hierarchical retrieval.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant D as Document index
    participant S as Section index
    participant C as Chunk index
    participant L as LLM
    O->>D: Search over the summaries
    D-->>O: Candidate documents
    O->>S: Search filtered by doc_id
    S-->>O: Candidate sections
    O->>C: Search filtered by section_path
    C-->>O: Chunks
    O->>O: Reranking and auto-merging
    O->>L: Question + chunks with breadcrumb
    L-->>O: Cited answer (document, section)
```
*Figure: Sequence of a hierarchical retrieval with successive filters.*

### Algorithm

```python
# Abstractions: search(index, query, k, filter=None) -> [hit]; rerank(q, hits) -> [hit]
#   parent_of(hit) -> section; llm(prompt) -> str

def hierarchical_retrieve(q, idx, k1=5, k2=10, k3=30, merge_ratio=0.5):
    docs = search(idx.documents, q, k1)
    sections = search(idx.sections, q, k2, filter={"doc_id": [d.id for d in docs]})
    chunks = search(idx.chunks, q, k3,
                    filter={"section_id": [s.id for s in sections]})
    chunks = rerank(q, chunks)[:10]
    by_section = group_by(chunks, key=lambda c: c.section_id)
    context = []
    for sec_id, members in by_section.items():
        section = idx.section(sec_id)
        if len(members) / section.n_chunks >= merge_ratio:
            context.append(section)    # auto-merging: move up to the parent
        else:
            context.extend(members)
    return context
```

### Cost and complexity

- **Query**: *L* successive searches (one per level) instead of one. Each is smaller thanks to the filters. The added latency is low.
- **Indexing**: optional summaries (one LLM call per document or per section). Without LLM summaries, headings and metadata are used, at near-zero cost.
- **Storage**: a few additional indexes, small compared with the chunk index.

### Advantages

- Higher precision on large heterogeneous corpora; structured citations.
- Exploits the document structure for free (Markdown headings, PDF outline, code tree).
- Compatible with incremental updates: a modified document touches only its own branch.

### Limitations and risks

- **Cascading errors**: a document discarded at level 1 is lost. Mitigation: a generous *k₁*, or a parallel flat search fused with RRF [@cormack2009].
- Depends on the quality of structure extraction (poorly tagged PDFs).
- Generated summaries cost money and can drift.

### Open-source implementations

Parent Document Retriever (LangChain) [@langchain-parentdoc], Auto-Merging Retriever and Hierarchical Node Parser (LlamaIndex) [@llamaindex-sentencewindow], Docling hierarchical chunkers [@auer2024], and the metadata filters of all common vector databases.

### When to use it / when to avoid it

**Use it** as soon as documents are long and structured (technical documentation, standards, contracts, code repositories). It is a **good default** for an enterprise platform. **Avoid it** for corpora of small unstructured documents (messages, short tickets), where a flat index is enough.

## Knowledge Graph RAG

### Definition

**Knowledge Graph RAG** (KG-RAG) queries an explicit **knowledge graph**, made of (subject, predicate, object) triples or of a property graph with a defined schema, to provide the LLM with structured facts. The graph can preexist (Wikidata, an enterprise reference repository, a CMDB) or be built from the corpus.

### Origin and publication

An old family (question answering over knowledge bases, KBQA), renewed by LLMs. The survey by Peng et al. proposes a taxonomy of it [@peng2024]. Two representative works:

- **Think-on-Graph** (ToG), Sun et al., 2023: the LLM acts as an agent that explores the graph with a *beam search* [@sun2023b];
- **G-Retriever**, He et al., 2024: subgraph retrieval over textual graphs, encoded by a GNN and provided to the LLM as a *soft prompt* [@he2024].

### Problem addressed

Structured facts (org charts, dependencies between components, bills of materials, asset ownership) are poorly served by text chunks: they are scattered, implicit, and hard to aggregate. A KG provides **exact, typed, and composable facts**, suited to multi-hop questions and to constraints ("all services that depend on X and are hosted in zone Y").

### How it works

The survey distinguishes three stages [@peng2024]:

1. **G-Indexing**: construction or import of the graph; indexing of nodes and edges (text, embeddings, graph index).
2. **G-Retrieval**, with several strategies:
   - **text-to-query**: the LLM translates the question into **Cypher** (property graph) or **SPARQL** (RDF), executed against the database. Precise, but sensitive to generation errors and to the schema;
   - **anchoring + expansion**: the entities of the question are linked to nodes (*entity linking*, by name or embedding similarity), then their *n*-hop neighborhood is extracted;
   - **LLM-guided exploration** (Think-on-Graph): at each step, the LLM chooses the relations and then the entities to follow, keeping the *N* best paths (beam width). It then evaluates whether the paths are sufficient to answer; otherwise it continues up to a maximum depth [@sun2023b];
   - **optimal subgraph** (G-Retriever): relevant nodes and edges are selected by similarity, then a connected subgraph is built with a **Prize-Collecting Steiner Tree** (PCST) formulation, which balances the relevance of the elements against the size of the subgraph [@he2024].
3. **G-Generation**: the subgraph is provided to the LLM in **textual** form (linearized triples, paths) or in **encoded** form (GNN + projection into a soft prompt, as in G-Retriever, which tunes the graph encoder with a frozen LLM [@he2024]).

Example of a text-to-Cypher query:

```text
Question: Which services depend directly or indirectly on the "billing-db" database?
Generated Cypher:
MATCH (s:Service)-[:DEPENDS_ON*1..3]->(d:Database {name: "billing-db"})
RETURN DISTINCT s.name
```

### Architecture

```mermaid
flowchart TB
    Q["Question"] --> EL["Entity linking"]
    Q --> T2Q["LLM: text-to-Cypher or SPARQL"]
    EL --> EXP["n-hop expansion"]
    EL --> TOG["LLM exploration (Think-on-Graph)"]
    EL --> PCST["PCST subgraph (G-Retriever)"]
    T2Q --> KG[("Knowledge graph")]
    EXP --> KG
    TOG --> KG
    PCST --> KG
    KG --> SG["Subgraph or results"]
    SG --> LIN["Linearization into triples"]
    SG --> GNN["GNN encoder (soft prompt)"]
    LIN --> LLM["LLM"]
    GNN --> LLM
    LLM --> A["Answer"]
```
*Figure: Knowledge Graph RAG retrieval strategies and two generation modes.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant A as LLM agent
    participant G as Graph
    U->>A: Multi-hop question
    A->>A: Extract the starting entities
    loop Until max depth or sufficient answer
        A->>G: Relations of the entities in the beam
        G-->>A: Candidate relations
        A->>A: Prune, keep the N best
        A->>G: Neighboring entities via these relations
        G-->>A: Candidate entities
        A->>A: Prune, update the paths
        A->>A: Evaluate whether the paths suffice
    end
    A-->>U: Answer + reasoning paths
```
*Figure: Think-on-Graph exploration loop (LLM-guided beam search).*

### Algorithm

```python
# Abstractions: kg.relations(entity) -> [rel]; kg.neighbors(entity, rel) -> [entity]
#   llm_score(question, items) -> [(item, score)]; llm_enough(question, paths) -> bool
#   llm(prompt) -> str; link_entities(question) -> [entity]

def think_on_graph(question, kg, width=3, max_depth=3):
    paths = [[e] for e in link_entities(question)]
    for _ in range(max_depth):
        candidates = []
        for path in paths:
            tail = path[-1]
            rels = top(llm_score(question, kg.relations(tail)), width)
            for rel, _ in rels:
                ents = top(llm_score(question, kg.neighbors(tail, rel)), width)
                candidates += [path + [rel, e] for e, _ in ents]
        paths = top(llm_score(question, candidates), width)  # beam
        if llm_enough(question, paths):
            break
    return llm(ANSWER_PROMPT.format(q=question, paths=linearize(paths)))
```

### Cost and complexity

- **Text-to-query**: one or two LLM calls (generation, possibly a correction after an error), then one database query. This is fast.
- **Think-on-Graph**: on the order of *width × depth × 2* pruning LLM calls, plus the evaluations. This is expensive and slow.
- **G-Retriever**: k-NN search, PCST solving, a GNN pass. The graph encoder (and possibly LoRA adapters) must be **trained**, so a GPU is needed for training [@he2024].
- **KG construction**: zero if the graph preexists, high if it must be extracted by an LLM.

### Advantages

- Exact, **explainable** facts: the reasoning path is a proof.
- Aggregations and constraints that are impossible with pure vector retrieval.
- Reuses existing reference repositories (CMDB, inventories, ontologies).

### Limitations and risks

- Cost of construction and of **schema maintenance**; incomplete coverage.
- Fragile text-to-Cypher: syntax errors, misreading of the schema. Validation and parameterized read-only queries are required.
- **Security**: an LLM-generated query must run under a **read-only** account, with a timeout and a depth limit; otherwise it can cause a denial of service.
- Trained approaches (G-Retriever) are domain-specific.

### Open-source implementations

LangChain and LlamaIndex Neo4j integrations (`KnowledgeGraphIndex`, `PropertyGraphIndex`, text-to-Cypher chains), the official Think-on-Graph and G-Retriever repositories, Apache AGE for Cypher in PostgreSQL, and SPARQL-compatible RDF engines.

### When to use it / when to avoid it

**Use it** when a structured reference repository already exists or when questions concern relations and aggregates. **Avoid it** when knowledge is essentially narrative and unstructured, where an automatically extracted graph is noisy and expensive.

## LightRAG

### Definition

LightRAG is a RAG system based on an LLM-extracted graph of entities and relations, with **dual-level retrieval** (specific entities and broad themes) and **incremental updates** that avoid rebuilding the index [@guo2024].

### Origin and publication

Guo et al., "LightRAG: Simple and Fast Retrieval-Augmented Generation", University of Hong Kong (HKU), arXiv, 2024 [@guo2024].

### Problem addressed

GraphRAG is expensive to build, and above all to **update**, since the communities and their reports must be regenerated. Its global search consumes many LLM calls. LightRAG seeks a compromise: keep the benefits of the graph, but without communities, with lighter keyword-based retrieval and incremental additions [@guo2024].

### How it works

1. **Graph-based indexing**:
   - the LLM extracts the **entities** and **relations** of each chunk;
   - **LLM profiling**: for each entity and each relation, the LLM generates a **key-value** pair. The key is one or more indexing keywords; the value is a descriptive paragraph. For relations, the keys can include **global themes**;
   - **deduplication** of identical entities and relations coming from different chunks [@guo2024].
2. **Dual-level retrieval**:
   - the LLM extracts **local keywords** (specific entities) and **global keywords** (themes, concepts) from the question;
   - **low level**: the local keywords are matched, by vector search, against the **entities**;
   - **high level**: the global keywords are matched against the **relations** (through their thematic keys);
   - **neighborhood integration**: one-hop neighbors of the elements found are added to enrich the context [@guo2024].
3. **Generation**: the entity and relation descriptions, together with the associated chunk excerpts, are provided to the LLM.
4. **Incremental update**: a new document goes through the same extraction. The resulting subgraph is **merged** into the existing graph (union of nodes and edges), with no global recomputation [@guo2024].

The reference implementation offers several query modes (naive, local, global, hybrid, and a mixed mode that combines graph and vector retrieval).

### Architecture

```mermaid
flowchart TB
    D["Documents"] --> C["Chunks"]
    C --> X["LLM: entities and relations"]
    X --> P["Key-value profiling"]
    P --> DD["Deduplication"]
    DD --> G[("Graph")]
    DD --> VE["Entity vector index"]
    DD --> VR["Relation vector index"]
    Q["Question"] --> KW["LLM: local and global keywords"]
    KW -->|"local"| VE
    KW -->|"global"| VR
    VE --> NB["One-hop neighbors"]
    VR --> NB
    G --> NB
    NB --> L["Generator LLM"]
    ND["New document"] -.->|"incremental union"| G
```
*Figure: LightRAG: key-value indexing, dual-level retrieval, and incremental insertion.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant L as LLM
    participant E as Entity index
    participant R as Relation index
    participant G as Graph
    U->>O: Question
    O->>L: Extract local and global keywords
    L-->>O: Keywords
    par Low level
        O->>E: Local keywords
        E-->>O: Entities
    and High level
        O->>R: Global keywords
        R-->>O: Relations
    end
    O->>G: One-hop neighborhood
    G-->>O: Neighboring nodes and edges + chunks
    O->>L: Context + question
    L-->>O: Answer
    O-->>U: Answer
```
*Figure: LightRAG dual-level retrieval.*

### Algorithm

```python
# Abstractions: llm_json(prompt) -> dict; vsearch(index, texts, k) -> [item]
#   graph.neighbors(x, hops) -> [item]; llm(prompt) -> str

def lightrag_query(question, store, k=20):
    kw = llm_json(KEYWORDS_PROMPT.format(q=question))
    entities = vsearch(store.entity_index, kw["low_level"], k)    # specific
    relations = vsearch(store.relation_index, kw["high_level"], k)  # thematic
    context = set(entities) | set(relations)
    for item in list(context):
        context |= set(store.graph.neighbors(item, hops=1))
    return llm(ANSWER_PROMPT.format(q=question, ctx=render(context)))

def lightrag_insert(doc, store):
    sub = extract_and_profile(doc)  # same pipeline as the initial indexing
    store.graph.union(dedupe(sub, store.graph))
    store.entity_index.upsert(sub.entities)
    store.relation_index.upsert(sub.relations)
```

### Cost and complexity

- **Indexing**: one LLM extraction-and-profiling call per chunk, with no community reports. This is less than GraphRAG, but the cost still depends on the LLM (see the project's state of the art).
- **Query**: one call to extract keywords, two vector searches, one graph read, and one generation call. The authors report a query cost well below that of GraphRAG global search [@guo2024].
- **Updates**: proportional to the added document.

### Advantages

- Native incremental updates: suited to living corpora.
- Covers both specific and thematic questions.
- The authors report, on several datasets and with an LLM judge, favorable results against naive RAG and GraphRAG [@guo2024].

### Limitations and risks

- The same extraction fragility as GraphRAG (wrong entities, approximate merging).
- No hierarchical synthesis: on "corpus overview" questions, coverage depends on the *top-k* of the relations.
- Deleting or modifying a document requires cleanly removing its contributions from the graph, which incremental union does not handle on its own.

### Open-source implementations

The official `LightRAG` repository (HKU), with several storage backends (files, Neo4j, PostgreSQL, vector databases). Third-party integrations exist in RAG interfaces.

### When to use it / when to avoid it

**Use it** as a lighter "graph" alternative to GraphRAG, on evolving corpora. **Avoid it** if the LLM indexing budget is zero (prefer LazyGraphRAG or hierarchical retrieval) or if the corpus is code.

## HippoRAG

### Definition

HippoRAG is a RAG framework inspired by the **hippocampal indexing theory** of human memory. It builds a schemaless knowledge graph from the corpus, then traverses it with **personalized PageRank** (PPR) seeded on the concepts of the question, which enables multi-hop retrieval **in a single step** [@gutierrez2024].

### Origin and publication

Gutiérrez et al., "HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models", Ohio State University, NeurIPS 2024 [@gutierrez2024].

### Problem addressed

Iterative multi-hop retrieval methods (alternating retrieval and reasoning, as in IRCoT [@trivedi2022]) are slow and expensive, because they require several LLM calls and several searches. HippoRAG aims to **integrate knowledge from several passages** in a single graph traversal [@gutierrez2024].

### How it works

The authors map each component to a brain region: the LLM plays the role of the **neocortex**, the retrieval encoders that of the **parahippocampal regions**, and the graph that of the **hippocampal index** [@gutierrez2024].

1. **Offline indexing**:
   - an LLM performs **open information extraction** (OpenIE) on each passage and produces triples. Noun phrases become nodes, and relations become edges;
   - a retrieval encoder adds **synonymy** edges between nodes whose embeddings are very close (above a threshold);
   - a node × passage matrix is kept (which node appears in which passage).
2. **Online retrieval**:
   - the LLM extracts the **named entities** of the question (*query named entities*);
   - each one is linked to the closest graph node by the encoder (*query nodes*);
   - a **personalized PageRank** is run with a restart distribution concentrated on these nodes. Probability spreads through the neighborhood, which surfaces the nodes at the crossroads of several concepts of the question;
   - **node specificity** (the inverse of the number of passages containing the node, analogous to IDF) weights the seed nodes;
   - node probabilities are aggregated over the passages through the node × passage matrix to obtain a passage ranking [@gutierrez2024].

Personalized PageRank, in text notation: `p = (1 - α) · s + α · Mᵀ · p`, where `s` is the restart vector (non-zero only on the question nodes), `M` the normalized transition matrix, and `α` the damping factor. Iterate until convergence.

### Architecture

```mermaid
flowchart TB
    P["Passages"] --> OIE["LLM: OpenIE (triples)"]
    OIE --> KG[("Schemaless graph")]
    ENC["Retrieval encoder"] --> SYN["Synonymy edges"]
    SYN --> KG
    OIE --> MAT["Node x passage matrix"]
    Q["Question"] --> NER["LLM: question entities"]
    NER --> LINK["Linking to nodes (encoder)"]
    LINK --> PPR["Personalized PageRank"]
    KG --> PPR
    PPR --> AGG["Aggregation over passages"]
    MAT --> AGG
    AGG --> TOP["Top-k passages"]
    TOP --> GEN["Generator LLM"]
```
*Figure: HippoRAG: OpenIE indexing, then personalized PageRank at query time.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant L as LLM
    participant E as Encoder
    participant G as Graph
    O->>L: Extract the question entities
    L-->>O: Named entities
    O->>E: Encode the entities
    E-->>O: Closest graph nodes
    O->>G: PPR seeded on these nodes
    G-->>O: Probability distribution over nodes
    O->>O: Aggregate over passages and sort
    O->>L: Question + top-k passages
    L-->>O: Answer
```
*Figure: Single-step multi-hop retrieval with HippoRAG.*

### Algorithm

```python
# Abstractions: llm_entities(text) -> [str]; nearest_node(graph, text) -> node
#   personalized_pagerank(graph, restart: dict, alpha) -> dict[node, float]
#   graph.passages_of(node) -> [passage_id]

def hipporag_retrieve(question, graph, n_passages_of, alpha=0.5, k=10):
    seeds = [nearest_node(graph, e) for e in llm_entities(question)]
    restart = {n: 1.0 / max(1, n_passages_of[n]) for n in seeds}  # specificity
    total = sum(restart.values()) or 1.0
    restart = {n: v / total for n, v in restart.items()}
    node_prob = personalized_pagerank(graph, restart, alpha)
    passage_score = {}
    for node, p in node_prob.items():
        for pid in graph.passages_of(node):
            passage_score[pid] = passage_score.get(pid, 0.0) + p
    return sorted(passage_score, key=passage_score.get, reverse=True)[:k]
```

### Cost and complexity

- **Indexing**: one OpenIE LLM call per passage, plus embeddings of all nodes and a synonymy computation (k-NN over the nodes).
- **Query**: one LLM call to extract entities, one PPR (iterations of sparse matrix × vector products, fast on CPU for medium-sized graphs), and one generation call. The authors report retrieval that is much cheaper and faster than iterative IRCoT retrieval, with comparable or better performance on multi-hop benchmarks [@gutierrez2024].

### Advantages

- Multi-hop **without a loop** of LLM calls.
- PPR is a classic, deterministic, explainable, and inexpensive algorithm.
- Adding passages is simple: new triples and new nodes, with no global clustering.

### Limitations and risks

- Depends on the quality of OpenIE and of question entity extraction: a missed entity does not seed the PPR.
- Threshold-based synonymy edges can wrongly merge related concepts.
- Limited gain on simple single-hop questions or on global synthesis questions.

### Open-source implementations

The official `HippoRAG` repository (OSU-NLP-Group), which includes later versions of the framework. PPR is available in common graph libraries (NetworkX, igraph) and in graph databases.

### When to use it / when to avoid it

**Use it** for multi-hop questions over corpora of scattered facts (encyclopedic, legal, scientific) when latency matters. **Avoid it** if questions are mostly global synthesis (prefer GraphRAG or RAPTOR) or if the LLM indexing budget is zero.

## Entity-centric retrieval

### Definition

**Entity-centric Retrieval** organizes retrieval around **entities** (people, organizations, products, components, code symbols) rather than passages. The entities of the question are identified, then everything the corpus says about them is collected: a consolidated profile, passages that mention the entity, and relations.

### Origin and publication

An **engineering pattern with no single founding publication** in the RAG context. It builds on long-established building blocks of information retrieval and NLP: named entity recognition (NER), *entity linking*, and entity-oriented search. It appears in GraphRAG local search [@edge2024], in the LightRAG low level [@guo2024], and in HippoRAG seeding [@gutierrez2024].

### Problem addressed

A question such as "what do we know about X?" or "which incidents involve service X?" requires **exhaustive coverage** of the mentions of X. A *top-k* vector search returns only part of them and mixes up homonyms.

### How it works

1. **Indexing**: NER on each chunk, then normalization and linking to a canonical identifier (alias dictionary, reference repository, knowledge base). Build an **inverted index** from entity to chunks and, optionally, an **entity profile** (consolidated description, attributes).
2. **Query**: NER on the question, then entity linking. Retrieve the profiles and the associated chunks, optionally filtered by relation type or by date.
3. **Ranking**: within the set restricted to the entity's mentions, rank the chunks by similarity to the question, then apply reranking.
4. **Fallback**: if no entity is recognized, switch to standard vector retrieval.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> NER["NER + entity linking"]
    NER -->|"entities found"| INV["Inverted index from entity to chunks"]
    NER -->|"no entity"| VEC["Standard vector retrieval"]
    INV --> CARD["Entity profiles"]
    INV --> RANK["Intra-entity ranking + reranking"]
    CARD --> CTX["Context"]
    RANK --> CTX
    VEC --> CTX
    CTX --> LLM["LLM"]
```
*Figure: Entity-centric retrieval with vector fallback.*

### Query walkthrough

A linear sequence: recognition, linking, inverted-index lookup, ranking, and generation. It does not call for a dedicated sequence diagram.

### Algorithm

```python
# Abstractions: ner(text) -> [mention]; link(mention) -> entity_id | None
#   inverted[entity_id] -> [chunk]; cards[entity_id] -> str
#   similarity(q, chunk) -> float; vector_search(q, k) -> [chunk]

def entity_centric(question, inverted, cards, k=15):
    ids = {link(m) for m in ner(question)} - {None}
    if not ids:
        return vector_search(question, k)
    candidates = set().union(*(inverted[i] for i in ids))
    ranked = sorted(candidates, key=lambda c: similarity(question, c), reverse=True)
    return [cards[i] for i in ids] + ranked[:k]
```

### Cost and complexity

NER at indexing time (a lightweight model on CPU, or an LLM if high quality is required); at query time, one NER pass, one index lookup, and a restricted ranking. This is inexpensive. LLM-based profile consolidation is optional.

### Advantages

- High recall for a given entity; disambiguation of homonyms.
- Entity filters are simple to explain and to audit.
- ACLs and *data lineage* are easy to apply per entity.

### Limitations and risks

- Depends on the quality of NER and linking, which is weak on rare entities or internal jargon without a dictionary.
- Does not answer thematic questions that involve no entity.
- Very frequent entities produce huge candidate sets: robust ranking is required.

### Open-source implementations

spaCy, GLiNER, and Flair for NER; in-house alias dictionaries; an inverted index in OpenSearch or PostgreSQL; the LightRAG low level and GraphRAG local search.

### When to use it / when to avoid it

**Use it** for corpora rich in named entities (CRM, incidents, inventories, code with symbols). **Avoid it** as the sole mechanism: it complements vector or hybrid retrieval.

## Multi-hop retrieval over a graph

### Definition

**Multi-hop retrieval over a graph** answers questions that require **chaining several facts** (A → B → C) by following edges, rather than by repeating text searches. The Agentic RAG and Tooling Protocols chapter covers the text-based variant (decomposition, IRCoT [@trivedi2022], Self-Ask [@press2022]).

### Origin and publication

This is not a single technique but a **class of problems and methods**. The graph approaches presented here are instances of it: LLM-guided exploration (Think-on-Graph [@sun2023b]), diffusion by personalized PageRank (HippoRAG [@gutierrez2024]), optimal subgraph (G-Retriever [@he2024]), and traversal by Cypher or SPARQL query. The survey by Peng et al. classifies them by granularity (nodes, triples, paths, subgraphs) and by paradigm (single-step, iterative, multi-stage) [@peng2024].

### Problem addressed

In "Who runs the company that acquired X's supplier?", the passage about the acquisition does not mention X, and the one about the management mentions neither X nor the acquisition. A single search does not find the chain. The graph materializes the **bridges** between passages.

### How it works

Four strategies, from the most deterministic to the most agentic:

1. **Query-based traversal**: the question is translated into a path pattern (`(x)-[:SUPPLIES]->(X)`, `(y)-[:ACQUIRED]->(x)`, `(p)-[:RUNS]->(y)`). This is exact if the schema covers the question.
2. **Bounded expansion**: start from the question entities and collect the *n*-hop neighborhood, then prune by relevance (similarity between the edges and the question). The number of nodes grows as *d*ⁿ (*d* = average degree): prune early.
3. **Diffusion**: a PPR seeded on the entities surfaces the intermediate nodes in a single pass (HippoRAG).
4. **Guided exploration**: an LLM chooses the edges to follow step by step (Think-on-Graph), which is more flexible but also more expensive.

In every case, the LLM receives the **paths** (evidence) together with the source passages of the edges, to enable citation.

### Architecture

```mermaid
flowchart TB
    Q["Multi-hop question"] --> E["Starting entities"]
    E --> S1["Hop 1: relevant neighbors"]
    S1 --> P1{"Pruning"}
    P1 --> S2["Hop 2: relevant neighbors"]
    S2 --> P2{"Pruning"}
    P2 --> S3["Hop n"]
    S3 --> CH["Candidate paths"]
    CH --> SRC["Source passages of the edges"]
    SRC --> LLM["LLM: answer + evidence path"]
```
*Figure: Bounded multi-hop expansion with pruning at each hop.*

### Query walkthrough

See the Think-on-Graph sequence diagram (Knowledge Graph RAG section) for the LLM-guided variant, and the HippoRAG diagram for the diffusion variant.

### Algorithm

```python
# Abstractions: graph.edges(node) -> [(rel, neighbor, passage_id)]
#   edge_score(question, rel, neighbor) -> float; llm(prompt) -> str

def bounded_multihop(question, seeds, graph, hops=3, beam=10):
    paths = [[s] for s in seeds]
    complete = []
    for _ in range(hops):
        expanded = []
        for path in paths:
            for rel, nxt, pid in graph.edges(path[-1]):
                if nxt in path:
                    continue  # avoid cycles
                expanded.append(path + [(rel, nxt, pid)])
        expanded.sort(key=lambda p: edge_score(question, *p[-1][:2]), reverse=True)
        paths = expanded[:beam]  # beam pruning
        complete += paths
    evidence = {step[2] for p in complete for step in p[1:]}
    return llm(PROMPT.format(q=question, paths=complete, passages=evidence))
```

### Cost and complexity

Depends on the strategy: one database query (traversal), *O(beam × degree × hops)* score evaluations (expansion), one PPR (diffusion), or *O(beam × hops)* LLM calls (guided exploration). Always bound the depth and the width.

### Advantages

- Solves questions that a single search cannot reach.
- Paths provide a readable **justification**.

### Limitations and risks

- Combinatorial explosion; highly connected nodes (*hubs*) dominate the traversal.
- A missing edge in the graph breaks the chain: graph completeness is critical.
- Errors accumulate at each hop.

### Open-source implementations

Cypher or SPARQL engines; NetworkX or igraph for expansion and PPR; the Think-on-Graph, HippoRAG, and G-Retriever repositories; LlamaIndex and LangChain graph integrations.

### When to use it / when to avoid it

**Use it** when a significant share of the questions is relational and a reliable graph exists or can be extracted. **Avoid it** when iterative text decomposition is enough and no graph is available.

## Summary tables

*Table: Comparison of structured approaches (LLM cost at indexing and query time).*

| Approach | Structure | LLM at indexing | LLM at query | Incremental | Target questions |
|---|---|---|---|---|---|
| GraphRAG | Graph + communities + reports | Very high | High (global), low (local) | Difficult | Global synthesis |
| LazyGraphRAG | NLP concept graph | None | Depends on budget | Easy | Local and global |
| RAPTOR | Summary tree | Moderate | One call | Difficult | Long documents |
| Hierarchical RAG | Native structure | None to low | One call | Easy | Large structured corpora |
| KG RAG | Typed graph | None if existing | One to several dozen | Depends on source | Relations, aggregates |
| LightRAG | Key-value graph | High | Two calls | Native | Specific and thematic |
| HippoRAG | OpenIE graph + PPR | High | Two calls | Easy | Multi-hop |

*Table: Quick selection criteria.*

| If the typical question is… | Start with | Alternative |
|---|---|---|
| "What are the themes of the corpus?" | GraphRAG (global) | LazyGraphRAG, RAPTOR |
| "What does chapter 4 say about X?" | Hierarchical RAG | RAPTOR |
| "Which services depend on X?" | KG RAG (Cypher) | Bounded multi-hop |
| "What links A and C?" | HippoRAG | Think-on-Graph |
| "Everything about customer X" | Entity-centric | LightRAG (low level) |
| Corpus that changes daily | LightRAG, LazyGraphRAG | Hierarchical RAG |

## Timeline

```mermaid
timeline
    title Structured RAG milestones cited in this chapter
    2023 : Think-on-Graph
    2024 : GraphRAG (Microsoft) : RAPTOR : G-Retriever : HippoRAG : LightRAG : LazyGraphRAG : Graph RAG survey (Peng et al.)
```
*Figure: Timeline of the cited publications (year of first release of the paper or blog post).*
