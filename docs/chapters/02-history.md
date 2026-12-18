# History and Timeline of RAG

RAG (*Retrieval-Augmented Generation*) did not appear all at once in 2020. It inherits several decades of *Information Retrieval* (IR) research and of *open-domain question answering* (open-domain QA). It then evolved rapidly with the arrival of large language models. This chapter traces that evolution, phase by phase, and shows the lineage between the families described in the following chapters.

Convention: the years shown are those of the **first public version** (arXiv or official publication) of the cited works, as listed in the bibliography. No months are given. Conference publication years may differ.

## Overview

```mermaid
timeline
    title From IR foundations to neural RAG
    section Classical information retrieval
        2009 : Probabilistic framework and BM25 consolidated
             : Reciprocal Rank Fusion
        2011 : Product Quantization
    section Vector search and open-domain QA
        2016 : HNSW
        2017 : DrQA retriever-reader
             : FAISS on GPU
        2019 : ORQA learned retriever
             : kNN-LM
             : Sentence-BERT
             : DiskANN
    section Birth of RAG
        2020 : REALM
             : DPR
             : RAG by Lewis et al.
             : Fusion-in-Decoder
             : ColBERT
        2021 : RETRO
             : SPLADE
             : BEIR
        2022 : Atlas
             : E5
```
*Figure: timeline of the foundations, from classical information retrieval to the birth of RAG (2009-2022).*

```mermaid
timeline
    title The LLM era, from prompting to self-correction
    section Prompt-based RAG
        2022 : HyDE
             : ReAct
             : IRCoT
             : Self-Ask
        2023 : Toolformer
             : FLARE
             : Lost in the middle
             : RAGAS
             : Survey by Gao et al.
    section Self-correction and adaptation
        2023 : Self-RAG
             : Chain-of-Note
             : RECOMP
        2024 : CRAG
             : Adaptive-RAG
             : RAFT
             : RAG-Fusion evaluated
             : Speculative RAG
             : Modular RAG
```
*Figure: timeline of the LLM era, from prompt-driven RAG to self-corrective methods (2022-2024).*

```mermaid
timeline
    title Graphs, multimodality, agents, and protocols
    section Structure and graphs
        2024 : RAPTOR
             : GraphRAG
             : LazyGraphRAG
             : LightRAG
             : HippoRAG
    section Multimodality and context
        2024 : ColPali
             : Contextual Retrieval
             : Cache-Augmented Generation
        2025 : VideoRAG
             : Multimodal RAG survey
    section Agents and protocols
        2024 : Model Context Protocol
        2025 : Agentic RAG survey
        2026 : MCP specification revision
```
*Figure: recent timeline: graphs, multimodality, agents, and protocols (2024-2026).*

## Chronological table

*Table: timeline of foundational work, part 1 (foundations and neural RAG).*

| Year | Work | Authors / organization | Contribution | Key |
|---|---|---|---|---|
| 2009 | BM25 and probabilistic framework | Robertson, Zaragoza | Reference synthesis of lexical scoring | [@robertson2009] |
| 2009 | Reciprocal Rank Fusion | Cormack et al. | Rank fusion without score calibration | [@cormack2009] |
| 2011 | Product Quantization | Jégou et al. | Vector compression, IVFADC | [@jegou2011] |
| 2016 | HNSW | Malkov, Yashunin | Hierarchical ANN graph | [@malkov2016] |
| 2017 | DrQA | Chen et al. (Facebook AI Research) | TF-IDF retriever + neural reader pipeline | [@chen2017] |
| 2017 | FAISS GPU | Johnson et al. | Billion-scale similarity search | [@johnson2017] |
| 2019 | ORQA | Lee et al. (Google) | Jointly learned retriever, ICT pre-training | [@lee2019] |
| 2019 | kNN-LM | Khandelwal et al. | Interpolating an LM with a kNN over its states | [@khandelwal2019] |
| 2019 | Sentence-BERT | Reimers, Gurevych | Sentence bi-encoder | [@reimers2019] |
| 2019 | DiskANN | Subramanya et al. (Microsoft) | ANN on SSD | [@subramanya2019] |
| 2020 | REALM | Guu et al. (Google) | Retrieval in LM pre-training | [@guu2020] |
| 2020 | DPR | Karpukhin et al. (Facebook AI) | Supervised dense dual-encoder retriever | [@karpukhin2020] |
| 2020 | RAG | Lewis et al. (Facebook AI) | Parametric + non-parametric memory, the term "RAG" | [@lewis2020] |
| 2020 | Fusion-in-Decoder | Izacard, Grave | Fusing many passages in the decoder | [@izacard2020] |
| 2020 | ColBERT | Khattab, Zaharia | MaxSim late interaction | [@khattab2020] |
| 2021 | RETRO | Borgeaud et al. (DeepMind) | LM with retrieval over a trillion-token database | [@borgeaud2021] |
| 2021 | SPLADE | Formal et al. | Learned sparse with expansion | [@formal2021] |
| 2021 | BEIR | Thakur et al. | Heterogeneous *zero-shot* IR benchmark | [@thakur2021] |
| 2022 | Atlas | Izacard et al. (Meta AI) | Pre-trained RAG, efficient in *few-shot* | [@izacard2022] |
| 2022 | E5 | Wang et al. | Embeddings via weakly supervised contrastive training | [@wang2022] |

*Table: timeline of foundational work, part 2 (LLM era, 2022-2023).*

| Year | Work | Authors / organization | Contribution | Key |
|---|---|---|---|---|
| 2022 | HyDE | Gao et al. | Retrieval via a generated hypothetical document | [@gao2022] |
| 2022 | ReAct | Yao et al. | Interleaved reasoning / acting (tools, search) | [@yao2022] |
| 2022 | IRCoT | Trivedi et al. | Retrieval interleaved with chain of thought | [@trivedi2022] |
| 2022 | Self-Ask | Press et al. | Decomposition into sub-questions + search | [@press2022] |
| 2022 | MTEB | Muennighoff et al. | Embedding benchmark | [@muennighoff2022] |
| 2023 | Toolformer | Schick et al. (Meta) | Self-supervised learning of tool use | [@schick2023] |
| 2023 | FLARE | Jiang et al. | Active retrieval triggered by low confidence | [@jiang2023b] |
| 2023 | Lost in the middle | Liu et al. | Sensitivity to position in the context | [@liu2023] |
| 2023 | Query2doc | Wang et al. | LLM-based query expansion | [@wang2023] |
| 2023 | Iter-RetGen | Shao et al. | Iterative retrieval-generation loop | [@shao2023] |
| 2023 | Self-RAG | Asai et al. | Reflection tokens to decide and critique | [@asai2023] |
| 2023 | RAG survey | Gao et al. | Naive / Advanced / Modular taxonomy | [@gao2023] |
| 2023 | RAGAS | Es et al. | Reference-free evaluation of RAG pipelines | [@es2023] |
| 2023 | RAG-Fusion | Raudaschl | Multi-query + RRF, engineering pattern | [@raudaschl2023ragfusion] |
| 2023 | MemGPT | Packer et al. | Hierarchical memory management for an agent | [@packer2023] |

*Table: timeline of foundational work, part 3 (2024-2026).*

| Year | Work | Authors / organization | Contribution | Key |
|---|---|---|---|---|
| 2024 | CRAG | Yan et al. | Retrieval evaluator and corrective actions | [@yan2024] |
| 2024 | RAPTOR | Sarthi et al. | Tree of recursive summaries | [@sarthi2024] |
| 2024 | RAG-Fusion (evaluation) | Rackauckas | Study of the pattern in an industrial setting | [@rackauckas2024] |
| 2024 | Adaptive-RAG | Jeong et al. | Routing by question complexity | [@jeong2024] |
| 2024 | RAFT | Zhang et al. | Fine-tuning with distractor documents | [@zhang2024] |
| 2024 | GraphRAG | Edge et al. (Microsoft) | Entity graph + community summaries | [@edge2024] |
| 2024 | LazyGraphRAG | Microsoft Research | GraphRAG with deferred indexing | [@microsoft2024lazygraphrag] |
| 2024 | LightRAG | Guo et al. | Lightweight graph, dual-level retrieval | [@guo2024] |
| 2024 | HippoRAG | Gutiérrez et al. | Hippocampus-inspired memory, PageRank | [@gutierrez2024] |
| 2024 | ColPali | Faysse et al. | Retrieval over page images, late interaction | [@faysse2024] |
| 2024 | Speculative RAG | Wang et al. | Drafts by a small model, verification by a large model | [@wang2024] |
| 2024 | Contextual Retrieval | Anthropic | Context added to chunks before indexing | [@anthropic2024contextual] |
| 2024 | CAG | Chan et al. | Preloading the corpus into the KV cache | [@chan2024] |
| 2024 | Modular RAG | Gao et al. | RAG as reconfigurable modules | [@gao2024] |
| 2024 | MCP | Anthropic | Open tools/resources protocol for LLMs | [@anthropic2024mcp] |
| 2025 | Agentic RAG survey | Singh et al. | Taxonomy of agentic architectures | [@singh2025] |
| 2025 | Multimodal RAG survey | Abootorabi et al. | Multimodal state of the art | [@abootorabi2025] |
| 2025 | VideoRAG | Jeong et al. | Retrieval and generation over video corpora | [@jeong2025] |
| 2026 | MCP specification | MCP community | Reference revision of the protocol | [@mcp2026spec] |

## Phase 1: information retrieval and open-domain question answering (before 2020)

### The information retrieval legacy

Classical information retrieval supplied three building blocks that remain at the heart of today's RAG systems: the **inverted index**, **BM25 probabilistic scoring**, whose reference synthesis is by Robertson and Zaragoza [@robertson2009], and rank **fusion methods** such as RRF [@cormack2009]. In parallel, nearest-neighbor search in vector spaces advanced with product quantization [@jegou2011], HNSW graphs [@malkov2016], FAISS on GPU [@johnson2017], and DiskANN on SSD [@subramanya2019]. This work later made large-scale dense retrieval practical.

### The retriever-reader paradigm

In 2017, **DrQA** formalized question answering over Wikipedia as a two-stage pipeline: an unlearned *retriever* (TF-IDF over hashed bigrams) selects articles, then a neural *reader* extracts an answer span [@chen2017]. This retriever-reader scheme is the direct ancestor of RAG. However, it is **extractive** (the answer is a span) and its retriever is not trained.

### The retriever becomes learned

**ORQA** took a decisive step: the retriever is a dense encoder, pre-trained on a self-supervised task (*Inverse Cloze Task*, which consists of recovering the context of a sentence), then learned jointly with the reader from question-answer pairs alone, without annotating relevant passages [@lee2019]. The paper's title sums up the idea: **latent**, weakly supervised retrieval.

### External memory for a language model

**kNN-LM** shows that a pre-trained language model can be improved, without retraining, by interpolating its output distribution with that of a nearest-neighbor search over a database of (context, next token) pairs [@khandelwal2019]. It is an early demonstration that memory can be **externalized** into an index rather than stored in the weights.

## Phase 2: parametric and non-parametric RAG (2020-2022)

### REALM and DPR

**REALM** integrates the retriever from the **pre-training** stage of the masked language model onward. Retrieval is treated as a latent variable and the gradient propagates back to the retriever, which requires periodically refreshing the document index [@guu2020]. The same year, **DPR** showed that a simple BERT dual encoder, trained in a supervised way on question-passage pairs with well-chosen negatives, is enough to outperform BM25 on open-domain question answering, according to the results reported by the authors [@karpukhin2020]. DPR became the standard retriever of subsequent work.

### The term "RAG"

Lewis et al. introduced the term **Retrieval-Augmented Generation** [@lewis2020]. Their conceptual contribution is twofold:

1. moving from extraction to **generation**: a pre-trained seq2seq model freely produces the answer from the passages retrieved by DPR;
2. theorizing the combination of a **parametric memory** (the weights) and a **non-parametric memory** (the dense index), which can be updated without retraining.

The retriever and the generator are fine-tuned together end to end, while the document index stays fixed.

### Reading more passages: Fusion-in-Decoder

**FiD** encodes each retrieved passage **independently** together with the question in the encoder, then lets the decoder attend over the concatenation of all these representations [@izacard2020]. Encoder cost grows linearly rather than quadratically with the number of passages, which makes it possible to use many more passages. The authors report that performance keeps increasing with that number.

### Retrieval at very large scale: RETRO

**RETRO** (DeepMind) builds retrieval into the very architecture of an autoregressive language model: the text is split into blocks and, for each block, neighbors retrieved from a database on the order of a trillion tokens are integrated through *chunked cross-attention* [@borgeaud2021]. The authors report performance comparable to that of much larger models. RETRO illustrates the idea that **external memory can substitute for part of the parameters**.

### Atlas

**Atlas** (Meta AI) combines a Contriever-style dense retriever and an FiD reader, pre-trained jointly, and reports strong *few-shot* learning performance on knowledge-intensive tasks with a moderate parameter count [@izacard2022]. Atlas marks the culmination of the "end-to-end trained RAG" lineage, just before general-purpose LLMs shifted attention toward **training-free** RAG.

### Parallel progress in retrieval

The same period saw the emergence of ColBERT late interaction [@khattab2020] and its compressed version ColBERTv2 [@santhanam2021], learned sparse retrieval with SPLADE [@formal2021], and benchmarks that revealed the *zero-shot* fragility of dense retrievers compared with BM25 out of domain: BEIR [@thakur2021], then MTEB for embeddings [@muennighoff2022]. General-purpose embeddings such as E5 [@wang2022] address this fragility through massive contrastive pre-training.

## Phase 3: the LLM era and prompt-driven RAG (2022-2023)

With instruction-tuned LLMs, the paradigm changes: **the generator is no longer trained**. It receives the passages in the prompt (*in-context retrieval augmentation*) and innovation shifts toward **orchestration** around the model. This is when the pipeline later called *Naive RAG* took shape: index, retrieve the top-k, concatenate, generate [@gao2023].

### Transforming the query

- **HyDE** has the LLM generate a hypothetical document that answers the question, then encodes that document instead of the question for dense retrieval, without relevance training data [@gao2022].
- **Query2doc** follows the same intuition for query expansion, including for lexical retrieval [@wang2023].
- **RAG-Fusion** generates several reformulations, runs one search per reformulation, and fuses the lists with RRF. It originated as an **engineering pattern** in a repository and a blog post [@raudaschl2023ragfusion], and was later the subject of a published evaluation in an industrial setting [@rackauckas2024].

### Interleaving reasoning and search

- **Self-Ask** has the model ask explicit sub-questions, which a search engine can answer, to narrow the compositionality gap [@press2022]. It follows the line of *least-to-most* decomposition [@zhou2022].
- **ReAct** interleaves reasoning traces and actions (including searches) in a single loop [@yao2022]. It is the template for most current agents.
- **IRCoT** triggers a search at each chain-of-thought step, using the current thought as the query, for multi-hop questions [@trivedi2022].
- **Iter-RetGen** alternates retrieval and generation, with the output of one round serving as the query for the next [@shao2023].

### The LLM decides when to search

- **Toolformer** learns in a self-supervised way when and how to call tools, including a search engine [@schick2023].
- **FLARE** (*Active RAG*) generates a tentative sentence and, if some tokens have low probability, uses it to launch a search before regenerating the sentence [@jiang2023b]. DRAGIN later refines this trigger by taking the model's information needs into account [@su2024].

### Diagnosing the limits

Two findings frame this phase. On the one hand, Liu et al. show that LLMs make poor use of information located in the middle of a long context [@liu2023]. On the other hand, Xu et al. show that retrieval and long context are complementary rather than competing [@xu2023b]. **Context compression** methods (RECOMP [@xu2023], LongLLMLingua [@jiang2023]) and critical reading (Chain-of-Note [@yu2023]) follow from this. Automated evaluation takes shape with RAGAS [@es2023].

### The Gao et al. taxonomy

The survey by Gao et al. organizes the field into three paradigms of increasing maturity [@gao2023]:

- **Naive RAG**: indexing, retrieval, generation, with no optimization;
- **Advanced RAG**: adds **pre-retrieval** steps (rewriting, expansion, routing) and **post-retrieval** steps (reranking, compression);
- **Modular RAG**: components become interchangeable, rearrangeable modules, with non-linear flows.

The same authors later develop the modular vision as a set of reconfigurable "LEGO" bricks, with operators and flow patterns (linear, conditional, branching, looping) [@gao2024]. This taxonomy serves as the backbone of the family chapters in this book.

## Phase 4: self-reflection, correction, and adaptation (2023-2024)

The linear pipeline shows its limits: it retrieves even when retrieval does not help, and it injects irrelevant passages without questioning them. A family of work gives the system the ability to **judge** its own retrieval.

- **Self-RAG** trains a model to emit *reflection tokens*: should it search, is the passage relevant, is the output supported, is it useful [@asai2023]. Retrieval becomes **on demand** and generation becomes **self-critiqued**.
- **CRAG** (*Corrective RAG*) adds a lightweight evaluator of retrieval quality. Depending on confidence, it keeps and refines the documents, discards them in favor of a web search, or combines both [@yan2024].
- **Adaptive-RAG** trains a small classifier that estimates question complexity and chooses between no retrieval, single-step retrieval, or iterative multi-step retrieval [@jeong2024].
- **Speculative RAG** has a small specialist model write several drafts in parallel, each over a subset of documents, then has a large general-purpose model verify them and pick the best [@wang2024].
- **RAFT** returns to training: it fine-tunes the model on examples that mix useful documents and **distractors**, with chain-of-thought answers that cite the passages, to adapt it to RAG in a given domain [@zhang2024].

```mermaid
stateDiagram-v2
    [*] --> Question
    Question --> Router : estimate complexity
    Router --> NoRetrieval : simple
    Router --> SingleRetrieval : medium
    Router --> Iterative : complex
    SingleRetrieval --> Evaluation
    Iterative --> Evaluation
    Evaluation --> Generation : correct passages
    Evaluation --> Correction : ambiguous or wrong passages
    Correction --> Generation
    NoRetrieval --> Generation
    Generation --> Critique
    Critique --> Generation : unsupported
    Critique --> [*] : supported
```
*Figure: summary of the mechanisms of the self-corrective era: routing (Adaptive-RAG), evaluation and correction (CRAG), and critique (Self-RAG).*

## Phase 5: structure, graphs, and multimodality (2024-2025)

### Moving beyond the isolated chunk

Chunk-based RAG handles **global** questions ("what are the main themes of this corpus?") poorly, as well as questions that require connecting scattered facts. Several approaches structure the index:

- **RAPTOR** recursively clusters chunks by similarity and summarizes them, building a **tree** of summaries that can be queried at several levels of abstraction [@sarthi2024];
- **GraphRAG** (Microsoft) uses an LLM to extract a graph of entities and relations, partitions it into hierarchical communities, precomputes one summary per community, then answers global questions through *map-reduce* aggregation over these summaries [@edge2024];
- **LazyGraphRAG** defers most of the LLM work to query time to sharply reduce indexing cost [@microsoft2024lazygraphrag];
- **LightRAG** proposes a lighter graph, dual-level retrieval (local entities and global themes), and incremental updates [@guo2024];
- **HippoRAG** draws on hippocampal indexing theory: a knowledge graph traversed by *Personalized PageRank* connects facts in a single retrieval step [@gutierrez2024].

A dedicated survey systematizes this *Graph RAG* field [@peng2024], which also includes G-Retriever [@he2024] and Think-on-Graph [@sun2023b].

### Better chunk preparation

On the engineering side, **Contextual Retrieval** (Anthropic) has an LLM generate a short context that situates each chunk within its document, then prepends it to the chunk before dense encoding and BM25 indexing [@anthropic2024contextual]. *Late chunking* first encodes the entire document with a long-context model, then splits the token embeddings into chunks [@gunther2024]. Both approaches target the same flaw: the chunk loses its context.

### Multimodality

**ColPali** directly encodes **page images** with a vision-language model and applies ColBERT late interaction, which avoids the fragile OCR + layout-parsing chain [@faysse2024]. Variants on other base models followed [@colqwen2024], as did VisRAG, which also generates from images [@yu2024]. **VideoRAG** extends retrieval and generation to video corpora [@jeong2025]. The survey by Abootorabi et al. maps the state of the art in multimodal RAG [@abootorabi2025].

### The return of "no retrieval"

**CAG** (*Cache-Augmented Generation*) argues that, for bounded and stable corpora, the entire knowledge base can be preloaded into the context and the KV cache reused, which eliminates retrieval latency and retrieval errors [@chan2024]. This is not a regression: it is **one point on the trade-off** between corpus size, context window, and cost, which the other chapters help locate.

## Phase 6: the agentic era and protocols (2024-2026)

### From pipeline to agent

**Agentic RAG** is the culmination of the ReAct / Toolformer / Self-RAG lineage: search becomes one **tool** among others, which the LLM calls itself, in a loop where it plans, reformulates, evaluates, and retries [@singh2025]. The survey by Singh et al. classifies these architectures by number of agents (single agent, multi-agent, hierarchical), type of control (corrective, adaptive), and optional use of graphs [@singh2025]. Work on agent **memory**, such as MemGPT [@packer2023] and MemoRAG [@qian2024], extends this trend.

A distinction is needed here between the **academic concept** (an agent that reasons and uses tools, grounded in [@yao2022; @schick2023]) and the **marketing name** "Agentic RAG," which many frameworks use for very heterogeneous implementations.

### Standardizing tool access: MCP

The **Model Context Protocol** (MCP), introduced by Anthropic in 2024, is an open protocol based on JSON-RPC that standardizes how a host application (an assistant, an IDE, a CLI client) discovers and calls **tools**, reads **resources**, and uses **prompts** exposed by servers [@anthropic2024mcp]. For RAG, MCP turns an index into a **reusable service** for any compatible client: the same search server can feed a webchat, a command-line coding assistant, or an IDE. The specification goes through dated revisions. This documentation relies on the 2026 reference revision [@mcp2026spec]. The chapters on integration with CLI clients detail the configuration.

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant H as "Host client (CLI or IDE)"
    participant L as LLM
    participant M as "RAG MCP server"
    participant I as "Hybrid index"
    U->>H: Question
    H->>M: List tools
    M-->>H: search_documents tool
    H->>L: Question and tool descriptions
    L-->>H: search_documents call with reformulated query
    H->>M: Tool call
    M->>I: Hybrid search and reranking
    I-->>M: Passages and metadata
    M-->>H: Results with sources
    H->>L: Tool results
    L-->>H: New search or final answer
    H-->>U: Sourced answer
```
*Figure: Agentic RAG via MCP; search is a tool that the LLM calls through the host client.*

## Family tree

The following diagram connects the main works by **conceptual** lineage: an arrow means "builds on" or "extends the idea of." It is not an exhaustive citation genealogy; it is an analytical reading.

```mermaid
flowchart TB
    IR["Classical IR BM25"] --> DRQA["DrQA retriever-reader"]
    DRQA --> ORQA["ORQA learned retriever"]
    ORQA --> REALM["REALM"]
    ORQA --> DPR["DPR dense"]
    KNN["kNN-LM"] --> RETRO["RETRO"]
    DPR --> RAG["RAG Lewis et al."]
    REALM --> RAG
    DPR --> FID["Fusion-in-Decoder"]
    FID --> ATLAS["Atlas"]
    RAG --> NAIVE["Prompt-based Naive RAG"]
    NAIVE --> ADV["Advanced RAG"]
    ADV --> HYB["Hybrid, Fusion, HyDE"]
    ADV --> MOD["Modular RAG"]
    NAIVE --> REACT["ReAct, Self-Ask, IRCoT"]
    REACT --> ACTIVE["FLARE, Self-RAG, CRAG, Adaptive"]
    ACTIVE --> AGENT["Agentic RAG and MCP"]
    MOD --> AGENT
    ADV --> GRAPH["RAPTOR, GraphRAG, LightRAG, HippoRAG"]
    ADV --> MM["Multimodal ColPali, VideoRAG"]
    NAIVE --> CAG["CAG"]
```
*Figure: analytical family tree of RAG families, from IR foundations to the agentic era.*

*Table: summary of the historical phases.*

| Phase | Period | Generator | Retriever | Dominant idea |
|---|---|---|---|---|
| IR and open-domain QA | Before 2020 | Extractive reader | TF-IDF, then learned | Retriever-reader |
| Neural RAG | 2020-2022 | Fine-tuned seq2seq | Dense, jointly trained | Two memories |
| Prompt-based RAG | 2022-2023 | Frozen LLM | Dense, lexical, hybrid | Orchestration |
| Self-correction | 2023-2024 | Frozen or adapted LLM | Triggered on demand | Judging one's own retrieval |
| Structure and multimodality | 2024-2025 | LLM, VLM | Graphs, trees, images | Moving beyond the chunk |
| Agents and protocols | 2024-2026 | LLM with tools | Tool called by the agent | Search as a tool |

## Academic concepts, engineering patterns, and marketing names

Not all "families" cited in the gray literature have the same status. The following table classifies them; it serves as a reading grid for the following chapters and for the lists of "RAG variants" circulating online [@rajacsp-rag20].

*Table: status of the main names.*

| Name | Status | Founding publication |
|---|---|---|
| RAG | Academic concept | [@lewis2020] |
| Naive / Advanced / Modular RAG | Academic taxonomy | [@gao2023; @gao2024] |
| Hybrid RAG | Engineering pattern | No single one; builds on [@cormack2009] |
| RAG-Fusion | Engineering pattern, evaluated later | [@raudaschl2023ragfusion; @rackauckas2024] |
| Self-RAG, CRAG, Adaptive-RAG | Academic concepts | [@asai2023; @yan2024; @jeong2024] |
| GraphRAG | Academic concept and product | [@edge2024] |
| Contextual Retrieval | Engineering pattern published by a vendor | [@anthropic2024contextual] |
| Agentic RAG | Broad concept, also a marketing name | Survey [@singh2025] |
| Branched, Conversational, Federated RAG | Engineering patterns | No founding publication identified; see [@qu2020] for the conversational case |

## Key takeaways

- RAG extends the retriever-reader scheme of open-domain question answering [@chen2017]. The retriever becomes learned [@lee2019; @karpukhin2020], then the reader becomes a generator [@lewis2020].
- Until 2022, retriever and generator are **trained** together. With LLMs, innovation shifts toward **orchestration** around a frozen model.
- The Naive → Advanced → Modular sequence [@gao2023; @gao2024] describes engineering maturity, not a strict chronology.
- The years 2023-2024 bring self-evaluation (Self-RAG, CRAG, Adaptive-RAG), structure (RAPTOR, GraphRAG), and multimodality (ColPali).
- The current era makes retrieval a **tool** for an agent, exposed through standardized protocols such as MCP [@anthropic2024mcp; @mcp2026spec].
