# Complementary Architectures and Techniques

The previous chapters describe pipelines in which a *retriever* selects passages at query time, and an LLM then generates an answer conditioned on those passages. Around this core sit techniques that blogs and lists of "families" often file under the "RAG" label [@rajacsp-rag20], even though they belong to training, memory management, caching, or data governance. This chapter presents them with the same template, and states each time what is *retrieval-augmented generation* in the strict sense and what is not.

## RAG in the strict sense and complementary techniques

### Demarcation criterion

This chapter adopts the operational definition derived from the founding paper [@lewis2020] and the reference survey [@gao2023]:

> A system is **RAG in the strict sense** if, **at inference time**, it queries a knowledge source **external to the model weights**, selects part of that source based on the query, and **conditions generation** on the result of that selection.

Three conditions are therefore necessary:

1. **Retrieval at inference**: selection happens for each query (or during generation), not once and for all at training time.
2. **Non-parametric knowledge**: the source can be modified without retraining the model.
3. **Conditioning**: the retrieval result actually influences the generated tokens (prompt context, cross-attention, distribution interpolation, and so on).

### Classification of the techniques in this chapter

*Table: position of the complementary techniques relative to the strict definition.*

| Technique | Retrieval at inference | External knowledge | Nature |
|---|---|---|---|
| RAFT | Yes (at use) | Yes | Training for RAG |
| CAG | No | Preloaded in context | Alternative to RAG |
| Fine-tuning + RAG | Yes | Yes + parametric | Combination |
| REALM, RETRO, Atlas, kNN-LM | Yes | Yes | RAG built into the model |
| Memory-Augmented RAG | Yes | Memory written by the agent | Extension |
| Semantic cache | Partial | Stored answers | Engineering pattern |
| Graph-enhanced RAG | Yes | Graph | RAG variant |
| Federated RAG | Yes | Separate silos | Architecture variant |
| Domain-Specific RAG | Yes | Domain corpus | Specialization |

```mermaid
flowchart LR
    Q["Query"] --> D{"Retrieval at inference?"}
    D -- "no" --> N1["CAG, fine-tuning alone, exact cache"]
    D -- "yes" --> E{"Source modifiable without retraining?"}
    E -- "no" --> N2["Parametric knowledge"]
    E -- "yes" --> F{"Where does retrieval act?"}
    F -- "prompt" --> R1["Classic RAG, RAFT, federated, domain-specific"]
    F -- "internal layers" --> R2["RETRO, Atlas, REALM"]
    F -- "output distribution" --> R3["kNN-LM"]
```
*Figure: decision tree to determine whether a technique is RAG in the strict sense.*

This split is not a hierarchy of value: a production system often combines strict RAG, a semantic cache, and a fine-tuned model. It serves to **reason about costs and risks**, which differ sharply depending on whether knowledge lives in the weights, in the KV cache, or in an index.

## RAFT: Retrieval-Augmented Fine-Tuning

### Definition

RAFT is a **supervised fine-tuning** recipe that trains an LLM to answer from a set of retrieved documents **that contain distractors**, by producing a reasoned answer (*chain-of-thought*) that quotes the useful passages verbatim [@zhang2024]. It is a training technique; the resulting model is then used in a classic RAG pipeline.

### Origin and publication

Zhang et al., "RAFT: Adapting Language Model to Domain Specific RAG", 2024 [@zhang2024]. The authors present it by analogy with an "open-book" exam in a domain known in advance.

### Problem addressed

A general-purpose model used for RAG suffers from two weaknesses: irrelevant passages returned by the retriever distract it, and it cannot always extract the decisive sentence from a technical document. Classic fine-tuning (without documents) does not teach the model to read a context; RAG alone does not adapt the model to the domain. RAFT targets the intersection: **a fixed domain and an imperfect retriever**.

### How it works

1. For each question `Q` in the training set, one or more **oracle documents** `D*` (which contain the answer) are available, and `k` **distractor documents** `D_i` are sampled from the same corpus.
2. For a fraction `P` of the examples, the training context is `D* + D_1..D_k` (shuffled order); for the fraction `1 − P`, the context contains **only distractors**. This second case forces the model to retain domain knowledge rather than depend exclusively on the context.
3. The target answer is a **reasoning chain** that quotes the relevant passages of `D*` between markers, then concludes.
4. The model is fine-tuned (full fine-tuning or LoRA-type adapters) on these `(Q, context, CoT answer)` triplets.
5. At inference, it is plugged into the domain retriever as in standard RAG.

### Architecture

```mermaid
flowchart LR
    C["Domain corpus"] --> G["Question generation"]
    G --> O["Oracle document selection"]
    C --> X["Distractor sampling"]
    O --> M{"Draw with probability P"}
    X --> M
    M -- "P" --> A["Context: oracle + distractors"]
    M -- "1 - P" --> B["Context: distractors only"]
    A --> T["CoT answer with citations"]
    B --> T
    T --> F["LLM fine-tuning"]
    F --> R["RAFT model in a RAG pipeline"]
```
*Figure: building the RAFT training set and integrating the model into a RAG pipeline.*

### Query walkthrough

At inference, the flow is identical to naive RAG: retrieval of the top-k passages, prompt construction, and generation. Only the generator's behavior changes: it cites, ignores distractors, and can answer from its domain knowledge when the context carries no signal.

### Algorithm

```python
# Abstractions: sample(corpus, k), shuffle(list), teacher_llm(prompt) -> str,
# finetune(model, dataset) -> model
def build_raft_dataset(questions, corpus, k=4, p_oracle=0.8):
    dataset = []
    for q in questions:
        oracle = q.oracle_docs                      # documents that contain the answer
        distractors = sample(corpus.excluding(oracle), k)
        if random() < p_oracle:
            context = shuffle(oracle + distractors)
        else:
            context = shuffle(distractors)          # no oracle: domain knowledge
        # Target answer: reasoning that quotes the passages, written by a teacher model
        target = teacher_llm(
            f"Question: {q.text}\nDocuments: {context}\n"
            "Reason step by step, quote the useful sentences between ##begin_quote## "
            "and ##end_quote##, then give the final answer.")
        dataset.append({"question": q.text, "context": context, "answer": target})
    return dataset

model = finetune(base_model, build_raft_dataset(questions, corpus))
```

The values `k = 4` and `p_oracle = 0.8` are illustrative and must be tuned for the domain.

### Cost and complexity

- **Offline**: generating the CoT answers (one teacher-model call per example), then fine-tuning (GPU, hours to days depending on size).
- **Online**: identical to classic RAG (one retriever call, one LLM call); CoT answers are longer, so generation latency increases.
- **Maintenance**: the model is tied to the domain; a deep change in the corpus may require retraining, whereas simple document updates do not.

### Advantages

- Robustness to distractors, a major weakness of real-world retrievers.
- Traceable answers thanks to verbatim quotes.
- Compatible with any existing retriever.

### Limitations and risks

- Requires question/oracle pairs, often generated synthetically, with a risk of teacher-model bias.
- Specializes the model: possible regression outside the domain.
- The generated quotes are not guaranteed to be exact; they must be checked against the context in post-processing.

### Open-source implementations

The authors' reference code (UC Berkeley's Gorilla repository); equivalent recipes can be reproduced with the usual fine-tuning tools (TRL, Axolotl, Unsloth, and LLaMA-Factory).

### When to use it / when to avoid it

Use it when the domain is stable, training GPUs are available, and error analysis shows a generator misled by distractors. Avoid it when the problem lies in the retriever's **recall** (RAFT does not invent the missing document) or when the nature of the corpus changes frequently.

## CAG: Cache-Augmented Generation

### Definition

*Cache-Augmented Generation* replaces retrieval with **preloading the entire knowledge base** into the context window of a long-context model, with a **precomputed KV cache** (the attention key/value tensors) reused for every query [@chan2024]. It is **not** RAG in the strict sense: there is no query-dependent selection.

### Origin and publication

Chan et al., "Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks", 2024 [@chan2024]. The idea extends work that compares RAG with long context [@xu2023b].

### Problem addressed

RAG introduces retrieval latency, selection errors (relevant document not returned), and operational complexity (index, embeddings, reranker). For a **small and stable** knowledge base that fits in the context window, these costs can be avoided.

### How it works

1. **Preloading**: concatenate the documents `D` into a prefix `P`.
2. **Precomputation**: run a *prefill* pass over `P` and keep the KV cache `C_P` (in GPU memory, in RAM, or on disk).
3. **Inference**: for each query `q`, load `C_P`, append the tokens of `q`, and generate.
4. **Reset**: truncate the cache to the length of `P` to remove the query and answer tokens, without recomputing the prefix.

**KV cache memory.** For a decoder-only transformer, the cache size per token is:

```text
bytes_per_token = 2 × n_layers × n_kv_heads × head_dim × bytes_per_element
                  ^ keys and values
cache_size      = bytes_per_token × n_tokens × n_concurrent_sequences
```

Purely illustrative example (hypothetical configuration): 32 layers, 8 KV heads (*grouped-query attention*), head dimension 128, and 16-bit precision (2 bytes) give 2 × 32 × 8 × 128 × 2 = 131,072 bytes, or 128 KiB per token. A 100,000-token prefix then takes about 12.2 GiB **per sequence** if the cache is not shared. Engines that share prefixes across requests (PagedAttention [@kwon2023], RadixAttention in SGLang [@zheng2023]) avoid duplicating that prefix.

### Architecture

```mermaid
flowchart LR
    D["Complete knowledge base"] --> P["Single prefill"]
    P --> K[("Prefix KV cache")]
    Q["User query"] --> G["Decoding"]
    K --> G
    G --> R["Answer"]
    G --> T["Truncate cache to prefix length"]
    T --> K
```
*Figure: CAG, a single prefill followed by KV cache reuse for each query.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant S as Inference server
    participant K as KV cache storage
    Note over S,K: Offline phase
    S->>S: prefill of the complete base
    S->>K: save cache
    Note over U,K: Online phase
    U->>S: question
    S->>K: load or reuse prefix
    S->>S: prefill of the question tokens only
    S->>U: generated answer
    S->>S: truncate cache
```
*Figure: sequence of a CAG query, with no retriever call at all.*

### Algorithm

```python
# Abstractions: llm.prefill(tokens) -> kv, llm.generate(kv, tokens) -> (text, kv),
# kv.truncate(n), tokenize(text)
def build_cache(documents):
    prefix = tokenize("\n\n".join(documents))
    kv = llm.prefill(prefix)
    return kv, len(prefix)

def answer(kv, prefix_len, question):
    text, kv = llm.generate(kv, tokenize(question))
    kv.truncate(prefix_len)          # back to the "base loaded" state
    return text
```

### Cost and complexity

- **Calls**: zero retriever calls, one LLM call per query.
- **Compute**: one expensive prefill (quadratic in length for attention) paid once; after that, each query pays for decoding with attention over the whole prefix, which is more expensive than a short RAG prompt.
- **Memory**: dominated by the KV cache (formula above); this is the main limiting factor on a local GPU.
- **Storage**: a serialized cache can take several gigabytes per knowledge base.

### Advantages

- No selection errors: the entire corpus is visible.
- Simple architecture (no index, no embeddings).
- Low latency after warm-up if the cache stays resident.

### Limitations and risks

- **Size**: bounded by the context window and by KV cache memory.
- **Freshness**: any change to the corpus requires recomputing the prefill (at least from the first modified document onward).
- **Long-context quality**: models make poor use of information placed in the middle of a long context [@liu2023].
- **Access control**: a single cache exposes the entire corpus to every user; you need one cache per permission scope.
- **Citations**: without a retrieval unit, source traceability must be requested from the model and verified.

### Open-source implementations

The authors' code; the *prefix caching* mechanisms of vLLM, SGLang, and llama.cpp (saving and reloading slot state) are enough to reproduce the pattern.

### When to use it / when to avoid it

Use it for a corpus of a few reference documents (manual, internal policy, specification) that is stable and queried heavily. Avoid it for a code repository, a document base that changes daily, or a corpus subject to differentiated access rights.

## Fine-tuning and RAG

### Definition

The combination of a **domain-fine-tuned** model (parametric knowledge, style, format) with **RAG** (non-parametric, fresh, and cited knowledge). The underlying question is that of **knowledge injection**: should facts be learned in the weights or supplied in the context?

### Origin and publication

Ovadia et al., "Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs", 2023 [@ovadia2023]. There is no founding publication for the combination itself: it is an engineering practice, of which RAFT is a formalized variant.

### Problem addressed

Deciding where to place knowledge. The authors report that, in their experiments, RAG consistently outperforms unsupervised fine-tuning, both for knowledge already seen during training and for new knowledge, and that LLMs struggle to learn new facts through unsupervised fine-tuning; exposing the model to many paraphrases of the same fact helps [@ovadia2023].

### How it works

1. **Form fine-tuning**: learn the output format, the jargon, the citation conventions, and out-of-scope refusal.
2. **RAG for facts**: any fact that may change or that must be cited stays in the index.
3. **Optional**: fine-tune the retriever (domain embeddings) and the reranker on domain pairs.
4. **Separate evaluation**: measure retrieval (recall@k) and generation (faithfulness to the context) independently [@es2023].

### Architecture

```mermaid
flowchart LR
    subgraph OFF ["Offline"]
        DS["Domain examples"] --> FT["Fine-tuning or LoRA"]
        CO["Corpus"] --> IX["Indexing"]
    end
    FT --> M["Adapted model"]
    IX --> I[("Index")]
    Q["Query"] --> R["Retriever"]
    I --> R
    R --> M
    M --> A["Cited answer"]
```
*Figure: division of roles between fine-tuning (form) and RAG (facts).*

### Query walkthrough

Identical to Advanced RAG; the difference lies in the generator's behavior. A sequence diagram would add nothing specific.

### Algorithm

```python
# Abstractions: retrieve(q, k), adapted_llm(prompt), verify_citations(answer, ctx)
def answer(question):
    ctx = retrieve(question, k=8)
    out = adapted_llm(build_prompt(question, ctx))   # fine-tuned model: format and refusal
    return verify_citations(out, ctx)
```

### Cost and complexity

One-time training cost (GPU) plus the operating cost of RAG. Most inference engines hot-load a LoRA adapter, which does not require a second full model.

### Advantages

- Fresh, traceable knowledge from RAG, and behavior controlled by fine-tuning.
- Allows a smaller model for equivalent format quality.

### Limitations and risks

- Fine-tuning can degrade the model's general capabilities or safety.
- Facts learned in the weights cannot be cited and become stale.
- Two MLOps chains (model versions and index versions).

### Open-source implementations

TRL, PEFT, Axolotl, Unsloth, and LLaMA-Factory for training; Sentence-Transformers [@reimers2019] to fine-tune embeddings.

### When to use it / when to avoid it

Use it when RAG supplies the right context but the model answers in the wrong format or ignores domain conventions. Avoid it as a way to make the model "learn the documentation": that is the index's job.

## End-to-end trained retrieval-augmented language models

### Definition

A family of models in which the retriever is part of the architecture and takes part in **training** (pretraining or joint fine-tuning). This is the "pretraining side" of RAG: retrieval is an internal mechanism of the model, not an orchestration step around a frozen LLM.

### Origin and publication

- **REALM** (Guu et al., 2020): masked language model pretraining with a jointly learned latent retriever [@guu2020], in the lineage of ORQA [@lee2019].
- **RAG** (Lewis et al., 2020): a DPR retriever [@karpukhin2020] and a seq2seq generator fine-tuned together [@lewis2020].
- **kNN-LM** (Khandelwal et al., 2019): interpolation of the LM distribution with a distribution derived from the nearest neighbors in a datastore of contexts [@khandelwal2019].
- **RETRO** (Borgeaud et al., 2021): chunked cross-attention over neighbors retrieved from a very large datastore [@borgeaud2021].
- **Atlas** (Izacard et al., 2022): a dense retriever and a Fusion-in-Decoder reader [@izacard2020] trained jointly, aimed at *few-shot* learning [@izacard2022].

### Problem addressed

Decoupling **knowledge** (in an index) from **linguistic competence** (in the weights) from training onward, to obtain smaller models with equal knowledge and knowledge that can be replaced without full retraining.

### How it works

1. **REALM**: for a masked text `x`, the retriever computes `p(z|x)` over the documents `z` through the dot product of embeddings; the model predicts the masked tokens according to `p(y|x) = Σ_z p(y|x,z)·p(z|x)`. The gradient flows through the retriever; the document index is refreshed asynchronously, because the embeddings change during training [@guu2020].
2. **kNN-LM**: (context representation → next token) pairs are stored for an entire corpus. At inference, `p(y|x) = λ·p_kNN(y|x) + (1 − λ)·p_LM(y|x)`, where `p_kNN` aggregates the neighbors according to their distance [@khandelwal2019]. No LM retraining is required; the datastore is, however, very large (one entry per token).
3. **RETRO**: the input is split into chunks; for each chunk, neighbors are retrieved with a frozen encoder, and **chunked cross-attention** layers integrate these neighbors into the decoder [@borgeaud2021].
4. **Atlas**: a dense retriever and an FiD reader, where each passage is encoded separately with the question and then fused in the decoder; the authors study several objectives for jointly training the retriever [@izacard2022].

### Architecture

```mermaid
flowchart TB
    X["Input"] --> E["Query encoder"]
    E --> S["MIPS search in the index"]
    I[("Document or context index")] --> S
    S --> Z["Retrieved neighbors"]
    Z --> F{"Integration point"}
    F -- "input context" --> A1["REALM, RAG, Atlas"]
    F -- "chunked cross-attention" --> A2["RETRO"]
    F -- "distribution interpolation" --> A3["kNN-LM"]
    A1 --> Y["Prediction"]
    A2 --> Y
    A3 --> Y
    Y -. "gradient if trained jointly" .-> E
```
*Figure: three points at which retrieval integrates into a language model.*

### Query walkthrough

For the end user, the query looks like a RAG query: encoding, retrieval, and generation. The difference is internal: retrieval can be repeated **for each chunk** (RETRO) or **for each token** (kNN-LM), which multiplies index accesses.

### Algorithm

```python
# Abstractions: encode(text) -> vector, index.search(vec, k) -> [(dist, token)],
# lm(context) -> distribution over the vocabulary, softmax, normalize
def knn_lm_next_token_dist(context, lam=0.25, k=1024, temperature=1.0):
    h = encode(context)                          # context representation
    neighbours = index.search(h, k)              # (distance, next token) pairs
    p_knn = normalize({tok: sum(softmax_weight(-d / temperature)
                                for d, t in neighbours if t == tok)
                       for _, tok in neighbours})
    p_lm = lm(context)
    return {y: lam * p_knn.get(y, 0.0) + (1 - lam) * p_lm[y] for y in p_lm}
```

The values of `lam`, `k`, and `temperature` are illustrative.

### Cost and complexity

- **Training**: very expensive (REALM, RETRO, Atlas), with index refreshes during training.
- **Inference**: kNN-LM queries the index for each token; RETRO for each chunk.
- **Storage**: the index can far exceed the size of the model, especially for kNN-LM.

### Advantages

- Replaceable knowledge (swapping the index) without full retraining.
- A clear theoretical basis: retrieval and generation optimized for the same objective.

### Limitations and risks

- Few models of this type are distributed ready to use; the ecosystem has concentrated on generic LLMs used with external RAG.
- Tight coupling between encoder and index: changing the encoder requires reindexing.
- Cannot be grafted onto an already distributed local model without training.

### Open-source implementations

The authors' research repositories (Atlas, kNN-LM), community reimplementations of RETRO, the RAG classes of the Transformers library, and Faiss [@douze2024] for nearest-neighbor search.

### When to use it / when to avoid it

A topic for research or in-house pretraining. For a local platform built on existing open models, you need to know these models to understand the history of RAG, but orchestration-based RAG is the pragmatic choice.

## Memory-Augmented RAG

### Definition

An extension of RAG in which the system **writes** to its own knowledge source: conversation history, facts about the user, intermediate results, and summaries. It distinguishes:

- **episodic memory**: dated events ("on the 3rd, the user asked X");
- **semantic memory**: consolidated, generalized facts ("the user works on the kernel");
- **working memory**: the model's current context.

### Origin and publication

- **MemGPT** (Packer et al., 2023) transposes the memory hierarchy of an operating system to the LLM: a limited main context and external stores, managed through function calls that the model itself emits [@packer2023].
- **MemoRAG** (Qian et al., 2024) builds a compressed **global memory** of the knowledge base with a lightweight long-context model, which produces answer clues that guide retrieval; a more powerful model then generates the answer [@qian2024].
- **HippoRAG** draws on hippocampal memory to index knowledge as a graph [@gutierrez2024].

The long-term user memory of consumer assistants is more a product feature than the subject of a single founding publication.

### Problem addressed

A finite context window cannot hold a long conversation or durable preferences; a static RAG system ignores what the user said the day before. For global or implicit questions ("what is the common thread of this report?"), a literal query also fails to find the right passages.

### How it works

1. **Write**: after each exchange, an extractor (LLM or rules) produces candidate memories, then deduplicates them, timestamps them, and attaches them to a user.
2. **Consolidation**: repeated episodic memories are summarized into semantic facts; contradicted facts are invalidated.
3. **Read**: for each query, hybrid search over the memory (similarity, recency, importance) in addition to document retrieval.
4. **Paging** (MemGPT): when the context approaches its limit, the model moves items to external storage and can recall them later through a function call.
5. **Global clues** (MemoRAG): the global memory generates "clues", that is, drafts or subquestions, used as retrieval queries.

### Architecture

```mermaid
flowchart LR
    U["User"] --> A["LLM agent"]
    A --> WM["Working memory: context"]
    A <--> EP[("Episodic memory")]
    A <--> SE[("Semantic memory")]
    A --> R["Document retriever"]
    R --> DOC[("Document index")]
    EP --> C["Periodic consolidation"]
    C --> SE
```
*Figure: episodic, semantic, and document memory around an agent.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant M as Memory
    participant R as Retriever
    U->>A: question
    A->>M: search for relevant memories
    M-->>A: facts and recent episodes
    A->>R: query enriched with memory
    R-->>A: passages
    A->>U: answer
    A->>M: write new memories
```
*Figure: reading and then writing memory around document retrieval.*

### Algorithm

```python
# Abstractions: memory.search(q, user, k), memory.write(item), retrieve(q, k),
# llm(prompt), extract_memories(dialogue) -> list, now()
def turn(user, question, history):
    mems = memory.search(question, user=user, k=5)       # score = sim + recency + importance
    query = llm(f"Rewrite the question with this context: {mems}\nQ: {question}")
    docs = retrieve(query, k=8)
    answer = llm(build_prompt(question, docs, mems, history[-6:]))
    for m in extract_memories(history + [question, answer]):
        memory.write({**m, "user": user, "ts": now()})   # episodic, timestamped
    return answer
```

### Cost and complexity

One or two additional LLM calls per turn (rewriting, extraction), one additional search over memory, storage that grows with usage, and periodic consolidation jobs.

### Advantages

- Personalization and continuity across sessions.
- Better handling of implicit or global questions (the MemoRAG case).

### Limitations and risks

- **Privacy**: memory is personal data; it requires a right to erasure, encryption, and per-user isolation.
- **Poisoning**: malicious content can be written to memory and influence future sessions.
- **Drift**: consolidated false facts become persistent; dates and a revision mechanism are required.

### Open-source implementations

Letta (the successor to MemGPT), the MemoRAG repository, Mem0, Zep/Graphiti, and the memory modules of LangGraph and LlamaIndex.

### When to use it / when to avoid it

Use it for personal or team assistants used over time. Avoid it, or disable it by default, for a multi-user service without personal data governance.

## Cache-Augmented RAG and semantic caching

### Definition

An engineering pattern that **stores results** (final answers, retrieval results, query embeddings, prefix KV caches) and reuses them when a new query is **identical or semantically close** to a query already processed. Not to be confused with CAG [@chan2024], which preloads a corpus.

### Origin and publication

**No founding publication identified**: it is an engineering pattern that comes from LLM gateways and caching libraries. Engine-side prefix caching, by contrast, rests on published work [@kwon2023; @zheng2023].

### Problem addressed

Real-world queries are redundant (FAQs, questions repeated across a team). Recomputing embeddings, retrieval, reranking, and generation for every rephrasing wastes GPU time and adds latency.

### How it works

Four cache levels, from safest to riskiest:

1. **Embedding cache**: key = hash(model, text) → vector. No semantic risk.
2. **KV prefix cache**: system prompt and recurring context shared by the inference engine.
3. **Retrieval cache**: key = hash(normalized query, filters, index version) → list of chunks.
4. **Semantic answer cache**: compute the query embedding; if a neighbor exceeds a similarity threshold `τ` **and** shares the same scope (user, permissions, collection, index version), return the stored answer.

Invalidation works by **index version**: any reindexing of a collection increments its version, which makes dependent entries stale.

### Architecture

```mermaid
flowchart LR
    Q["Query"] --> N["Normalization and embedding"]
    N --> C{"Neighbor above threshold τ, same scope, and same version?"}
    C -- "yes" --> H["Cached answer"]
    C -- "no" --> RC{"Retrieval result cached?"}
    RC -- "yes" --> G["Generation"]
    RC -- "no" --> R["Retrieval and reranking"]
    R --> G
    G --> W["Write to caches"]
    W --> A["Answer"]
    H --> A
```
*Figure: two-level semantic cache in front of a RAG pipeline.*

### Query walkthrough

The sequence reduces to two paths: "hit", which answers in a few milliseconds without an LLM call, and "miss", which runs the full pipeline and then writes to the cache. The architecture diagram above is enough to describe it.

### Algorithm

```python
# Abstractions: embed(text), cache.nearest(vec, scope) -> (entry, sim) | None,
# cache.put(...), rag_pipeline(q) -> (answer, sources), index_version(collection)
def cached_answer(question, user_scope, collection, tau=0.95):
    scope = (user_scope, collection, index_version(collection))
    vec = embed(normalize(question))
    hit = cache.nearest(vec, scope=scope)
    if hit and hit.sim >= tau:
        return hit.entry.answer, hit.entry.sources
    answer, sources = rag_pipeline(question)
    cache.put(vec, scope=scope, answer=answer, sources=sources, ttl=86400)
    return answer, sources
```

The threshold `tau` and the time to live (`ttl`) are illustrative; calibrate them on a set of query pairs annotated as "equivalent" or "different".

### Cost and complexity

One embedding and one nearest-neighbor search per query; a large gain on a hit. Storage remains modest (vectors and answer texts).

### Advantages

- Lower latency and GPU load.
- Stable answers to repeated questions.

### Limitations and risks

- **False positives**: two questions close in embedding space can differ on a decisive detail ("version 5" versus "version 6", negation).
- **Cross-user leakage** if the permission scope is not part of the key.
- **Staleness** if invalidation by index version is forgotten.

### Open-source implementations

GPTCache, the semantic caches of LLM gateways (LiteLLM), and RedisVL; the *prefix caching* of vLLM, SGLang, and llama.cpp for the KV level.

### When to use it / when to avoid it

Useful for repetitive traffic (support, FAQs). For code or sensitive data, restrict yourself to embedding, prefix, and retrieval caches, and enable the answer cache only with a strict threshold and a complete scope.

## Graph-enhanced RAG

### Definition

A RAG family in which knowledge is structured as a **graph** (entities, relationships, communities) and retrieval exploits that structure (traversals, subgraphs, community summaries). The chapter "Hierarchical and Structured RAG" covers it in detail.

### Origin and publication

Reference survey [@peng2024]; representative work: GraphRAG [@edge2024], LightRAG [@guo2024], HippoRAG [@gutierrez2024], G-Retriever [@he2024], and Think-on-Graph [@sun2023b].

### Problem addressed

Relational, *multi-hop*, or global questions ("which themes run through the corpus?") that isolated chunks serve poorly.

### How it works

1. Extract entities and relationships, with an LLM or, for code, with static analysis.
2. Build the graph, detect communities, and write summaries.
3. Run local search (entity neighborhood) or global search (community summaries).

### Architecture

```mermaid
flowchart LR
    D["Documents"] --> X["Entity and relationship extraction"]
    X --> G[("Graph")]
    Q["Query"] --> L["Query entities"]
    L --> G
    G --> S["Subgraph and summaries"]
    S --> M["LLM"]
```
*Figure: minimal schema of a Graph-enhanced RAG system.*

### Query walkthrough

See the chapter "Hierarchical and Structured RAG".

### Algorithm

```python
# Abstractions: link_entities(q), graph.neighbourhood(nodes, hops), summarize, llm
def graph_rag(question):
    seeds = link_entities(question)
    sub = graph.neighbourhood(seeds, hops=2)
    return llm(build_prompt(question, summarize(sub)))
```

### Cost and complexity

Indexing is expensive when extraction goes through an LLM; global queries are expensive; the LazyGraphRAG variant defers part of the cost to query time [@microsoft2024lazygraphrag].

### Advantages

Relational reasoning and an overview of the corpus.

### Limitations and risks

Quality depends on extraction; incremental maintenance of the graph is tricky.

### Open-source implementations

Microsoft GraphRAG, LightRAG, HippoRAG, and Neo4j GraphRAG; for code, Joern (code property graph), covered in the next chapter.

### When to use it / when to avoid it

Use it when questions are about relationships; avoid it for one-off factual lookups.

## Federated RAG

### Definition

An architecture in which retrieval is **distributed across several separately governed data silos** (departments, subsidiaries, partners, geographic sites): the query is broadcast (*fan-out*) to local retrievers that apply their own permissions and return only authorized results, then an orchestrator fuses the results.

### Origin and publication

The term appears in blog and overview typologies; no publication in this document's bibliography establishes it (source needed). Federated search is a long-standing notion in information retrieval, but its reference is not available here either (source needed).

### Problem addressed

Centralizing all documents in a single index is sometimes forbidden (data sovereignty, trade secrets, regulations on health or personal data) or impractical (volumes, freshness). Federated RAG leaves the data where it is.

### How it works

1. **Routing**: the orchestrator selects the relevant silos (catalog metadata, a classifier, or broadcast to all).
2. **Fan-out**: parallel requests with a per-silo timeout; the caller's identity is propagated (delegated token) so that each silo applies its ACLs.
3. **Local retrieval**: each silo uses its own retriever (BM25, dense, hybrid) and returns top-k results, scores, and metadata, possibly excerpts rather than full documents.
4. **Fusion**: scores from heterogeneous silos are not comparable; use rank-based fusion such as RRF [@cormack2009], then a **central reranker** on the excerpts.
5. **Generation** centrally, or locally in each silo if even excerpts must not leave it (in that case, only partial answers are federated).
6. **Traceability**: each citation carries the silo identifier.

### Architecture

```mermaid
flowchart TB
    U["Authenticated user"] --> O["Orchestrator"]
    O --> RT["Silo routing"]
    RT --> S1["Silo A: local retriever and ACL"]
    RT --> S2["Silo B: local retriever and ACL"]
    RT --> S3["Silo C: local retriever and ACL"]
    S1 --> F["RRF fusion"]
    S2 --> F
    S3 --> F
    F --> RR["Central reranker"]
    RR --> G["LLM"]
    G --> U
```
*Figure: Federated RAG, with fan-out to governed silos and rank-based fusion.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant A as Silo A
    participant B as Silo B
    participant L as LLM
    U->>O: question and identity token
    par Fan-out
        O->>A: query and delegated token
        A-->>O: authorized top-k
    and
        O->>B: query and delegated token
        B-->>O: authorized top-k or timeout
    end
    O->>O: RRF fusion and reranking
    O->>L: prompt with excerpts labeled by silo
    L-->>O: answer
    O->>U: answer cited with silo and document
```
*Figure: federated query with parallel calls and tolerance for slow silos.*

### Algorithm

```python
# Abstractions: route(q) -> [silo], silo.search(q, token, k, timeout) -> [hit],
# rrf(rankings, k), rerank(q, hits), llm(prompt), delegate(token, silo)
async def federated_answer(question, user_token, k=10, timeout=2.0):
    silos = route(question)
    results = await gather_with_timeout(
        [s.search(question, delegate(user_token, s), k, timeout) for s in silos])
    rankings = [r for r in results if r is not None]          # failed silos ignored
    fused = rrf(rankings, k=60)
    top = rerank(question, fused)[:8]
    answer = llm(build_prompt(question, top))                 # each excerpt carries its silo
    return answer, [(h.silo, h.doc_id, h.span) for h in top]
```

### Cost and complexity

Latency is that of the slowest admitted silo (hence the timeout), plus central reranking. Network cost is proportional to the number of silos queried. No central index is needed.

### Advantages

- Respects data sovereignty and each silo's own permissions.
- Freshness: each silo indexes at its own pace.

### Limitations and risks

- Uneven quality across local retrievers; scores are not comparable.
- Inference leakage: even excerpts can reveal information; the orchestrator must be trusted, or generation must stay local.
- Complex operations (interface contracts, monitoring, timeouts).

### Open-source implementations

No established reference project is selected here; the pattern is built with an in-house orchestrator and MCP servers (one server per silo) [@anthropic2024mcp], which matches the architecture of this platform.

### When to use it / when to avoid it

Use it when centralization is forbidden or too costly. Avoid it if a central index with ACL filtering is acceptable: that is simpler and generally of better quality.

## Domain-Specific RAG

### Definition

RAG in which every component is adapted to a **domain**: corpus, chunking, embeddings, vocabulary, reranker, prompt, and evaluation. Medical, legal, industrial, and software code (next chapter) are typical examples.

### Origin and publication

No single founding publication. For the medical domain, Xiong et al. propose a benchmark (MIRAGE) and a toolkit (MedRAG) that systematically compare corpora, retrievers, and LLMs in that domain [@xiong2024]. RAFT [@zhang2024] addresses generator adaptation.

### Problem addressed

General-purpose embeddings and retrievers handle jargon poorly (medical abbreviations, references to statutory articles, industrial part codes), and questions in these domains demand strong traceability.

### How it works

1. **Reference corpus**: authoritative sources, versioned and dated (for legal content, the version in force at a given date).
2. **Chunking that follows the domain structure**: article/paragraph for legal content, leaflet section for medical content, and bill of materials for industrial content.
3. **Vocabulary**: expansion through a thesaurus or ontology, normalization of abbreviations, and reinforced lexical search on codes and identifiers.
4. **Domain embeddings**: a specialized or fine-tuned model, evaluated on a domain dataset rather than on a generic benchmark [@muennighoff2022; @thakur2021].
5. **Combining corpora and retrievers**: Xiong et al. study the effect of combining several corpora and retrievers on their medical benchmark [@xiong2024].
6. **Guardrails**: out-of-scope refusal, warnings, and mandatory citations.

### Architecture

```mermaid
flowchart LR
    Q["Domain question"] --> V["Vocabulary normalization"]
    V --> H["Hybrid search"]
    T[("Thesaurus or ontology")] --> V
    C1[("Reference corpus")] --> H
    C2[("Secondary corpus")] --> H
    H --> R["Domain reranker"]
    R --> G["LLM and domain prompt"]
    G --> GF["Guardrails and citations"]
```
*Figure: domain-adapted components in a RAG pipeline.*

### Query walkthrough

Identical to Advanced RAG, with a vocabulary normalization step before retrieval and a compliance check after generation.

### Algorithm

```python
# Abstractions: expand(q, thesaurus), hybrid_search(q, corpora, k),
# domain_rerank(q, hits), llm(prompt), check_policy(answer, hits)
def domain_rag(question):
    q = expand(question, thesaurus)            # synonyms, abbreviations, codes
    hits = hybrid_search(q, corpora=["reference", "secondary"], k=40)
    top = domain_rerank(question, hits)[:8]
    answer = llm(domain_prompt(question, top))
    return check_policy(answer, top)           # mandatory citation, out-of-scope refusal
```

### Cost and complexity

The operating cost is close to that of Advanced RAG. The effort concentrates on building the corpus and the domain evaluation sets and, optionally, on fine-tuning the models.

### Advantages

Quality and traceability suited to the domain's regulatory requirements.

### Limitations and risks

Cost of domain expertise; liability in case of error (medical, legal); the need for evaluation by domain experts.

### Open-source implementations

The authors' MedRAG toolkit [@xiong2024]; for other domains, general-purpose frameworks configured with specialized components.

### When to use it / when to avoid it

Use it whenever the domain has its own vocabulary and evidentiary requirements. Avoid it if a well-evaluated general-purpose RAG system already reaches the expected quality.

## Comparative summary

*Table: comparison of the complementary architectures and techniques.*

| Technique | RAG in the strict sense? | Training required | Cost | Use case |
|---|---|---|---|---|
| RAFT | Yes, at use | Generator fine-tuning | High offline | Stable domain, distractors |
| CAG | No | None | High KV memory | Small, stable corpus |
| Fine-tuning + RAG | Yes | Form fine-tuning | Medium | Domain format and jargon |
| REALM, RETRO, Atlas, kNN-LM | Yes, internal | Pretraining or joint training | Very high | Research, in-house models |
| Memory-Augmented RAG | Yes | None | Extra LLM calls | Persistent assistants |
| Semantic cache | Partial | None | Low | Repetitive queries |
| Graph-enhanced RAG | Yes | None | High indexing cost | Relational questions |
| Federated RAG | Yes | None | Network latency | Governed silos |
| Domain-Specific RAG | Yes | Optional | Domain expertise | Medical, legal, industrial |
