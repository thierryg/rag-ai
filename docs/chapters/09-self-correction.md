# Self-Correcting RAG

"Naive" RAG pipelines always run the same sequence: one retrieval, one context injection, one generation. They implicitly assume that *retrieval* (the document search) has returned the right passages and that the model will know how to use them. Both assumptions fail for a non-negligible share of real queries: retrieval fails silently, returns off-topic passages, or simply was not needed.

This chapter groups the techniques that add a **control loop** around retrieval or generation. What they have in common is that they make the system able to answer three questions before producing its final answer:

1. Should it retrieve (and when, during generation)?
2. Is what was retrieved relevant and sufficient?
3. Is the generated answer actually supported by the sources?

The reference survey classifies these approaches under the adaptive and iterative *retrieval* of Advanced and Modular RAG [@gao2023; @gao2024]. Here we distinguish:

- **academic concepts** with a founding publication: CRAG [@yan2024], Self-RAG [@asai2023], Adaptive-RAG [@jeong2024], FLARE [@jiang2023b], DRAGIN [@su2024], Speculative RAG [@wang2024], Chain-of-Note [@yu2023];
- an **engineering pattern** with no single founding publication: *Confidence-based Retrieval*, which generalizes triggering retrieval from a confidence signal.

In the context of the platform described in this documentation (local server, quantized models, no dependency on a remote service), each technique is assessed for its **compatibility with a local model**: access to token log-probabilities, need for a retrained model, and number of additional LLM calls.

```mermaid
flowchart LR
    Q["Question"] --> D1{"Retrieve?"}
    D1 -- "no" --> G["Direct generation"]
    D1 -- "yes" --> R["Retrieval"]
    R --> D2{"Relevant passages?"}
    D2 -- "yes" --> GEN["Grounded generation"]
    D2 -- "no" --> FB["Fallback: secondary corpus or abstention"]
    FB --> GEN
    GEN --> D3{"Answer supported?"}
    D3 -- "yes" --> OUT["Final answer"]
    D3 -- "no" --> R
    G --> OUT
```
*Figure: the three control points shared by self-correcting RAG systems (before, during, and after generation).*

## Corrective RAG (CRAG)

### Definition

Corrective Retrieval-Augmented Generation (CRAG) is a method that inserts a **lightweight relevance evaluator** between the *retriever* and the generator. The evaluator judges the overall quality of the retrieved documents and triggers one of three actions: *Correct*, *Incorrect*, or *Ambiguous*. Documents judged useful are then refined through a decompose-then-recompose procedure before being passed to the generator.

### Origin and publication

CRAG was proposed by Yan et al. in 2024 [@yan2024]. The authors present it as a *plug-and-play* method: it modifies neither the *retriever* nor the generator and can be grafted onto an existing RAG pipeline, including Self-RAG.

### Problem addressed

A conventional RAG pipeline trusts the *retriever* blindly. When the retriever fails, the generator receives inaccurate context, which it tends to adopt as its own: the retrieval error becomes a "sourced" hallucination. CRAG addresses two failure modes:

- **retrieval failure**: no relevant document was found;
- **noise in relevant documents**: a useful passage also contains a lot of unrelated text, which dilutes the model's attention.

### How it works

1. **Initial retrieval**: the *retriever* returns k documents for question q.
2. **Evaluation**: a lightweight evaluator, fine-tuned to score the relevance of a (question, document) pair, produces a score for each document. The authors use a small model from the T5 family, much lighter than the generator [@yan2024].
3. **Decision** based on two thresholds, upper and lower:
   - if at least one document exceeds the upper threshold → **Correct** action;
   - if all documents are below the lower threshold → **Incorrect** action;
   - otherwise → **Ambiguous** action.
4. **Correct action — knowledge refinement** (*decompose-then-recompose*):
   - split each retained document into *knowledge strips* of a few sentences;
   - score each strip with the evaluator;
   - discard irrelevant strips;
   - concatenate the remaining strips in order to form the internal knowledge.
5. **Incorrect action — external search**: the documents are discarded. The question is rewritten as keywords and submitted to a web search. The results are then refined in the same way.
6. **Ambiguous action**: both sources are combined, refined internal knowledge and external knowledge.
7. **Generation**: the generator receives the question and the retained knowledge.

**Adapting to a sovereign platform.** Falling back to a web search is incompatible with a local platform, which must not send queries to the Internet and whose corpus may be confidential. In this setting, the *Incorrect* action must be replaced by one of the following strategies, at the operator's choice:

- query a **secondary local corpus**: mirrored reference documentation, an extended knowledge base, another index, or another retrieval strategy such as BM25 alone if the initial retrieval was dense;
- **rephrase** the query and rerun the local retrieval once;
- **abstain explicitly**: return "I don't know" or "no relevant source in the indexed corpus," with the list of documents examined.

Explicit abstention is preferable to ungrounded generation. It is also a valuable signal for the operator, because it reveals gaps in the corpus.

### Architecture

```mermaid
flowchart TB
    Q["Question q"] --> RET["Local retriever"]
    RET --> DOCS["k documents"]
    DOCS --> EV["Lightweight evaluator"]
    EV --> DEC{"Score vs. thresholds"}
    DEC -- "Correct" --> REF["Refinement: split, score, filter, recompose"]
    DEC -- "Ambiguous" --> REF
    DEC -- "Ambiguous" --> ALT
    DEC -- "Incorrect" --> ALT["Fallback: rewrite + secondary corpus"]
    ALT --> REF2["Fallback refinement"]
    DEC -- "Incorrect, no fallback" --> ABS["Explicit abstention"]
    REF --> GEN["LLM generator"]
    REF2 --> GEN
    GEN --> A["Answer + citations"]
```
*Figure: CRAG architecture adapted to a local platform, without web search.*

```mermaid
stateDiagram-v2
    [*] --> Retrieval
    state "Initial retrieval" as Retrieval
    state "Document evaluation" as Evaluation
    state "Internal refinement" as Refine
    state "Local fallback retrieval" as Fallback
    state "Combination" as Combine
    state "Generation" as Generate
    state "Abstention" as Abstain
    Retrieval --> Evaluation
    Evaluation --> Refine : Correct
    Evaluation --> Fallback : Incorrect
    Evaluation --> Combine : Ambiguous
    Combine --> Refine
    Combine --> Fallback
    Fallback --> Refine : relevant results
    Fallback --> Abstain : nothing relevant
    Refine --> Generate
    Generate --> [*]
    Abstain --> [*]
```
*Figure: CRAG's control loop as a state machine.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant R as Retriever
    participant E as Evaluator
    participant S as Secondary corpus
    participant L as LLM
    U->>O: question
    O->>R: search(q, k)
    R-->>O: k documents
    O->>E: score(q, doc) for each document
    E-->>O: scores
    alt Correct
        O->>E: score(q, strip) for each strip
        E-->>O: relevant strips
    else Incorrect
        O->>L: rewrite q as keywords
        L-->>O: q'
        O->>S: search(q')
        S-->>O: fallback documents
    else Ambiguous
        O->>S: search(q')
        S-->>O: fallback documents
    end
    O->>L: generate(q, refined knowledge)
    L-->>O: answer
    O-->>U: answer and sources, or abstention
```
*Figure: sequence of a CRAG query, with the three decision branches.*

### Algorithm

```python
# Assumed abstractions:
#   retrieve(query, k) -> list[Doc]          search in the main index
#   retrieve_secondary(query, k) -> list[Doc] local fallback corpus (may be empty)
#   evaluator(query, text) -> float          relevance score in [-1, 1]
#   split_strips(doc) -> list[str]           split into strips of a few sentences
#   llm(prompt) -> str                       call to the generator
UPPER, LOWER = 0.5, -0.5                     # thresholds to calibrate on a validation set

def refine(query, docs, strip_threshold=0.0):
    strips = [s for d in docs for s in split_strips(d)]
    kept = [s for s in strips if evaluator(query, s) > strip_threshold]
    return "\n".join(kept)

def crag(query, k=5):
    docs = retrieve(query, k)
    scores = [evaluator(query, d.text) for d in docs]

    if max(scores) > UPPER:                              # Correct
        knowledge = refine(query, [d for d, s in zip(docs, scores) if s > LOWER])
    elif max(scores) < LOWER:                            # Incorrect
        keywords = llm(f"Rewrite as search keywords: {query}")
        fallback = retrieve_secondary(keywords, k)
        knowledge = refine(query, fallback)
        if not knowledge:
            return "I don't know: no relevant source in the indexed corpus."
    else:                                                # Ambiguous
        internal = refine(query, docs)
        keywords = llm(f"Rewrite as search keywords: {query}")
        external = refine(query, retrieve_secondary(keywords, k))
        knowledge = "\n".join(x for x in (internal, external) if x)

    return llm(f"Context:\n{knowledge}\n\nQuestion: {query}\n"
               "Answer only from the context and cite the sources.")
```

### Cost and complexity

- **LLM calls**: one generation call, plus one rewrite call in the *Incorrect* and *Ambiguous* branches.
- **Evaluator calls**: k calls for the documents, then one call per strip. The number of strips is proportional to the length of the retained documents. Because the evaluator is small, these calls can be batched, on CPU or GPU.
- **Retrieval**: one or two calls.
- **Relative latency**: moderate. Strip-level refinement is the most expensive part when documents are long.
- **Training**: the evaluator must be fine-tuned on annotated (question, passage) pairs. Failing that, it can be replaced with an existing reranking *cross-encoder*, which is an approximation and not the published method.

### Advantages

- Grafts onto an existing pipeline without modifying the generator.
- Reduces the generator's exposure to irrelevant documents.
- Makes retrieval failure observable: every decision can be logged and measured.
- Compatible with a quantized local generator, because no log-probabilities are required.

### Limitations and risks

- Quality depends entirely on the evaluator and on threshold calibration, both of which vary with the domain and the corpus.
- Splitting into strips can break reasoning that spans several sentences, as well as source code. For code, split by syntactic unit (function, class) rather than by sentence.
- The published version assumes web access. Without adaptation, it is unusable in an air-gapped environment, and a naive adaptation could leak confidential queries.
- The fallback can mask an indexing problem instead of revealing it: track the rate of *Incorrect* decisions.

### Open-source implementations

- The authors' research repository (the paper's code).
- LangGraph and LlamaIndex examples and tutorials, which reproduce the principle as a state graph or a *query pipeline*.
- Framework implementations often replace the fine-tuned evaluator with an *LLM-as-a-judge*, which increases cost and departs from the paper.

### When to use it / when to avoid it

- **Use it** when the corpus is heterogeneous and retrieval fails on a significant share of queries, or when abstention is better than a wrong answer (support, compliance, operations documentation).
- **Avoid it** when latency is critical and retrieval is already very reliable, or when no validation set is available to calibrate the thresholds.

## Self-RAG

### Definition

Self-RAG (*Self-Reflective Retrieval-Augmented Generation*) is a framework in which **a single language model** learns to decide when to retrieve, to judge the relevance of passages, to check that its own output is supported by those passages, and to assess the overall usefulness of its answer. These decisions are expressed through special **reflection tokens**, added to the vocabulary and generated like any other token.

### Origin and publication

Self-RAG was proposed by Asai et al. in 2023 [@asai2023]. The authors released trained models from the Llama 2 family, the training code, and the inference code.

### Problem addressed

Conventional RAG retrieves a fixed number of passages, whether they are useful or not. It also has no mechanism to check that generation stays faithful to the sources. Self-RAG targets:

- **on-demand retrieval**, only when the model needs it;
- **verifiable faithfulness**: each answer segment is annotated with the degree of support from the sources;
- **inference-time control**: factual precision or fluency can be favored without retraining.

### How it works

**Reflection tokens.** Four families of tokens are defined [@asai2023]:

*Table: Self-RAG reflection tokens.*

| Token | Evaluated input | Values | Role |
|---|---|---|---|
| Retrieve | question, generation so far | yes, no, continue | Decide whether to retrieve |
| IsRel | question, passage | relevant, irrelevant | Passage relevance |
| IsSup | question, passage, segment | fully, partially, no support | Support of the segment by the passage |
| IsUse | question, answer | scale from 1 to 5 | Overall usefulness of the answer |

**Two-stage training.**

1. **Critic model**: a powerful proprietary LLM is prompted to annotate a data sample with reflection tokens. An open critic model is then fine-tuned on these annotations, through distillation.
2. **Generator model**: the critic annotates a large instruction corpus offline. The reflection tokens and the retrieved passages are inserted into each example, and the generator is trained with a standard next-token prediction objective on this augmented corpus. The inserted passages are masked out of the loss. At inference time, the critic is no longer needed: the generator produces the reflection tokens itself.

**Inference.**

1. The model reads the question and predicts the Retrieve token. If the probability of `Retrieve=yes` exceeds a configurable threshold, retrieval is triggered.
2. For each retrieved passage, the model generates a candidate answer segment **in parallel**, together with the IsRel and IsSup tokens.
3. **Segment-level beam search**: each candidate receives a score that combines the segment likelihood and a weighted sum of the normalized probabilities of the critique tokens, of the form `score = log p(segment) + Σ_G w_G · s_G`, where G ranges over IsRel, IsSup, and IsUse. The best candidates are kept.
4. The process repeats segment by segment until the end of the answer.

The weights w_G are **inference parameters**: increasing the weight of IsSup favors answers strictly supported by the sources, at the expense of fluency or completeness.

### Architecture

```mermaid
flowchart TB
    subgraph TRAIN["Offline training"]
        P["Annotator LLM"] --> CD["Critic data"]
        CD --> C["Fine-tuned critic"]
        C --> AUG["Corpus augmented with reflection tokens"]
        AUG --> GTR["Generator training"]
    end
    subgraph INF["Inference"]
        Q["Question"] --> M["Self-RAG generator"]
        M --> RT{"Retrieve = yes?"}
        RT -- "no" --> SEG["Segment without source"]
        RT -- "yes" --> RET["Retriever"]
        RET --> PAR["Parallel candidate segments"]
        PAR --> CRIT["IsRel, IsSup, IsUse tokens"]
        CRIT --> BEAM["Segment-level beam search"]
        BEAM --> M
        SEG --> M
    end
    GTR --> M
```
*Figure: Self-RAG training and inference pipeline.*

```mermaid
stateDiagram-v2
    [*] --> Decide
    state "Predict Retrieve" as Decide
    state "Retrieval" as Search
    state "Generate candidates" as Candidates
    state "Critique IsRel and IsSup" as Critique
    state "Beam selection" as Select
    state "Generate without source" as NoRet
    state "Evaluate IsUse" as Utility
    Decide --> Search : yes
    Decide --> NoRet : no
    Decide --> Candidates : continue
    Search --> Candidates
    Candidates --> Critique
    Critique --> Select
    NoRet --> Select
    Select --> Decide : next segment
    Select --> Utility : end of answer
    Utility --> [*]
```
*Figure: Self-RAG's control loop, segment by segment.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant M as Self-RAG generator
    participant R as Retriever
    U->>M: question
    M->>M: predict Retrieve
    M->>R: retrieve if p(yes) above threshold
    R-->>M: passages d1 to dk
    par for each passage
        M->>M: segment, IsRel, IsSup
    end
    M->>M: weighted score and beam search
    M->>M: next segment or end
    M->>M: IsUse on the full answer
    M-->>U: answer and supporting passages
```
*Figure: Self-RAG inference sequence.*

### Algorithm

```python
# Assumed abstractions:
#   model.next_token_probs(prefix, candidates) -> dict[str, float]
#        normalized probabilities of a set of reflection tokens
#   model.generate_segment(prefix) -> tuple[str, float]   (segment, log-probability)
#   retrieve(query, k) -> list[str]
W = {"IsRel": 1.0, "IsSup": 1.0, "IsUse": 0.5}    # inference weights, tunable
RETRIEVE_THRESHOLD = 0.2

def critique_score(prefix, segment, passage):
    rel = model.next_token_probs(prefix + passage, ["relevant", "irrelevant"])["relevant"]
    sup = model.next_token_probs(prefix + passage + segment,
                                 ["fully", "partially", "no"])
    sup_score = sup["fully"] + 0.5 * sup["partially"]
    return W["IsRel"] * rel + W["IsSup"] * sup_score

def self_rag(question, k=5, beam=2, max_segments=8):
    beams = [(question, 0.0)]
    for _ in range(max_segments):
        candidates = []
        for prefix, score in beams:
            p = model.next_token_probs(prefix, ["yes", "no", "continue"])
            if p["yes"] > RETRIEVE_THRESHOLD:
                for passage in retrieve(prefix, k):            # in parallel in practice
                    seg, logp = model.generate_segment(prefix + passage)
                    s = score + logp + critique_score(prefix, seg, passage)
                    candidates.append((prefix + seg, s))
            else:
                seg, logp = model.generate_segment(prefix)
                candidates.append((prefix + seg, score + logp))
        beams = sorted(candidates, key=lambda c: c[1], reverse=True)[:beam]
        if all(prefix.endswith("</s>") for prefix, _ in beams):
            break
    return beams[0][0]
```

### Cost and complexity

- **LLM calls**: one call per passage and per segment when retrieval is triggered, multiplied by the beam width. The cost is therefore significantly higher than a naive RAG for questions that trigger retrieval, and close to a simple generation for the others.
- **Retrieval**: zero to one call per segment.
- **Training**: mandatory. A specifically trained generator is required: an arbitrary instruction model cannot be used.
- **Low-level access**: the method assumes access to the probabilities of specific tokens, which not all inference server APIs provide.

### Advantages

- Learned retrieval decision, with no external classifier.
- Segment-level citations, with a support indicator.
- Precision/fluency trade-off tunable at inference time.
- The models released by the authors are open and can be served locally.

### Limitations and risks

- The generator is locked into the model family and size chosen for training. Moving to a newer model requires retraining.
- Aggressive quantization can disturb the reflection-token probabilities and therefore the decisions (source needed).
- Beam decoding with parallel calls is poorly supported by generic OpenAI-compatible APIs. It requires library-style access to the inference engine.
- The critic's annotations inherit the biases of the annotator LLM.

### Open-source implementations

- The authors' official repository: code, training data, and released models.
- Graph-based adaptations in LangGraph, which **imitate** the reflection tokens with successive LLM-judge calls. These are then patterns inspired by Self-RAG, not Self-RAG itself.

### When to use it / when to avoid it

- **Use it** when segment-by-segment traceability is a hard requirement and the team can train or adopt a dedicated model.
- **Avoid it** when the platform must be able to swap generation models freely, which is the case for the installer described in this document. Prefer CRAG or an LLM-judge imitation instead, and document how it differs from the published method.

## Adaptive-RAG

### Definition

Adaptive-RAG is a **complexity-based routing** strategy: a small classifier estimates the complexity of the question and chooses among three strategies: no retrieval, single-step retrieval, or iterative multi-step retrieval.

### Origin and publication

Adaptive-RAG was proposed by Jeong et al. in 2024 [@jeong2024].

### Problem addressed

Applying the same strategy to every query is suboptimal in both directions:

- a multi-step strategy on a simple question wastes time and compute;
- a single-step strategy on a compound, so-called *multi-hop*, question fails for lack of intermediate information.

### How it works

1. **Three complexity classes**:
   - **A**: the question can be answered by the model alone, without retrieval;
   - **B**: a single retrieval is enough;
   - **C**: several retrievals interleaved with reasoning are required, in the spirit of IRCoT [@trivedi2022].
2. **Classifier**: a small language model, fine-tuned to predict the class from the question text alone.
3. **Automatic labeling**: in the absence of human complexity annotations, the authors derive labels from the results of the three strategies. The simplest strategy that yields a correct answer is retained. Unanswered questions receive a label derived from the nature of the source dataset, single-step or multi-hop [@jeong2024].
4. **Routing**: at inference time, the predicted class selects the strategy.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> CLF["Complexity classifier"]
    CLF -- "A" --> NR["LLM without retrieval"]
    CLF -- "B" --> SS["Single-step RAG"]
    CLF -- "C" --> MS["Iterative multi-step RAG"]
    NR --> OUT["Answer"]
    SS --> OUT
    MS --> OUT
```
*Figure: Adaptive-RAG routing based on the estimated complexity of the question.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant C as Classifier
    participant O as Orchestrator
    participant R as Retriever
    participant L as LLM
    U->>O: question
    O->>C: classify(question)
    C-->>O: class C
    loop until answered or budget exhausted
        O->>R: search(question + partial reasoning)
        R-->>O: passages
        O->>L: reasoning step
        L-->>O: intermediate sentence
    end
    O-->>U: final answer
```
*Figure: Adaptive-RAG handling a question classified as multi-step.*

### Algorithm

```python
# Assumed abstractions:
#   classifier(question) -> str                    "A", "B", or "C"
#   retrieve(query, k) -> list[str]
#   llm(prompt) -> str
#   iterative_rag(question, max_steps) -> str      for example IRCoT
def adaptive_rag(question):
    level = classifier(question)
    if level == "A":
        return llm(question)
    if level == "B":
        ctx = "\n".join(retrieve(question, k=5))
        return llm(f"Context:\n{ctx}\n\nQuestion: {question}")
    return iterative_rag(question, max_steps=4)
```

### Cost and complexity

- **Classifier**: one call to a small model, negligible compared with the generator.
- **LLM calls**: one for A and B, several for C.
- **Gain**: depends directly on the query distribution. The larger the share of simple questions, the larger the gain.
- **Training**: of the classifier, with labeled data produced automatically on the target corpus.

### Advantages

- Simple concept, easy to integrate into a Modular RAG router [@gao2024].
- The generator is unchanged, which makes it compatible with any local model.
- Decisions are observable and easy to monitor.

### Limitations and risks

- A classifier error propagates: a complex question classified as A is handled without sources.
- The automatic labels depend on the generator and the *retriever* used during labeling. Changing models can invalidate the classifier.
- Class A is risky on a private corpus: the model does not know the internal documents. On the local platform, we recommend **reserving class A for generic questions**, or disabling it.

### Open-source implementations

- The authors' repository.
- LangGraph adaptive-routing tutorials, which often use an LLM as the classifier, making them a variant.

### When to use it / when to avoid it

- **Use it** when traffic mixes simple and compound questions and average latency matters.
- **Avoid it** when every question concerns a private corpus that the model does not know: class A then makes no sense, and simple B/C routing is enough.

## FLARE (Active RAG)

### Definition

FLARE (*Forward-Looking Active REtrieval augmented generation*) is a method for **active retrieval during generation**. The model tentatively generates the next sentence. If that sentence contains low-confidence tokens, the model uses it to formulate a query, retrieves documents, and then regenerates the sentence.

### Origin and publication

FLARE was proposed by Jiang et al. in 2023, under the title *Active Retrieval Augmented Generation* [@jiang2023b].

### Problem addressed

For long-form generation, such as a report, a summary, or an explanation of code spanning several files, a single retrieval at the start is insufficient. Information needs evolve as the text progresses. Retrieving at a fixed interval, every n tokens, is blind: it sometimes retrieves needlessly and sometimes too late.

### How it works

1. Optionally retrieve documents from the initial question.
2. **Look-ahead generation**: generate a temporary sentence ŝ without accepting it.
3. **Confidence test**: if every token in ŝ has a probability above the threshold θ, accept ŝ and move on to the next sentence.
4. Otherwise, **formulate a query** from ŝ, using one of two variants [@jiang2023b]:
   - **masked query** (implicit): remove the low-probability tokens from ŝ, to avoid searching with potentially wrong information;
   - **generated question** (explicit): ask the LLM to produce a question targeting each uncertain span.
5. Retrieve documents with this query, then **regenerate** the sentence with the new context.
6. Repeat until the end of the generation.

The authors also describe a **FLARE-instruct** variant, in which the model is prompted to emit search queries itself within its text. The confidence-based variant is called **FLARE-direct**.

### Architecture

```mermaid
flowchart TB
    Q["Question + accepted text"] --> TMP["Generate a temporary sentence"]
    TMP --> CONF{"All tokens above θ?"}
    CONF -- "yes" --> ACC["Accept the sentence"]
    CONF -- "no" --> QF["Formulate the query"]
    QF --> MASK["Masked variant"]
    QF --> GQ["Generated-question variant"]
    MASK --> RET["Retriever"]
    GQ --> RET
    RET --> REGEN["Regenerate the sentence with the documents"]
    REGEN --> ACC
    ACC --> FIN{"End of text?"}
    FIN -- "no" --> Q
    FIN -- "yes" --> OUT["Answer"]
```
*Figure: FLARE's look-ahead generation loop.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant L as LLM
    participant R as Retriever
    O->>L: generate the next sentence with log-probs
    L-->>O: temporary sentence and probabilities
    alt a token below threshold θ
        O->>O: mask the uncertain tokens
        O->>R: search(masked query)
        R-->>O: documents
        O->>L: regenerate the sentence with the documents
        L-->>O: revised sentence
    end
    O->>O: accept the sentence
```
*Figure: one FLARE-direct iteration.*

### Algorithm

```python
# Assumed abstractions:
#   llm_with_logprobs(prompt, stop=".") -> list[tuple[str, float]]  tokens and probabilities
#   llm(prompt) -> str
#   retrieve(query, k) -> list[str]
THETA = 0.4

def flare(question, max_sentences=12, variant="masked"):
    accepted, docs = "", retrieve(question, k=3)
    for _ in range(max_sentences):
        ctx = "\n".join(docs)
        tokens = llm_with_logprobs(f"{ctx}\n\nQ: {question}\nA: {accepted}", stop=".")
        sentence = "".join(t for t, _ in tokens)
        if not sentence.strip():
            break
        if min(p for _, p in tokens) < THETA:
            if variant == "masked":
                query = "".join(t for t, p in tokens if p >= THETA)
            else:
                uncertain = " ".join(t for t, p in tokens if p < THETA)
                query = llm(f"Ask a question about \"{uncertain}\" in: {sentence}")
            docs = retrieve(question + " " + query, k=3)
            ctx = "\n".join(docs)
            sentence = llm(f"{ctx}\n\nQ: {question}\nA: {accepted}")  # regeneration
        accepted += sentence
    return accepted
```

### Cost and complexity

- **LLM calls**: at least one per sentence, two when retrieval is triggered, three in the generated-question variant.
- **Retrieval**: zero to one per sentence.
- **Latency**: high for long answers, because sentences are produced sequentially.
- **Prerequisite**: access to token log-probabilities. Common local inference servers usually expose them through a `logprobs` parameter, but this must be checked for each engine.

### Advantages

- Retrieval targeted exactly where the model hesitates.
- No training required.
- Well suited to long-form generation.

### Limitations and risks

- Token probabilities are an imperfect indicator: a model can be confidently wrong. Conversely, a rare word can have a low probability without being wrong.
- Quantization changes the probability distribution. The threshold θ must therefore be recalibrated for each model and each quantization level.
- The output stream (*streaming*) is disrupted, because a sentence can be regenerated after it has been produced.

### Open-source implementations

- The authors' repository.
- The FLARE module in LangChain (legacy chain) and equivalents in LlamaIndex.

### When to use it / when to avoid it

- **Use it** for long, factual answers on a server that exposes log-probabilities.
- **Avoid it** for short questions, where a single retrieval is enough, or when smooth *streaming* is an interface requirement.

## DRAGIN

### Definition

DRAGIN (*Dynamic Retrieval Augmented Generation based on the real-time Information Needs of LLMs*) is a dynamic retrieval method that refines FLARE on two points: **when to retrieve** and **what to retrieve**. Both decisions are made from the model's internal signals (uncertainty, attention, semantic importance) rather than from token probability alone.

### Origin and publication

DRAGIN was proposed by Su et al. in 2024 [@su2024].

### Problem addressed

Earlier dynamic retrieval methods trigger retrieval according to static rules and formulate the query from the last sentence or the last few tokens. The query therefore ignores part of the context that led to the information need.

### How it works

1. **RIND** (*Real-time Information Needs Detection*): for each generated token, combine:
   - the **uncertainty**, measured by the entropy of the probability distribution;
   - the token's **influence** on subsequent tokens, measured by the attention they pay to it;
   - the **semantic significance**, which excludes stop words.

   If a token's combined score exceeds a threshold, retrieval is triggered.
2. **QFS** (*Query Formulation based on Self-attention*): instead of taking the last sentence, select from the **entire** generated context the tokens that receive the most attention from the triggering token, and use them as the query.
3. Truncate the generation at the trigger point, inject the documents, and resume.

### Architecture

```mermaid
flowchart LR
    GEN["Token-by-token generation"] --> RIND["RIND: entropy x attention x semantics"]
    RIND -- "below threshold" --> GEN
    RIND -- "above threshold" --> QFS["QFS: most-attended context tokens"]
    QFS --> RET["Retriever"]
    RET --> INJ["Truncation and document injection"]
    INJ --> GEN
```
*Figure: information-need detection (RIND) and query formulation (QFS) in DRAGIN.*

### Query walkthrough

The walkthrough is identical to FLARE's, except that the decision and the query come from RIND and QFS. No specific sequence diagram is therefore provided.

### Algorithm

```python
# Assumed abstractions (internal model access required):
#   model.step(prefix) -> (token, entropy, attention_matrix)
#   is_content_word(token) -> bool
#   retrieve(query, k) -> list[str]
def dragin(question, threshold=1.2, top_n=6, max_tokens=512):
    tokens, docs = [], []
    while len(tokens) < max_tokens:
        tok, entropy, attn = model.step(build_prompt(question, docs, tokens))
        # influence: maximum attention received from preceding tokens (simplified)
        influence = attn[:, -1].max()
        score = entropy * influence * (1.0 if is_content_word(tok) else 0.0)
        if score > threshold:
            weights = attn[-1, :len(tokens)]
            best = sorted(range(len(tokens)), key=lambda i: weights[i], reverse=True)[:top_n]
            query = " ".join(tokens[i] for i in sorted(best))
            docs = retrieve(query, k=3)
            continue                       # resume without accepting the uncertain token
        tokens.append(tok)
        if tok == "</s>":
            break
    return "".join(tokens)
```

This pseudocode simplifies how the signals are combined. The exact computation is given in the paper [@su2024].

### Cost and complexity

- **Calls**: step-by-step generation, with access to attention.
- **Strong prerequisites**: access to the attention matrices, which rules out servers exposed only through an HTTP API and requires running the model in the same process (a Transformers-style library).
- **Latency**: high, and poorly compatible with optimized engines based on continuous *batching*.

### Advantages

- Richer queries than the last sentence alone.
- Better-targeted triggering than a raw probability threshold.
- No training.

### Limitations and risks

- Requires internal access to the model, which is incompatible with most quantized serving engines.
- Optimized attention implementations, such as fused attention kernels, do not materialize the attention matrix, which severely degrades performance.
- Essentially academic research.

### Open-source implementations

- The authors' repository.

### When to use it / when to avoid it

- **Use it** for research and experimentation on dynamic retrieval.
- **Avoid it** in production on a quantized inference server: prefer FLARE or simpler confidence-based triggering.

## Speculative RAG

### Definition

Speculative RAG is a two-tier method. A **small specialized model** (*drafter*) writes several answer drafts in parallel, each from a different subset of the retrieved documents. A **large generalist model** (*verifier*) then evaluates these drafts and picks the best one, without rereading all the documents.

### Origin and publication

Speculative RAG was proposed by Wang et al. in 2024 [@wang2024]. The name echoes speculative decoding, but the mechanism operates at the level of whole answers rather than tokens.

### Problem addressed

Injecting many documents into the context of a large model is expensive: prefill latency grows with context length. The model also suffers from the *lost in the middle* effect, which causes it to neglect passages placed in the middle of a long context [@liu2023]. Speculative RAG spreads the reading of the documents across several small parallel calls, and submits only short drafts to the large model.

### How it works

1. **Retrieval**: retrieve a set of documents.
2. **Partitioning**: cluster the documents by embedding similarity into several groups, then form m subsets by drawing one document from each group. Each subset thus covers varied perspectives while limiting redundancy.
3. **Parallel drafting**: the *drafter*, a small model fine-tuned for this task, produces for each subset an answer draft accompanied by a **rationale**.
4. **Verification**: the *verifier*, a generalist model that is not fine-tuned, computes for each draft a score that combines:
   - the probability of the draft according to the *drafter*;
   - a **self-consistency** score, that is, the probability the verifier assigns to the (draft, rationale) pair given the question;
   - a **self-reflection** score, that is, the probability that it answers "yes" to a question such as "does the rationale support the answer?"
5. **Selection**: the draft with the highest score is returned.

### Architecture

```mermaid
flowchart TB
    Q["Question"] --> RET["Retriever"]
    RET --> CL["Embedding-based clustering"]
    CL --> S1["Subset 1"]
    CL --> S2["Subset 2"]
    CL --> S3["Subset m"]
    S1 --> D1["Drafter: draft 1 + rationale"]
    S2 --> D2["Drafter: draft 2 + rationale"]
    S3 --> D3["Drafter: draft m + rationale"]
    D1 --> V["Generalist verifier"]
    D2 --> V
    D3 --> V
    V --> BEST["Best draft"]
```
*Figure: parallel drafting by a small model and verification by a large model in Speculative RAG.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant R as Retriever
    participant D as Drafter
    participant V as Verifier
    O->>R: search(q)
    R-->>O: documents
    O->>O: cluster and sample m subsets
    par parallel drafts
        O->>D: q + subset 1
        D-->>O: draft 1, rationale, probability
    and
        O->>D: q + subset m
        D-->>O: draft m, rationale, probability
    end
    O->>V: score each draft and rationale
    V-->>O: consistency and reflection scores
    O-->>O: keep the best draft
```
*Figure: Speculative RAG sequence.*

### Algorithm

```python
# Assumed abstractions:
#   retrieve(query, k) -> list[Doc]
#   kmeans(vectors, m) -> list[list[Doc]]
#   drafter(question, docs) -> (answer, rationale, logprob)
#   verifier_logprob(prompt, continuation) -> float
import random

def speculative_rag(question, k=10, m=4):
    docs = retrieve(question, k)
    clusters = kmeans([d.vector for d in docs], m)
    subsets = [[random.choice(c) for c in clusters] for _ in range(m)]
    drafts = [drafter(question, s) for s in subsets]          # parallelizable
    best, best_score = None, float("-inf")
    for answer, rationale, p_draft in drafts:
        p_consistency = verifier_logprob(f"Q: {question}", f"{answer}\n{rationale}")
        p_reflect = verifier_logprob(
            f"Q: {question}\nA: {answer}\nRationale: {rationale}\n"
            "Does the rationale support the answer?", "Yes")
        score = p_draft + p_consistency + p_reflect
        if score > best_score:
            best, best_score = answer, score
    return best
```

### Cost and complexity

- **LLM calls**: m calls to the small model, in parallel, then m short evaluations by the large model, with no long generation.
- **GPU**: two models must be loaded at the same time, which increases the memory footprint on a single server.
- **Latency**: according to the authors, the method reduces latency compared with a standard RAG that makes the large model read every document, while improving accuracy on the evaluated datasets [@wang2024].
- **Training**: only the *drafter* is fine-tuned.

### Advantages

- Exploits the parallelism and *batching* of inference servers.
- Short context for the large model.
- Diverse perspectives thanks to partitioning.

### Limitations and risks

- Two models to maintain, one of them specifically trained.
- The *verifier* does not read the documents: it evaluates the draft's internal consistency, not its faithfulness to the sources. A consistent but wrong draft can be selected.
- The score assumes access to the *verifier*'s log-probabilities.

### Open-source implementations

- Research implementations and community reimplementations (source needed). No reference integration was identified in the main frameworks at the time of writing.

### When to use it / when to avoid it

- **Use it** when retrieval returns many documents, the large model's latency is the bottleneck, and the server has enough VRAM for two models.
- **Avoid it** on a modest single-GPU machine, or when strict faithfulness to the sources takes priority: in that case, add a verification step against the documents.

## Confidence-based Retrieval

### Definition

*Confidence-based Retrieval* refers to the **general pattern** of conditioning retrieval, or its repetition, on a **confidence signal** about the answer: token probabilities, consistency across several samples, or a verifier's verdict.

### Origin and publication

**No single founding publication** exists for this pattern. It is an engineering generalization that groups mechanisms found in FLARE [@jiang2023b], DRAGIN [@su2024], Self-RAG [@asai2023], and Adaptive-RAG [@jeong2024]. The term is used in guides and blogs, without a standardized definition.

### Problem addressed

It avoids unnecessary retrievals, which cost latency and can introduce noise, and triggers a retrieval, or an additional retrieval, when the model "does not know."

### How it works

Three families of signals, which can be combined:

1. **Token probabilities**: minimum probability, mean log-probability, or entropy over the answer or a sentence. This is the cheapest signal, but it requires the `logprobs` option.
2. **Self-consistency**: generate n answers with a nonzero temperature and measure their agreement, by exact match, embedding similarity, or vote. Low agreement signals uncertainty. This signal works with any API, but costs n generations.
3. **Verifier**: a judge, reranking, or NLI (*Natural Language Inference*) model assesses whether the answer is supported by the sources. If it is not, a new retrieval is triggered, or the system abstains.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> G0["Answer without retrieval or with minimal retrieval"]
    G0 --> SIG["Signals: log-probs, consistency, verifier"]
    SIG --> AGG{"Sufficient confidence?"}
    AGG -- "yes" --> OUT["Answer"]
    AGG -- "no" --> RET["Retrieval or broadened retrieval"]
    RET --> G1["New grounded generation"]
    G1 --> SIG2{"Budget remaining?"}
    SIG2 -- "yes" --> SIG
    SIG2 -- "no" --> ABS["Explicit abstention"]
```
*Figure: generic confidence-conditioned retrieval pattern.*

### Query walkthrough

The walkthrough follows the previous figure. A detailed sequence adds nothing beyond those of FLARE and CRAG.

### Algorithm

```python
# Assumed abstractions:
#   llm(prompt, temperature=0.0, logprobs=False) -> (text, token_probs | None)
#   retrieve(query, k) -> list[str]
#   verifier(question, answer, docs) -> float    probability that the answer is supported
#   similarity(a, b) -> float
def confidence(question, answer, probs, samples, docs):
    s_tok = min(probs) if probs else 1.0
    s_cons = sum(similarity(answer, s) for s in samples) / max(len(samples), 1)
    s_ver = verifier(question, answer, docs) if docs else 0.0
    return 0.3 * s_tok + 0.3 * s_cons + 0.4 * s_ver      # weights to calibrate

def confidence_rag(question, budget=2, threshold=0.7):
    docs, k = [], 0
    for attempt in range(budget + 1):
        prompt = build_prompt(question, docs)
        answer, probs = llm(prompt, logprobs=True)
        samples = [llm(prompt, temperature=0.8)[0] for _ in range(3)]
        if confidence(question, answer, probs, samples, docs) >= threshold:
            return answer
        k += 5
        docs = retrieve(question, k)                     # broaden the retrieval
    return "I don't know: insufficient confidence after retrieval."
```

### Cost and complexity

- Depends on the signals chosen: near zero for log-probabilities, n additional generations for self-consistency, one judge-model call for the verifier.
- Simple to implement in an orchestrator.

### Advantages

- Works with any model, by choosing the available signals.
- Naturally provides an abstention mechanism.
- The signals can be exported as monitoring metrics.

### Limitations and risks

- Language models are often poorly calibrated: high confidence does not guarantee a correct answer (source needed).
- Thresholds depend on the model, the quantization, and the domain.
- Self-consistency multiplies the inference cost.

### Open-source implementations

- No reference project. The pattern is built from orchestrator primitives, such as LangGraph graphs or LlamaIndex *query pipelines*, and from the `logprobs` option of OpenAI-compatible servers.

### When to use it / when to avoid it

- **Use it** as an inexpensive generic safeguard, especially to decide when to abstain.
- **Avoid it** as the sole quality mechanism in a critical domain: combine it with a source-grounded verifier.

## Chain-of-Note

### Definition

Chain-of-Note (CoN) is a method in which the model writes, **before answering**, a **reading note** for each retrieved document. In each note, it assesses the document's relevance to the question; it then answers from these notes, or declares that it does not know.

### Origin and publication

Chain-of-Note was proposed by Yu et al. in 2023 [@yu2023].

### Problem addressed

RAG models have two robustness weaknesses:

- **noise**: they are misled by irrelevant or misleading documents;
- **the unknown**: when neither the documents nor their own knowledge contain the answer, they make something up instead of answering "unknown."

### How it works

1. Retrieve k documents.
2. For each document, write a note that summarizes what it contributes to the question.
3. The authors distinguish three typical situations [@yu2023]:
   - a document directly contains the answer: the answer is formulated from that document;
   - the documents do not answer directly but provide useful context: the model combines this context with its own knowledge;
   - the documents are irrelevant and the model does not know the answer: it answers "unknown."
4. Produce the final answer from the chain of notes.

The authors train an open model on notes generated by a proprietary LLM, to obtain this behavior without depending on a closed model. The scheme can also be approximated by simple *prompting* of an instruction model, with an effectiveness that must be measured locally.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> RET["Retriever"]
    RET --> D1["Doc 1"]
    RET --> D2["Doc 2"]
    RET --> D3["Doc k"]
    D1 --> N1["Note 1: relevance and contribution"]
    D2 --> N2["Note 2"]
    D3 --> N3["Note k"]
    N1 --> SYN["Synthesis of the notes"]
    N2 --> SYN
    N3 --> SYN
    SYN --> OUT["Answer or unknown"]
```
*Figure: per-document reading notes in Chain-of-Note.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant R as Retriever
    participant L as LLM
    O->>R: search(q)
    R-->>O: documents d1 to dk
    O->>L: question, documents, note-taking instruction
    L-->>O: note 1, note 2, note k, then answer or unknown
    O->>O: extract the answer and log the notes
```
*Figure: Chain-of-Note performed in a single generation call.*

### Algorithm

```python
# Assumed abstractions:
#   retrieve(query, k) -> list[str]
#   llm(prompt) -> str
PROMPT = """For each document, write a note: summarize what it contributes to the question
and state whether it is relevant. Then answer the question based on the notes.
If no note allows you to answer, reply exactly: unknown.

Question: {q}
{docs}
Notes, then answer:"""

def chain_of_note(question, k=5):
    docs = retrieve(question, k)
    numbered = "\n".join(f"Document {i + 1}: {d}" for i, d in enumerate(docs))
    out = llm(PROMPT.format(q=question, docs=numbered))
    notes, _, answer = out.rpartition("Answer:")
    return answer.strip() or "unknown", notes
```

### Cost and complexity

- **LLM calls**: only one, but the output is longer by one note per document, which increases decoding latency in proportion to k.
- **Retrieval**: one call.
- **Training**: optional. The authors use it, but it is not required for a *prompting*-based approximation.

### Advantages

- Explicit abstention mechanism ("unknown").
- Readable, loggable notes, useful for auditing and debugging *retrieval*.
- Works with any instruction model, including quantized ones.

### Limitations and risks

- The output grows with k: limit k or rerank first.
- Small quantized models can produce superficial notes or ignore the abstention instruction: validate on the local test set.
- Notes are not proof of faithfulness: a model can write a correct note and still answer incorrectly.

### Open-source implementations

- The scheme can be implemented through a *prompt* in any orchestrator. No dedicated reference library was identified.

### When to use it / when to avoid it

- **Use it** when retrieved documents are often noisy and abstention must be explicit, for example for a heterogeneous document base or a ticket history.
- **Avoid it** when k is large or decoding latency is critical.

## Comparing the approaches

*Table: comparison of self-correcting RAG techniques by trigger, cost, and prerequisites.*

| Technique | Retrieval trigger | LLM calls per query | Training required? | Compatible with a quantized local model? | Main risks |
|---|---|---|---|---|---|
| CRAG | Always, then evaluator | 1 to 2 | Lightweight evaluator | Yes | Poorly calibrated thresholds |
| Self-RAG | Retrieve token | Several per segment | Generator and critic | Yes, dedicated model | Locked-in model |
| Adaptive-RAG | Complexity classifier | 1 to several | Classifier | Yes | Class A on a private corpus |
| FLARE | Token probability | 1 to 3 per sentence | No | Yes, with logprobs | Threshold sensitive to quantization |
| DRAGIN | Entropy and attention | 1 per step | No | Difficult | Internal model access |
| Speculative RAG | Always | m small and m verifications | Drafter | Yes, if two models fit in VRAM | No verification against sources |
| Confidence-based | Confidence signal | 1 to n | No | Yes | Poor calibration |
| Chain-of-Note | Always | 1, long output | Optional | Yes | Superficial notes |

*Table: technical prerequisites on the inference server side.*

| Technique | Log-probabilities | Internal attention | Two models | OpenAI-compatible API is enough |
|---|---|---|---|---|
| CRAG | No | No | Separate evaluator | Yes |
| Self-RAG | Yes, targeted tokens | No | No | Partially |
| Adaptive-RAG | No | No | Separate classifier | Yes |
| FLARE | Yes | No | No | Yes, if `logprobs` |
| DRAGIN | Yes | Yes | No | No |
| Speculative RAG | Yes | No | Yes | Partially |
| Confidence-based | Depends on signal | No | Depends on signal | Yes |
| Chain-of-Note | No | No | No | Yes |

### Recommendation for the local platform

For a local server that serves interchangeable quantized models, the analysis leads to the following combination:

1. **Simplified Adaptive-RAG**, with B/C routing only, to avoid unnecessary iterations.
2. **CRAG with local fallback**, with abstention as the default outcome.
3. **Prompt-based Chain-of-Note** for noisy corpora, enabled per collection.
4. **Confidence signals** exported as metrics: abstention rate, rate of *Incorrect* decisions, mean evaluator score.

Self-RAG, DRAGIN, and Speculative RAG remain advanced options, reserved for deployments that accept a dedicated model or low-level access to the inference engine.

## Timeline

```mermaid
timeline
    title Self-correcting RAG
    2023 : FLARE, active retrieval
         : Self-RAG, reflection tokens
         : Chain-of-Note, reading notes
    2024 : CRAG, evaluator and corrective actions
         : Adaptive-RAG, complexity-based routing
         : DRAGIN, real-time information needs
         : Speculative RAG, drafts and verification
```
*Figure: timeline of the main publications on self-correcting RAG.*
