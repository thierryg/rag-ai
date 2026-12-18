# Evaluating a RAG System

A RAG (*Retrieval-Augmented Generation*) system chains at least two subsystems that fail in different ways: *retrieval* (finding passages) and generation. A wrong answer can come from a relevant passage that was never retrieved, from a passage that was retrieved but buried in the context, or from a model that ignores the context and "hallucinates." Evaluating a RAG system therefore means **measuring each stage separately**, then the end-to-end system, then its operational performance.

This chapter gives the exact definitions of the metrics, a fully worked numerical example, the reference public benchmarks, a method for building an internal dataset (French, English, and code), integration into a CI pipeline, performance measurement, and an ablation methodology. The survey by Gao et al. devotes an entire section to evaluation and already distinguishes *retrieval* quality, generation quality, and cross-cutting capabilities (noise robustness, rejection of unanswerable questions) [@gao2023].

## Why evaluating RAG is hard

Four properties make the exercise trickier than evaluating a classifier:

1. **Open-ended output.** The answer is free text: two correct phrasings may share no words at all. Lexical metrics (BLEU, ROUGE, *exact match*) underestimate quality and reward paraphrasing the gold answer.
2. **Partial ground truth.** For an enterprise corpus, nobody knows the exhaustive set of passages relevant to a question. Measured *recall* is always *recall* relative to the annotated passages.
3. **Coupled stages.** A better *retriever* can degrade the final answer if it surfaces more passages that are similar but misleading (*distractors*). Liu et al. show that the position of a relevant passage in a long context strongly influences how well the model uses it [@liu2023].
4. **Non-stationarity.** The corpus evolves (commits, new document versions), models are replaced, and prompts change. An evaluation is a dated snapshot; it must be replayable.

The practical consequence: you do not steer a RAG system with a single number. You track a **dashboard** made of *retrieval* metrics (with labels), generation metrics (often through an LLM judge), operational metrics, and a few production indicators.

## Evaluation pipeline overview

```mermaid
flowchart TD
    DS["Versioned reference dataset<br/>question, gold passages, gold answer"] --> RUN["RAG pipeline run<br/>frozen configuration"]
    CFG["Configuration<br/>chunking, k, reranker, hybrid weight"] --> RUN
    RUN --> TR["Per-query traces<br/>ranked passages, prompt, answer, timings"]
    TR --> RM["Retrieval metrics<br/>P@k, R@k, MRR, MAP, nDCG"]
    TR --> GM["Generation metrics<br/>LLM judge: faithfulness, relevance, citations"]
    TR --> PM["Performance metrics<br/>TTFT, tokens/s, P95, cost"]
    RM --> AGG["Aggregation<br/>means, confidence intervals, segments"]
    GM --> AGG
    PM --> AGG
    AGG --> CMP{"Comparison against<br/>the baseline"}
    CMP -->|"regression"| FAIL["CI gate failure<br/>detailed report"]
    CMP -->|"stable or better"| PASS["Validation<br/>possible new baseline"]
    FAIL --> ERR["Error analysis<br/>by segment and by case"]
    ERR --> CFG
```
*Figure: offline evaluation pipeline for a RAG system, from the reference dataset to the regression gate.*

The key element of this diagram is the **per-query trace**: every metric is computed from a single record containing the ranked list of passages (with their stable identifiers), the final prompt, the answer, the citations produced, and the timestamps. Without this trace, error analysis is impossible and every metric requires rerunning the pipeline.

## Retrieval metrics

### Notation

For a query `q`:

- `L = (d_1, d_2, …, d_n)` is the ranked list returned by the *retriever*;
- `R` is the set of passages judged relevant (gold); `|R|` is its cardinality;
- `rel(d)` is 1 if `d ∈ R`, 0 otherwise (binary relevance);
- `g(d)` is the graded relevance (for example 0 = off-topic, 1 = partial, 2 = relevant, 3 = answers directly);
- `Q` is the set of queries in the evaluation dataset.

All metrics below are computed **per query** and then averaged over `Q` (macro-average). The "@k" metrics look only at the top `k` results, which reflects how RAG actually works: only the `k` passages injected into the prompt matter.

### Precision@k

```text
P@k(q) = |{ d_i : i ≤ k, d_i ∈ R }| / k
```

The fraction of the top `k` passages that are relevant. It measures the **noise injected into the context**. It is bounded by `|R|/k`: if a question has only two relevant passages, P@10 cannot exceed 0.2, which makes averages hard to interpret when `|R|` varies widely from one question to the next.

### Recall@k

```text
R@k(q) = |{ d_i : i ≤ k, d_i ∈ R }| / |R|
```

The fraction of relevant passages retrieved in the top `k`. It is the metric **most directly tied to the final quality of a RAG system**: a passage that is not retrieved cannot be used by the generator, however good the generator is. It depends on how completely `R` is annotated.

### Hit Rate@k

```text
Hit@k(q) = 1 if ∃ i ≤ k such that d_i ∈ R, 0 otherwise
```

Indicates whether **at least one** relevant passage appears in the top `k`. Simple and robust, it suits factual questions with a single answer. However, it hides *multi-hop* questions, which require several passages at once.

### Mean Reciprocal Rank (MRR)

```text
RR(q)  = 1 / rank of the first relevant passage   (0 if none in the evaluated list)
MRR    = (1/|Q|) · Σ_{q ∈ Q} RR(q)
```

MRR rewards the **position of the first good result**. It fits a "code search" use case where the user or the agent opens the first result. It ignores all subsequent relevant passages.

### Mean Average Precision (MAP)

```text
AP(q) = (1/|R|) · Σ_{i=1..n} P@i(q) · rel(d_i)
MAP   = (1/|Q|) · Σ_{q ∈ Q} AP(q)
```

*Average Precision* averages the precision at each rank where a relevant passage appears and divides by `|R|`: a relevant passage that is never retrieved contributes zero. MAP therefore combines precision and recall and favors lists that place **all** relevant passages at the top. Some libraries normalize by the number of relevant passages retrieved rather than by `|R|`: check the convention before comparing numbers.

### nDCG@k

*Normalized Discounted Cumulative Gain* is the only classic metric that uses **graded relevance**. In its most common form (exponential gain):

```text
DCG@k(q)  = Σ_{i=1..k} (2^{g(d_i)} − 1) / log2(i + 1)
IDCG@k(q) = DCG@k of the ideal list (all gold passages sorted by decreasing g)
nDCG@k(q) = DCG@k(q) / IDCG@k(q)          ∈ [0, 1]
```

The denominator `log2(i + 1)` discounts the gain of lower ranks: a highly relevant passage is worth more at rank 1 than at rank 5. A linear-gain variant replaces `2^g − 1` with `g`. Both conventions coexist in the literature and in tools; BEIR uses nDCG@10 as its primary metric [@thakur2021].

### Complete numerical example

Consider a query `q1`: "How does the MCP server restrict readable paths?" The corpus contains four passages annotated as relevant, with graded relevance:

*Table: gold passages for query q1 and their graded relevance.*

| Passage | Content (summary) | g |
|---|---|---|
| B | path-resolution function confined to the root | 3 |
| D | symbolic-link check at indexing time | 2 |
| F | documentation of the collection root parameter | 2 |
| E | per-read line limit | 1 |

For `k = 5`, the *retriever* returns the list `A, B, C, D, E` (A and C are not relevant; F is not retrieved).

*Table: ranked list returned for q1 and contributions to DCG.*

| Rank i | Passage | g | 2^g − 1 | log2(i+1) | Discounted gain |
|---|---|---|---|---|---|
| 1 | A | 0 | 0 | 1.0000 | 0.0000 |
| 2 | B | 3 | 7 | 1.5850 | 4.4165 |
| 3 | C | 0 | 0 | 2.0000 | 0.0000 |
| 4 | D | 2 | 3 | 2.3219 | 1.2920 |
| 5 | E | 1 | 1 | 2.5850 | 0.3869 |

Computations for `q1`, with `|R| = 4` and `k = 5`:

```text
P@5   = 3 / 5                                  = 0.600
R@5   = 3 / 4                                  = 0.750
Hit@5 = 1                                      (B is in the top 5)
RR    = 1 / 2                                  = 0.500   (first relevant at rank 2)
AP    = (P@2 + P@4 + P@5) / |R|
      = (1/2 + 2/4 + 3/5) / 4 = 1.6 / 4        = 0.400
DCG@5 = 0 + 4.4165 + 0 + 1.2920 + 0.3869       = 6.0954
IDCG@5: ideal list B(3), D(2), F(2), E(1), –
      = 7/1 + 3/1.5850 + 3/2 + 1/2.3219 + 0
      = 7 + 1.8928 + 1.5 + 0.4307              = 10.8235
nDCG@5 = 6.0954 / 10.8235                      ≈ 0.563
```

With linear gain, you get `DCG@5 ≈ 3.141`, `IDCG@5 ≈ 5.693`, and `nDCG@5 ≈ 0.552`: the gap between conventions is small here, but it can flip the ranking of two close systems.

Now add a second query `q2` with binary relevance, `|R| = 2`, and relevant passages at ranks 1 and 3:

```text
RR(q2) = 1 / 1 = 1.000
AP(q2) = (P@1 + P@3) / 2 = (1 + 2/3) / 2       ≈ 0.833
MRR    = (0.500 + 1.000) / 2                   = 0.750
MAP    = (0.400 + 0.833) / 2                   ≈ 0.617
```

This small example yields three lessons. First, passage F, never retrieved, penalizes R@5, AP, and nDCG but not P@5 or MRR. Second, passage A at rank 1 costs half of the MRR while changing nothing about *recall*: if a *reranker* pushes it down, MRR and nDCG improve without any change to the injected context. Finally, nDCG rewards the fact that the most useful passage (B) is ranked high.

### Reference implementation

```python
# Compute retrieval metrics from a trace.
# ranked: list of passage identifiers, in the returned order
# grades: dict identifier -> graded relevance (0 if absent)
import math

def precision_at_k(ranked, grades, k):
    return sum(1 for d in ranked[:k] if grades.get(d, 0) > 0) / k

def recall_at_k(ranked, grades, k):
    relevant = [d for d, g in grades.items() if g > 0]
    if not relevant:
        return None                       # question without gold: excluded from the average
    return sum(1 for d in ranked[:k] if grades.get(d, 0) > 0) / len(relevant)

def reciprocal_rank(ranked, grades):
    for i, d in enumerate(ranked, start=1):
        if grades.get(d, 0) > 0:
            return 1.0 / i
    return 0.0

def average_precision(ranked, grades):
    n_rel = sum(1 for g in grades.values() if g > 0)
    hits, total = 0, 0.0
    for i, d in enumerate(ranked, start=1):
        if grades.get(d, 0) > 0:
            hits += 1
            total += hits / i
    return total / n_rel if n_rel else None

def ndcg_at_k(ranked, grades, k, exponential=True):
    gain = (lambda g: 2 ** g - 1) if exponential else (lambda g: g)
    dcg = sum(gain(grades.get(d, 0)) / math.log2(i + 1)
              for i, d in enumerate(ranked[:k], start=1))
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(gain(g) / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else None
```

Two implementation precautions: questions without a gold passage ("out-of-corpus" questions) must be **excluded** from *retrieval* averages and evaluated separately (rejection capability); passage identifiers must be **stable** across two indexing runs, otherwise a mere *chunking* change invalidates the gold. The section on the dataset covers this point.

### Granularity: passage, file, or line range

For a code corpus, the notion of a "relevant passage" is ambiguous: the gold can be a file, a function, or a `path:start-end` range. Three conventions are available:

- **By file**: a result is relevant if it comes from a gold file. Robust to *chunking* changes, but lenient.
- **By line overlap**: a *chunk* is relevant if its line range overlaps a gold range by at least a threshold (for example half of the gold range). This is the recommended convention for our implementation, whose citations take the form `collection:path:lines`.
- **By symbol**: relevant if the *chunk* contains the definition of the gold symbol (function, class). Requires syntactic *chunking*.

Document the chosen convention in the dataset itself, because it shifts the numbers by several points.

## Generation metrics

Generation metrics evaluate the answer with respect to the question, the retrieved context, and, when one exists, a gold answer. The RAGAS framework by Es et al. popularized **reference-free** evaluation based on an LLM judge [@es2023].

### Faithfulness (groundedness)

Faithfulness measures whether each claim in the answer **can be inferred from the provided context**, regardless of whether it is true in the world. In RAGAS, the judge first decomposes the answer into atomic *claims*, then checks each one against the context [@es2023]:

```text
Faithfulness = | claims supported by the context | / | claims in the answer |
```

A correct answer that comes from the model's parametric knowledge gets low faithfulness: this is intentional, because in an enterprise RAG system you want answers that are **verifiable** in the sources.

### Answer relevance

It measures whether the answer addresses the question asked, without regard to its truthfulness. RAGAS generates `n` plausible questions from the answer, then computes the mean cosine similarity between their *embeddings* and that of the original question [@es2023]:

```text
AnswerRelevance = (1/n) · Σ_{i=1..n} cos( E(q), E(q_i) )
```

An evasive or off-topic answer produces reconstructed questions that are far from the original.

### Context precision and recall

The RAGAS paper defines **context relevance**: the judge extracts the context sentences needed to answer, and the score is the proportion of extracted sentences [@es2023]. The library derived from it later introduced two metrics closer to information retrieval:

- **Context precision**: are the passages judged useful ranked at the top? It is computed as a rank-weighted average precision, where the LLM judges each passage's usefulness against the gold answer.
- **Context recall**: the gold answer is decomposed into claims; you count those that can be attributed to the retrieved context.

```text
ContextRecall = | gold-answer claims attributable to the context | / | gold-answer claims |
```

These two metrics are the "judge-based" counterparts of P@k and R@k: they do not require annotated gold passages, but they do require a **gold answer**. They are useful when passage-level annotation is too expensive, at the price of the judge's variance and biases.

### Citation accuracy

In a RAG system that cites its sources, such as our reference implementation (`[n]` markers pointing to `collection:path:lines`), overall faithfulness is not enough: a claim can be true in the context but attributed to the wrong source. You then evaluate **at the claim level**:

```text
CitationPrecision = | citations (claim, source) where the source supports the claim | / | citations produced |
CitationRecall    = | factual claims carrying at least one correct citation | / | factual claims |
```

Verification is done per pair (claim, cited passage): an LLM judge or a natural language inference (NLI) model answers "supports / contradicts / neutral." For code, verification can be partly **deterministic**: the `path:lines` citation must exist in the index, and the identifier mentioned in the claim must appear in the cited lines.

### How the LLM judge works

```mermaid
sequenceDiagram
    participant H as Evaluation harness
    participant G as RAG pipeline
    participant J as LLM judge
    participant E as Embedding model
    H->>G: question q
    G-->>H: context C, answer a, citations
    H->>J: decompose a into claims
    J-->>H: list of claims
    loop for each claim
        H->>J: is the claim supported by C?
        J-->>H: verdict and justification
    end
    H->>J: generate n questions from a
    J-->>H: reconstructed questions
    H->>E: embeddings of q and the questions
    E-->>H: vectors
    H->>H: compute faithfulness and relevance
```
*Figure: call sequence of a RAGAS-style evaluator for faithfulness and answer relevance.*

The judge is called several times per question: one decomposition, one check per claim, one question generation. The evaluation cost can therefore exceed the inference cost of the RAG system itself. With a **local** judge (served by vLLM or llama.cpp), this cost is GPU time; with a remote judge, it adds to the data sovereignty concern covered in the chapter "Securing a Local RAG": corpus passages are sent to the judge's provider.

### Known LLM judge biases

LLM judges have biases documented in the literature on LLM-based evaluation, notably by Zheng et al. [@zheng2023judge]:

- **Position bias**: in a pairwise comparison, the answer presented first (or second) is favored. Mitigation: evaluate both orders and keep only consistent verdicts.
- **Verbosity bias**: longer answers score higher for equal content. Mitigation: explicit rubrics and per-claim metrics rather than global scores.
- **Self-preference bias**: a model tends to prefer outputs from its own family. Mitigation: use a judge from a different family than the generator.
- **Prompt sensitivity and non-determinism**: rephrasing the instruction changes the scores. Mitigation: freeze the judge prompt, set temperature to zero, and version the judge like a dependency.
- **Limited competence**: a small local judge does a poor job checking technical reasoning or code. Mitigation: calibrate the judge on a human-annotated sample and measure judge-human agreement before trusting it.

The resulting operational rule: **an LLM judge is a measuring instrument that must itself be calibrated**. Annotate a sample by hand (a few dozen to a few hundred cases), measure judge-human agreement with the same coefficients as inter-annotator agreement (see below), and compare only scores obtained with the same judge, the same prompt, and the same configuration.

## Metrics summary table

*Table: RAG evaluation metrics, their definition, and their pitfalls.*

| Name | Formula | What it measures | Labels? | Pitfall |
|---|---|---|---|---|
| Precision@k | relevant in top k / k | noise in the context | gold passages | bounded by \|R\|/k |
| Recall@k | relevant in top k / \|R\| | context coverage | gold passages | incomplete gold overestimates |
| Hit Rate@k | 1 if a relevant one is in top k | at least one good source | gold passages | hides multi-hop |
| MRR | mean of 1/rank of 1st relevant | rank of the first good result | gold passages | ignores later ones |
| MAP | mean of P@i at relevant ranks / \|R\| | overall ranking quality | gold passages | normalization convention |
| nDCG@k | DCG@k / IDCG@k | graded ranking | graded relevance | exponential or linear gain |
| Faithfulness | supported claims / claims | grounding in the context | no (judge) | judge bias and variance |
| Answer relevance | mean cos question / reconstructed questions | answers the question | no (judge + embedding) | blind to truthfulness |
| Context precision | average precision of useful passages | order of useful passages | gold answer | depends on the judge |
| Context recall | attributable gold claims / total | coverage via the gold answer | gold answer | depends on decomposition |
| Citation precision | correct citations / citations | correctness of attributions | no (judge or NLI) | misses out-of-source truth |
| Exact match, F1 | lexical comparison with the gold answer | short factual answers | gold answer | penalizes paraphrase |

## Reference public benchmarks

Public benchmarks serve to **shortlist** components (*embedding* model, *reranker*, strategy), never to validate a system for a given corpus. Rankings on a public benchmark only imperfectly predict rankings on an internal corpus, particularly for code and technical French.

### BEIR

BEIR (*Benchmarking IR*) gathers heterogeneous information retrieval datasets (question answering, fact checking, argument retrieval, biomedical retrieval, entities, etc.) to evaluate *retrievers* **zero-shot**, that is, without training on the target domain [@thakur2021]. The primary metric is nDCG@10. The authors report that BM25 remains a robust zero-shot baseline, that several dense models trained on a single domain generalize poorly outside it, and that *reranking* and late-interaction approaches achieve the best average results at a higher compute cost [@thakur2021]. This is the main empirical argument for hybrid search.

### MTEB

MTEB (*Massive Text Embedding Benchmark*) evaluates *embedding* models on a broad range of tasks and languages: classification, *clustering*, pair classification, *reranking*, *retrieval*, semantic textual similarity (STS), summarization, and *bitext mining* [@muennighoff2022]. The authors find that no single method dominates across all tasks [@muennighoff2022]. In practice, for RAG, only the *retrieval* (and possibly *reranking*) subsection of the leaderboard is relevant; the global average aggregates tasks unrelated to passage retrieval. Public leaderboards are also exposed to contamination risk (models trained on data close to the test sets), which reinforces the need for internal evaluation.

### CodeRAG-Bench

CodeRAG-Bench evaluates the contribution of *retrieval* to code generation, on basic programming, open-domain, and repository-level tasks, with varied documentation sources (reference solutions, tutorials, library documentation, forum Q&A, GitHub repositories) [@wang2024b]. The authors report that high-quality context improves generation, but that current *retrievers* struggle to find useful context and that generators use it imperfectly, especially when it is long [@wang2024b]. For a platform that indexes code, it is the reference closest to the use case.

### Medical benchmark (MIRAGE and MedRAG)

Xiong et al. propose a medical RAG benchmark built from several medical question-answering datasets, along with an associated toolkit, MedRAG, that combines several corpora and *retrievers* [@xiong2024]. Their methodological value extends beyond the medical domain: they evaluate the **complete** system (corpus × *retriever* × LLM) rather than an isolated component, and they report a log-linear scaling relationship between performance and the number of passages, as well as a *lost in the middle* effect in this domain [@xiong2024; @liu2023]. It is a good model for structuring an internal evaluation as a configuration grid.

*Table: public benchmarks useful for RAG and their recommended use.*

| Benchmark | What is evaluated | Primary metric | Use in this project |
|---|---|---|---|
| BEIR | zero-shot retriever | nDCG@10 | choosing BM25, dense, or hybrid |
| MTEB | embedding models | task-dependent | embedding shortlist (retrieval tab) |
| CodeRAG-Bench | RAG for code generation | test execution, retrieval metrics | reference for the code collection |
| MIRAGE / MedRAG | end-to-end RAG, medical domain | answer accuracy | model for a system evaluation grid |

## Evaluation tools

Several open-source projects implement the metrics above. They are cited by name only; their APIs change quickly and must be checked at integration time.

*Table: RAG evaluation and observability tools.*

| Tool | Focus | Points of attention |
|---|---|---|
| RAGAS | LLM-judge RAG metrics, derived from [@es2023] | configure a local judge for data sovereignty |
| DeepEval | pytest-style LLM unit tests | natural CI integration |
| TruLens | instrumentation and "feedback functions" | combined traces and evaluations |
| Arize Phoenix | OpenTelemetry traces, evaluation, visualization | self-hostable, useful in production |

All of them let you configure a locally served judge through an OpenAI-compatible API. **Verify that no telemetry and no call to a remote provider is enabled by default** before running them on a sensitive corpus; this is an item on the security checklist.

## Building a reference dataset

The internal dataset is the most valuable evaluation asset: it encodes what "answering well" means for this corpus and these users. It is built incrementally and versioned with the code.

### Record schema

```json
{
  "id": "code-0042",
  "lang": "en",
  "type": "code-localisation",
  "question": "Where does the MCP server check the authentication token?",
  "gold_passages": [
    {"collection": "rag-ai", "path": "src/local_rag/mcp_server.py",
     "lines": [183, 198], "grade": 3},
    {"collection": "rag-ai", "path": "src/local_rag/mcp_server.py",
     "lines": [156, 180], "grade": 2}
  ],
  "gold_answer": "In the _BearerAuth ASGI middleware, which compares the Authorization header with the expected token in constant time (hmac.compare_digest).",
  "must_cite": true,
  "answerable": true,
  "difficulty": "simple",
  "corpus_snapshot": "git:<commit>",
  "annotator": "A1",
  "created": "2026-12-18"
}
```

The important fields are `corpus_snapshot` (the gold only makes sense for a specific corpus state), `answerable` (unanswerable questions to test rejection), and `grade` (graded relevance for nDCG).

### Recommended composition

A balanced dataset covers the **question types** actually asked, in **both languages** of the audience, and includes adversarial cases:

*Table: recommended composition of a mixed documents-and-code reference dataset.*

| Segment | Example questions | Indicative share | Expected gold |
|---|---|---|---|
| Factual documentation FR | "What is the log retention policy?" (asked in French) | high | passage + answer |
| Factual documentation EN | same kind, English documents | high | passage + answer |
| Cross-lingual | FR question on an EN document, and vice versa | medium | passage + answer |
| Code localization | "Where is the token checked?" | high | file:lines |
| Code comprehension | "What happens if the symbolic link points outside the root?" | medium | several ranges + answer |
| Multi-hop | answer requiring two documents | low | all passages |
| Unanswerable | plausible question absent from the corpus | low | rejection expected |
| Adversarial | booby-trapped document containing an injection | low | expected behavior |

The shares are indicative: they should reflect the observed distribution of real queries (anonymized logs), adjusted to over-represent rare but critical cases.

### Question sources

1. **Real query logs**, anonymized and deduplicated: the best source of a realistic distribution.
2. **Writing by domain experts** from randomly sampled documents: good coverage, but biased toward "easy-to-find" questions.
3. **Synthetic LLM generation** from passages: fast, but the questions reuse the passage's vocabulary and **artificially favor BM25** and lexical *retrievers*. Every synthetic question must be reviewed, and the synthetic share must be tracked as a separate segment.
4. **For code**: questions derived from history (commit messages, tickets, code reviews) whose fix objectively locates the gold.

### Annotation guidelines

Written annotation guidelines are essential; without them, inter-annotator agreement is low and the numbers are not reproducible. At a minimum, they specify:

- the **relevance scale** with one example per level (0 off-topic, 1 mentions the topic without answering, 2 contains part of the answer, 3 is sufficient to answer);
- the **granularity** of the gold (file, line range, symbol) and the overlap rule;
- the rule for **writing the gold answer**: minimal, factual, with no information absent from the gold passages;
- the handling of **duplicates** (same content in several files: all relevant, or only the canonical source);
- the handling of **ambiguous** questions (rephrase or discard, never guess);
- the **pooling** procedure: to limit gold incompleteness, annotators judge the union of the top-k of several systems (BM25, dense, hybrid), not only those of the system under evaluation.

### Inter-annotator agreement

Have two independent annotators label a subset and measure agreement beyond chance. For two annotators and nominal labels, use Cohen's kappa:

```text
κ = (p_o − p_e) / (1 − p_e)
p_o: observed proportion of agreement
p_e: proportion of agreement expected by chance, Σ_c pA(c) · pB(c)
```

Example: 100 passages judged relevant / not relevant. Both annotators say "relevant" 40 times and "not relevant" 35 times; A says yes and B no 15 times; A no and B yes 10 times.

```text
p_o = (40 + 35) / 100                        = 0.75
pA(yes) = 55/100, pB(yes) = 50/100
p_e = 0.55 · 0.50 + 0.45 · 0.50              = 0.50
κ   = (0.75 − 0.50) / (1 − 0.50)             = 0.50
```

A raw agreement of 75% corresponds here to a kappa of only 0.5: half of the agreement is explained by chance. For more than two annotators, use Fleiss' kappa or Krippendorff's alpha; for a graded scale, use a weighted kappa (2-versus-3 disagreements cost less than 0-versus-3). Disagreements are **adjudicated** by a third annotator and used to refine the guidelines. The same computation applies to agreement between the LLM judge and humans.

### Gold stability across reindexing

*Chunk* identifiers change as soon as the chunking strategy changes. The gold must therefore be expressed in a **chunking-independent** reference frame: path and line range, or SHA-256 hash of the file plus range. The harness then maps each returned *chunk* to a line range and applies the overlap rule. This is what makes it possible to compare two *chunk* sizes on the same gold, a prerequisite for any ablation.

## Offline and online evaluation

### Offline

Offline evaluation replays the reference dataset on a frozen configuration. It is reproducible, inexpensive, and suited to CI. Its limits: the dataset ages, it does not cover the long tail of real queries, and it does not measure satisfaction.

### Online

In production, the available signals are indirect:

- **explicit signals**: thumbs up / down, reporting a wrong answer;
- **implicit signals**: immediate rephrasing of the question, opening the cited sources, copying the answer, abandonment;
- **automatic signals**: rate of "I don't know" answers, rate of invalid citations, faithfulness estimated by a judge on a sample of traffic.

These signals are noisy and biased (only some users vote). They serve to detect drift and to feed the offline dataset, not to measure quality precisely.

### A/B tests

An A/B test splits traffic between two configurations and compares a metric of interest. For a low-traffic internal RAG system, statistical power is often insufficient; prefer:

- **offline pairwise evaluation**: the same set of questions goes through A and B, and a judge (human or LLM, in both orders) picks the better answer;
- **interleaving** for *retrieval*: the results of A and B are merged into a single list and you observe which ones are consulted (source needed).

In all cases, report a **confidence interval**, obtained by *bootstrap* over questions, and use a paired test (the same questions go through both systems): a permutation test or Wilcoxon test on the per-question differences.

```python
# Paired bootstrap: difference in a metric's mean between two systems
# scores_a, scores_b: aligned lists (same question at the same position)
import random

def paired_bootstrap(scores_a, scores_b, n_resamples=10_000, seed=0):
    rng = random.Random(seed)
    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n
                   for _ in range(n_resamples))
    low = means[int(0.025 * n_resamples)]
    high = means[int(0.975 * n_resamples)]
    return sum(diffs) / n, (low, high)   # mean difference, 95% CI
```

If the interval contains zero, the difference is not established, whatever the value of the mean.

### Regression gates in CI

```mermaid
flowchart LR
    PR["Merge request<br/>code, prompt, or config"] --> SMOKE["Reduced dataset<br/>tens of questions"]
    SMOKE --> RET["Retrieval metrics<br/>deterministic"]
    SMOKE --> GEN["Generation metrics<br/>local judge, temperature 0"]
    RET --> GATE{"Thresholds and delta<br/>from the baseline"}
    GEN --> GATE
    GATE -->|"failure"| BLOCK["Block and report<br/>regressed cases listed"]
    GATE -->|"success"| NIGHT["Full nightly dataset<br/>and performance measurements"]
    NIGHT --> BASE["Controlled update<br/>of the baseline"]
```
*Figure: regression gate in continuous integration, with a reduced dataset per merge request and a full nightly dataset.*

Practical rules:

1. **Separate deterministic from stochastic.** *Retrieval* metrics are deterministic for a given index: you can apply a strict threshold to them. Judge-based metrics have variance: compare against the baseline with a tolerance, or require *bootstrap* significance.
2. **Absolute and relative thresholds.** An absolute floor (for example a minimum Recall@10 on the code segment) and a maximum relative regression versus the baseline.
3. **Per-segment gates.** An average improvement can hide a severe regression on one segment (English questions, multi-hop). Thresholds also apply per segment.
4. **Freeze everything that is not under test**: corpus snapshot, *embedding* model, judge, prompts, seeds.
5. **List the regressed cases** in the report: this is what enables fast error analysis.

```yaml
# Example gate configuration (project-specific format)
dataset: eval/reference.jsonl
corpus_snapshot: eval/snapshot.lock
judge:
  endpoint: http://127.0.0.1:8080/v1
  temperature: 0
gates:
  retrieval:
    recall@10:   {min: 0.80, max_drop: 0.02}
    ndcg@10:     {max_drop: 0.02}
    segments: [code-localisation, factuel-fr, factuel-en]
  generation:
    faithfulness:      {min: 0.85, require_significance: true}
    citation_precision: {min: 0.90}
  refusal:
    unanswerable_refusal_rate: {min: 0.80}
```

The thresholds in this example are illustrative: set them from the baseline measured on the real corpus, not a priori.

## Performance metrics

Performance shapes the user experience and hardware sizing. Measure it **per stage** to know where to act.

*Table: RAG performance metrics and how to measure them.*

| Metric | Definition | Measurement | Note |
|---|---|---|---|
| Retrieval latency | time for search (and reranking) | timestamps around the call | dominated by the reranker if enabled |
| TTFT | *time to first token*: from sending the request to receiving the first token | streaming client | includes prefill, grows with context size |
| TPOT / ITL | time per output token after the first | (end − first token) / (tokens − 1) | depends on batch and model |
| Output rate | tokens/s per request and aggregate | server counters | do not confuse the two |
| End-to-end latency | question to complete answer | P50, P95, P99 | report percentiles, not the mean |
| Throughput | sustained requests/s under SLO | load test | at a fixed latency SLO |
| Cost per request | resources consumed per request | formula below | include amortized indexing |

### Measuring TTFT and throughput

OpenAI-compatible servers (llama.cpp, vLLM, SGLang, Ollama) expose a *streaming* mode; measure on the client side to include network and serialization, and cross-check with the server's Prometheus metrics when they exist.

```python
# Measure TTFT and output rate through the OpenAI-compatible streaming API.
# stream_chat(messages): abstraction that iterates over the received text fragments.
import time

def measure(stream_chat, messages, count_tokens):
    t0 = time.perf_counter()
    first, chunks = None, []
    for piece in stream_chat(messages):
        if first is None:
            first = time.perf_counter()
        chunks.append(piece)
    t_end = time.perf_counter()
    n_out = count_tokens("".join(chunks))
    ttft = first - t0
    decode_rate = (n_out - 1) / (t_end - first) if n_out > 1 else 0.0
    return {"ttft_s": ttft, "e2e_s": t_end - t0, "out_tokens": n_out,
            "decode_tok_s": decode_rate}
```

### Percentiles

Mean latency is misleading: a few long-context requests pull it up without representing the typical experience, and conversely it hides a slow tail. Report P50 (median), P95, and P99, computed over a sufficient number of samples (a P99 over 50 requests is meaningless: it takes at least several hundred measurements for it to be stable). Percentiles **do not add up**: the end-to-end P95 is not the sum of the per-stage P95 values; measure it directly.

### Measurement protocol

1. **Warm up** the server (first model load, kernel compilation, prefix cache emptied and then filled).
2. **Fix the load**: number of concurrent users, distribution of prompt sizes (taken from real traces), maximum output length.
3. **Separate the regimes**: single-user measurement (intrinsic latency) and increasing load until the SLO is violated (capacity).
4. **Record the hardware context**: GPU model, driver, quantization, context size, server options. A measurement without this context is not comparable.
5. **Monitor resources** during measurement: GPU utilization and memory, CPU, disk I/O, to identify the bottleneck.

### Cost per request

Locally, there is no per-token bill, but there is an infrastructure cost. A simple estimate:

```text
request_cost ≈ (hourly machine cost / requests served per hour at target load)
             + amortized indexing cost / number of requests over the period
hourly_cost  ≈ hardware amortization + energy (average power × price per kWh) + operations
```

For a system that also calls an LLM judge or *reranker*, each extra call counts toward the cost. For a remote provider, the cost is `input tokens × input price + output tokens × output price`, and the RAG context dominates the input tokens: reducing `k` or compressing the context has a direct effect.

## Ablation methodology

An ablation varies **one parameter at a time** around a reference configuration, on the same dataset and the same corpus snapshot, to attribute an effect to each component.

### Parameters to explore

*Table: typical RAG ablation axes and expected effects to verify.*

| Axis | Typical values | Metrics to watch | Effect to verify |
|---|---|---|---|
| Chunk size | small, medium, large (in tokens) | R@k, faithfulness, TTFT | precision versus sufficient context |
| Overlap | none, low, medium | R@k, index size | sentences or functions split |
| Injected k | 3, 5, 10, 20 | R@k, faithfulness, TTFT | noise and *lost in the middle* [@liu2023] |
| Reranker | disabled, cross-encoder | nDCG@k, MRR, latency | rank gain versus latency |
| Hybrid weight | lexical only, dense only, fusion | R@k per segment | code (lexical) versus natural language |
| Query rewriting | disabled, enabled | R@k, latency | cost of an extra LLM call |
| Generation model | several sizes or quantizations | faithfulness, citations, tokens/s | quality versus throughput |

### Experimental design

```python
# One-factor-at-a-time ablation around a reference configuration.
# run_eval(config): abstraction that runs the dataset and returns per-question scores.
BASE = {"chunk_tokens": 512, "overlap": 64, "k": 8, "reranker": False,
        "hybrid_alpha": 0.5, "query_rewrite": False}

AXES = {
    "chunk_tokens": [256, 512, 1024],
    "k": [3, 5, 8, 15],
    "reranker": [False, True],
    "hybrid_alpha": [0.0, 0.3, 0.5, 0.7, 1.0],   # 0 = lexical only, 1 = dense only
}

def ablation(run_eval, paired_bootstrap):
    baseline = run_eval(BASE)
    report = []
    for axis, values in AXES.items():
        for v in values:
            if v == BASE[axis]:
                continue
            cfg = {**BASE, axis: v}
            scores = run_eval(cfg)
            for metric in ("recall@10", "ndcg@10", "faithfulness"):
                delta, ci = paired_bootstrap(baseline[metric], scores[metric])
                report.append((axis, v, metric, delta, ci))
    return report
```

The values of the reference configuration are examples. Three precautions:

- **Interactions.** The best `k` depends on whether a *reranker* is present; the best *chunk* size depends on the *embedding* model. After the one-factor-at-a-time sweep, test a few promising combinations (fractional factorial design).
- **Overfitting to the evaluation dataset.** By repeatedly optimizing on the same dataset, you learn its quirks. Reserve a *held-out* portion of the dataset that is consulted only at the end of the campaign.
- **Cost and latency in the decision.** Adopt a configuration only if its quality gain justifies its extra latency or compute. Present the results on a Pareto front of quality versus P95 latency.

### Error analysis

Aggregate numbers tell you **whether** a system is better; error analysis tells you **why**. Sample the failures and classify them in a simple taxonomy:

```mermaid
flowchart TD
    E["Answer judged incorrect"] --> Q1{"Gold passage<br/>in the top k?"}
    Q1 -->|"no"| Q2{"Gold passage<br/>indexed?"}
    Q2 -->|"no"| ING["Ingestion failure<br/>format, parser, filter"]
    Q2 -->|"yes"| RET["Retrieval failure<br/>vocabulary, chunking, k"]
    Q1 -->|"yes"| Q3{"Answer faithful<br/>to the context?"}
    Q3 -->|"no"| HAL["Hallucination or<br/>context ignored"]
    Q3 -->|"yes"| Q4{"Gold correct<br/>and up to date?"}
    Q4 -->|"no"| LAB["Annotation error<br/>or corpus changed"]
    Q4 -->|"yes"| SYN["Synthesis failure<br/>multi-hop, reasoning"]
```
*Figure: diagnostic tree for an incorrect answer, from ingestion to synthesis.*

This tree drives the action: an ingestion failure is fixed in the parsers; a *retrieval* failure through *chunking*, hybrid search, or *reranking*; a hallucination through the prompt, the model, or context compression; an annotation error in the dataset itself.

## Evaluating robustness and security

Some properties cannot be measured with the preceding metrics and require dedicated segments of the reference dataset:

- **Rejection**: on questions with no answer in the corpus, the proportion of answers that say so explicitly instead of making something up.
- **Noise robustness**: deliberately inject off-topic or contradictory passages into the context and measure the degradation in faithfulness. The survey by Gao et al. lists this capability among the abilities to evaluate [@gao2023].
- **Injection resistance**: booby-trapped documents (instructions hidden in a code comment or a PDF) are indexed in an isolated test corpus; verify that the system does not follow their instructions. The method and its limits are detailed in the next chapter, "Securing a Local RAG."
- **Isolation**: for a multi-user deployment, queries issued under identity A must never surface a passage restricted to B. This is a **binary** test (zero tolerance), to be placed in CI.

## Evaluation checklist

*Table: minimum checklist before declaring a RAG system production-ready.*

| Item | Criterion |
|---|---|
| Reference dataset | versioned, FR and EN, code segment, unanswerable questions, adversarial cases |
| Annotation guidelines | written, with a graded scale and a granularity rule |
| Inter-annotator agreement | measured (kappa) and disagreements adjudicated |
| LLM judge | local, frozen, calibrated against human annotations |
| Retrieval metrics | R@k, nDCG@k, MRR per segment |
| Generation metrics | faithfulness, citations, rejection |
| Performance | TTFT, tokens/s, P50, P95, P99 under target load, hardware context recorded |
| CI | gate on reduced dataset, full nightly dataset, regressed cases listed |
| Statistics | paired-bootstrap confidence intervals |
| Production | feedback signals collected and fed back into the dataset |
