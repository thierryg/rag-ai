# Chunking and Indexing

Chunking turns a normalized document into retrieval units, the *chunks*, which are indexed and then injected into the prompt. It is the most underestimated setting in a RAG system: a chunk that is too small loses its context, and a chunk that is too large dilutes the signal in the embedding and consumes the LLM window. This chapter describes chunking strategies, the techniques that **decouple the retrieval unit from the context unit** (parent-child, sentence-window, auto-merging), contextual enrichment (late chunking, contextual retrieval), context compression and ordering, and finally metadata and incremental indexing.

Format conversion (Docling, Tika, Pandoc, ASR) is described in the state of the art (`docs/research/01-STATE_OF_THE_ART.md`, section "Document processing"); syntax-tree chunking of source code is covered in the Code RAG chapter.

```mermaid
flowchart LR
    DOC["Normalized document"] --> SPLIT["Chunking"]
    SPLIT --> ENR["Enrichment: context, metadata"]
    ENR --> EMB["Dense and sparse embeddings"]
    ENR --> LEX["Lexical index"]
    EMB --> VDB["Vector index"]
    VDB --> RET["Retrieval"]
    LEX --> RET
    RET --> EXP["Expansion: parent, window, merge"]
    EXP --> CMP["Compression and ordering"]
    CMP --> LLM["LLM prompt"]
```
*Figure: Chunking → indexing → context assembly pipeline.*

## Common concepts

- **Retrieval unit**: what is encoded and compared with the query. **Context unit**: what is given to the LLM. Advanced techniques separate the two.
- **Size**: always measured in **tokens of the embedding model's tokenizer**, not in characters; the same text yields a different token count depending on the model and the language.
- **Model limit**: anything beyond the encoder window is silently truncated; the chunker must guarantee `size ≤ window`.
- **Overlap**: the portion repeated between two consecutive chunks.

*Table: Chunk-size trade-offs.*

| Size | Embedding precision | Context carried | Number of vectors | Prompt cost | Main risk |
|---|---|---|---|---|---|
| Sentence | Very targeted | Very low | Very high | Low | Fragment meaningless on its own |
| Short paragraph | Targeted | Low | High | Low | Unresolved references such as "it" or "this module" |
| Medium section | Good | Good | Medium | Medium | Several topics in one vector |
| Long section | Diluted | High | Low | High | Signal drowned out, encoder truncation |
| Whole document | Very diluted | Complete | Minimal | Very high | Low recall, saturated window |

No universal size has been published; choose it by evaluating on the corpus (Recall@k and answer faithfulness).

## Fixed-size chunking

### Definition

Splitting into windows of `n` tokens (or characters), regardless of structure or meaning.

### Origin and publication

A basic engineering practice with no founding publication; fixed-size passages were already used in dense retrieval research, with DPR splitting Wikipedia into 100-word blocks [@karpukhin2020].

### Problem addressed

Produce units of uniform size, compatible with the encoder window, from any text.

### How it works

1. Tokenize the text with the encoder's tokenizer.
2. Cut every `n` tokens, with an overlap `o` (see Sliding window).
3. Detokenize and keep the *offsets* for citation.

### Architecture

```mermaid
flowchart LR
    T["Text"] --> TK["Encoder tokenizer"]
    TK --> W["Windows of n tokens"]
    W --> C["Chunks + offsets"]
```
*Figure: Fixed-size chunking.*

### Query walkthrough

No effect at query time: the retrieved chunk is injected as is.

### Algorithm

```python
# Assumed abstraction: tokenizer.encode(text) -> list[int]; tokenizer.decode(ids) -> str
def fixed_chunks(text, n=512, overlap=64):
    ids = tokenizer.encode(text)
    step = n - overlap
    return [tokenizer.decode(ids[i:i + n]) for i in range(0, max(len(ids) - overlap, 1), step)]
```

### Cost and complexity

`O(length)`; no model other than the tokenizer.

### Advantages

Simple, deterministic, predictable volume.

### Limitations and risks

Cuts through sentences, tables, and code blocks; mixes unrelated sections.

### Open-source implementations

LangChain `TokenTextSplitter` / `CharacterTextSplitter`, LlamaIndex `TokenTextSplitter`, Haystack `DocumentSplitter`.

### When to use it / when to avoid it

Use it for unstructured text (raw transcripts, flat logs) or as a fallback; avoid it for structured documentation and code.

## Recursive chunking

### Definition

Recursive splitting along an ordered list of separators (paragraph, line, sentence, word, character): the text is cut at the coarsest separator that keeps the chunk under the maximum size.

### Origin and publication

An engineering pattern popularized by LangChain's `RecursiveCharacterTextSplitter`; no founding publication identified.

### Problem addressed

Respect the natural boundaries of the text while guaranteeing a maximum size.

### How it works

1. Try the coarsest separator (for example, a double line break).
2. For each piece that is too large, apply the next separator.
3. Merge small adjacent pieces up to the target size.

### Architecture

```mermaid
flowchart TB
    T["Text"] --> S1["Separator: paragraph"]
    S1 -->|"piece too large"| S2["Separator: line"]
    S2 -->|"piece too large"| S3["Separator: sentence"]
    S3 -->|"piece too large"| S4["Separator: word"]
    S1 --> M["Merge small pieces"]
    S2 --> M
    S3 --> M
    S4 --> M
    M --> C["Chunks ≤ max size"]
```
*Figure: Recursive chunking by separators.*

### Query walkthrough

No effect at query time.

### Algorithm

```python
# Assumed abstraction: ntok(text) -> int (embedding-model tokens)
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

def recursive_split(text, max_tok=512, seps=SEPARATORS):
    if ntok(text) <= max_tok or not seps:
        return [text]
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep) if sep else list(text)
    chunks, buf = [], ""
    for p in parts:
        cand = buf + sep + p if buf else p
        if ntok(cand) <= max_tok:
            buf = cand
        else:
            if buf:
                chunks.append(buf)
            if ntok(p) > max_tok:                       # piece too large: use a finer separator
                chunks.extend(recursive_split(p, max_tok, rest))
                buf = ""
            else:
                buf = p
    return chunks + ([buf] if buf else [])
```

### Cost and complexity

Near-linear; repeated tokenizer calls.

### Advantages

A good default trade-off; separators can be adapted (Markdown, programming languages).

### Limitations and risks

Ignores semantics and the heading hierarchy; tables remain poorly handled.

### Open-source implementations

LangChain `RecursiveCharacterTextSplitter` (with per-language presets), LlamaIndex `SentenceSplitter`, semchunk.

### When to use it / when to avoid it

A reasonable default for plain text and simple Markdown; prefer structure-aware chunking when the structure is available.

## Semantic chunking

### Definition

Splitting where the **meaning changes**: consecutive sentences are encoded, and the text is cut where the similarity between neighbors drops.

### Origin and publication

An engineering pattern spread by tutorials and built into LangChain and LlamaIndex; no founding publication identified (source needed).

### Problem addressed

Prevent a chunk from mixing two topics, which dilutes its embedding.

### How it works

1. Segment the text into sentences.
2. Encode each sentence (or a small window of sentences).
3. Compute the cosine distance between neighbors.
4. Cut where the distance exceeds a threshold (percentile, standard deviation, or absolute value).
5. Apply a safety maximum size.

### Architecture

```mermaid
flowchart LR
    T["Text"] --> SS["Sentence segmentation"]
    SS --> E["Sentence embeddings"]
    E --> D["Distances between neighbors"]
    D --> B["Threshold: percentile"]
    B --> C["Topical chunks"]
```
*Figure: Semantic chunking by similarity breakpoints.*

### Query walkthrough

No effect at query time.

### Algorithm

```python
# Assumed abstractions: split_sentences(text), embed(list[str]) -> normalized array
import numpy as np

def semantic_chunks(text, pct=95):
    sents = split_sentences(text)
    if len(sents) < 2: return sents
    E = embed(sents)
    dist = 1 - np.sum(E[:-1] * E[1:], axis=1)          # cosine distance between neighbors
    cut = np.percentile(dist, pct)
    chunks, cur = [], [sents[0]]
    for s, d in zip(sents[1:], dist):
        if d > cut:
            chunks.append(" ".join(cur)); cur = []
        cur.append(s)
    return chunks + [" ".join(cur)]
```

### Cost and complexity

One embedding per sentence at ingestion, on top of the chunk embeddings: ingestion cost is multiplied.

### Advantages

More topically homogeneous chunks on loosely structured text.

### Limitations and risks

The threshold is hard to tune, sizes are very irregular, and results are not deterministic if the model changes; the gain over recursive chunking is not guaranteed (to be evaluated).

### Open-source implementations

LangChain `SemanticChunker` (experimental), LlamaIndex `SemanticSplitterNodeParser`, Chonkie.

### When to use it / when to avoid it

Use it on long text without headings (transcripts, blog posts); avoid it when explicit structure exists.

## Structure-aware chunking

### Definition

Chunking that follows the logical and visual structure of the document: headings, sections, lists, tables, figures, captions, code blocks, and pages.

### Origin and publication

Docling (Auer et al., 2024) [@auer2024] produces a structured document (layout, reading order, tables) and provides hierarchical chunkers that exploit this structure. The principle itself is an engineering pattern.

### Problem addressed

Preserve the integrity of logical units (a table must not be split in two), and attach to each chunk its **heading path**, which serves as context.

### How it works

1. Convert the document into a tree (sections, paragraphs, tables, figures) with provenance (page, bounding box).
2. Create one chunk per element or per section, merging small siblings up to the target size and splitting large elements.
3. Serialize tables (as Markdown, or as one line per record with the headers repeated).
4. Prefix the encoded text with the heading path, for example "Guide > Installation > Prerequisites".

### Architecture

```mermaid
flowchart LR
    F["PDF, DOCX, HTML"] --> DL["Docling: layout, tables, reading order"]
    DL --> TREE["Tree: sections, tables, figures"]
    TREE --> HC["Hierarchical chunker"]
    HC --> TOK["Fit to tokenizer size"]
    TOK --> C["Chunks + heading path + page"]
```
*Figure: Structure-guided chunking.*

### Query walkthrough

No effect at query time; the page and the heading path enable precise citations.

### Algorithm

```python
# Assumed abstractions: parse(file) -> tree; node.children, node.kind, node.text, node.heading
#   ntok(text), serialize_table(node) -> str
def structure_chunks(node, path=(), max_tok=512):
    path = path + (node.heading,) if node.heading else path
    if node.kind == "table":
        yield {"text": serialize_table(node), "path": path, "page": node.page}
        return
    text = node.text_without_children()
    if text:
        yield {"text": " > ".join(path) + "\n" + text, "path": path, "page": node.page}
    for child in node.children:
        yield from structure_chunks(child, path, max_tok)
    # a later pass merges small sibling chunks and re-splits oversized ones
```

### Cost and complexity

Dominated by layout analysis (vision models for PDFs, where a GPU helps); the chunking itself is negligible.

### Advantages

Readable chunks, intact tables, per-page citations, and a heading path that is highly informative for retrieval.

### Limitations and risks

Depends on extraction quality; poorly titled or scanned documents; sections of very uneven size.

### Open-source implementations

Docling (`HierarchicalChunker`, `HybridChunker`), LangChain `MarkdownHeaderTextSplitter` / `HTMLHeaderTextSplitter`, LlamaIndex `MarkdownNodeParser`, Unstructured (`chunk_by_title`).

### When to use it / when to avoid it

The default for any structured source (Markdown, HTML, PDF, DOCX); useless on flat text.

## AST-based chunking

### Definition

Chunking source code along its abstract syntax tree (AST): functions, methods, and classes, with their signatures and comments.

### Origin and publication

Covered in detail in the Code RAG chapter (Tree-sitter, symbol graphs). Work on code retrieval for generation, such as RepoCoder [@zhang2023] and CodeRAG-Bench [@wang2024b], motivates its use; the syntactic unit as a chunk is an engineering pattern.

### Problem addressed

Never cut a function in the middle; keep the class, module, and import context.

### How it works

1. Parse the file with an incremental parser.
2. Create one chunk per top-level definition; large classes are split by method, with a header that recalls the class.
3. Metadata: language, qualified symbol, start and end lines.

### Architecture

```mermaid
flowchart LR
    SRC["Source file"] --> P["Parser: Tree-sitter"]
    P --> AST["AST"]
    AST --> DEF["Functions, classes, methods"]
    DEF --> C["Chunks + symbol + lines"]
```
*Figure: AST-based code chunking; details in the Code RAG chapter.*

### Query walkthrough

See the Code RAG chapter.

### Algorithm

```python
# Assumed abstractions: parse_ast(source, lang) -> tree; tree.definitions() -> nodes
def ast_chunks(path, source, lang):
    for node in parse_ast(source, lang).definitions():
        header = f"# {path} :: {node.qualified_name}"
        yield {"text": header + "\n" + node.source, "lines": (node.start_line, node.end_line)}
```

### Cost and complexity

Fast, incremental parsing, with no GPU.

### Advantages

Semantically complete units, line-accurate citations.

### Limitations and risks

One parser per language; generated or minified files; very long functions must be re-split.

### Open-source implementations

Tree-sitter, LlamaIndex `CodeSplitter`, LangChain `RecursiveCharacterTextSplitter.from_language`.

### When to use it / when to avoid it

Always for code; not applicable to documents.

## Sliding window and overlap

### Definition

Successive windows that overlap by `o` tokens (the stride is `n − o`), so that information located at the boundary between two chunks appears whole in at least one of them.

### Origin and publication

A classic technique for processing long sequences, with no founding publication for RAG.

### Problem addressed

Arbitrary cuts separate a question from its answer, or a definition from its term.

### How it works

1. Choose `n` (size) and `o` (overlap), often a modest fraction of `n`.
2. The number of chunks becomes about `L / (n − o)` instead of `L / n`.
3. During context assembly, merge adjacent chunks retrieved together so that the overlap is not duplicated.

### Architecture

```mermaid
flowchart LR
    T["Text of L tokens"] --> W1["Window 1: 0 to n"]
    T --> W2["Window 2: n-o to 2n-o"]
    T --> W3["Window 3: ..."]
    W1 --> DEDUP["Merge adjacent chunks at assembly"]
    W2 --> DEDUP
    W3 --> DEDUP
```
*Figure: Sliding windows with overlap.*

### Query walkthrough

During assembly, consecutive chunks from the same document are merged and the overlap is removed.

### Algorithm

See `fixed_chunks(text, n, overlap)` above; the merge at assembly time:

```python
def merge_adjacent(chunks):
    """chunks: dicts {doc, start, end, text}, character offsets."""
    chunks = sorted(chunks, key=lambda c: (c["doc"], c["start"]))
    out = []
    for c in chunks:
        if out and out[-1]["doc"] == c["doc"] and c["start"] <= out[-1]["end"]:
            last = out[-1]
            last["text"] += c["text"][last["end"] - c["start"]:]
            last["end"] = max(last["end"], c["end"])
        else:
            out.append(dict(c))
    return out
```

### Cost and complexity

Storage and embeddings multiplied by `n / (n − o)`.

### Advantages

Reduces losses at boundaries; simple.

### Limitations and risks

Duplicates in the top-k (two neighboring windows take two slots); higher cost.

### Open-source implementations

The `chunk_overlap` / `overlap` parameter of every LangChain, LlamaIndex, and Haystack splitter.

### When to use it / when to avoid it

Use it with fixed-size or recursive chunking; unnecessary with strict structure-aware chunking or with sentence-window retrieval.

## Parent-child retrieval

### Definition

Small **child chunks** are indexed for retrieval, but the LLM receives the **parent chunk** (section or document) they come from. Also called *Parent Document Retrieval* or *small-to-big*.

### Origin and publication

An engineering pattern documented by LangChain under the name `ParentDocumentRetriever` [@langchain-parentdoc]; no founding academic publication.

### Problem addressed

Resolve the tension between embedding precision (small chunks) and context richness (large chunks).

### How it works

1. Split each document into parents (sections or whole documents).
2. Split each parent into children; store `parent_id` in the children's metadata.
3. Index only the children; store the parents in a key-value *docstore*.
4. At query time: retrieve the children, map them to distinct parents, and return the parents ordered by their best child.

### Architecture

```mermaid
flowchart LR
    D["Document"] --> PS["Parent splitter"]
    PS --> PAR["Parents"]
    PAR --> CS["Child splitter"]
    CS --> CH["Children + parent_id"]
    CH --> VI["Vector index"]
    PAR --> DS["Key-value docstore"]
```
*Figure: Parent-child indexing.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant V as Child index
    participant S as Parent docstore
    O->>V: retrieve top-k children
    V-->>O: children with parent_id
    O->>O: deduplicate parent_ids
    O->>S: get parents
    S-->>O: parent texts
    O->>O: truncate to token budget
```
*Figure: Retrieval on children, return of parents.*

### Algorithm

```python
# Assumed abstractions: child_index.search(q, k) -> [child]; docstore.get(ids) -> [parent]
def parent_child_retrieve(query, k=20, max_parents=4):
    seen, order = set(), []
    for child in child_index.search(query, k):
        pid = child.metadata["parent_id"]
        if pid not in seen:
            seen.add(pid); order.append(pid)
    return docstore.get(order[:max_parents])
```

### Cost and complexity

Extra storage (docstore); a longer context, hence more expensive generation; retrieval is unchanged.

### Advantages

Good retrieval precision and complete context; simple to implement.

### Limitations and risks

Parents can exceed the token budget; a single relevant child brings in an entire noisy parent.

### Open-source implementations

LangChain `ParentDocumentRetriever` / `MultiVectorRetriever`, LlamaIndex `RecursiveRetriever`, Haystack `AutoMergingRetriever`.

### When to use it / when to avoid it

Use it for sectioned technical documentation; avoid it when parents are very long and the context is limited.

## Sentence-window retrieval

### Definition

**Individual sentences** are indexed; at return time, each retrieved sentence is replaced by a **window** of `w` sentences before and after it.

### Origin and publication

An engineering pattern from LlamaIndex (`SentenceWindowNodeParser` and `MetadataReplacementPostProcessor`) [@llamaindex-sentencewindow]; no founding publication.

### Problem addressed

Very fine-grained retrieval at the sentence level, without depriving the LLM of the immediate context.

### How it works

1. Segment the text into sentences; for each sentence, store the window of `w` neighboring sentences in its metadata.
2. Encode only the sentence.
3. After retrieval (and optional reranking), substitute the window text for the sentence text.

### Architecture

```mermaid
flowchart LR
    T["Text"] --> S["Sentences"]
    S --> N["Node: sentence + window as metadata"]
    N --> E["Embedding of the sentence alone"]
    E --> I["Index"]
    I --> R["Retrieved sentences"]
    R --> MR["Replacement with the window"]
    MR --> P["Prompt"]
```
*Figure: Sentence-window: retrieval by sentence, context by window.*

### Query walkthrough

Retrieval, reranking on the sentences or on the windows, then substitution and merging of overlapping windows.

### Algorithm

```python
# Assumed abstractions: split_sentences, index.add(text, metadata), index.search(q, k)
def build_sentence_window(doc, w=3):
    s = split_sentences(doc.text)
    for i, sent in enumerate(s):
        window = " ".join(s[max(0, i - w): i + w + 1])
        index.add(sent, {"window": window, "doc": doc.id, "pos": i})

def retrieve_windows(query, k=6):
    return [hit.metadata["window"] for hit in index.search(query, k)]
```

### Cost and complexity

One vector per sentence: a large index; duplicated metadata.

### Advantages

Very good match precision; local context preserved.

### Limitations and risks

Short sentences carry little signal ("Yes.", "See below."); index volume; duplicate windows.

### Open-source implementations

LlamaIndex `SentenceWindowNodeParser` + `MetadataReplacementPostProcessor`.

### When to use it / when to avoid it

Use it for fact-dense text (reports, standards); avoid it for code and tables.

## Auto-merging retrieval

### Definition

A hierarchy of chunks is built (for example large, medium, and small); retrieval runs on the **leaves**, and when a sufficient share of a parent's children is retrieved, those children are **merged** into their parent.

### Origin and publication

An engineering pattern from LlamaIndex (`HierarchicalNodeParser` + `AutoMergingRetriever`) [@llamaindex-sentencewindow]; no founding publication.

### Problem addressed

Choose the context granularity dynamically: an isolated passage stays small, while a region dense in hits moves up to the next level.

### How it works

1. Split hierarchically; each node knows its parent.
2. Index the leaves; store all levels in the docstore.
3. After retrieval, compute for each parent the share of its children that were retrieved.
4. If the share exceeds a configurable threshold, replace the children with the parent; repeat level by level.

### Architecture

```mermaid
flowchart TB
    L["Retrieved leaves"] --> G["Group by parent"]
    G --> R["Ratio of retrieved children / total children"]
    R -->|"ratio ≥ threshold"| M["Replace with the parent"]
    R -->|"ratio < threshold"| K["Keep the leaves"]
    M --> UP["Next level up"]
    UP --> G
    K --> OUT["Final context"]
    M --> OUT
```
*Figure: Automatic merging of leaves into parents.*

### Query walkthrough

Leaf retrieval, a local merge loop, then optional reranking of the resulting nodes.

### Algorithm

```python
# Assumed abstractions: leaf_index.search(q, k); docstore.get(id); node.parent_id; node.child_ids
from collections import defaultdict

def auto_merge(query, k=12, threshold=0.5):
    nodes = {n.id: n for n in leaf_index.search(query, k)}
    changed = True
    while changed:
        changed = False
        groups = defaultdict(list)
        for n in nodes.values():
            if n.parent_id: groups[n.parent_id].append(n.id)
        for pid, kids in groups.items():
            parent = docstore.get(pid)
            if len(kids) / len(parent.child_ids) >= threshold:
                for c in kids: nodes.pop(c)
                nodes[pid] = parent; changed = True
    return list(nodes.values())
```

### Cost and complexity

A docstore holding all levels; a negligible merge loop; variable context size.

### Advantages

Adaptive granularity; coherent context when an entire section is relevant.

### Limitations and risks

The threshold must be tuned; context size is unpredictable; depends on a meaningful hierarchy.

### Open-source implementations

LlamaIndex `AutoMergingRetriever`, Haystack `AutoMergingRetriever`.

### When to use it / when to avoid it

Use it for long hierarchical documents (manuals, specifications); avoid it when the LLM window is very constrained.

## Hierarchical chunking

### Definition

Indexing of **several levels** of granularity (document, section, paragraph), optionally with **summaries** for the upper levels, and retrieval on one or more levels.

### Origin and publication

The structural hierarchy is an engineering pattern. Its recursive-summary variant is RAPTOR (Sarthi et al., 2024) [@sarthi2024], which clusters chunks by similarity, summarizes them, and repeats to build a tree; RAPTOR is covered in the Hierarchical and Structured RAG chapter.

### Problem addressed

Answer both local questions (a detail) and global ones (what this document is about, which decisions this chapter makes).

### How it works

1. Build the tree (structural, or by clustering for RAPTOR).
2. Produce the text of each internal node: truncated concatenation or LLM summary.
3. Index all levels in the same index (*collapsed tree*) or in separate indexes (top-down traversal).

### Architecture

```mermaid
flowchart TB
    DOC["Document level: summary"] --> S1["Section 1: summary"]
    DOC --> S2["Section 2: summary"]
    S1 --> P1["Paragraph"]
    S1 --> P2["Paragraph"]
    S2 --> P3["Paragraph"]
    DOC --> IDX["All-level index"]
    S1 --> IDX
    S2 --> IDX
    P1 --> IDX
    P2 --> IDX
    P3 --> IDX
```
*Figure: Multi-level hierarchical index.*

### Query walkthrough

Either a single retrieval across all levels, or a descent: find the relevant sections, then search within their paragraphs.

### Algorithm

```python
# Assumed abstractions: llm_summarize(text) -> str; index.add(text, meta); node.children
def index_tree(node, level=0):
    if node.children:
        for c in node.children: index_tree(c, level + 1)
        text = llm_summarize("\n".join(c.text for c in node.children))
    else:
        text = node.text
    node.text = text
    index.add(text, {"level": level, "node_id": node.id, "parent": node.parent_id})
```

### Cost and complexity

One LLM call per internal node when summaries are used; a larger index; ancestors are recomputed on every change.

### Advantages

Global and local questions are served by the same index.

### Limitations and risks

LLM ingestion cost, potentially unfaithful summaries, complex incremental updates.

### Open-source implementations

LlamaIndex `HierarchicalNodeParser`, the RAPTOR reference implementation, Docling `HierarchicalChunker` for the structural level.

### When to use it / when to avoid it

Use it for corpora of long, slowly changing documents; avoid it for sources that change constantly.

## Late chunking

### Definition

**The whole document** (or a long window) is encoded with a long-context embedding model, then chunked **after** the encoder: the embedding of a chunk is the mean of the token embeddings in its span, which have "seen" the whole document.

### Origin and publication

Günther et al., 2024 [@gunther2024].

### Problem addressed

A chunk encoded on its own loses its references to the rest of the document (pronouns, the product name mentioned earlier). Late chunking injects that context without any LLM call.

### How it works

1. Determine the chunk boundaries (with any strategy) as token positions.
2. Pass the whole document (within the model window) through the encoder and collect **all** token states.
3. For each chunk `[a, b)`, compute `e = mean(H[a:b])` (restricted *mean pooling*), then normalize.
4. For documents longer than the window, process them in large overlapping windows.

### Architecture

```mermaid
flowchart LR
    D["Whole document"] --> ENC["Long-context encoder"]
    ENC --> H["States of all tokens"]
    B["Chunk boundaries"] --> POOL["Mean pooling per span"]
    H --> POOL
    POOL --> E["One contextualized embedding per chunk"]
```
*Figure: Late chunking: chunk after the encoder.*

### Query walkthrough

Unchanged: the query is encoded normally and compared with the chunk embeddings.

### Algorithm

```python
# Assumed abstraction: encoder_token_states(text) -> (H: array[n_tokens, dim], offsets: list[(start_char, end_char)])
import numpy as np

def late_chunk(text, char_spans):
    H, offsets = encoder_token_states(text)
    out = []
    for (cs, ce) in char_spans:
        idx = [i for i, (s, e) in enumerate(offsets) if s >= cs and e <= ce]
        v = H[idx].mean(axis=0)
        out.append(v / np.linalg.norm(v))
    return out
```

### Cost and complexity

One encoder pass per document instead of one per chunk, but over a long sequence (quadratic attention cost); no LLM call; requires a model that supports mean pooling and a long context.

### Advantages

Global context at no query-time cost; compatible with any boundary strategy; the authors report retrieval gains on several BEIR datasets [@gunther2024].

### Limitations and risks

Limited to the encoder window; unusable with APIs that return only the pooled vector; the whole document must be re-encoded on every change.

### Open-source implementations

The authors' reference repository (jina-ai/late-chunking), Chonkie; can be implemented with sentence-transformers or transformers by collecting the token states.

### When to use it / when to avoid it

Use it for medium-length documents rich in coreferences; avoid it for code (prefer AST + headers) or very long documents.

## Contextual chunking and contextual retrieval

### Definition

Before indexing, an LLM writes a **short context** for each chunk that situates it within the document; this context is prepended to the chunk, and the enriched text is then indexed both densely (*contextual embeddings*) and with BM25 (*contextual BM25*).

### Origin and publication

Anthropic engineering blog post, 2024, "Introducing Contextual Retrieval" [@anthropic2024contextual]. It is a publication by engineers, not a peer-reviewed paper.

### Problem addressed

A chunk such as "Revenue grew by 3% over the quarter" states neither the company nor the quarter; neither the embedding nor BM25 can link it to the query.

### How it works

1. For each chunk, send the LLM the **full document** followed by the chunk, with an instruction along the lines of: "Here is the document; here is the chunk to situate; give a short, succinct context to situate this chunk within the document in order to improve its retrieval; answer only with this context" [@anthropic2024contextual].
2. Prepend the answer (on the order of a few dozen to about a hundred tokens, depending on the source) to the chunk.
3. Index the enriched text densely and with BM25, then fuse; reranking can follow.
4. **Prompt caching**: since the document is identical for all of its chunks, it is placed at the start of the prompt and cached; only the chunk and the instruction vary. This sharply reduces the cost of this step.

**Results reported by the source** [@anthropic2024contextual]: on their evaluation sets, the authors report a reduction in the top-20 retrieval failure rate of 35% with contextual embeddings alone, 49% when combining contextual embeddings and contextual BM25, and 67% when reranking is added; they estimate the cost of generating the contexts at about 1.02 dollars per million document tokens with prompt caching, using the model and pricing of the time.

### Architecture

```mermaid
flowchart LR
    D["Full document"] --> CACHE["Cached prefix"]
    CH["Chunk i"] --> PR["Prompt: document + chunk + instruction"]
    CACHE --> PR
    PR --> LLM["Lightweight LLM"]
    LLM --> CTX["Succinct context"]
    CTX --> CAT["Context + chunk"]
    CH --> CAT
    CAT --> EMB["Contextual embeddings"]
    CAT --> BM["Contextual BM25"]
```
*Figure: Per-chunk context generation and dual indexing.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant I as Indexer
    participant L as LLM
    participant E as Embeddings
    participant X as Hybrid index
    loop for each chunk of the document
        I->>L: cached document, chunk, instruction
        L-->>I: succinct context
        I->>E: encode context and chunk
        E-->>I: vector
        I->>X: upsert dense and BM25
    end
```
*Figure: Ingestion sequence with contextual retrieval; the user query follows the usual hybrid pipeline.*

### Algorithm

```python
# Assumed abstractions: llm(prompt, cache_prefix=None) -> str; embed; bm25_index; vec_index
CONTEXT_INSTR = ("Here is the chunk to situate within the document:\n<chunk>\n{chunk}\n</chunk>\n"
                 "Give a short, succinct context to situate this chunk within the document "
                 "in order to improve its retrieval. Answer only with this context.")

def contextualize_document(doc, chunks):
    prefix = f"<document>\n{doc.text}\n</document>"          # identical for all chunks: cached
    for c in chunks:
        ctx = llm(CONTEXT_INSTR.format(chunk=c.text), cache_prefix=prefix)
        enriched = ctx.strip() + "\n\n" + c.text
        vec_index.upsert(c.id, embed([enriched])[0], {**c.metadata, "context": ctx})
        bm25_index.upsert(c.id, enriched)
```

### Cost and complexity

One LLM call per chunk at ingestion, with a document-sized prompt (hence the value of the prefix cache; locally, the prefix cache of inference servers such as vLLM or SGLang [@kwon2023; @zheng2023] plays this role); no extra cost at query time apart from slightly longer chunks.

### Advantages

Large reported gains; compatible with any chunking strategy and with hybrid retrieval; the context is readable and can be stored as metadata.

### Limitations and risks

High ingestion cost and processing time on large corpora; documents longer than the LLM window; possibly hallucinated context; reindexing whenever the contextualization LLM changes; information leakage if a confidential document is sent to an external API (ruled out here: the LLM is local).

### Open-source implementations

The pattern is reproduced in LlamaIndex, LangChain, and Haystack examples; easy to implement with any local inference server that supports prefix caching.

### When to use it / when to avoid it

Use it for high-value, relatively stable corpora whose chunks are not self-contained (financial reports, contracts, internal documentation); avoid it for high-volume, low-value streams (logs).

## Context compression

### Definition

Reduce the retrieved context before generation: keep only the useful sentences (extractive), summarize it (abstractive), or remove uninformative tokens.

### Origin and publication

- **RECOMP** (Xu et al., 2023) [@xu2023]: extractive (sentence selection) and abstractive (summarization by a small model) compressors, trained for the task; compression can yield an empty result when the documents do not help (*selective augmentation*).
- **LongLLMLingua** (Jiang et al., 2023) [@jiang2023]: question-aware prompt compression, from coarse (documents) to fine (tokens), with document reordering and dynamic compression ratios, based on the perplexity computed by a small language model.

### Problem addressed

Reduce generation cost and latency, stay within the LLM window, and limit the distraction caused by irrelevant passages.

### How it works

1. **Extractive**: score each sentence against the question (cross-encoder or dedicated compressor), and keep the best ones in their original order.
2. **Abstractive**: a small model summarizes the passages with respect to the question.
3. **Token-level** (LongLLMLingua): estimate the importance of documents, then of tokens, conditioned on the question, and remove the least informative ones until the budget is met.

### Architecture

```mermaid
flowchart LR
    R["Reranked passages"] --> EX["Extractive: useful sentences"]
    R --> AB["Abstractive: targeted summary"]
    R --> TK["Token pruning"]
    EX --> BUD["Token budget"]
    AB --> BUD
    TK --> BUD
    BUD --> P["Compressed prompt"]
```
*Figure: Three families of context compression.*

### Query walkthrough

A local step between reranking and generation; one additional small-model call for the abstractive and token-level variants.

### Algorithm

```python
# Assumed abstractions: split_sentences; sentence_scorer(q, sents) -> list[float]; ntok
def extractive_compress(question, passages, budget=1500, min_score=0.0):
    cands = []
    for p_idx, p in enumerate(passages):
        for s_idx, s in enumerate(split_sentences(p.text)):
            cands.append((p_idx, s_idx, s))
    scores = sentence_scorer(question, [c[2] for c in cands])
    kept, used = [], 0
    for (p_idx, s_idx, s), sc in sorted(zip(cands, scores), key=lambda x: -x[1]):
        if sc < min_score or used + ntok(s) > budget: continue
        kept.append((p_idx, s_idx, s)); used += ntok(s)
    return [s for _, _, s in sorted(kept)]                 # original order; the list may be empty
```

### Cost and complexity

One more scoring or summarization model; savings on the number of generation tokens.

### Advantages

Shorter prompts and less noise; quality and cost gains reported by the respective authors [@xu2023; @jiang2023].

### Limitations and risks

Loss of nuance, less precise citations (an extracted sentence loses its surroundings), possibly unfaithful summaries.

### Open-source implementations

LLMLingua (Microsoft repository, includes LongLLMLingua), the RECOMP repository, LangChain `ContextualCompressionRetriever`, LlamaIndex `LongLLMLinguaPostprocessor`.

### When to use it / when to avoid it

Use it when the local LLM window is small or the passages are long; avoid it when exact citation is required.

## Context ordering and lost in the middle

### Definition

Choose the **order** in which passages are presented to the LLM.

### Origin and publication

Liu et al., 2023 [@liu2023]: on multi-document question-answering and key-value retrieval tasks, the models studied perform better when the relevant information is at the **beginning** or the **end** of the context, and degrade when it is in the middle (a U-shaped curve), according to the authors.

### Problem addressed

Prevent the best passage from being buried in the middle of a long context.

### How it works

1. Start from the list sorted by decreasing relevance.
2. Place passages alternately at the head and the tail, so that the most relevant ones sit at the ends and the least relevant ones in the center.
3. Better still, reduce the number of passages (reranking, threshold, compression).

### Architecture

```mermaid
flowchart LR
    L["Sorted list 1, 2, 3, 4, 5"] --> RO["Reorder toward the ends"]
    RO --> O["Order: 1, 3, 5, 4, 2"]
    O --> P["Prompt"]
```
*Figure: Place the most relevant passages at the ends of the context.*

### Query walkthrough

A local step right before prompt construction.

### Algorithm

```python
def reorder_extremes(ranked):
    """ranked: passages from most to least relevant -> most relevant at both ends."""
    head, tail = [], []
    for i, p in enumerate(ranked):
        (head if i % 2 == 0 else tail).append(p)
    return head + tail[::-1]

# reorder_extremes([1, 2, 3, 4, 5]) -> [1, 3, 5, 4, 2]
```

### Cost and complexity

Negligible.

### Advantages

Free, with no model.

### Limitations and risks

The effect depends on the model and the context length; it does not replace reducing the number of passages; logical order (chronological, document order) may matter more for some tasks.

### Open-source implementations

LangChain `LongContextReorder`, LlamaIndex `LongContextReorder`, Haystack `LostInTheMiddleRanker`.

### When to use it / when to avoid it

Use it as soon as the context holds more than a few passages; prefer document order for consecutive excerpts of the same text.

## Metadata to keep per chunk

Each chunk is a self-contained record. Metadata supports filtering (ACL, collection), citation, deduplication, and incremental indexing.

*Table: Minimum chunk metadata.*

| Field | Example | Use |
|---|---|---|
| `chunk_id` | hash of `source_id + offsets + version` | Stable identity, upsert |
| `source_id`, `uri` | path, URL, repository + commit | Citation, deletion by source |
| `page`, `bbox` | page 12, bounding box | PDF citation |
| `lines` | 120-164 | Code and log citation |
| `heading_path` | Guide > Installation > GPU | Context, filters, display |
| `content_hash` | SHA-256 of the normalized text | Change detection |
| `acl` | authorized groups | Query-time filtering |
| `mtime`, `indexed_at` | timestamps | Freshness, purge |
| `embed_model`, `chunker_version` | identifiers | Targeted reindexing |
| `lang`, `mime`, `kind` | fr, application/pdf, table | Routing, analyzer |
| `parent_id`, `prev_id`, `next_id` | identifiers | Parent-child, windows |

The ACL must be applied **inside** the index query (a filter during traversal), never only afterward, so as not to leak information or deplete the top-k (see the state of the art, section "Vector databases").

```mermaid
classDiagram
    class Source {
        source_id
        uri
        acl
        mtime
        content_hash
    }
    class Document {
        doc_id
        mime
        lang
    }
    class Chunk {
        chunk_id
        text
        heading_path
        page
        lines
        content_hash
        embed_model
        chunker_version
    }
    class VectorRecord {
        chunk_id
        dense
        sparse
    }
    Source "1" --> "*" Document
    Document "1" --> "*" Chunk
    Chunk "1" --> "1" VectorRecord
    Chunk --> Chunk : parent_id
```
*Figure: Source, document, chunk, and vector data model.*

## Incremental indexing

### Principles

1. **Fingerprints**: a hash of the source file decides whether to reprocess it; a per-chunk hash decides whether to re-encode (a modified file often changes only a few chunks).
2. **Stable identifiers**: derived from the source and the logical position (heading path, symbol), not from a counter, so that an upsert replaces instead of duplicating.
3. **Tombstones**: a source that is deleted or has become inaccessible is marked, then its chunks are deleted from **all** indexes (vector, lexical, docstore) in the same logical operation.
4. **Embedding model change**: the vectors are not comparable; build a new collection in parallel (*blue/green*), validate it by evaluation, then switch an alias. The `embed_model` and `chunker_version` fields make it possible to target the reindexing.
5. **Consistency**: an operation log (*outbox*) to replay an interrupted indexing run; idempotence of every step.

```mermaid
stateDiagram-v2
    [*] --> Detected
    Detected --> Unchanged : same hash
    Detected --> Modified : different hash
    Detected --> Deleted : source missing
    Modified --> Chunked
    Chunked --> Diff : compare chunk hashes
    Diff --> Upsert : new or modified chunks
    Diff --> Tombstone : vanished chunks
    Deleted --> Tombstone
    Upsert --> Indexed
    Tombstone --> Purge
    Purge --> Indexed
    Unchanged --> [*]
    Indexed --> [*]
```
*Figure: Lifecycle of a source in incremental indexing.*

```python
# Assumed abstractions: list_sources(); load_state(source_id) -> {file_hash, chunk_hashes}
#   chunk(source) -> [chunk]; sha256(text); upsert(chunks); delete(chunk_ids); save_state(...)
def sync():
    seen = set()
    for src in list_sources():
        seen.add(src.id)
        state = load_state(src.id)
        fh = sha256(src.read_bytes())
        if state and state.file_hash == fh:
            continue
        chunks = chunk(src)
        new = {c.id: sha256(c.text) for c in chunks}
        old = state.chunk_hashes if state else {}
        upsert([c for c in chunks if old.get(c.id) != new[c.id]])
        delete([cid for cid in old if cid not in new])          # tombstones
        save_state(src.id, fh, new)
    for sid in known_source_ids() - seen:                       # deleted sources
        delete(load_state(sid).chunk_hashes.keys()); drop_state(sid)
```

## Strategy by document type

*Table: Document type and recommended chunking strategy.*

| Type | Chunking | Enrichment | Key metadata | Note |
|---|---|---|---|---|
| Source code | AST by function / class | Path + symbol header | Repository, commit, lines, symbol | See the Code RAG chapter; BM25 is essential |
| Markdown, RST | By headings + recursive | Heading path | heading_path, anchor | Code blocks never split |
| Scientific PDF | Structure-aware (Docling) | Paper title, section, contextual retrieval | Page, bbox, section | Tables and captions kept separate |
| Spreadsheets, CSV | By row or block of rows | Repeated headers, sheet name | Sheet, range | Aggregate questions: SQL tool rather than RAG |
| Logs | By time window or event | Host, service, level | Timestamp, lines | BM25 first; no overlap |
| Audio transcripts | By speaker turn or semantic segment | Speaker, meeting title | Start and end timestamps | Timestamp = citation |
| Web pages, wiki | HTML structure | Page title, breadcrumb | URL, date | Strip menus and footers |

## Strategy summary

*Table: Comparison of chunking and assembly strategies.*

| Strategy | Nature | Ingestion cost | LLM at ingestion | Returned context | Source |
|---|---|---|---|---|---|
| Fixed-size | Chunking | Very low | No | Chunk | Pattern |
| Recursive | Chunking | Very low | No | Chunk | Pattern |
| Semantic | Chunking | Medium | No | Chunk | Pattern |
| Structure-aware | Chunking | Medium to high | No | Chunk + headings | [@auer2024] |
| Parent-child | Assembly | Low | No | Parent | [@langchain-parentdoc] |
| Sentence-window | Assembly | Medium | No | Window | [@llamaindex-sentencewindow] |
| Auto-merging | Assembly | Medium | No | Variable | [@llamaindex-sentencewindow] |
| Hierarchical | Indexing | High with summaries | Optional | Multi-level | [@sarthi2024] |
| Late chunking | Embedding | Medium | No | Chunk | [@gunther2024] |
| Contextual retrieval | Enrichment | High | Yes | Chunk + context | [@anthropic2024contextual] |

**Default recommendation of this document** (to be validated by evaluation): structure-aware (Docling) or AST chunking depending on the type, a medium target size in encoder tokens, the heading path as a prefix, parent-child for assembly, contextual retrieval enabled for high-value collections, then reranking and ordering toward the ends.
