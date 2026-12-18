# Multimodal RAG

An enterprise corpus is almost never pure text. It contains scanned PDFs, slide decks whose information lives in diagrams, spreadsheets, drawings, screenshots, meeting recordings, and training videos. A pipeline that extracts only the text layer loses a significant share of the information, and all of it for a scan with no text layer.

This chapter presents the **multimodal RAG** families, which retrieve from and generate over non-text content. Two strategies compete:

1. **Convert everything to text** (OCR, layout analysis, image captions, audio transcription), then apply a conventional text RAG. This is simple and compatible with existing tooling, but every conversion **loses** information and **propagates** its errors.
2. **Retrieve in the native modality**: page-image embeddings (ColPali, VisRAG), joint image-text embeddings, video representations. Visual information is preserved, but this requires vision models, GPUs, and more storage.

The project's tooling choices (Docling as the pivot format, Tesseract as the default OCR engine, Marker and Surya excluded because of their model-weight licenses, a "Multimodal" profile for ColPali) are documented in the state of the art (`docs/research/01-STATE_OF_THE_ART.md`, sections on document parsing and on specialized indexing methods). This chapter explains the **mechanisms** without repeating those decisions.

```mermaid
flowchart TB
    MM["Multimodal RAG"] --> T["Conversion to text"]
    MM --> N["Retrieval in the native modality"]
    T --> T1["OCR-based RAG"]
    T --> T2["Document Layout RAG"]
    T --> T3["Tables: serialization"]
    T --> T4["Image RAG via captions"]
    T --> T5["Audio RAG (transcription)"]
    N --> N1["Visual RAG: ColPali, ColQwen"]
    N --> N2["VisRAG"]
    N --> N3["Image RAG via joint embeddings"]
    N --> N4["Video RAG"]
```
*Figure: the two main multimodal RAG strategies and the techniques covered in this chapter.*

## Multimodal RAG: overview

### Definition

**Multimodal RAG** refers to any retrieval-augmented generation system whose **query**, **corpus**, or **answer** includes at least one modality other than text: image, rendered document page, table, audio, or video.

### Origin and publication

There is no single founding publication: the family brings together work from multimodal information retrieval, vision-language models (VLMs), and RAG. The survey by Abootorabi et al., "Ask in Any Modality," provides an overview: datasets, metrics, retrieval, fusion, augmentation, and generation strategies, as well as training directions [@abootorabi2025].

### Problem addressed

- Make content **without a usable text layer** searchable (scans, photos, audio).
- Preserve information **carried by the layout** (tables, charts, diagrams, the position of a value in a form).
- Provide **verifiable citations** in the original modality: page and region, audio timestamp, video shot.

### How it works

Every multimodal pipeline breaks down along the axes of the survey [@abootorabi2025]:

1. **Representation**: each corpus item is either converted to text, encoded by an encoder for its modality, or both (hybrid representation).
2. **Retrieval space**:
   - **unified space**: text and images in the same space (joint encoders, VLMs), which allows a single search;
   - **separate spaces**: one index per modality, with rank fusion (for example RRF [@cormack2009]).
3. **Fusion and reranking**: text or multimodal rerankers.
4. **Generation**: by a text LLM (if everything was converted to text) or by a **VLM** that receives the retrieved images or pages directly.
5. **Citation**: each fragment keeps its **provenance** (file, page, bbox, timestamp).

### Architecture

```mermaid
flowchart LR
    SRC["Sources: PDF, images, audio, video"] --> ROUTE{"Routing by MIME type"}
    ROUTE --> PDF["Layout parsing + OCR"]
    ROUTE --> IMG["Caption or image encoder"]
    ROUTE --> AUD["Timestamped ASR"]
    ROUTE --> VID["Frame sampling + ASR"]
    PDF --> TXT[("Text and hybrid index")]
    PDF --> VIS[("Multi-vector visual index")]
    IMG --> TXT
    IMG --> VIS
    AUD --> TXT
    VID --> TXT
    VID --> VIS
    Q["Query"] --> TXT
    Q --> VIS
    TXT --> FUS["RRF fusion + reranking"]
    VIS --> FUS
    FUS --> GEN["LLM or VLM"]
    GEN --> ANS["Answer + provenance"]
```
*Figure: reference architecture of a multimodal RAG with separate text and visual indexes.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant T as Text index
    participant V as Visual index
    participant R as Reranker
    participant G as VLM
    U->>O: Question
    par Text retrieval
        O->>T: Hybrid query
        T-->>O: Chunks + provenance
    and Visual retrieval
        O->>V: Encoded query (late interaction)
        V-->>O: Candidate pages
    end
    O->>O: RRF fusion
    O->>R: Fused candidates
    R-->>O: Top-k
    O->>G: Question + chunks + page images
    G-->>O: Answer citing page and region
    O-->>U: Answer + links to sources
```
*Figure: a query in a dual-index multimodal RAG.*

### Algorithm

```python
# Abstractions: text_search(q, k) -> [hit] ; visual_search(q, k) -> [page_hit]
#   rrf(*rankings, k=60) -> [hit] ; rerank(q, hits) -> [hit]
#   vlm(question, texts, images) -> str ; load_page_image(hit) -> image

def multimodal_answer(question, k=20, top=5):
    text_hits = text_search(question, k)
    page_hits = visual_search(question, k)
    fused = rerank(question, rrf(text_hits, page_hits))[:top]
    texts = [h.text for h in fused if h.kind == "text"]
    images = [load_page_image(h) for h in fused if h.kind == "page"]
    answer = vlm(question, texts, images)
    return answer, [h.provenance for h in fused]  # file, page, bbox
```

### Cost and complexity

Cost depends on the modalities: OCR and layout analysis on CPU or GPU at ingestion; visual encoders on GPU; bulky multi-vector storage; VLM generation that is more expensive in tokens (a page image amounts to many visual tokens). The table in the "Comparing document pipelines" section gives a qualitative view of these differences.

### Advantages

- Real coverage of the enterprise corpus.
- Precise citations into the original document.
- Ability to answer questions about charts and diagrams.

### Limitations and risks

- Operational complexity (several models, several indexes).
- Harder evaluation: few annotated internal test sets.
- **Security**: binary files are attack vectors (parsers, decompression bombs). Parsing must run in a sandbox with resource limits. Images can contain **prompt injections** that are invisible to the eye but read by OCR or a VLM.

### Open-source implementations

Docling, ColPali and byaldi, RAGFlow (DeepDoc), Kotaemon, LlamaIndex (multimodal readers), Haystack (converters). Details and licenses are in the project's state of the art.

### When to use it / when to avoid it

**Use it** as soon as the corpus contains scans, slide decks, diagrams, or audio that carry information. **Avoid it** (or limit it to text conversion) if the corpus is natively textual (Markdown, code, HTML), where it adds cost without benefit.

## OCR-based RAG

### Definition

**OCR-based RAG** converts images (scans, photos, PDFs without a text layer) to text through **optical character recognition** (OCR), then applies a standard text RAG to the resulting text.

### Origin and publication

**No founding publication**: this is the historical engineering pipeline, the direct combination of an OCR engine and a text RAG. The ColPali paper uses it as a *baseline* [@faysse2024].

### Problem addressed

Make documents with no extractable text searchable: digitized archives, scanned invoices, photos of whiteboards, "image-only" PDFs.

### How it works

1. **Detection**: does the PDF have a usable text layer? Heuristic: ratio of characters extracted per page, proportion of non-printable characters. If yes, extract the text directly. If not, or when in doubt, fall back to OCR.
2. **Rasterization**: each page is rendered as an image at a resolution sufficient for OCR.
3. **Preprocessing**: *deskew*, binarization, denoising, orientation detection.
4. **OCR**: line detection, then recognition. The output is text with **bounding boxes** and **confidence scores** per word or per line (for example, Tesseract's hOCR or TSV output).
5. **Reconstruction**: ordering of lines, then paragraphs. Without layout analysis, multiple columns are often interleaved.
6. **Post-processing**: optional spelling correction, Unicode normalization, removal of repeated headers and footers.
7. **Chunking + embeddings** as for native text, keeping `page` and `bbox` as metadata.

**Error propagation.** Each step adds noise that propagates downstream:

- a misrecognized character (`0`/`O`, `1`/`l`, lost accents) breaks BM25 lexical matching on identifiers and references;
- interleaved columns produce incoherent chunks that degrade the embeddings;
- a table flattened row by row loses the association between values and headers;
- the LLM receives noisy text and may **invent a plausible correction**.

Mitigations: keep the **OCR confidence** as metadata and penalize unreliable chunks; also index character n-grams to tolerate errors; display the source page image in the citation so the user can verify.

### Architecture

```mermaid
flowchart LR
    F["PDF or image"] --> D{"Usable text layer?"}
    D -->|"yes"| EX["Direct extraction"]
    D -->|"no"| RA["Rasterization"]
    RA --> PRE["Preprocessing (deskew, binarization)"]
    PRE --> OCR["OCR: text + bbox + confidence"]
    OCR --> REC["Line and paragraph reconstruction"]
    EX --> CH["Chunking"]
    REC --> CH
    CH --> EMB["Embeddings + BM25"]
    EMB --> IDX[("Index with page, bbox, confidence")]
```
*Figure: OCR-based RAG pipeline; errors from each step propagate to the index.*

### Query walkthrough

Identical to a text RAG (see the chapter "Core Paradigms: Naive, Advanced, and Modular RAG"). Only the citation display differs: it shows the page image and the `bbox` region.

### Algorithm

```python
# Abstractions: has_text_layer(pdf, page) -> bool ; extract_text(pdf, page) -> str
#   rasterize(pdf, page, dpi) -> image ; preprocess(image) -> image
#   ocr(image, langs) -> [Word(text, bbox, conf)] ; group_lines(words) -> [Line]
#   chunk(lines, size) -> [Chunk]

def ingest_page(pdf, page, langs=("fra", "eng"), min_conf=60):
    if has_text_layer(pdf, page):
        return chunk_text(extract_text(pdf, page), page=page)
    words = ocr(preprocess(rasterize(pdf, page, dpi=300)), langs)
    lines = group_lines(words)
    chunks = chunk(lines, size=512)
    for c in chunks:
        c.meta.update(page=page, bbox=c.union_bbox(),
                      ocr_conf=c.mean_conf(),
                      low_quality=c.mean_conf() < min_conf)
    return chunks
```

### Cost and complexity

CPU OCR takes on the order of a second per page for a classic engine, and runs faster on GPU for neural engines (an indicative order of magnitude that depends heavily on hardware and resolution). Storage is the same as for a text RAG. There is no additional cost at query time.

### Advantages

- Simple, mature, CPU-based, with no GPU dependency.
- Compatible with the entire text pipeline (BM25, embeddings, rerankers).

### Limitations and risks

- Loss of structure (columns, tables, forms) and of all graphical information.
- Quality varies widely with the scan, the language, and handwriting.
- Silent errors: to the pipeline, bad OCR text looks like normal text.

### Open-source implementations

Tesseract, PaddleOCR, EasyOCR, RapidOCR, docTR, OCRmyPDF (adds a text layer to PDFs). See the state of the art for licenses and exclusions.

### When to use it / when to avoid it

**Use it** as the foundation for predominantly textual scans. **Avoid using it alone** for documents with rich layouts: prefer Document Layout RAG, which includes OCR as a substep.

## Document Layout RAG

### Definition

**Document Layout RAG** adds **layout analysis** to extraction: detection of regions (title, paragraph, list, table, figure, caption, formula, header, footer), **reading order**, recognition of **table structure**, and then production of a structured document in which each element carries its **provenance** (page, bbox).

### Origin and publication

Document analysis (*Document AI*) is a long-established field. For RAG, the most widely used open reference is **Docling** (IBM Research), described in the *Docling Technical Report* by Auer et al. [@auer2024]. The report describes a pipeline that combines a layout analysis model, a table structure recognition model (TableFormer), and optional OCR, with a unified output format [@auer2024].

### Problem addressed

Text extracted "flat" from a PDF mixes columns, headers, and notes. It flattens tables and ignores figures. Blind chunking cuts through the middle of a section or a table. Layout analysis produces **semantically coherent** chunks and **localized** citations.

### How it works

1. **Page rendering** (and extraction of native text cells when they exist).
2. **Layout analysis**: an object detector trained on annotated pages predicts typed regions with their bboxes [@auer2024].
3. **Reading order**: regions are ordered (columns, main flow, notes, captions attached to their figure or table).
4. **Targeted OCR**: only on regions without native text (scans, images that contain text).
5. **Table structure**: a dedicated model reconstructs rows, columns, merged cells, and headers [@auer2024].
6. **Figures**: image extraction, caption attachment, and optionally description by a VLM or classification (chart, diagram, photo).
7. **Structured document**: a headings → sections → elements hierarchy. Each element keeps `page`, `bbox`, and its type.
8. **Structural chunking**: splitting along the hierarchy (one section, or one whole table, per chunk), with the **heading path** as a prefix, and merging or splitting according to a token limit. This is the role of Docling's hierarchical and hybrid chunkers.

### Architecture

```mermaid
flowchart TB
    P["PDF pages or images"] --> R["Rendering + native text cells"]
    R --> L["Layout model: typed regions + bbox"]
    L --> RO["Reading order"]
    L --> OCR["Targeted OCR (regions without text)"]
    L --> TS["Table structure"]
    L --> FG["Figures + captions"]
    RO --> DOC["Structured document with provenance"]
    OCR --> DOC
    TS --> DOC
    FG --> DOC
    DOC --> HC["Hierarchical chunking"]
    DOC --> TB["Serialized tables"]
    DOC --> FD["Figure descriptions (optional VLM)"]
    HC --> IDX[("Index: text + page + bbox + heading path")]
    TB --> IDX
    FD --> IDX
```
*Figure: Document Layout RAG pipeline (Docling-style architecture).*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant I as Index
    participant L as LLM
    participant V as Viewer
    U->>O: Question
    O->>I: Hybrid search
    I-->>O: Chunks with page, bbox, heading path
    O->>L: Question + chunks prefixed by their section
    L-->>O: Answer with chunk identifiers
    O-->>U: Answer + citations
    U->>V: Click on a citation
    V-->>U: Rendered page, bbox region highlighted
```
*Figure: bbox provenance makes it possible to highlight the source region on the page.*

### Algorithm

```python
# Abstractions: convert(path) -> StructuredDoc (layout, order, tables, provenance)
#   iter_sections(doc) -> [(heading_path, [element])] ; count_tokens(text) -> int
#   serialize_table(table, mode) -> str ; describe_figure(image) -> str (VLM, optional)

def layout_chunks(path, max_tokens=512, figures_vlm=False):
    doc = convert(path)
    for heading_path, elements in iter_sections(doc):
        prefix = " > ".join(heading_path)
        buffer, prov = [], []
        for el in elements:
            if el.kind == "table":
                yield Chunk(prefix + "\n" + serialize_table(el, mode="markdown"),
                            prov=[el.prov], kind="table")
                continue
            if el.kind == "figure":
                text = el.caption + (("\n" + describe_figure(el.image)) if figures_vlm else "")
                yield Chunk(prefix + "\n" + text, prov=[el.prov], kind="figure")
                continue
            if count_tokens("\n".join(buffer + [el.text])) > max_tokens and buffer:
                yield Chunk(prefix + "\n" + "\n".join(buffer), prov=prov)
                buffer, prov = [], []
            buffer.append(el.text); prov.append(el.prov)   # prov = (page, bbox)
        if buffer:
            yield Chunk(prefix + "\n" + "\n".join(buffer), prov=prov)
```

### Cost and complexity

Layout and table models run on CPU, and faster on GPU. Ingestion is slower than raw extraction, but it happens only once per document. Storage is slightly higher (provenance metadata). There is no additional cost at query time. Figure description by a VLM is the most expensive item and should be enabled selectively.

### Advantages

- Coherent chunks, preserved tables, highlightable citations.
- A single pivot format for PDF, DOCX, PPTX, HTML, and images.
- Remains compatible with a standard text RAG.

### Limitations and risks

- Layout errors (mistyped regions, wrong reading order on unusual layouts) are not visible downstream.
- Purely graphical information (curves, diagrams) is accessible only through a text description, and therefore lossily.
- Lower ingestion throughput than raw extraction.

### Open-source implementations

Docling [@auer2024], PP-Structure (PaddleOCR), DeepDoc (RAGFlow), Unstructured (partitioning), LayoutParser. See the state of the art for licenses (Marker and Surya excluded by default).

### When to use it / when to avoid it

**Use it as the default** for any corpus of office documents and PDFs. **Avoid it** for plain text or Markdown (unnecessary), and complement it with Visual RAG when the information is mostly graphical.

## Tables in documents

### Definition

**Tables** pose a specific problem: their meaning depends on the association between each cell and its **row and column headers**. Once extracted (see Document Layout RAG), a table must be **serialized** to text for encoding and generation, or stored in structured form so it can be queried.

### Origin and publication

These are **engineering patterns** with no single founding publication in the RAG context. Table structure recognition is documented by Docling [@auer2024].

### Problem addressed

A table flattened row by row ("2023 12.4 15.1 2024 13.0") loses its headers. The embedding no longer captures the meaning, and the LLM can no longer associate a value with its column. Large tables also exceed the size of a chunk.

### How it works

Four serialization strategies, often combined:

1. **Markdown**: `| Year | Revenue | Margin |`. Compact and well understood by LLMs, but unable to represent merged cells. Headers disappear if the table is split without repeating them.
2. **HTML**: `<table><tr><th rowspan=2>…`. Preserves merges (`rowspan`, `colspan`) and multi-level headers, at the cost of many more tokens.
3. **Row-wise "key: value" linearization**: each row becomes a self-contained sentence, for example `Year: 2024 ; Revenue: 13.0 ; Margin: 8%`, with the table title as a prefix. Each row can form its own chunk without depending on the header. This is the most robust strategy for **row-level** retrieval.
4. **Table summary**: an LLM writes a summary (purpose of the table, columns, trends, extremes). The **summary is indexed** for retrieval, and the **full table is returned** (Markdown or HTML) to the generator. This is the "small to retrieve, large to read" pattern, analogous to the Parent Document Retriever [@langchain-parentdoc].

For **large tables**: split into blocks of rows, **repeating the header** in each block. For numeric tables queried through aggregates (sums, averages), you can also load the table into a SQL database and let the LLM generate a query (*text-to-SQL*), which turns it into relational retrieval (see the chapter "Hierarchical and Structured RAG").

*Table: table serialization strategies.*

| Strategy | Tokens | Merged cells | Row-level retrieval | LLM readability |
|---|---|---|---|---|
| Markdown | Low | No | Medium | Good |
| HTML | High | Yes | Medium | Good |
| "Key: value" row | Medium | Flattened | Excellent | Good |
| Summary + parent table | Low at index time | Depends on parent | Low | Excellent |
| SQL table | None at index time | No | Exact | Via SQL |

### Architecture

```mermaid
flowchart LR
    T["Structured table"] --> MD["Markdown"]
    T --> HT["HTML"]
    T --> KV["Key: value rows"]
    T --> SM["LLM summary"]
    T --> SQ["SQL table"]
    MD --> IDX[("Retrieval index")]
    KV --> IDX
    SM --> IDX
    IDX -->|"chunk found"| PAR["Full parent table"]
    PAR --> LLM["Generator LLM"]
    SQ -->|"text-to-SQL"| LLM
```
*Figure: table serializations and the "small to retrieve, large to read" path.*

### Query walkthrough

Same as the Parent Document Retriever: a row or a summary is found, then the full table is retrieved. No specific sequence.

### Algorithm

```python
# Abstractions: table.title, table.headers -> [str], table.rows -> [[str]]
#   llm(prompt) -> str ; to_markdown(table) -> str

def serialize_rows(table):
    for i, row in enumerate(table.rows):
        pairs = " ; ".join(f"{h}: {v}" for h, v in zip(table.headers, row))
        yield Chunk(f"{table.title} — {pairs}", parent=table.id, row=i)

def markdown_blocks(table, rows_per_block=30):
    header = "| " + " | ".join(table.headers) + " |\n|" + "---|" * len(table.headers)
    for start in range(0, len(table.rows), rows_per_block):
        body = "\n".join("| " + " | ".join(r) + " |"
                         for r in table.rows[start:start + rows_per_block])
        yield Chunk(f"{table.title}\n{header}\n{body}", parent=table.id)  # repeated header

def summary_chunk(table):
    return Chunk(llm(TABLE_SUMMARY_PROMPT.format(md=to_markdown(table))),
                 parent=table.id, kind="table_summary")
```

### Cost and complexity

Deterministic serializations: negligible cost. Summary: one LLM call per table. Choosing HTML can multiply the size of the context sent to the LLM.

### Advantages

Significant gains on financial, technical, and regulatory corpora, where key information is tabular.

### Limitations and risks

Badly extracted tables (shifted cells): serialization propagates the error. Tables rendered as images: these require Visual RAG or a VLM.

### Open-source implementations

Docling's Markdown, HTML, and DataFrame export [@auer2024], pandas for conversions, DuckDB or SQLite for the text-to-SQL path.

### When to use it / when to avoid it

**Always** handle tables separately when the corpus contains them. Choose "key: value" rows for point lookups, and summary + parent for analytical questions.

## Visual RAG: ColPali, ColQwen, and VisRAG

### Definition

**Visual RAG** (or *vision-native* retrieval) encodes **page images directly** with a vision-language model, **without OCR or layout analysis**, and searches that space from a text query. Generation can then be performed by a VLM that reads the retrieved pages.

### Origin and publication

- **ColPali**: Faysse et al., "ColPali: Efficient Document Retrieval with Vision Language Models," 2024 [@faysse2024]. The paper also introduces the **ViDoRe** benchmark (*Visual Document Retrieval*). ColPali builds on the PaliGemma VLM and on ColBERT's late-interaction mechanism [@khattab2020].
- **ColQwen**: a variant of the same method on the Qwen2-VL VLM, published by the vidore team (ColQwen2) [@colqwen2024]. Qwen2-VL accepts dynamic resolutions: the number of patches depends on the image size.
- **VisRAG**: Yu et al., "VisRAG: Vision-based Retrieval-augmented Generation on Multi-modality Documents," 2024 [@yu2024]. It proposes a complete pipeline, retrieval (**VisRAG-Ret**) and generation (**VisRAG-Gen**), built on VLMs.

### Problem addressed

OCR and layout pipelines are **slow, brittle, and lose visual information** (charts, diagrams, formatting). The ColPali authors show that directly encoding the page image can be both **simpler** and **more effective** for retrieval on visually rich documents. They report better results than text-extraction-based pipelines on ViDoRe, as well as faster indexing [@faysse2024]. The VisRAG authors also report end-to-end gains over an extraction-based text RAG [@yu2024].

### How it works

**ColPali, indexing** [@faysse2024]:

1. Each page is rendered as an image.
2. The VLM's vision encoder splits the image into **patches**. Each patch yields an embedding, which the VLM's language model then contextualizes.
3. A linear projection reduces each output embedding to a **low dimension** (128 in the paper). The result is **one vector per patch**: a page becomes a **matrix** of several hundred to about a thousand vectors, not a single vector.

**ColPali, late-interaction retrieval (MaxSim)** [@khattab2020; @faysse2024]:

1. The text query is encoded as **one vector per token** (*q₁…qₙ*).
2. For each page *d* with patches *d₁…dₘ*: `score(q, d) = Σᵢ maxⱼ ⟨qᵢ, dⱼ⟩`. Each query token looks for its best-matching patch, and the maxima are summed.
3. Pages are sorted by score.

This computation is exact but expensive on a large corpus. In practice, it runs in two stages: preselection through an approximate multi-vector index (or one mean vector per page), then exact MaxSim recomputation on the candidates. ColBERTv2 proposed compression techniques for text multi-vector indexes [@santhanam2021]; applying them to visual patches is an engineering practice (source needed).

**VisRAG** [@yu2024]:

- **VisRAG-Ret**: a VLM used as a **dual encoder** produces **a single vector** per page and per query, through a position-weighted mean of the hidden states. Retrieval is a conventional ANN search, which makes storage much lighter than multi-vector.
- **VisRAG-Gen**: the retrieved pages are passed **as images** to the generator VLM. The authors study several ways to handle multiple pages: image concatenation, weighted selection of per-page answers, or a VLM that accepts multiple images [@yu2024].

**Storage cost (illustrative calculation).** Assumption: about 1,000 vectors of dimension 128 per page, stored in 16 bits. That gives 1,000 × 128 × 2 bytes ≈ 256 KB per page, or about 256 GB for one million pages, before compression. A dense text embedding of dimension 1,024 in 32 bits takes 4 KB per chunk. The gap is about **two orders of magnitude**, which justifies quantization (binarization, reducing the number of vectors) or single-vector approaches such as VisRAG-Ret.

### Architecture

```mermaid
flowchart TB
    PG["PDF page"] --> IMG["Page image"]
    IMG --> VE["Vision encoder: patches"]
    VE --> LM["VLM language model"]
    LM --> PR["128-dim projection"]
    PR --> MV[("Multi-vector index: N vectors per page")]
    Q["Text query"] --> QE["Encoder: one vector per token"]
    QE --> PRE["Approximate preselection"]
    MV --> PRE
    PRE --> MS["Exact MaxSim on candidates"]
    MS --> TOP["Top-k pages"]
    TOP --> VLM["Generator VLM"]
    VLM --> A["Answer citing the pages"]
```
*Figure: ColPali-style Visual RAG — multi-vector patch embeddings and MaxSim late interaction.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant E as ColPali encoder
    participant I as Multi-vector index
    participant S as Image storage
    participant G as VLM
    U->>O: Text question
    O->>E: Encode the query
    E-->>O: Per-token vectors
    O->>I: Approximate preselection
    I-->>O: Candidate pages
    O->>I: Exact MaxSim on candidates
    I-->>O: Sorted top-k pages
    O->>S: Load the page images
    S-->>O: Images
    O->>G: Question + page images
    G-->>O: Answer
    O-->>U: Answer + page numbers
```
*Figure: end-to-end Visual RAG query, from multi-vector retrieval to VLM generation.*

### Algorithm

```python
# Abstractions: render(pdf, page) -> image
#   encode_page(image) -> matrix [m, 128] ; encode_query(text) -> matrix [n, 128]
#   ann_candidates(query_vecs, k) -> [page_id] (approximate multi-vector index)
#   vlm(question, images) -> str ; dot(a, b) -> float

def maxsim(query_vecs, page_vecs):
    return sum(max(dot(q, d) for d in page_vecs) for q in query_vecs)

def index_pages(pdfs, store):
    for pdf in pdfs:
        for p in range(pdf.n_pages):
            image = render(pdf, p)
            store.put(page_id=(pdf.id, p), vectors=encode_page(image), image=image)

def visual_rag(question, store, k_candidates=100, k=4):
    qv = encode_query(question)
    cands = ann_candidates(qv, k_candidates)
    ranked = sorted(cands, key=lambda pid: maxsim(qv, store.vectors(pid)), reverse=True)
    pages = ranked[:k]
    return vlm(question, [store.image(pid) for pid in pages]), pages
```

### Cost and complexity

- **Indexing**: one VLM pass per page, **GPU recommended**. According to the ColPali authors, this is often faster than a full OCR + layout pipeline [@faysse2024].
- **Storage**: bulky multi-vector storage (see the calculation above). Single-vector (VisRAG-Ret) stays light.
- **Query**: query encoding (GPU, or slow on CPU), MaxSim proportional to (number of candidates × *n* × *m*), then VLM generation that is expensive in visual tokens.

### Advantages

- No OCR or layout step: a short pipeline that is robust to complex layouts.
- Exploits graphical information (charts, diagrams, logos, formatting).
- Patch-token similarity maps provide a form of **interpretability**: which regions were matched [@faysse2024].

### Limitations and risks

- **Licenses**: model weights depend on the license of the base VLM, which must be checked for each variant (see the state of the art).
- Storage and GPU.
- Citation at the **page** level rather than the passage level, unless the patch maps are exploited.
- No exact lexical matching (references, serial numbers): combine with a hybrid text index.
- Generator VLMs can misread small print on a full page.

### Open-source implementations

`colpali-engine` (vidore), byaldi (simplified wrapper), the official VisRAG repository, vector databases with multi-vector support (Qdrant, Vespa, Milvus depending on the version), RAGatouille for text multi-vector retrieval.

### When to use it / when to avoid it

**Use it** for visually rich documents (slide decks, annual reports, technical data sheets with diagrams, forms) and as a complement to a text index. **Avoid it** for massive text corpora with no visual information, or without a GPU.

## Image RAG

### Definition

**Image RAG** retrieves **images** (photos, diagrams, screenshots) relevant to a text or visual query and uses them for generation.

### Origin and publication

There is no single founding publication for the RAG pattern. It relies on two families of techniques covered by the multimodal survey [@abootorabi2025]: **captioning** by a VLM, and contrastively trained two-tower **joint image-text encoders**, of which CLIP is the best-known example [@radford2021].

### Problem addressed

The images in a corpus (equipment photos, architecture diagrams, error screenshots) are invisible to a text RAG.

### How it works

**Approach 1, captions**:

1. A VLM describes each image (description, visible text, objects, image type).
2. The caption is indexed as text (BM25 + dense).
3. At query time, the caption is retrieved, and the image is returned with its caption.

**Approach 2, joint embeddings**:

1. A **dual encoder** consists of an image encoder and a text encoder. It is trained contrastively on image-caption pairs so that an image and its descriptive text have nearby vectors in a **shared space**.
2. Each image is encoded once into a vector.
3. The text query is encoded by the text encoder. Retrieval is a conventional ANN search (cosine similarity).
4. An image can also serve as the query (image → image or image → text retrieval).

*Table: captions vs. joint embeddings.*

| Criterion | Captions (VLM) | Joint embeddings |
|---|---|---|
| Indexing cost | High (generation) | Low (one encoding) |
| Fine details, text in the image | Good if the VLM describes them | Poor |
| Query by image | No | Yes |
| BM25 compatibility | Yes | No |
| Explainability | Readable caption | Opaque score |

### Architecture

```mermaid
flowchart LR
    IM["Corpus images"] --> CAP["VLM: caption"]
    IM --> IE["Image encoder"]
    CAP --> TI[("Text index")]
    IE --> VI[("Shared vector index")]
    Q["Text query"] --> TE["Text encoder"]
    TE --> VI
    Q --> TI
    VI --> F["RRF fusion"]
    TI --> F
    F --> G["VLM: answer with images"]
```
*Figure: Image RAG combining indexed captions and joint image-text embeddings.*

### Query walkthrough

Parallel retrieval over the caption text index and the shared vector index, followed by fusion and generation: the same sequence as in the multimodal overview.

### Algorithm

```python
# Abstractions: vlm_caption(image) -> str ; image_encoder(image) -> vector
#   text_encoder(text) -> vector ; ann(index, vec, k) -> [hit] ; bm25(index, q, k) -> [hit]
#   rrf(*rankings) -> [hit]

def index_image(img, text_index, vec_index):
    text_index.add(img.id, vlm_caption(img))
    vec_index.add(img.id, image_encoder(img))

def image_search(query, text_index, vec_index, k=10):
    return rrf(bm25(text_index, query, k), ann(vec_index, text_encoder(query), k))[:k]
```

### Cost and complexity

Captions: one VLM call per image (GPU). Joint embeddings: one lightweight encoding per image. Query: text encoding and ANN, which are inexpensive.

### Advantages

Makes images findable. Joint embeddings enable search by image.

### Limitations and risks

Joint encoders capture text in the image and technical details poorly. VLM captions can hallucinate elements that are not there. Image rights and confidentiality (faces, personal data) must be respected.

### Open-source implementations

Open implementations of joint encoders (OpenCLIP, SigLIP), local VLMs served through vLLM or llama.cpp, standard vector databases.

### When to use it / when to avoid it

**Use it** when images carry the information (maintenance, support, design). **Avoid it** for decorative images: filter them out at ingestion.

## Audio RAG

### Definition

**Audio RAG** makes recordings (meetings, calls, podcasts, training sessions) searchable by **transcribing** them with **timestamped** automatic speech recognition (ASR), then applying a text RAG. Citations point to **time segments**.

### Origin and publication

**No founding publication has been identified** for this pattern: it is an engineering composition of ASR and text RAG. Open ASR models such as Whisper [@radford2022] made it common. The multimodal survey also covers approaches in which audio is encoded directly [@abootorabi2025].

### Problem addressed

Spoken information is inaccessible to search, and replaying a recording to find a passage is expensive.

### How it works

1. **Normalization**: conversion to mono, resampling, voice activity detection (VAD) to skip silences.
2. **ASR**: transcription with **timestamps** per segment, or even per word, plus language detection.
3. **Diarization (optional)**: assignment of each segment to a speaker ("Speaker 1," "Speaker 2"), followed by naming, either manually or from metadata. This enables questions such as "what did X say about Y?"
4. **Temporal chunking**: segments are grouped into windows (for example, 30 to 90 seconds, or by change of speaker or topic), with overlap. Each chunk keeps `start`, `end`, `speaker`, and `source`.
5. **Indexing**: standard hybrid indexing.
6. **Citation**: the answer points to `file@hh:mm:ss`, with a player that seeks to the right moment.

Typical errors: proper nouns and jargon are mistranscribed, which degrades BM25. Mitigations: an ASR vocabulary or initial prompt that contains the jargon, and post hoc corrections.

### Architecture

```mermaid
flowchart LR
    A["Audio or video file"] --> N["Normalization + VAD"]
    N --> ASR["Timestamped ASR"]
    N --> DIA["Diarization (optional)"]
    ASR --> AL["Segment and speaker alignment"]
    DIA --> AL
    AL --> CH["Temporal chunks: start, end, speaker"]
    CH --> IDX[("Hybrid index")]
    IDX --> LLM["LLM"]
    LLM --> CIT["Answer + timestamped links"]
```
*Figure: Audio RAG through timestamped transcription, with optional diarization.*

### Query walkthrough

Identical to a text RAG. The citation is a timestamp, and the client opens the player at the `start` time.

### Algorithm

```python
# Abstractions: vad(audio) -> [interval] ; asr(audio, intervals) -> [Seg(text, start, end)]
#   diarize(audio) -> [Turn(speaker, start, end)] ; overlap(a, b) -> float

def audio_chunks(audio, window_s=60, overlap_s=10, with_speakers=False):
    segs = asr(audio, vad(audio))
    if with_speakers:
        turns = diarize(audio)
        for s in segs:
            s.speaker = max(turns, key=lambda t: overlap(s, t)).speaker
    t, end = 0.0, segs[-1].end if segs else 0.0
    while t < end:
        part = [s for s in segs if s.start < t + window_s and s.end > t]
        if part:
            yield Chunk(text=" ".join(f"[{s.speaker}] {s.text}" if with_speakers else s.text
                                      for s in part),
                        start=part[0].start, end=part[-1].end, source=audio.id)
        t += window_s - overlap_s
```

### Cost and complexity

ASR: GPU recommended for large volumes. Optimized implementations also run on CPU, more slowly. Diarization adds a pass. Storage and query: the same as a text RAG.

### Advantages

Reuses the entire text pipeline. Precise temporal citations.

### Limitations and risks

Loss of prosody and tone. ASR errors on proper nouns. **Privacy** and consent issues: meeting recordings contain personal data, which requires ACLs and retention periods.

### Open-source implementations

Whisper and its reimplementations (faster-whisper, whisper.cpp), pyannote for diarization, Silero VAD, Docling (audio input via ASR; see the state of the art).

### When to use it / when to avoid it

**Use it** for archives of meetings, calls, and training sessions. **Avoid it** for music or non-speech signals, which require dedicated audio encoders.

## Video RAG

### Definition

**Video RAG** retrieves the videos or segments in a video corpus that are relevant to a query, then generates an answer using both the **visual content** (sampled frames) and the **textual content** (transcript, subtitles).

### Origin and publication

Jeong et al., "VideoRAG: Retrieval-Augmented Generation over Video Corpus," 2025 [@jeong2025]. The authors propose to **dynamically retrieve** relevant videos from a corpus and use their visual and textual information for generation, by means of large vision-language models. They also handle videos without subtitles by generating an automatic transcript [@jeong2025]. Other work uses the same name for different approaches: check the exact reference when comparing.

### Problem addressed

Approaches that convert video to text alone (transcription) lose what is **shown**: gestures, manipulations, screens, whiteboard diagrams. Conversely, feeding an entire video to a VLM exceeds the context window.

### How it works

1. **Segmentation**: splitting into shots (scene-change detection) or fixed windows.
2. **Frame sampling**: a few keyframes per segment (uniform, or at scene changes). The number of frames is the main cost lever.
3. **Transcription**: existing subtitles, or timestamped ASR (see Audio RAG).
4. **Representations**:
   - textual: segment transcript, VLM captions of the keyframes, on-screen text (OCR);
   - visual: keyframe embeddings, or a video representation from a VLM;
   - in VideoRAG, a joint visual and textual representation used for retrieval [@jeong2025].
5. **Retrieval**: over segments (or videos), by fusing text and visual scores.
6. **Generation**: a VLM receives the sampled frames and the transcript of the selected segments, and answers by citing `video@hh:mm:ss`.

### Architecture

```mermaid
flowchart TB
    V["Video"] --> SEG["Shot segmentation"]
    SEG --> FR["Keyframe sampling"]
    SEG --> TR["Subtitles or ASR"]
    FR --> FE["Frame embeddings"]
    FR --> FC["VLM captions + on-screen OCR"]
    TR --> TT["Timestamped text"]
    FE --> VI[("Visual index")]
    FC --> TI[("Text index")]
    TT --> TI
    Q["Query"] --> VI
    Q --> TI
    VI --> FU["Per-segment fusion"]
    TI --> FU
    FU --> G["VLM: frames + transcript"]
    G --> A["Answer + timestamps"]
```
*Figure: Video RAG combining sampled frames and transcript.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant T as Text index
    participant V as Visual index
    participant G as VLM
    U->>O: Question
    par
        O->>T: Search over transcripts and captions
        T-->>O: Text segments
    and
        O->>V: Search over keyframes
        V-->>O: Visual segments
    end
    O->>O: Per-segment fusion, top-k
    O->>G: Sampled frames + segment transcripts
    G-->>O: Answer
    O-->>U: Answer + timestamped video links
```
*Figure: Video RAG query with parallel text and visual retrieval.*

### Algorithm

```python
# Abstractions: shots(video) -> [Segment(start, end)] ; sample_frames(video, seg, n) -> [image]
#   transcript(video, seg) -> str ; image_encoder(img) -> vector ; vlm_caption(img) -> str
#   text_search(q, k) -> [hit] ; visual_search(q, k) -> [hit] ; fuse_by_segment(*h) -> [seg]
#   vlm(question, images, texts) -> str

def index_video(video, text_idx, vis_idx, frames_per_shot=3):
    for seg in shots(video):
        frames = sample_frames(video, seg, frames_per_shot)
        text = transcript(video, seg) + "\n" + "\n".join(vlm_caption(f) for f in frames)
        text_idx.add((video.id, seg.start, seg.end), text)
        for f in frames:
            vis_idx.add((video.id, seg.start, seg.end), image_encoder(f))

def video_rag(question, k=3):
    segs = fuse_by_segment(text_search(question, 20), visual_search(question, 20))[:k]
    images = [img for s in segs for img in s.frames]
    return vlm(question, images, [s.transcript for s in segs]), segs
```

### Cost and complexity

Ingestion is the most expensive in this chapter: video decoding, ASR, and encoding and captioning of many frames, all on GPU. Storage is proportional to the number of keyframes. VLM generation over several frames remains expensive in tokens.

### Advantages

Access to information that is **shown**, not just spoken. Temporal citations.

### Limitations and risks

Ingestion cost. Sampling can miss the decisive frame. VLMs reason poorly about fine-grained temporal structure. Data volume and privacy (people on camera).

### Open-source implementations

FFmpeg and PySceneDetect for segmentation; Whisper-style ASR; local image encoders and VLMs; the VideoRAG authors' repository [@jeong2025].

### When to use it / when to avoid it

**Use it** for tutorials, technical training, and screen recordings. **Avoid it** when the transcript is enough (talks without visual aids): Audio RAG costs much less.

## Comparing document pipelines

For a document corpus (PDFs, office files), the main choice is among four pipelines. The table below is a **qualitative analysis** based on the mechanisms described in this chapter. It does not reproduce published measurements. Quantitative comparisons are in the cited papers, in particular ColPali on the ViDoRe benchmark [@faysse2024].

*Table: qualitative comparison of text-only, OCR, layout-aware, and vision-native pipelines.*

| Pipeline | Accuracy (rich docs) | GPU cost | Storage | Possible citations | Graphical info |
|---|---|---|---|---|---|
| Text only (PDF layer) | Low to medium | None | Low | Page, passage | Lost |
| OCR-based | Medium, depends on scan | Optional | Low | Page, line bbox | Lost |
| Layout-aware (Docling-style) | Good on text and tables | Optional | Low | Page, element bbox, section | Via captions |
| Vision-native (ColPali-style) | Good on visual docs | Required | High (multi-vector) | Page, region via patches | Preserved |
| Hybrid layout + vision | Most robust | Required | High | Page, bbox, section | Preserved |

```mermaid
flowchart TD
    S["New corpus"] --> Q1{"Reliable text layer?"}
    Q1 -->|"yes"| Q2{"Rich layout or tables?"}
    Q1 -->|"no, scans"| Q3{"Mostly textual scans?"}
    Q3 -->|"yes"| OCR["OCR + layout"]
    Q3 -->|"no"| VIS["Vision-native + OCR for lexical"]
    Q2 -->|"no"| TXT["Simple text extraction"]
    Q2 -->|"yes"| Q4{"Info carried by charts or diagrams?"}
    Q4 -->|"no"| LAY["Layout-aware"]
    Q4 -->|"yes"| Q5{"GPU available?"}
    Q5 -->|"yes"| HYB["Hybrid layout + vision-native"]
    Q5 -->|"no"| LAYV["Layout-aware + targeted VLM captions"]
```
*Figure: decision tree for choosing a document pipeline.*

*Table: summary of non-document modalities.*

| Modality | Text conversion | Native retrieval | Citation | Reference publication |
|---|---|---|---|---|
| Image | VLM caption | Joint encoder | Image | No single reference |
| Audio | Timestamped ASR | Audio encoder | Timestamp | No single reference |
| Video | Transcript + captions | Keyframes, VLM | Timestamp | VideoRAG [@jeong2025] |
| Document page | OCR, layout | ColPali, VisRAG | Page, region | [@faysse2024; @yu2024] |

## Timeline

```mermaid
timeline
    title Multimodal RAG: milestones cited in this chapter
    2020 : ColBERT, late interaction
    2024 : Docling Technical Report : ColPali and ViDoRe : ColQwen2 : VisRAG
    2025 : Ask in Any Modality survey : VideoRAG
```
*Figure: timeline of the publications cited in this chapter.*
