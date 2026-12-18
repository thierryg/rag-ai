# Code RAG: Indexing and Querying Software Repositories

A software repository is not a prose corpus. It is **formal** (a strict grammar per language), **referential** (an identifier points to a definition that often lives in another file), **versioned** (every line has a Git history), and **multi-language** (C, shell scripts, Makefile, Kconfig, Device Tree, and YAML coexist in the same tree). This chapter describes how to adapt each RAG step (chunking, indexing, retrieval, expansion, and citation) to these properties. This is the platform's "Code RAG" profile; the reference implementation (`src/local_rag/index.py`) provides its lexical foundation: BM25 through SQLite FTS5, exact trigram search, and `collection:path:start-end` citations.

## Why naive vector RAG fails on code

A naive pipeline (N-token windows, dense embeddings, top-k by cosine similarity) makes systematic errors on code.

1. **Rare, exact identifiers.** A question such as "where is `skb_put_zero` used?" requires an **exact** match. A dense embedding projects the identifier into a semantic neighborhood (`skb_put`, `skb_push`, etc.) and can rank first a fragment that does not contain it. Lexical search (BM25 [@robertson2009]) and substring search do not make this error.
2. **Destructive chunking.** A fixed window cuts a function in two, separates a signature from its body, or mixes the end of one class with the start of another. The chunk loses its identity: you can no longer tell "what" it is about.
3. **Long-range dependencies.** The meaning of a call `ops->probe(dev)` depends on a table of function pointers initialized in another file, sometimes in another subsystem. No single chunk contains the answer.
4. **Cross-file references.** A question such as "which functions use the `foo` structure?" is about the reference **relationship**, which textual similarity does not capture.
5. **Mixed vocabulary.** Questions are in natural language (for example, French), while code uses abbreviated English identifiers (`cfg`, `ctx`, `mtx`). The bridge relies on comments, docstrings, and split names.
6. **Version.** An answer that is correct for one revision can be wrong for another; a citation without a commit hash cannot be verified.

According to its authors, the CodeRAG-Bench benchmark concludes that high-quality retrieved contexts improve code generation, but that retrievers struggle to find useful contexts and generators struggle to exploit them [@wang2024b]. The engineering response is to **combine** several representations and several retrieval modes.

## Code representations

### Complementary representations

- **AST** (*Abstract Syntax Tree*) and **CST** (*Concrete Syntax Tree*): the syntactic structure of a file. A CST keeps every token (punctuation, comments); an AST abstracts them away.
- **Symbol table**: the list of definitions (functions, types, global variables, macros) with their scope.
- **Cross-references** (*xrefs*): for each occurrence of an identifier, the symbol it refers to, resolved across files.
- **Call graph**: a directed caller → callee graph.
- **CFG** (*Control Flow Graph*): the basic blocks of a function and the possible branches.
- **DFG** (*Data Flow Graph*): value propagation (variable definitions and uses).
- **PDG** (*Program Dependence Graph*): data and control dependencies combined.
- **CPG** (*Code Property Graph*): the fusion of the AST, CFG, and PDG into a single **property graph**, queryable through graph traversals, proposed to model and discover vulnerabilities [@yamaguchi2014].

```mermaid
flowchart LR
    SRC["Source code"] --> CST["CST: Tree-sitter"]
    CST --> AST["AST"]
    AST --> SYM["Symbol table"]
    SYM --> XR["Cross-references: SCIP"]
    XR --> CG["Call graph"]
    AST --> CFG["CFG per function"]
    CFG --> DFG["DFG"]
    DFG --> PDG["PDG"]
    AST --> CPG["Code Property Graph"]
    CFG --> CPG
    PDG --> CPG
```
*Figure: derivation of code representations, from text to the property graph.*

*Table: comparison of code representations for RAG.*

| Representation | Content | Scope | Typical tool | Cost | RAG usage |
|---|---|---|---|---|---|
| CST / AST | Syntax | File | Tree-sitter | Low | Chunking, metadata |
| Symbols | Definitions | File | Tree-sitter, Ctags | Low | Search by name |
| Xrefs | Definition ↔ uses | Repository | SCIP, LSP | Medium (build) | "Who uses X?" |
| Call graph | Caller → callee | Repository | SCIP + heuristics | Medium | Context expansion |
| CFG | Execution paths | Function | Joern | High | Explaining logic |
| DFG / PDG | Data flow | Function or repository | Joern | High | Taint, security |
| CPG | AST + CFG + PDG | Repository | Joern | Very high | Vulnerability hunting |

### Limits of static analysis

Any representation beyond the AST is an **approximation** of actual behavior. The RAG system must say so in its answers.

*Table: sources of static analysis imprecision and mitigations.*

| Phenomenon | Effect on the index | Mitigation |
|---|---|---|
| C macros | Code invisible or distorted before preprocessing | Index with clangd/scip-clang and `compile_commands.json` |
| Conditional compilation | Only one branch true per configuration | Index for a named configuration and cite it |
| Function pointers | Missing call edges | Link through initialized operation tables |
| Dynamic dispatch | Multiple targets (virtuals, interfaces) | Over-approximate with known implementations |
| Reflection, `eval`, monkeypatching | Invisible calls | Flag the uncertainty, use text search |
| Generated code | Absent from the repository or bulky | Index the generator sources, mark generated code |
| Templates, generics | Multiple instantiations | Index the generic definition |
| Build-dependent includes | Resolution varies with flags | One index per build target |

## Tree-sitter: concrete syntax trees and queries

### Principle

Tree-sitter is a parser generator and an **incremental**, **error-tolerant** parsing library: it produces a concrete syntax tree even for an incomplete file, by inserting localized `ERROR` nodes. Each node carries its type, its byte and line/column bounds, and **named fields** (`name`, `body`, `parameters`, and so on). More than a hundred community grammars exist, of varying quality depending on the language.

What Tree-sitter **does not do**:

- no cross-file name or type resolution;
- no preprocessor: in C, `#ifdef` directives appear as `preproc_*` nodes, both branches are parsed, and macros are not expanded.

### Queries

The Tree-sitter query language describes tree patterns as S-expressions and **captures** nodes under names prefixed with `@`. The `tags.scm` file convention uses `@name`, `@definition.function`, `@definition.class`, `@reference.call`, etc.

```text
; C: function definition
(function_definition
  declarator: (function_declarator
    declarator: (identifier) @name)) @definition.function

; C: struct definition with a body
(struct_specifier
  name: (type_identifier) @name
  body: (field_declaration_list)) @definition.struct

; Python: classes and functions (methods included)
(class_definition name: (identifier) @name) @definition.class
(function_definition name: (identifier) @name) @definition.function

; Function calls (approximate, unresolved references)
(call_expression function: (identifier) @name) @reference.call
```

Node names (`function_definition`, `struct_specifier`, and so on) depend on each grammar: check them in the `node-types.json` file of the grammar in use.

### Symbol extraction

```python
# Abstractions (abstract API, not tied to a specific library):
#   parse(source: bytes, language) -> Tree
#   run_query(tree, query_text) -> iterable of (pattern_capture_dict)
#   node.start_line, node.end_line (1-based), node.text, node.parent
#   QUERIES[language] -> query text in tags.scm format
#   leading_comment(node) -> str | None   # docstring or comment preceding the node
from dataclasses import dataclass, field

@dataclass
class Symbol:
    name: str
    kind: str              # function, method, class, struct, macro...
    path: str
    start_line: int
    end_line: int
    signature: str
    doc: str | None
    parent: str | None     # qualified path of the container: Module.Class
    commit: str
    children: list["Symbol"] = field(default_factory=list)

def extract_symbols(path, source, language, commit):
    tree = parse(source, language)
    symbols = []
    for captures in run_query(tree, QUERIES[language]):
        node = next(n for tag, n in captures.items() if tag.startswith("definition."))
        kind = next(tag for tag in captures if tag.startswith("definition.")).split(".", 1)[1]
        name = captures["name"].text
        body = node.child_by_field("body")
        # Signature: node text up to the start of the body (body excluded)
        signature = source[node.start_byte: body.start_byte if body else node.end_byte]
        symbols.append(Symbol(
            name=name, kind=kind, path=path,
            start_line=node.start_line, end_line=node.end_line,
            signature=normalize_ws(signature), doc=leading_comment(node),
            parent=qualified_parent(node), commit=commit))
    if tree.has_errors:
        log_warning(path, "partial tree: ERROR nodes present")
    return symbols

def qualified_parent(node):
    names = []
    p = node.parent
    while p is not None:
        if p.type in CONTAINER_TYPES:          # class, namespace, impl, module...
            names.append(p.child_by_field("name").text)
        p = p.parent
    return ".".join(reversed(names)) or None
```

## Symbol indexes: SCIP, LSIF, and LSP

### Three ways to obtain cross-references

- **LSP** (*Language Server Protocol*): a live language server (clangd, rust-analyzer, gopls, Pyright, and so on) answers `textDocument/definition`, `textDocument/references`, or call hierarchy requests. Results are precise, but this requires one process per language and per workspace, a loading time, and a configured build environment.
- **LSIF** (*Language Server Index Format*): an offline export of LSP answers as a JSON-lines graph. It is **superseded by SCIP** and should not be adopted.
- **SCIP** (*SCIP Code Intelligence Protocol*): an offline index in Protobuf format, produced by per-language indexers (scip-clang, scip-java, scip-python, scip-typescript, scip-go, `rust-analyzer scip`, etc.), designed to be readable and mergeable.

### SCIP data model

```mermaid
classDiagram
    class Index {
        +Metadata metadata
        +Document[] documents
        +SymbolInformation[] external_symbols
    }
    class Document {
        +string relative_path
        +string language
        +Occurrence[] occurrences
        +SymbolInformation[] symbols
    }
    class Occurrence {
        +int[] range
        +string symbol
        +int symbol_roles
        +int[] enclosing_range
    }
    class SymbolInformation {
        +string symbol
        +string[] documentation
        +Relationship[] relationships
        +string kind
        +string display_name
        +string enclosing_symbol
    }
    class Relationship {
        +string symbol
        +bool is_reference
        +bool is_implementation
        +bool is_type_definition
        +bool is_definition
    }
    Index "1" *-- "many" Document : documents
    Document "1" *-- "many" Occurrence : occurrences
    Document "1" *-- "many" SymbolInformation : symbols
    SymbolInformation "1" *-- "many" Relationship : relationships
```
*Figure: main entities of a SCIP index (documents, occurrences, symbols, and relationships).*

Implementation notes:

1. A SCIP **symbol** is a globally unique string (scheme, package manager, package name and version, descriptors): it is the join key across repositories.
2. An **occurrence** links a range of the file to a symbol; its `symbol_roles` field is a bitmask (definition, import, write, read, and so on). SCIP ranges are **0-based**: add 1 to produce `file:line` citations.
3. **Relationships** express the implementation of an interface or a virtual method, which makes it possible to over-approximate dynamic dispatch.
4. The call graph is derived from the reference occurrences of a function symbol that fall within the range (`enclosing_range`) of another definition.

*Table: LSP, LSIF, and SCIP compared for RAG use.*

| Criterion | Live LSP | LSIF | SCIP |
|---|---|---|---|
| Mode | Interactive server | Offline export | Offline export |
| Format | JSON-RPC | JSON-lines (graph) | Protobuf |
| Precision | Maximum | That of the indexer | That of the indexer |
| Freshness | Real time | Per export | Per export |
| Operating cost | Process per language | Bulky files | Compact files |
| Status | Active standard | Superseded | Recommended |
| Use in the platform | Ad hoc queries | No | Reference graph |

## Symbol-based chunking

### Principle

The indexing unit becomes the **symbol** (function, method, class, struct, enum, significant macro) instead of a window of lines. Each chunk carries:

- the symbol's **code** (re-split into sub-windows if it is too long, repeating the signature at the top of each sub-window);
- the **signature** and the **docstring** or header comment;
- the **parent context**: file, module, namespace, enclosing class; this is the code equivalent of *contextual retrieval* [@anthropic2024contextual];
- the **line range** and the **commit hash**;
- the **split identifiers** (see the hybrid search section).

Small neighboring symbols (getters, constants) are grouped so as not to multiply tiny chunks; large ones are split. The text between symbols (includes, global declarations) forms a "file header" chunk. A hierarchy of summaries (file, then module, then project) serves architecture questions, in the style of RAPTOR [@sarthi2024].

### Unit hierarchy

```mermaid
classDiagram
    class Project {
        +string name
        +string repo_url
        +string commit
        +string summary
    }
    class Module {
        +string path
        +string build_target
        +string summary
    }
    class Namespace {
        +string qualified_name
    }
    class Class {
        +string name
        +string signature
        +string doc
        +int start_line
        +int end_line
    }
    class Method {
        +string name
        +string signature
        +string doc
        +int start_line
        +int end_line
        +string[] callees
    }
    Project "1" *-- "many" Module : contains
    Module "1" *-- "many" Namespace : contains
    Namespace "1" *-- "many" Class : contains
    Class "1" *-- "many" Method : contains
    Method ..> Method : calls
```
*Figure: PROJECT, MODULE, NAMESPACE, CLASS, METHOD hierarchy used for chunking and parent context.*

Depending on the language, some levels are empty: in C, there is neither namespace nor class, and the struct and its operation functions play that role; in Go, the package stands in for the namespace.

### Chunk example

```json
{
  "collection": "linux",
  "path": "drivers/net/ethernet/example/example_main.c",
  "commit": "<indexed commit hash>",
  "symbol": "example_probe",
  "kind": "function",
  "parent": "drivers/net/ethernet/example",
  "signature": "static int example_probe(struct pci_dev *pdev, const struct pci_device_id *id)",
  "doc": "Initializes the device and registers the network interface.",
  "start_line": 812,
  "end_line": 905,
  "identifiers": ["example", "probe", "pci", "dev", "device", "id"],
  "config": "x86_64 defconfig"
}
```

The line numbers and names are fictitious; the format is the one the platform uses to cite `linux:drivers/.../example_main.c:812-905@<commit>`.

### Per-language strategies

*Table: chunking units and pitfalls per language or format.*

| Language / format | Chunk unit | Parent context | Main tool | Pitfalls |
|---|---|---|---|---|
| C | Function, struct, macro | File, associated header | Tree-sitter, scip-clang | Macros, `#ifdef`, function pointers |
| C++ | Method, class, template | Namespace, class | Tree-sitter, scip-clang | Overloads, templates, headers |
| Rust | `fn`, `impl`, trait, `mod` | Crate, module, `impl` block | Tree-sitter, rust-analyzer | Procedural macros, traits |
| Go | Function, method, type | Package | Tree-sitter, scip-go | Implicit interfaces |
| Python | Function, class, method | Module, class | Tree-sitter, scip-python | Dynamic typing, decorators |
| Java / Kotlin | Method, class | Package, class | Tree-sitter, scip-java | Annotations, reflection |
| JS / TS | Function, class, export | ES module | Tree-sitter, scip-typescript | Anonymous functions, bundles |
| Shell | Function, main block | Script | Tree-sitter | `source`, `eval`, dynamic variables |
| SQL | Statement, procedure | Schema, migration file | Tree-sitter (community) | Dialects |
| Pascal / Delphi | Procedure, unit, class | Unit (`unit`) | Ctags, community grammar | Variable coverage |
| Ada / Fortran | Subprogram, package, module | Package, module | Ctags, community grammar | Variable coverage |
| VHDL / Verilog | Entity, architecture, module | Library, module | Ctags, community grammar | Instance hierarchy |
| Kconfig | `config` or `menu` block | Parent Kconfig file | Dedicated parser | `depends on`, `select` |
| Device Tree | Node | Node path, included `.dtsi` | Dedicated grammar | Includes, `&label` overrides |
| systemd | Unit section | Unit file | INI parser | `*.d/` drop-ins |
| Makefile / CMake | Rule, target | Directory | Tree-sitter | Variables, includes |

For configuration files, the "symbol" is the named entry (`config FOO`, `ethernet@...` node, `[Service]`, CMake target). These files are valuable for linking code to its activation: a Kconfig option leads to the compiled files through `obj-$(CONFIG_FOO)` in the Makefile, and a Device Tree `compatible` string leads to the driver through its match table.

## Hybrid search over code

### Four complementary signals

1. **Exact and regex.** A **trigram** index maps each three-character sequence to the documents that contain it: a query is decomposed into trigrams, the intersection of the posting lists yields candidates, and an exact check then eliminates false positives. Zoekt applies this principle, with positions and regular expression support. The reference implementation uses the SQLite FTS5 `trigram` tokenizer (table `chunks_tri`) for exact substring search, with a minimum of three characters.
2. **BM25 over identifiers.** The standard tokenizer does not split `getHttpResponseCode`. You therefore add a **split identifiers** field: `camelCase` and `PascalCase` split at case transitions (with acronym handling: `HTTPServer` → `http server`), `snake_case` and `kebab-case` split at separators, and the whole form is kept as well. BM25 [@robertson2009] then weights rare names. The reference implementation schema (`chunks_fts`, boosted title weight) extends naturally with an `identifiers` column.
3. **Embeddings for intent.** Natural-language questions ("where is reconnection handled?") are served by an embedding model applied to the text "signature, docstring, parent context, code". A multilingual encoder narrows the gap between a question in a natural language such as French and code in English [@chen2024].
4. **Graph expansion.** Starting from the best symbols, add their callers and callees (SCIP call graph), the definitions of the types they use, and the implementations of interfaces, within a token budget.

The rankings are fused with **RRF** [@cormack2009] (rank rather than score, because BM25, trigram, and cosine scores are not comparable), then a cross-encoder **reranker** [@nogueira2019] or an LLM reranker [@sun2023] orders the final candidates.

### Identifier normalization

```python
import re

_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

def split_identifier(token: str) -> list[str]:
    """getHTTPResponse_code -> ['get', 'http', 'response', 'code']"""
    parts = []
    for piece in re.split(r"[_\-\.:/]+", token):
        parts.extend(m.group(0).lower() for m in _CAMEL.finditer(piece))
    return parts

def identifier_field(code: str) -> str:
    idents = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", code))
    out = set()
    for ident in idents:
        out.add(ident.lower())              # whole form: exact match
        out.update(split_identifier(ident)) # subwords: partial match
    return " ".join(sorted(out))
```

### Call graph expansion

```python
# Abstractions: graph.callers(sym) / graph.callees(sym) -> list[Symbol],
# graph.type_defs(sym) -> list[Symbol], graph.implementations(sym) -> list[Symbol],
# tokens(symbol) -> int, base score carried by each hit
def expand(hits, graph, budget_tokens=6000, max_hops=1, decay=0.5):
    selected, used = {}, 0
    frontier = [(h.symbol, h.score, 0) for h in hits]
    while frontier:
        frontier.sort(key=lambda t: -t[1])
        sym, score, hop = frontier.pop(0)
        if sym.id in selected:
            continue
        cost = tokens(sym)
        if used + cost > budget_tokens:
            continue                                 # try a smaller symbol
        selected[sym.id], used = (sym, score, hop), used + cost
        if hop >= max_hops:
            continue
        neighbours = (graph.callees(sym) + graph.callers(sym)
                      + graph.type_defs(sym) + graph.implementations(sym))
        for n in neighbours:
            frontier.append((n, score * decay, hop + 1))   # per-hop penalty
    return [s for s, _, _ in sorted(selected.values(), key=lambda t: -t[1])]
```

The `decay` factor and the number of hops are illustrative. In the Linux kernel, a heavily called utility function (`kfree`, for example) would make caller expansion explode: cap the degree and exclude "hub" symbols above a threshold.

## Hybrid Code RAG

### Definition

A RAG pipeline specialized for software repositories: symbol-based chunking, multiple indexes (trigrams, BM25 over identifiers, vectors, reference graph), ranking fusion, graph expansion, reranking, and generation with `file:line@commit` citations.

### Origin and publication

**No single founding publication**: it is an engineering assembly. It builds on published work (Code Property Graph [@yamaguchi2014], repository-level iterative retrieval [@zhang2023], the CodeRAG-Bench benchmark [@wang2024b], RRF fusion [@cormack2009]) and on tools without an academic publication (Tree-sitter, SCIP, Zoekt).

### Problem addressed

Answering natural-language questions about a repository (architecture, usage, behavior, evolution, security) with **verifiable** answers and without hallucinated APIs.

### How it works

1. **Ingestion**: walk the repository at a given commit, detect the language, and exclude build directories and secrets.
2. **Analysis**: Tree-sitter for symbols; SCIP if an indexer and the build configuration are available; Ctags as a fallback.
3. **Chunking** by symbol, with metadata.
4. **Indexing**: trigrams, BM25 with identifiers, vectors, and a graph (symbols, references, calls, includes).
5. **Query analysis**: detect literal identifiers (mixed case, `_`, `::`, `->`), paths, and commit names; choose which signals to query.
6. Parallel **retrieval**, RRF fusion, graph expansion, and reranking.
7. **Generation** with mandatory citations, then verification that each citation exists at the indexed commit.

### Architecture

```mermaid
flowchart TB
    G["Git repository at a commit"] --> W["Walk and filters"]
    W --> S["Secret scan"]
    S --> L["Language detection"]
    L --> TS["Tree-sitter: symbols"]
    L --> SC["SCIP: references"]
    L --> CT["Ctags: fallback"]
    TS --> CH["Symbol-based chunking"]
    CT --> CH
    CH --> TRI[("Trigram index")]
    CH --> BM[("BM25 and identifiers")]
    CH --> EMB["Embeddings"]
    EMB --> VEC[("Vector index")]
    SC --> GR[("Reference graph")]
    TS --> GR
    CH --> META[("Metadata: lines, commit, license")]
```
*Figure: ingestion pipeline from a code repository to the lexical, vector, and graph indexes.*

### Query walkthrough

```mermaid
sequenceDiagram
    participant C as CLI client via MCP
    participant O as Orchestrator
    participant T as Trigram index
    participant B as BM25 index
    participant V as Vector index
    participant G as Reference graph
    participant R as Reranker
    participant L as LLM
    C->>O: Which functions modify struct foo?
    O->>O: detect identifier foo
    par Parallel retrieval
        O->>T: substring struct foo
        T-->>O: exact candidates
    and
        O->>B: foo and split identifiers
        B-->>O: BM25 candidates
    and
        O->>V: question embedding
        V-->>O: semantic candidates
    end
    O->>O: RRF fusion
    O->>G: references and writes of symbol foo
    G-->>O: calling functions and write sites
    O->>R: question and expanded candidates
    R-->>O: ordered top 10
    O->>L: prompt with excerpts cited by file and lines
    L-->>O: answer with citations
    O->>O: verify citations at the commit
    O-->>C: answer and source list
```
*Figure: a code question handled through hybrid search, graph expansion, and reranking.*

### Algorithm

```python
# Abstractions: detect_identifiers(q), trigram.search(s, k), bm25.search(q, k),
# vector.search(embed(q), k), rrf(rankings, k), expand(hits, graph, budget),
# rerank(q, hits), llm(prompt), verify(citations, commit)
def code_rag(question, commit, k=50):
    idents = detect_identifiers(question)           # foo, net_device, path/to/file.c
    rankings = []
    for ident in idents:
        if len(ident) >= 3:
            rankings.append(trigram.search(ident, k))
    rankings.append(bm25.search(question + " " + " ".join(idents), k))
    rankings.append(vector.search(embed(question), k))
    fused = rrf(rankings, k=60)[:k]
    expanded = expand(fused[:15], graph, budget_tokens=6000)
    top = rerank(question, expanded)[:10]
    answer = llm(code_prompt(question, top, commit))  # rule: cite path:start-end
    return verify(answer, top, commit)                # out-of-context citations rejected
```

### Cost and complexity

- **Indexing**: Tree-sitter is fast (linear in file size); SCIP requires the build configuration and takes roughly as long as a compilation; embeddings dominate the GPU cost, proportional to the number of symbols.
- **Query**: three parallel searches, graph queries, one reranking pass (cross-encoder over a few dozen candidates), and one LLM call.
- **Storage**: the trigram index is larger than the BM25 index; vectors grow linearly with the number of chunks.

### Advantages

- Exactness on identifiers, recall on intent, and relational context from the graph.
- Verifiable citations, tied to a commit.

### Limitations and risks

- Exactness bounded by static analysis (see the limits table).
- SCIP is unavailable if the project does not build in the indexing environment.
- Expansion can drown the context: a strict budget is required, taking the "lost in the middle" effect into account [@liu2023].

### Open-source implementations

Tree-sitter, Universal Ctags, SCIP indexers, Zoekt, Joern, and Semgrep CE; self-hostable code search tools; this platform's reference implementation for the lexical foundation.

### When to use it / when to avoid it

Use it whenever the corpus contains maintained source code. For a few isolated scripts, the lexical foundation (trigrams and BM25) is enough.

## RepoCoder: repository-level iterative retrieval

### Definition

A repository-level code completion method that **alternates retrieval and generation**: the code generated in one iteration serves as the query for the next retrieval [@zhang2023].

### Origin and publication

Zhang et al., "RepoCoder: Repository-Level Code Completion Through Iterative Retrieval and Generation", 2023 [@zhang2023]. The authors also propose the RepoEval benchmark (line, API call, and function body completion).

### Problem addressed

Unfinished code is a poor query: it does not yet contain the identifiers it will need. A first draft surfaces them and enables a more precise retrieval. This is the ITER-RETGEN principle [@shao2023] applied to code.

### How it works

1. The repository is split into **sliding windows** of lines.
2. Iteration 1: the query consists of the last lines before the cursor; retrieve the most similar windows; generate a completion.
3. Iteration `i > 1`: the query combines the lines preceding the cursor and the **generated completion**; retrieve again and generate again.
4. Stop after a fixed number of iterations.

### Architecture

```mermaid
flowchart LR
    U["Unfinished code"] --> Q["Query: window before the cursor"]
    Q --> R["Similar window retrieval"]
    I[("Repository windows")] --> R
    R --> G["Code LLM"]
    G --> D["Candidate completion"]
    D --> N{"Iterations left?"}
    N -- "yes" --> Q2["Query: context + completion"]
    Q2 --> R
    N -- "no" --> F["Final completion"]
```
*Figure: RepoCoder retrieval-generation loop.*

### Query walkthrough

The sequence is the loop above, executed synchronously in the editor or the agent; a sequence diagram adds no further information.

### Algorithm

```python
# Abstractions: windows(repo, size, stride), similar(query, windows, k), code_llm(prompt)
def repocoder(prefix_lines, repo, iterations=2, k=5, size=20):
    pool = windows(repo, size=size, stride=size // 2)
    query = "\n".join(prefix_lines[-size:])
    completion = ""
    for _ in range(iterations):
        ctx = similar(query, pool, k)
        completion = code_llm(build_prompt(ctx, prefix_lines))
        query = "\n".join(prefix_lines[-size // 2:]) + "\n" + completion
    return completion
```

### Cost and complexity

`iterations` retriever and LLM calls per completion; latency is multiplied accordingly.

### Advantages

No static analysis required; language-independent.

### Limitations and risks

Multiplied cost; a wrong draft can steer retrieval toward bad examples.

### Open-source implementations

The authors' code; the pattern can be reproduced with any retriever.

### When to use it / when to avoid it

Code completion and generation in an existing repository. Of little use for explanation questions, which hybrid Code RAG serves better.

## Recipes for typical questions

Each recipe lists the retrieval signals to combine. They are exposed as specialized MCP tools [@anthropic2024mcp] rather than as a single `search` tool, so that the client agent picks the right recipe.

### Architecture of a C++ project

1. Read the build files (`CMakeLists.txt`, targets, dependencies between targets): this is the most reliable module graph.
2. Retrieve the README, architecture documents, and file header comments.
3. List the main namespaces and classes per module (symbols), with their hierarchical summaries.
4. Build the include graph between directories and aggregate it per module.
5. Generate a synthesis that cites the build files and the public headers.

### Functions that use a structure

1. SCIP: reference occurrences of the struct symbol and its fields; distinguish reads from writes through the roles.
2. Lexical fallback: trigrams on `struct foo`, `foo->`, and `.field`; Tree-sitter to link each occurrence to its enclosing function.
3. Watch out for accessor macros (`container_of` in the kernel) and `typedef`s: search for the alias too.

### Dependencies between modules

- C/C++: `#include` graph and build targets; for the kernel, `obj-$(CONFIG_...)`, `EXPORT_SYMBOL*`, and `depends on` in Kconfig.
- Python, JS/TS, Go, Rust, Java: import statements and manifests (`pyproject.toml`, `package.json`, `go.mod`, `Cargo.toml`, `pom.xml`).
- Return the aggregated graph, then cite the import lines that justify each edge.

### How a Linux driver works

1. Find the entry point: `module_init` / `module_exit`, or the registration macros (`module_platform_driver`, `module_pci_driver`, and so on).
2. Read the driver structure (`struct platform_driver`, `struct pci_driver`, and so on): its `probe` and `remove` fields and its match table (`of_match_table`, `id_table`) link the driver to the hardware.
3. Link the `compatible` strings to Device Tree nodes and to the bindings in `Documentation/devicetree/bindings`.
4. Follow the operation tables (`file_operations`, `net_device_ops`, and so on): these are **function pointers**, which only this explicit linking makes traceable.
5. Expand to the callees of `probe` (allocation, IRQ, DMA) with a budget of one or two hops.
6. State the Kconfig option that compiles the driver and the assumed configuration.

### System calls used

- User-space code: calls to libc wrappers and to `syscall(SYS_...)`; the static list is an over-approximation, to be complemented by a dynamic trace (`strace`) outside RAG.
- Kernel: `SYSCALL_DEFINEn(name, ...)` definitions and per-architecture system call tables.
- Answer with the list of cited call sites, stating that indirect calls (third-party libraries, `dlopen`) are not covered.

### Differences between two versions

1. `git diff --name-status -M <a>..<b>` for added, modified, deleted, and renamed files; `git log --oneline <a>..<b> -- <path>` for the messages.
2. Map each hunk onto the **symbols** whose range covers it: this yields the list of modified functions rather than lines.
3. Retrieve both versions of the symbols and let the LLM explain the difference, citing `path:lines@<a>` and `path:lines@<b>`.

### Vulnerability hunting

1. **Semgrep** for syntactic and semantic patterns (in-house rules or rules under a compatible license; the registry rules are not under an OSI license).
2. **Joern** for flow queries over the CPG, from an untrusted source (user input, `copy_from_user`) to a dangerous sink (memory copy, format string), following the approach of Yamaguchi et al. [@yamaguchi2014].
3. RAG explains and contextualizes each finding (callers, conditions, configuration). It **never concludes that a vulnerability is absent**.
4. CodeQL is excluded for proprietary code without a suitable license, as the project's state of the art notes.

## Linux kernel specifics

- **`compile_commands.json`**: produced after a build by `scripts/clang-tools/gen_compile_commands.py`; essential for clangd and scip-clang to resolve macros and includes.
- **Configuration**: the code actually compiled depends on `.config`. The semantic index (SCIP) is therefore valid **for a given configuration**; record its identifier (architecture, defconfig name, `.config` hash) in the metadata and restate it in answers. The lexical index, for its part, covers all branches.
- **cscope / ctags tradition**: the `make cscope` and `make tags` targets remain useful, fast complements, without semantic resolution.
- **Architectures**: `arch/<arch>/` duplicates symbols; filter by target architecture.
- **Generated files** (`include/generated/`, headers produced at build time): index them separately and mark them as generated.
- **Documentation**: `Documentation/` (reStructuredText) and the `MAINTAINERS` file (maintainers per path) are valuable sources to index in the same collection.
- **Volume**: exclude `.git`, build objects, and, if needed, non-targeted architectures to keep index size under control.

## Incremental indexing with Git

### Principle

The reference implementation detects changes by file size, `mtime`, and SHA-256. Git provides richer information: the **blob identifier** of each file (`git ls-files -s`), the **diff between commits**, and **rename detection**.

```mermaid
flowchart TB
    A["Previous indexed commit"] --> D["git diff --name-status -M"]
    B["New commit"] --> D
    D --> M{"Change type"}
    M -- "A added" --> P["Analysis and chunking"]
    M -- "M modified" --> P
    M -- "D deleted" --> X["Delete chunks"]
    M -- "R renamed" --> RN{"Identical content?"}
    RN -- "yes" --> U["Update path only"]
    RN -- "no" --> P
    P --> SD["Symbol-level diff"]
    SD --> E["Re-embed changed symbols only"]
    E --> I[("Index and graph")]
    U --> I
    X --> I
    I --> H["Record indexed commit"]
```
*Figure: incremental reindexing driven by the Git diff.*

### Algorithm

```python
# Abstractions: git(*args) -> str, index.get_commit(coll), index.set_commit(coll, sha),
# extract_symbols(path, source, lang, commit), index.symbols_of(path) -> dict[key, Symbol],
# content_hash(symbol), embed_and_store(symbols), index.delete_path(path), index.rename(old, new)
def incremental_reindex(coll, repo):
    old, new = index.get_commit(coll), git("rev-parse", "HEAD").strip()
    if old == new:
        return
    changes = git("diff", "--name-status", "-M", f"{old}..{new}").splitlines()
    for line in changes:
        status, *paths = line.split("\t")
        if status == "D":
            index.delete_path(paths[0])
        elif status.startswith("R"):
            index.rename(paths[0], paths[1])            # keep chunks, update citations
            if status != "R100":                        # rename with modification
                reindex_file(coll, paths[1], new)
        else:                                           # A, M, T...
            reindex_file(coll, paths[-1], new)
    index.set_commit(coll, new)                         # final transaction

def reindex_file(coll, path, commit):
    source = git("show", f"{commit}:{path}").encode()
    new_syms = {s.key: s for s in extract_symbols(path, source, detect_language(path), commit)}
    old_syms = index.symbols_of(path)
    changed = [s for k, s in new_syms.items()
               if k not in old_syms or content_hash(old_syms[k]) != content_hash(s)]
    removed = [k for k in old_syms if k not in new_syms]
    index.delete_symbols(path, removed)
    index.update_lines(path, new_syms)                  # shifted lines with unchanged content
    embed_and_store(changed)                            # only modified symbols go to the GPU
```

Points to watch:

- **Stable symbol key**: `(path, kind, qualified name, overload rank)`, not the line range, which changes as soon as a line is inserted above.
- **Graph**: a signature change invalidates incoming edges; at minimum, reanalyze the calling files (or regenerate the module's SCIP index).
- **Working copy**: uncommitted changes can be indexed in an ephemeral collection, cited with an "uncommitted" label.
- **Branches**: one index per tracked branch, or one index per commit with identical blobs shared.

## Citations and traceability

The platform's citation format is `collection:path:start-end`, with 1-based lines, as in the reference implementation. For code, `@<commit>` is appended:

- the range is **stable** for one commit, and only for that commit;
- a client can rebuild a permalink to the forge (path, commit, line anchors);
- post-generation verification rereads the lines at the stated commit (`git show <commit>:<path>`) and rejects any citation that matches no excerpt supplied to the LLM.

## Security and compliance

### Secrets

Repositories contain keys, tokens, and passwords, sometimes in their history. Before indexing:

1. exclude sensitive files by pattern (`.env`, `*.pem`, `id_rsa*`, credential files);
2. run a secret detector (gitleaks, trufflehog, detect-secrets) on the retained files;
3. **redact** detected secrets in the indexed text and the embedding, and log the event without the value;
4. never index the full history without the same treatment.

### Licenses

- Detect the `SPDX-License-Identifier` or the `LICENSE` file and record it as chunk metadata.
- Flag in the answer when a reproduced excerpt comes from code under a reciprocal license (GPL, for example); this is useful information for anyone copying code.
- Comply with the terms of use of the analysis tools (see CodeQL and the Semgrep rules above).

### Prompt injection and access rights

Comments, strings, and documentation in a third-party repository can contain malicious instructions: the prompt must present excerpts as **data**, and the exposed MCP tools must remain read-only. Access rights follow those of the repositories: one collection per repository or per scope, filtered by the caller's identity.

## Summary

*Table: choice of signals by question asked about code.*

| Question | Exact / trigrams | BM25 identifiers | Embeddings | Graph | Specialized tool |
|---|---|---|---|---|---|
| Where is X defined? | Yes | Yes | No | SCIP definition | Ctags as fallback |
| Who uses X? | Yes | Yes | No | References | — |
| How does Y work? | No | Yes | Yes | Callees | — |
| Project architecture | No | Yes | Yes | Modules, includes | Build files |
| Dependencies between modules | Yes | No | No | Imports, includes | Manifests |
| Differences between versions | No | No | No | Touched symbols | `git diff` |
| Potential vulnerabilities | Yes | No | No | CPG | Semgrep, Joern |
