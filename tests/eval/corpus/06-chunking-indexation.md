# Découpage et indexation

Le découpage (*chunking*) transforme un document normalisé en unités de recherche, les *chunks*, qui sont indexées puis injectées dans le prompt. C'est le réglage le plus sous-estimé d'un RAG : un chunk trop petit perd son contexte, un chunk trop grand dilue le signal dans l'embedding et consomme la fenêtre du LLM. Ce chapitre décrit les stratégies de découpage, les techniques qui **découplent l'unité de recherche de l'unité de contexte** (parent-child, sentence-window, auto-merging), l'enrichissement contextuel (late chunking, contextual retrieval), la compression et l'ordonnancement du contexte, puis les métadonnées et l'indexation incrémentale.

La conversion des formats (Docling, Tika, Pandoc, ASR) est décrite dans l'état de l'art (`docs/research/01-ETAT_DE_L_ART.md`, section « Traitement documentaire ») ; le découpage du code source par arbre syntaxique est traité dans le chapitre consacré au Code RAG.

```mermaid
flowchart LR
    DOC["Document normalisé"] --> SPLIT["Découpage"]
    SPLIT --> ENR["Enrichissement : contexte, métadonnées"]
    ENR --> EMB["Embeddings dense et sparse"]
    ENR --> LEX["Index lexical"]
    EMB --> VDB["Index vectoriel"]
    VDB --> RET["Recherche"]
    LEX --> RET
    RET --> EXP["Expansion : parent, fenêtre, fusion"]
    EXP --> CMP["Compression et ordonnancement"]
    CMP --> LLM["Prompt du LLM"]
```
*Figure : Chaîne découpage → indexation → assemblage du contexte.*

## Notions communes

- **Unité de recherche** : ce qui est encodé et comparé à la requête. **Unité de contexte** : ce qui est donné au LLM. Les techniques avancées les dissocient.
- **Taille** : toujours mesurée en **tokens du tokenizer du modèle d'embedding**, pas en caractères ; un même texte n'a pas le même nombre de tokens selon le modèle et la langue.
- **Limite du modèle** : tout ce qui dépasse la fenêtre de l'encodeur est tronqué silencieusement ; le découpeur doit garantir `taille ≤ fenêtre`.
- **Chevauchement** (*overlap*) : portion répétée entre deux chunks consécutifs.

*Tableau : Compromis liés à la taille des chunks.*

| Taille | Précision de l'embedding | Contexte porté | Nombre de vecteurs | Coût du prompt | Risque principal |
|---|---|---|---|---|---|
| Phrase | Très ciblée | Très faible | Très élevé | Faible | Fragment incompréhensible seul |
| Paragraphe court | Ciblée | Faible | Élevé | Faible | Références « il », « ce module » non résolues |
| Section moyenne | Bonne | Bon | Moyen | Moyen | Plusieurs sujets dans un vecteur |
| Section longue | Diluée | Élevé | Faible | Élevé | Signal noyé, troncature encodeur |
| Document entier | Très diluée | Complet | Minimal | Très élevé | Rappel faible, fenêtre saturée |

Il n'existe pas de taille universelle publiée ; elle doit être choisie par évaluation sur le corpus (Recall@k et fidélité de la réponse).

## Fixed-size Chunking

### Définition

Découpage en fenêtres de `n` tokens (ou caractères), sans tenir compte de la structure ni du sens.

### Origine et publication

Pratique d'ingénierie élémentaire, sans publication fondatrice ; les passages de taille fixe sont déjà utilisés dans les travaux de recherche dense, DPR découpant Wikipédia en blocs de 100 mots [@karpukhin2020].

### Problème résolu

Produire des unités de taille homogène, compatibles avec la fenêtre de l'encodeur, sur n'importe quel texte.

### Fonctionnement détaillé

1. Tokeniser le texte avec le tokenizer de l'encodeur.
2. Couper tous les `n` tokens, avec un chevauchement `o` (voir Sliding window).
3. Détokeniser et conserver les décalages (*offsets*) pour la citation.

### Architecture

```mermaid
flowchart LR
    T["Texte"] --> TK["Tokenizer de l'encodeur"]
    TK --> W["Fenêtres de n tokens"]
    W --> C["Chunks + offsets"]
```
*Figure : Découpage de taille fixe.*

### Déroulement d'une requête

Sans effet à la requête : le chunk retrouvé est injecté tel quel.

### Algorithme

```python
# Abstraction supposée : tokenizer.encode(text) -> list[int] ; tokenizer.decode(ids) -> str
def fixed_chunks(text, n=512, overlap=64):
    ids = tokenizer.encode(text)
    step = n - overlap
    return [tokenizer.decode(ids[i:i + n]) for i in range(0, max(len(ids) - overlap, 1), step)]
```

### Coût et complexité

`O(longueur)` ; aucun modèle hormis le tokenizer.

### Avantages

Simple, déterministe, prévisible en volume.

### Limites et risques

Coupe au milieu des phrases, des tableaux, des blocs de code ; mélange des sections sans rapport.

### Implémentations open source

LangChain `TokenTextSplitter` / `CharacterTextSplitter`, LlamaIndex `TokenTextSplitter`, Haystack `DocumentSplitter`.

### Quand l'utiliser / quand l'éviter

Utiliser pour des textes sans structure (transcriptions brutes, logs plats) ou comme repli ; éviter pour la documentation structurée et le code.

## Recursive Chunking

### Définition

Découpage récursif selon une liste ordonnée de séparateurs (paragraphe, ligne, phrase, mot, caractère) : on coupe au séparateur le plus grossier qui permet de respecter la taille maximale.

### Origine et publication

Pattern d'ingénierie popularisé par le `RecursiveCharacterTextSplitter` de LangChain ; pas de publication fondatrice identifiée.

### Problème résolu

Respecter les frontières naturelles du texte tout en garantissant une taille maximale.

### Fonctionnement détaillé

1. Essayer le séparateur le plus grossier (par exemple double saut de ligne).
2. Pour chaque morceau trop grand, réappliquer avec le séparateur suivant.
3. Fusionner les petits morceaux adjacents jusqu'à la taille cible.

### Architecture

```mermaid
flowchart TB
    T["Texte"] --> S1["Séparateur : paragraphe"]
    S1 -->|"morceau trop grand"| S2["Séparateur : ligne"]
    S2 -->|"morceau trop grand"| S3["Séparateur : phrase"]
    S3 -->|"morceau trop grand"| S4["Séparateur : mot"]
    S1 --> M["Fusion des petits morceaux"]
    S2 --> M
    S3 --> M
    S4 --> M
    M --> C["Chunks ≤ taille max"]
```
*Figure : Découpage récursif par séparateurs.*

### Déroulement d'une requête

Sans effet à la requête.

### Algorithme

```python
# Abstraction supposée : ntok(text) -> int (tokens du modèle d'embedding)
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
            if ntok(p) > max_tok:                       # morceau trop grand : séparateur plus fin
                chunks.extend(recursive_split(p, max_tok, rest))
                buf = ""
            else:
                buf = p
    return chunks + ([buf] if buf else [])
```

### Coût et complexité

Quasi linéaire ; appels répétés au tokenizer.

### Avantages

Bon compromis par défaut ; séparateurs adaptables (Markdown, langages de programmation).

### Limites et risques

Ignore la sémantique et la hiérarchie de titres ; les tableaux restent mal gérés.

### Implémentations open source

LangChain `RecursiveCharacterTextSplitter` (avec préréglages par langage), LlamaIndex `SentenceSplitter`, semchunk.

### Quand l'utiliser / quand l'éviter

Défaut raisonnable pour le texte brut et le Markdown simple ; préférer le découpage structurel quand la structure est disponible.

## Semantic Chunking

### Définition

Découpage aux points où le **sens change** : on encode des phrases consécutives et on coupe là où la similarité entre voisines chute.

### Origine et publication

Pattern d'ingénierie diffusé par des tutoriels et intégré à LangChain et LlamaIndex ; aucune publication fondatrice identifiée (source à ajouter).

### Problème résolu

Éviter qu'un chunk mélange deux sujets, ce qui dilue son embedding.

### Fonctionnement détaillé

1. Segmenter en phrases.
2. Encoder chaque phrase (ou une petite fenêtre de phrases).
3. Calculer la distance cosinus entre voisines.
4. Couper là où la distance dépasse un seuil (percentile, écart-type ou valeur absolue).
5. Appliquer une taille maximale de sécurité.

### Architecture

```mermaid
flowchart LR
    T["Texte"] --> SS["Segmentation en phrases"]
    SS --> E["Embeddings des phrases"]
    E --> D["Distances entre voisines"]
    D --> B["Seuil : percentile"]
    B --> C["Chunks thématiques"]
```
*Figure : Découpage sémantique par rupture de similarité.*

### Déroulement d'une requête

Sans effet à la requête.

### Algorithme

```python
# Abstractions supposées : split_sentences(text), embed(list[str]) -> array normalisé
import numpy as np

def semantic_chunks(text, pct=95):
    sents = split_sentences(text)
    if len(sents) < 2: return sents
    E = embed(sents)
    dist = 1 - np.sum(E[:-1] * E[1:], axis=1)          # distance cosinus entre voisines
    cut = np.percentile(dist, pct)
    chunks, cur = [], [sents[0]]
    for s, d in zip(sents[1:], dist):
        if d > cut:
            chunks.append(" ".join(cur)); cur = []
        cur.append(s)
    return chunks + [" ".join(cur)]
```

### Coût et complexité

Un embedding par phrase à l'ingestion, en plus des embeddings de chunks : coût d'ingestion multiplié.

### Avantages

Chunks plus homogènes thématiquement sur des textes peu structurés.

### Limites et risques

Seuil difficile à régler, tailles très irrégulières, non déterministe si le modèle change ; gain non garanti par rapport au découpage récursif (à évaluer).

### Implémentations open source

LangChain `SemanticChunker` (experimental), LlamaIndex `SemanticSplitterNodeParser`, Chonkie.

### Quand l'utiliser / quand l'éviter

Utiliser sur des textes longs sans titres (transcriptions, articles de blog) ; éviter quand la structure explicite existe.

## Structure-aware Chunking

### Définition

Découpage qui suit la structure logique et visuelle du document : titres, sections, listes, tableaux, figures, légendes, blocs de code, pages.

### Origine et publication

Docling (Auer et al., 2024) [@auer2024] produit un document structuré (layout, ordre de lecture, tables) et fournit des découpeurs hiérarchiques qui exploitent cette structure. Le principe lui-même est un pattern d'ingénierie.

### Problème résolu

Préserver l'intégrité des unités logiques (un tableau ne doit pas être coupé en deux), et attacher à chaque chunk son **chemin de titres**, qui lui sert de contexte.

### Fonctionnement détaillé

1. Convertir le document en arbre (sections, paragraphes, tableaux, figures) avec provenance (page, boîte englobante).
2. Créer un chunk par élément ou par section, en fusionnant les petits frères jusqu'à la taille cible et en découpant les gros éléments.
3. Sérialiser les tableaux (Markdown ou une ligne par enregistrement en répétant les en-têtes).
4. Préfixer le texte encodé par le chemin de titres, par exemple « Guide > Installation > Prérequis ».

### Architecture

```mermaid
flowchart LR
    F["PDF, DOCX, HTML"] --> DL["Docling : layout, tables, ordre de lecture"]
    DL --> TREE["Arbre : sections, tableaux, figures"]
    TREE --> HC["Découpeur hiérarchique"]
    HC --> TOK["Ajustement à la taille tokenizer"]
    TOK --> C["Chunks + chemin de titres + page"]
```
*Figure : Découpage guidé par la structure.*

### Déroulement d'une requête

Sans effet à la requête ; la page et le chemin de titres permettent des citations précises.

### Algorithme

```python
# Abstractions supposées : parse(file) -> tree ; node.children, node.kind, node.text, node.heading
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
    # une passe ultérieure fusionne les petits chunks frères et redécoupe les trop grands
```

### Coût et complexité

Dominé par l'analyse du layout (modèles de vision pour les PDF, GPU utile) ; découpage lui-même négligeable.

### Avantages

Chunks lisibles, tableaux intacts, citations par page, chemin de titres très informatif pour la recherche.

### Limites et risques

Dépend de la qualité de l'extraction ; documents mal titrés ou scannés ; sections de tailles très inégales.

### Implémentations open source

Docling (`HierarchicalChunker`, `HybridChunker`), LangChain `MarkdownHeaderTextSplitter` / `HTMLHeaderTextSplitter`, LlamaIndex `MarkdownNodeParser`, Unstructured (`chunk_by_title`).

### Quand l'utiliser / quand l'éviter

Défaut pour toute source structurée (Markdown, HTML, PDF, DOCX) ; inutile sur du texte plat.

## AST-based Chunking

### Définition

Découpage du code source selon son arbre syntaxique abstrait (AST) : fonctions, méthodes, classes, avec leurs signatures et commentaires.

### Origine et publication

Traité en détail dans le chapitre consacré au Code RAG (Tree-sitter, graphes de symboles). Les travaux sur la recherche de code pour la génération, comme RepoCoder [@zhang2023] et CodeRAG-Bench [@wang2024b], en motivent l'usage ; l'unité syntaxique comme chunk est un pattern d'ingénierie.

### Problème résolu

Ne jamais couper une fonction au milieu ; conserver le contexte de classe, de module et d'import.

### Fonctionnement détaillé

1. Analyser le fichier avec un parseur incrémental.
2. Un chunk par définition de premier niveau ; les grosses classes sont découpées par méthode avec un en-tête rappelant la classe.
3. Métadonnées : langage, symbole qualifié, lignes de début et de fin.

### Architecture

```mermaid
flowchart LR
    SRC["Fichier source"] --> P["Parseur : Tree-sitter"]
    P --> AST["AST"]
    AST --> DEF["Fonctions, classes, méthodes"]
    DEF --> C["Chunks + symbole + lignes"]
```
*Figure : Découpage du code par AST ; détails dans le chapitre Code RAG.*

### Déroulement d'une requête

Voir le chapitre Code RAG.

### Algorithme

```python
# Abstractions supposées : parse_ast(source, lang) -> tree ; tree.definitions() -> nodes
def ast_chunks(path, source, lang):
    for node in parse_ast(source, lang).definitions():
        header = f"# {path} :: {node.qualified_name}"
        yield {"text": header + "\n" + node.source, "lines": (node.start_line, node.end_line)}
```

### Coût et complexité

Analyse syntaxique rapide et incrémentale, sans GPU.

### Avantages

Unités sémantiquement complètes, citations à la ligne près.

### Limites et risques

Un parseur par langage ; fichiers générés ou minifiés ; fonctions très longues à redécouper.

### Implémentations open source

Tree-sitter, LlamaIndex `CodeSplitter`, LangChain `RecursiveCharacterTextSplitter.from_language`.

### Quand l'utiliser / quand l'éviter

Toujours pour le code ; inapplicable aux documents.

## Sliding Window et Overlap

### Définition

Fenêtres successives qui se recouvrent de `o` tokens (le pas vaut `n − o`), pour qu'une information située à la frontière de deux chunks apparaisse entière dans au moins l'un d'eux.

### Origine et publication

Technique classique de traitement de séquences longues, sans publication fondatrice pour le RAG.

### Problème résolu

Les coupures arbitraires séparent une question de sa réponse ou une définition de son terme.

### Fonctionnement détaillé

1. Choisir `n` (taille) et `o` (recouvrement), souvent une fraction modeste de `n`.
2. Le nombre de chunks devient environ `L / (n − o)` au lieu de `L / n`.
3. À l'assemblage du contexte, fusionner les chunks adjacents retrouvés ensemble pour ne pas dupliquer le recouvrement.

### Architecture

```mermaid
flowchart LR
    T["Texte de L tokens"] --> W1["Fenêtre 1 : 0 à n"]
    T --> W2["Fenêtre 2 : n-o à 2n-o"]
    T --> W3["Fenêtre 3 : ..."]
    W1 --> DEDUP["Fusion des adjacents à l'assemblage"]
    W2 --> DEDUP
    W3 --> DEDUP
```
*Figure : Fenêtres glissantes avec recouvrement.*

### Déroulement d'une requête

À l'assemblage, les chunks consécutifs d'un même document sont fusionnés en retirant le recouvrement.

### Algorithme

Voir `fixed_chunks(text, n, overlap)` ci-dessus ; la fusion à l'assemblage :

```python
def merge_adjacent(chunks):
    """chunks : dicts {doc, start, end, text}, offsets en caractères."""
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

### Coût et complexité

Stockage et embeddings multipliés par `n / (n − o)`.

### Avantages

Réduit les pertes aux frontières, simple.

### Limites et risques

Doublons dans le top-k (deux fenêtres voisines occupent deux places) ; coût accru.

### Implémentations open source

Paramètre `chunk_overlap` / `overlap` de tous les découpeurs LangChain, LlamaIndex, Haystack.

### Quand l'utiliser / quand l'éviter

Avec le découpage fixe ou récursif ; inutile avec un découpage structurel strict ou avec sentence-window.

## Parent-Child Retrieval

### Définition

On indexe de **petits chunks enfants** pour la recherche, mais on renvoie au LLM le **chunk parent** (section ou document) dont ils sont issus. Aussi appelé *Parent Document Retrieval* ou *small-to-big*.

### Origine et publication

Pattern d'ingénierie documenté par LangChain sous le nom `ParentDocumentRetriever` [@langchain-parentdoc] ; pas de publication académique fondatrice.

### Problème résolu

Résoudre la tension entre précision de l'embedding (petits chunks) et richesse du contexte (gros chunks).

### Fonctionnement détaillé

1. Découper chaque document en parents (sections ou documents entiers).
2. Découper chaque parent en enfants ; stocker `parent_id` dans les métadonnées des enfants.
3. Indexer seulement les enfants ; stocker les parents dans un *docstore* clé-valeur.
4. À la requête : rechercher les enfants, remonter aux parents distincts, les renvoyer dans l'ordre du meilleur enfant.

### Architecture

```mermaid
flowchart LR
    D["Document"] --> PS["Découpeur parent"]
    PS --> PAR["Parents"]
    PAR --> CS["Découpeur enfant"]
    CS --> CH["Enfants + parent_id"]
    CH --> VI["Index vectoriel"]
    PAR --> DS["Docstore clé-valeur"]
```
*Figure : Indexation parent-enfant.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant V as Index des enfants
    participant S as Docstore des parents
    O->>V: recherche top-k enfants
    V-->>O: enfants avec parent_id
    O->>O: dédupliquer les parent_id
    O->>S: get parents
    S-->>O: textes des parents
    O->>O: tronquer au budget de tokens
```
*Figure : Recherche sur les enfants, restitution des parents.*

### Algorithme

```python
# Abstractions supposées : child_index.search(q, k) -> [child] ; docstore.get(ids) -> [parent]
def parent_child_retrieve(query, k=20, max_parents=4):
    seen, order = set(), []
    for child in child_index.search(query, k):
        pid = child.metadata["parent_id"]
        if pid not in seen:
            seen.add(pid); order.append(pid)
    return docstore.get(order[:max_parents])
```

### Coût et complexité

Un stockage supplémentaire (docstore) ; contexte plus long donc génération plus coûteuse ; recherche inchangée.

### Avantages

Bonne précision de recherche et contexte complet ; simple à mettre en œuvre.

### Limites et risques

Les parents peuvent dépasser le budget de tokens ; un seul enfant pertinent fait entrer tout un parent bruité.

### Implémentations open source

LangChain `ParentDocumentRetriever` / `MultiVectorRetriever`, LlamaIndex `RecursiveRetriever`, Haystack `AutoMergingRetriever`.

### Quand l'utiliser / quand l'éviter

Utiliser pour la documentation technique sectionnée ; éviter quand les parents sont très longs et le contexte limité.

## Sentence-Window Retrieval

### Définition

On indexe des **phrases isolées** ; à la restitution, chaque phrase retrouvée est remplacée par une **fenêtre** de `w` phrases avant et après.

### Origine et publication

Pattern d'ingénierie de LlamaIndex (`SentenceWindowNodeParser` et `MetadataReplacementPostProcessor`) [@llamaindex-sentencewindow] ; pas de publication fondatrice.

### Problème résolu

Recherche très fine à la phrase, sans priver le LLM du contexte immédiat.

### Fonctionnement détaillé

1. Segmenter en phrases ; pour chaque phrase, stocker dans les métadonnées la fenêtre de `w` phrases voisines.
2. Encoder seulement la phrase.
3. Après la recherche (et le reranking éventuel), substituer le texte de la fenêtre au texte de la phrase.

### Architecture

```mermaid
flowchart LR
    T["Texte"] --> S["Phrases"]
    S --> N["Nœud : phrase + fenêtre en métadonnée"]
    N --> E["Embedding de la phrase seule"]
    E --> I["Index"]
    I --> R["Phrases retrouvées"]
    R --> MR["Remplacement par la fenêtre"]
    MR --> P["Prompt"]
```
*Figure : Sentence-window : recherche à la phrase, contexte en fenêtre.*

### Déroulement d'une requête

Recherche, reranking sur les phrases ou sur les fenêtres, puis substitution et fusion des fenêtres qui se chevauchent.

### Algorithme

```python
# Abstractions supposées : split_sentences, index.add(text, metadata), index.search(q, k)
def build_sentence_window(doc, w=3):
    s = split_sentences(doc.text)
    for i, sent in enumerate(s):
        window = " ".join(s[max(0, i - w): i + w + 1])
        index.add(sent, {"window": window, "doc": doc.id, "pos": i})

def retrieve_windows(query, k=6):
    return [hit.metadata["window"] for hit in index.search(query, k)]
```

### Coût et complexité

Un vecteur par phrase : index volumineux ; métadonnées dupliquées.

### Avantages

Très bonne précision de correspondance ; contexte local préservé.

### Limites et risques

Phrases courtes pauvres en signal (« Oui. », « Voir ci-dessous. ») ; volume d'index ; doublons de fenêtres.

### Implémentations open source

LlamaIndex `SentenceWindowNodeParser` + `MetadataReplacementPostProcessor`.

### Quand l'utiliser / quand l'éviter

Utiliser pour des textes denses de faits (rapports, normes) ; éviter pour du code et des tableaux.

## Auto-Merging Retrieval

### Définition

On construit une hiérarchie de chunks (par exemple grands, moyens, petits) ; on recherche sur les **feuilles**, puis, si une proportion suffisante des enfants d'un même parent est retrouvée, on **fusionne** ces enfants en leur parent.

### Origine et publication

Pattern d'ingénierie de LlamaIndex (`HierarchicalNodeParser` + `AutoMergingRetriever`) [@llamaindex-sentencewindow] ; pas de publication fondatrice.

### Problème résolu

Choisir dynamiquement la granularité du contexte : un passage isolé reste petit, une zone dense en résultats remonte au niveau supérieur.

### Fonctionnement détaillé

1. Découper hiérarchiquement, chaque nœud connaît son parent.
2. Indexer les feuilles ; stocker tous les niveaux dans le docstore.
3. Après recherche, pour chaque parent, calculer la part de ses enfants retrouvés.
4. Si la part dépasse un seuil configurable, remplacer les enfants par le parent ; répéter niveau par niveau.

### Architecture

```mermaid
flowchart TB
    L["Feuilles retrouvées"] --> G["Regroupement par parent"]
    G --> R["Ratio enfants retrouvés / enfants totaux"]
    R -->|"ratio ≥ seuil"| M["Remplacer par le parent"]
    R -->|"ratio < seuil"| K["Garder les feuilles"]
    M --> UP["Niveau supérieur"]
    UP --> G
    K --> OUT["Contexte final"]
    M --> OUT
```
*Figure : Fusion automatique des feuilles en parents.*

### Déroulement d'une requête

Recherche des feuilles, boucle de fusion locale, puis reranking éventuel des nœuds obtenus.

### Algorithme

```python
# Abstractions supposées : leaf_index.search(q, k) ; docstore.get(id) ; node.parent_id ; node.child_ids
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

### Coût et complexité

Docstore de tous les niveaux ; boucle de fusion négligeable ; contexte de taille variable.

### Avantages

Granularité adaptative, contexte cohérent quand une section entière est pertinente.

### Limites et risques

Seuil à régler ; taille de contexte imprévisible ; dépend d'une hiérarchie pertinente.

### Implémentations open source

LlamaIndex `AutoMergingRetriever`, Haystack `AutoMergingRetriever`.

### Quand l'utiliser / quand l'éviter

Utiliser pour de longs documents hiérarchiques (manuels, spécifications) ; éviter si la fenêtre du LLM est très contrainte.

## Hierarchical Chunking

### Définition

Indexation de **plusieurs niveaux** de granularité (document, section, paragraphe), éventuellement avec des **résumés** pour les niveaux supérieurs, et recherche sur un ou plusieurs niveaux.

### Origine et publication

La hiérarchie structurelle est un pattern d'ingénierie. Sa variante à résumés récursifs est RAPTOR (Sarthi et al., 2024) [@sarthi2024], qui regroupe les chunks par similarité, les résume, et répète pour construire un arbre ; RAPTOR est traité dans le chapitre consacré aux RAG à structure.

### Problème résolu

Répondre à la fois aux questions locales (un détail) et globales (de quoi parle ce document, quelles décisions dans ce chapitre).

### Fonctionnement détaillé

1. Construire l'arbre (structurel, ou par regroupement pour RAPTOR).
2. Produire le texte de chaque nœud interne : concaténation tronquée ou résumé LLM.
3. Indexer tous les niveaux dans le même index (*collapsed tree*) ou dans des index séparés (parcours de haut en bas).

### Architecture

```mermaid
flowchart TB
    DOC["Niveau document : résumé"] --> S1["Section 1 : résumé"]
    DOC --> S2["Section 2 : résumé"]
    S1 --> P1["Paragraphe"]
    S1 --> P2["Paragraphe"]
    S2 --> P3["Paragraphe"]
    DOC --> IDX["Index tous niveaux"]
    S1 --> IDX
    S2 --> IDX
    P1 --> IDX
    P2 --> IDX
    P3 --> IDX
```
*Figure : Index hiérarchique multi-niveaux.*

### Déroulement d'une requête

Soit recherche unique sur tous les niveaux, soit descente : trouver les sections pertinentes, puis chercher dans leurs paragraphes.

### Algorithme

```python
# Abstractions supposées : llm_summarize(text) -> str ; index.add(text, meta) ; node.children
def index_tree(node, level=0):
    if node.children:
        for c in node.children: index_tree(c, level + 1)
        text = llm_summarize("\n".join(c.text for c in node.children))
    else:
        text = node.text
    node.text = text
    index.add(text, {"level": level, "node_id": node.id, "parent": node.parent_id})
```

### Coût et complexité

Un appel LLM par nœud interne si résumés ; index plus volumineux ; recalcul des ancêtres à chaque modification.

### Avantages

Questions globales et locales servies par le même index.

### Limites et risques

Coût d'ingestion LLM, résumés potentiellement infidèles, mise à jour incrémentale complexe.

### Implémentations open source

LlamaIndex `HierarchicalNodeParser`, implémentation de référence RAPTOR, Docling `HierarchicalChunker` pour le niveau structurel.

### Quand l'utiliser / quand l'éviter

Utiliser pour des corpus de longs documents peu volatils ; éviter pour des sources qui changent en permanence.

## Late Chunking

### Définition

On encode **le document entier** (ou une longue fenêtre) avec un modèle d'embedding à contexte long, puis on découpe **après** l'encodeur : l'embedding d'un chunk est la moyenne des embeddings de tokens de son intervalle, qui ont « vu » tout le document.

### Origine et publication

Günther et al., 2024 [@gunther2024].

### Problème résolu

Un chunk encodé seul perd ses références au reste du document (pronoms, nom du produit cité plus haut). Le late chunking injecte ce contexte sans appel LLM.

### Fonctionnement détaillé

1. Déterminer les frontières des chunks (n'importe quelle stratégie) en positions de tokens.
2. Passer tout le document (dans la limite de la fenêtre du modèle) dans l'encodeur, en récupérant **tous** les états de tokens.
3. Pour chaque chunk `[a, b)`, calculer `e = moyenne(H[a:b])` (*mean pooling* restreint), puis normaliser.
4. Pour les documents plus longs que la fenêtre, traiter par grandes fenêtres chevauchantes.

### Architecture

```mermaid
flowchart LR
    D["Document entier"] --> ENC["Encodeur à contexte long"]
    ENC --> H["États de tous les tokens"]
    B["Frontières des chunks"] --> POOL["Mean pooling par intervalle"]
    H --> POOL
    POOL --> E["Un embedding contextualisé par chunk"]
```
*Figure : Late chunking : découper après l'encodeur.*

### Déroulement d'une requête

Inchangé : la requête est encodée normalement et comparée aux embeddings de chunks.

### Algorithme

```python
# Abstraction supposée : encoder_token_states(text) -> (H: array[n_tokens, dim], offsets: list[(start_char, end_char)])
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

### Coût et complexité

Un passage d'encodeur par document au lieu d'un par chunk, mais à longue séquence (coût d'attention quadratique) ; aucun appel LLM ; nécessite un modèle supportant le mean pooling et un long contexte.

### Avantages

Contexte global gratuit à la requête ; compatible avec toute stratégie de frontières ; les auteurs rapportent des gains de recherche sur plusieurs jeux BEIR [@gunther2024].

### Limites et risques

Limité à la fenêtre de l'encodeur ; inutilisable avec des API qui ne renvoient que le vecteur poolé ; réencodage du document entier à chaque modification.

### Implémentations open source

Dépôt de référence des auteurs (jina-ai/late-chunking), Chonkie ; implémentable avec sentence-transformers ou transformers en récupérant les états de tokens.

### Quand l'utiliser / quand l'éviter

Utiliser pour des documents de longueur moyenne riches en coréférences ; éviter pour du code (préférer AST + en-têtes) ou des documents très longs.

## Contextual Chunking et Contextual Retrieval

### Définition

Avant l'indexation, un LLM rédige pour chaque chunk un **court contexte** qui le situe dans le document ; ce contexte est préfixé au chunk, puis le texte enrichi est indexé à la fois en dense (*contextual embeddings*) et en BM25 (*contextual BM25*).

### Origine et publication

Billet technique d'Anthropic, 2024, « Introducing Contextual Retrieval » [@anthropic2024contextual]. Il s'agit d'une publication d'ingénieurs, non d'un article évalué par les pairs.

### Problème résolu

Un chunk comme « Le chiffre d'affaires a augmenté de 3 % sur le trimestre » ne dit ni quelle entreprise ni quel trimestre ; ni l'embedding ni BM25 ne peuvent le relier à la requête.

### Fonctionnement détaillé

1. Pour chaque chunk, envoyer au LLM le **document complet** puis le chunk, avec une consigne du type : « Voici le document ; voici le chunk à situer ; donne un contexte court et succinct pour situer ce chunk dans le document afin d'améliorer sa recherche ; réponds uniquement par ce contexte » [@anthropic2024contextual].
2. Préfixer la réponse (de l'ordre de quelques dizaines à une centaine de tokens selon la source) au chunk.
3. Indexer le texte enrichi en dense et en BM25, puis fusionner ; un reranking peut suivre.
4. **Prompt caching** : le document étant identique pour tous ses chunks, il est placé en tête du prompt et mis en cache ; seuls le chunk et la consigne varient. Cela réduit fortement le coût de cette étape.

**Résultats rapportés par la source** [@anthropic2024contextual] : sur leurs jeux d'évaluation, les auteurs rapportent une baisse du taux d'échec de recherche top-20 de 35 % avec les seuls contextual embeddings, de 49 % en combinant contextual embeddings et contextual BM25, et de 67 % en ajoutant un reranking ; ils estiment le coût de génération des contextes à environ 1,02 dollar par million de tokens de document avec prompt caching, avec le modèle et les tarifs de l'époque.

### Architecture

```mermaid
flowchart LR
    D["Document complet"] --> CACHE["Préfixe mis en cache"]
    CH["Chunk i"] --> PR["Prompt : document + chunk + consigne"]
    CACHE --> PR
    PR --> LLM["LLM léger"]
    LLM --> CTX["Contexte succinct"]
    CTX --> CAT["Contexte + chunk"]
    CH --> CAT
    CAT --> EMB["Contextual embeddings"]
    CAT --> BM["Contextual BM25"]
```
*Figure : Génération du contexte par chunk et double indexation.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant I as Indexeur
    participant L as LLM
    participant E as Embeddings
    participant X as Index hybride
    loop pour chaque chunk du document
        I->>L: document en cache, chunk, consigne
        L-->>I: contexte succinct
        I->>E: encoder contexte et chunk
        E-->>I: vecteur
        I->>X: upsert dense et BM25
    end
```
*Figure : Séquence d'ingestion avec contextual retrieval ; la requête utilisateur suit le pipeline hybride habituel.*

### Algorithme

```python
# Abstractions supposées : llm(prompt, cache_prefix=None) -> str ; embed ; bm25_index ; vec_index
CONTEXT_INSTR = ("Voici le chunk à situer dans le document :\n<chunk>\n{chunk}\n</chunk>\n"
                 "Donne un contexte court et succinct pour situer ce chunk dans le document "
                 "afin d'améliorer sa recherche. Réponds uniquement par ce contexte.")

def contextualize_document(doc, chunks):
    prefix = f"<document>\n{doc.text}\n</document>"          # identique pour tous les chunks : mis en cache
    for c in chunks:
        ctx = llm(CONTEXT_INSTR.format(chunk=c.text), cache_prefix=prefix)
        enriched = ctx.strip() + "\n\n" + c.text
        vec_index.upsert(c.id, embed([enriched])[0], {**c.metadata, "context": ctx})
        bm25_index.upsert(c.id, enriched)
```

### Coût et complexité

Un appel LLM par chunk à l'ingestion, avec un prompt de la taille du document (d'où l'intérêt du cache de préfixe ; en local, le cache de préfixe des serveurs d'inférence de type vLLM ou SGLang [@kwon2023; @zheng2023] joue ce rôle) ; aucun coût supplémentaire à la requête hormis des chunks un peu plus longs.

### Avantages

Gains rapportés importants, compatible avec toute stratégie de découpage et avec l'hybride ; le contexte est lisible et stockable en métadonnée.

### Limites et risques

Coût d'ingestion et temps de traitement élevés sur gros corpus ; documents plus longs que la fenêtre du LLM ; contexte halluciné possible ; réindexation à chaque changement du LLM de contextualisation ; fuite d'information si un document confidentiel est envoyé à une API externe (à proscrire ici : LLM local).

### Implémentations open source

Pattern reproduit dans des exemples LlamaIndex, LangChain et Haystack ; facile à implémenter avec tout serveur d'inférence local supportant le cache de préfixe.

### Quand l'utiliser / quand l'éviter

Utiliser pour des corpus de valeur, relativement stables, aux chunks peu autonomes (rapports financiers, contrats, documentation interne) ; éviter pour des flux à forte volumétrie et faible valeur (logs).

## Compression du contexte

### Définition

Réduire le contexte récupéré avant la génération : ne garder que les phrases utiles (extractif), le résumer (abstractif) ou supprimer les tokens peu informatifs.

### Origine et publication

- **RECOMP** (Xu et al., 2023) [@xu2023] : compresseurs extractif (sélection de phrases) et abstractif (résumé par un petit modèle), entraînés pour la tâche ; la compression peut produire un résultat vide quand les documents n'aident pas (*selective augmentation*).
- **LongLLMLingua** (Jiang et al., 2023) [@jiang2023] : compression de prompt sensible à la question, du grossier (documents) au fin (tokens), avec réordonnancement des documents et taux de compression dynamiques, fondée sur la perplexité calculée par un petit modèle de langage.

### Problème résolu

Réduire le coût et la latence de génération, rester dans la fenêtre du LLM, et limiter la distraction causée par des passages non pertinents.

### Fonctionnement détaillé

1. **Extractif** : scorer chaque phrase par rapport à la question (cross-encoder ou compresseur dédié), garder les meilleures dans l'ordre d'origine.
2. **Abstractif** : un petit modèle résume les passages au regard de la question.
3. **Par tokens** (LongLLMLingua) : estimer l'importance des documents puis des tokens conditionnellement à la question et supprimer les moins informatifs jusqu'au budget.

### Architecture

```mermaid
flowchart LR
    R["Passages reranked"] --> EX["Extractif : phrases utiles"]
    R --> AB["Abstractif : résumé ciblé"]
    R --> TK["Élagage de tokens"]
    EX --> BUD["Budget de tokens"]
    AB --> BUD
    TK --> BUD
    BUD --> P["Prompt compressé"]
```
*Figure : Trois familles de compression du contexte.*

### Déroulement d'une requête

Étape locale entre le reranking et la génération ; un appel de petit modèle supplémentaire pour les variantes abstractive et par tokens.

### Algorithme

```python
# Abstractions supposées : split_sentences ; sentence_scorer(q, sents) -> list[float] ; ntok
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
    return [s for _, _, s in sorted(kept)]                 # ordre d'origine ; liste vide possible
```

### Coût et complexité

Un modèle de scoring ou de résumé de plus ; gain sur le nombre de tokens de génération.

### Avantages

Prompts plus courts, moins de bruit ; gains de qualité et de coût rapportés par les auteurs respectifs [@xu2023; @jiang2023].

### Limites et risques

Perte de nuances, citations moins précises (une phrase extraite perd son voisinage), résumé possiblement infidèle.

### Implémentations open source

LLMLingua (dépôt Microsoft, inclut LongLLMLingua), dépôt RECOMP, LangChain `ContextualCompressionRetriever`, LlamaIndex `LongLLMLinguaPostprocessor`.

### Quand l'utiliser / quand l'éviter

Utiliser quand la fenêtre du LLM local est petite ou que les passages sont longs ; éviter quand la citation exacte est exigée.

## Ordonnancement du contexte et lost in the middle

### Définition

Choisir l'**ordre** dans lequel les passages sont présentés au LLM.

### Origine et publication

Liu et al., 2023 [@liu2023] : sur des tâches de question-answering multi-documents et de récupération clé-valeur, les performances des modèles étudiés sont meilleures quand l'information pertinente est au **début** ou à la **fin** du contexte, et se dégradent quand elle est au milieu (courbe en U), selon les auteurs.

### Problème résolu

Éviter que le meilleur passage soit noyé au milieu d'un long contexte.

### Fonctionnement détaillé

1. Partir de la liste triée par pertinence décroissante.
2. Placer alternativement les passages en tête et en queue, de sorte que les plus pertinents soient aux extrémités et les moins pertinents au centre.
3. Mieux encore, réduire le nombre de passages (reranking, seuil, compression).

### Architecture

```mermaid
flowchart LR
    L["Liste triée 1, 2, 3, 4, 5"] --> RO["Réordonnancement aux extrémités"]
    RO --> O["Ordre : 1, 3, 5, 4, 2"]
    O --> P["Prompt"]
```
*Figure : Placer les passages les plus pertinents aux extrémités du contexte.*

### Déroulement d'une requête

Étape locale juste avant la construction du prompt.

### Algorithme

```python
def reorder_extremes(ranked):
    """ranked : passages du plus au moins pertinent -> plus pertinents aux deux extrémités."""
    head, tail = [], []
    for i, p in enumerate(ranked):
        (head if i % 2 == 0 else tail).append(p)
    return head + tail[::-1]

# reorder_extremes([1, 2, 3, 4, 5]) -> [1, 3, 5, 4, 2]
```

### Coût et complexité

Négligeable.

### Avantages

Gratuit, sans modèle.

### Limites et risques

L'effet dépend du modèle et de la longueur du contexte ; il ne remplace pas la réduction du nombre de passages ; l'ordre logique (chronologique, ordre du document) peut être plus important pour certaines tâches.

### Implémentations open source

LangChain `LongContextReorder`, LlamaIndex `LongContextReorder`, Haystack `LostInTheMiddleRanker`.

### Quand l'utiliser / quand l'éviter

Utiliser dès que le contexte contient plus de quelques passages ; préférer l'ordre du document pour les extraits consécutifs d'un même texte.

## Métadonnées à conserver par chunk

Chaque chunk est un enregistrement autonome. Les métadonnées servent au filtrage (ACL, collection), à la citation, à la déduplication et à l'indexation incrémentale.

*Tableau : Métadonnées minimales d'un chunk.*

| Champ | Exemple | Usage |
|---|---|---|
| `chunk_id` | hash de `source_id + offsets + version` | Identité stable, upsert |
| `source_id`, `uri` | chemin, URL, dépôt + commit | Citation, suppression par source |
| `page`, `bbox` | page 12, boîte englobante | Citation PDF |
| `lines` | 120-164 | Citation code et logs |
| `heading_path` | Guide > Installation > GPU | Contexte, filtres, affichage |
| `content_hash` | SHA-256 du texte normalisé | Détection de changement |
| `acl` | groupes autorisés | Filtrage à la requête |
| `mtime`, `indexed_at` | horodatages | Fraîcheur, purge |
| `embed_model`, `chunker_version` | identifiants | Réindexation ciblée |
| `lang`, `mime`, `kind` | fr, application/pdf, table | Routage, analyseur |
| `parent_id`, `prev_id`, `next_id` | identifiants | Parent-child, fenêtres |

L'ACL doit être appliquée **dans** la requête à l'index (filtre pendant le parcours), jamais seulement après, pour ne pas fuiter d'information ni appauvrir le top-k (voir l'état de l'art, section « Bases vectorielles »).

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
*Figure : Modèle de données source, document, chunk, vecteur.*

## Indexation incrémentale

### Principes

1. **Empreintes** : un hash du fichier source décide s'il faut le retraiter ; un hash par chunk décide s'il faut réencoder (un fichier modifié ne change souvent que quelques chunks).
2. **Identifiants stables** : dérivés de la source et de la position logique (chemin de titres, symbole), pas d'un compteur, pour que l'upsert remplace au lieu de dupliquer.
3. **Tombstones** : une source supprimée ou devenue inaccessible est marquée, puis ses chunks sont supprimés de **tous** les index (vectoriel, lexical, docstore) dans la même opération logique.
4. **Changement de modèle d'embedding** : les vecteurs sont incomparables ; on construit une nouvelle collection en parallèle (*blue/green*), on la valide par évaluation, puis on bascule un alias. Les champs `embed_model` et `chunker_version` permettent de cibler la réindexation.
5. **Cohérence** : journal des opérations (*outbox*) pour rejouer une indexation interrompue ; idempotence de chaque étape.

```mermaid
stateDiagram-v2
    [*] --> Detecte
    Detecte --> Inchange : hash identique
    Detecte --> Modifie : hash différent
    Detecte --> Supprime : source absente
    Modifie --> Decoupe
    Decoupe --> Diff : comparer hash des chunks
    Diff --> Upsert : chunks nouveaux ou modifiés
    Diff --> Tombstone : chunks disparus
    Supprime --> Tombstone
    Upsert --> Indexe
    Tombstone --> Purge
    Purge --> Indexe
    Inchange --> [*]
    Indexe --> [*]
```
*Figure : Cycle de vie d'une source en indexation incrémentale.*

```python
# Abstractions supposées : list_sources() ; load_state(source_id) -> {file_hash, chunk_hashes}
#   chunk(source) -> [chunk] ; sha256(text) ; upsert(chunks) ; delete(chunk_ids) ; save_state(...)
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
    for sid in known_source_ids() - seen:                       # sources supprimées
        delete(load_state(sid).chunk_hashes.keys()); drop_state(sid)
```

## Stratégie par type de document

*Tableau : Type de document et stratégie de découpage recommandée.*

| Type | Découpage | Enrichissement | Métadonnées clés | Remarque |
|---|---|---|---|---|
| Code source | AST par fonction / classe | En-tête chemin + symbole | Dépôt, commit, lignes, symbole | Voir chapitre Code RAG ; BM25 indispensable |
| Markdown, RST | Par titres + récursif | Chemin de titres | heading_path, ancre | Blocs de code non coupés |
| PDF scientifique | Structurel (Docling) | Titre du papier, section, contextual retrieval | Page, bbox, section | Tableaux et légendes à part |
| Tableurs, CSV | Par ligne ou bloc de lignes | En-têtes répétés, nom de feuille | Feuille, plage | Questions agrégées : outil SQL plutôt que RAG |
| Logs | Par fenêtre temporelle ou événement | Hôte, service, niveau | Horodatage, lignes | BM25 prioritaire ; pas d'overlap |
| Transcriptions audio | Par tour de parole ou segment sémantique | Locuteur, titre de réunion | Horodatages début et fin | Horodatage = citation |
| Pages web, wiki | Structurel HTML | Titre de page, fil d'Ariane | URL, date | Retirer menus et pieds de page |

## Synthèse des stratégies

*Tableau : Comparaison des stratégies de découpage et d'assemblage.*

| Stratégie | Nature | Coût d'ingestion | LLM à l'ingestion | Contexte restitué | Source |
|---|---|---|---|---|---|
| Fixed-size | Découpage | Très faible | Non | Chunk | Pattern |
| Recursive | Découpage | Très faible | Non | Chunk | Pattern |
| Semantic | Découpage | Moyen | Non | Chunk | Pattern |
| Structure-aware | Découpage | Moyen à élevé | Non | Chunk + titres | [@auer2024] |
| Parent-child | Assemblage | Faible | Non | Parent | [@langchain-parentdoc] |
| Sentence-window | Assemblage | Moyen | Non | Fenêtre | [@llamaindex-sentencewindow] |
| Auto-merging | Assemblage | Moyen | Non | Variable | [@llamaindex-sentencewindow] |
| Hierarchical | Indexation | Élevé si résumés | Optionnel | Multi-niveaux | [@sarthi2024] |
| Late chunking | Embedding | Moyen | Non | Chunk | [@gunther2024] |
| Contextual retrieval | Enrichissement | Élevé | Oui | Chunk + contexte | [@anthropic2024contextual] |

**Recommandation par défaut de ce document** (à valider par évaluation) : découpage structurel (Docling) ou AST selon le type, taille cible moyenne en tokens de l'encodeur, chemin de titres en préfixe, parent-child pour l'assemblage, contextual retrieval activable pour les collections de forte valeur, reranking puis ordonnancement aux extrémités.
