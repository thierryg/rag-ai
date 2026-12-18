# RAG hiérarchique et structuré

Les familles des chapitres précédents traitent le corpus comme un **ensemble plat de passages** (*chunks*) : on encode chaque passage, on cherche les plus proches voisins de la requête, puis on les injecte dans le prompt. Ce modèle atteint ses limites dans deux situations :

1. **Les questions globales** (*query-focused summarization*) : « Quels sont les grands thèmes de ce corpus ? », « Quels risques reviennent dans l'ensemble des rapports d'incident ? ». Aucun passage isolé ne contient la réponse. Elle émerge de l'agrégation de tout le corpus.
2. **Les questions relationnelles et multi-sauts** (*multi-hop*) : « Quel fournisseur du composant X a aussi livré le client Y ? ». La réponse demande de suivre des relations entre entités dispersées dans des documents différents.

Ce chapitre présente les approches qui ajoutent au corpus une **structure explicite** : un graphe d'entités et de relations (GraphRAG, LightRAG, HippoRAG, Knowledge Graph RAG) ou un arbre de résumés (RAPTOR, Hierarchical RAG). Le survey de Peng et al. propose un cadre commun pour la famille « Graph RAG », en trois étapes : indexation fondée sur le graphe (*G-Indexing*), recherche guidée par le graphe (*G-Retrieval*) et génération enrichie par le graphe (*G-Generation*) [@peng2024].

Pour les choix d'outillage (stockage de graphe dans PostgreSQL, Apache AGE ou Neo4j, statut de Kùzu, coût d'indexation de GraphRAG dans la plateforme), se reporter à l'état de l'art du projet (`docs/research/01-ETAT_DE_L_ART.md`, sections « Méthodes d'indexation spécialisées » et « Graphe de code »). Le **graphe de code** (appels, imports, héritage), extrait par analyse statique et non par LLM, est traité dans le chapitre consacré au Code RAG.

```mermaid
flowchart TB
    R["RAG structuré"] --> G["Famille graphe"]
    R --> H["Famille hiérarchique"]
    G --> G1["GraphRAG (Microsoft)"]
    G --> G2["LazyGraphRAG"]
    G --> G3["LightRAG"]
    G --> G4["HippoRAG"]
    G --> G5["Knowledge Graph RAG"]
    G5 --> G6["Think-on-Graph"]
    G5 --> G7["G-Retriever"]
    H --> H1["RAPTOR"]
    H --> H2["Hierarchical RAG et Tree-based Retrieval"]
    X["Patterns transverses"] --> X1["Entity-centric Retrieval"]
    X --> X2["Multi-hop Retrieval sur graphe"]
```
*Figure : cartographie des approches structurées présentées dans ce chapitre.*

## Recherche vectorielle vs relationnelle vs graphe

Avant de détailler les techniques, il faut distinguer trois **modèles de recherche**. Ils ne s'excluent pas : la plupart des systèmes de Graph RAG utilisent la recherche vectorielle comme **point d'entrée** dans le graphe (on retrouve les entités proches de la requête par similarité d'embeddings), puis la navigation dans le graphe pour l'expansion.

- **Recherche vectorielle** : chaque objet est un point dans un espace d'embeddings. La requête est encodée dans le même espace et on renvoie les *k* plus proches voisins (ANN, *Approximate Nearest Neighbors*, par exemple HNSW [@malkov2016]). Elle capte la **similarité sémantique** mais ignore les relations explicites.
- **Recherche relationnelle** : les données sont des tables typées reliées par des clés. La requête SQL exprime des **filtres exacts, des jointures et des agrégations**. Les relations sont exactes, mais il faut connaître le schéma, et la similarité sémantique est absente (sauf extension vectorielle de type pgvector).
- **Recherche dans un graphe** : les données sont des nœuds et des arêtes typées. Les requêtes expriment des **parcours** (voisinage à *n* sauts, plus court chemin, motifs) ou des algorithmes globaux (PageRank, détection de communautés). Deux modèles coexistent : le **property graph** (nœuds et arêtes portant des propriétés, interrogé en Cypher, en openCypher ou en GQL) et le **RDF** (triplets sujet-prédicat-objet, interrogé en SPARQL).

*Tableau : comparaison des trois modèles de recherche.*

| Critère | Vectorielle | Relationnelle | Graphe |
|---|---|---|---|
| Modèle de données | Vecteurs denses + métadonnées | Tables, clés étrangères | Nœuds, arêtes typées, propriétés ou triplets |
| Requêtes typiques | « Passages qui parlent de X » | Filtres, jointures, `GROUP BY` | Voisinage, chemins, motifs, PageRank |
| Forces | Sémantique floue, synonymes, multilingue | Exactitude, transactions, agrégats | Multi-sauts, relations explicites, explicabilité |
| Faiblesses | Aucune relation, *top-k* myope | Schéma rigide, pas de sémantique | Construction coûteuse, qualité de l'extraction |
| Exemples de moteurs | Qdrant, Milvus, pgvector, FAISS | PostgreSQL, SQLite | Neo4j, Apache AGE, Memgraph, moteurs RDF |
| Usage en RAG | Recherche de premier niveau | Filtres d'ACL, métadonnées, code | Expansion, multi-sauts, résumés globaux |

```mermaid
flowchart LR
    Q["Requête utilisateur"] --> V["Recherche vectorielle (ANN)"]
    Q --> S["Recherche relationnelle (SQL)"]
    V --> E["Entités et passages d'entrée"]
    S --> F["Filtres exacts (ACL, dates, types)"]
    E --> T["Parcours de graphe (n sauts, PPR)"]
    F --> T
    T --> C["Sous-graphe + passages sources"]
    C --> L["LLM générateur"]
    L --> A["Réponse citée"]
```
*Figure : combinaison typique des trois modèles — le vectoriel trouve les points d'entrée, le relationnel filtre, le graphe étend.*

**Analyse.** Dans un RAG local destiné à un public d'ingénieurs, PostgreSQL peut porter les trois modèles : pgvector pour l'ANN, les tables pour les filtres, et des tables d'arêtes interrogées par CTE récursives (`WITH RECURSIVE`) pour les parcours de faible profondeur. Une base orientée graphe ne se justifie que si les parcours deviennent profonds, fréquents ou algorithmiques (PageRank personnalisé, Leiden à grande échelle). C'est la position retenue dans l'état de l'art du projet.

## GraphRAG (Microsoft)

### Définition

GraphRAG est une méthode de Microsoft Research qui construit, **par LLM**, un graphe d'entités et de relations à partir d'un corpus textuel, le partitionne en **communautés hiérarchiques** et pré-génère un **résumé par communauté**. Ces résumés servent à répondre aux questions globales par une agrégation de type *map-reduce* [@edge2024].

### Origine et publication

Edge et al., « From Local to Global: A Graph RAG Approach to Query-Focused Summarization », Microsoft Research, arXiv, 2024 [@edge2024]. L'implémentation de référence est le projet open source `graphrag` de Microsoft. Le mode de **recherche locale** décrit ci-dessous provient de cette implémentation et de sa documentation, et non de l'article, centré sur la recherche globale.

### Problème résolu

Le RAG vectoriel classique échoue sur les questions de **synthèse globale** (*sensemaking*) : la requête « quels sont les thèmes principaux ? » ne ressemble sémantiquement à aucun passage, et même si elle y ressemblait, *k* passages ne couvrent pas un corpus entier. À l'inverse, injecter tout le corpus dépasse la fenêtre de contexte. GraphRAG pré-calcule à l'indexation une synthèse hiérarchique du corpus que la requête peut exploiter à différents niveaux de granularité [@edge2024].

### Fonctionnement détaillé

**Indexation** (hors ligne, coûteuse) :

1. **Découpage** : les documents sources sont découpés en *text units* (chunks). La taille des chunks est un compromis : des chunks plus longs réduisent le nombre d'appels LLM mais diminuent le rappel de l'extraction, ce que les auteurs observent [@edge2024].
2. **Extraction des éléments** : pour chaque chunk, un LLM extrait les **entités** (nom, type, description), les **relations** entre entités (source, cible, description) et, en option, les **claims** (affirmations factuelles : sujet, objet, type, statut, période, description). Les prompts sont adaptés au domaine par quelques exemples (*few-shot*).
3. **Gleanings** : le LLM est relancé une ou plusieurs fois pour lui demander s'il a manqué des entités, ce qui augmente le rappel sans agrandir les chunks [@edge2024].
4. **Résumé des éléments** : une même entité est extraite de nombreux chunks. Ses descriptions sont fusionnées puis résumées par le LLM en une description unique. Il en va de même pour les relations.
5. **Construction du graphe** : les entités deviennent des nœuds, les relations des arêtes pondérées (par exemple par le nombre d'occurrences).
6. **Détection de communautés** : l'algorithme de **Leiden** partitionne le graphe de façon **hiérarchique**, récursivement, jusqu'à obtenir des communautés de petite taille. On obtient des niveaux C0 (racine, peu de grandes communautés) à Cn (feuilles, nombreuses petites communautés) [@edge2024].
7. **Rapports de communauté** : pour chaque communauté de chaque niveau, le LLM rédige un **community report** (titre, résumé, constats clés, note d'importance). Pour les communautés feuilles, il s'appuie sur les descriptions des entités, des relations et des claims, triées par degré. Pour les niveaux supérieurs, quand le contenu dépasse la fenêtre, il substitue aux éléments bruts les rapports des sous-communautés.
8. **Embeddings** : les descriptions d'entités, les text units et, selon la configuration, les rapports sont encodés pour la recherche locale.

**Recherche globale** (map-reduce sur les rapports) :

1. On choisit un **niveau de communauté** (plus le niveau est bas, plus les rapports sont nombreux et fins, plus la requête est coûteuse).
2. Les rapports du niveau sont mélangés puis regroupés en lots de taille fixe (en tokens).
3. **Map** : pour chaque lot, en parallèle, le LLM produit une réponse intermédiaire et une **note d'utilité** (de 0 à 100 dans l'article). Les réponses de note nulle sont écartées [@edge2024].
4. **Reduce** : les réponses intermédiaires sont triées par note décroissante et ajoutées au contexte jusqu'à la limite de tokens. Le LLM rédige alors la réponse globale.

**Recherche locale** (implémentation de référence) :

1. Le LLM ou un encodeur identifie les **entités** pertinentes : on compare l'embedding de la requête aux embeddings des descriptions d'entités.
2. À partir de ces entités, on collecte les **text units** associées, les **relations** sortantes et entrantes, les **claims** (*covariates*) et les **rapports** des communautés auxquelles elles appartiennent.
3. Chaque source reçoit une part de budget de tokens. Les candidats sont classés (par exemple par nombre de relations), puis tronqués pour tenir dans la fenêtre.
4. Le LLM génère la réponse à partir de ce contexte mixte, en citant les identifiants des éléments.

### Architecture

```mermaid
flowchart TB
    D["Documents sources"] --> C["Text units (chunks)"]
    C --> X["Extraction LLM : entités, relations, claims"]
    X --> GL["Gleanings (relances)"]
    GL --> SU["Résumé des descriptions"]
    SU --> G["Graphe entités-relations"]
    G --> LE["Leiden hiérarchique"]
    LE --> CR["Rapports de communautés C0..Cn"]
    SU --> EM["Embeddings des entités"]
    C --> EMT["Embeddings des text units"]
    CR --> GS["Recherche globale (map-reduce)"]
    EM --> LS["Recherche locale"]
    EMT --> LS
    CR --> LS
    G --> LS
```
*Figure : pipeline d'indexation de GraphRAG et ses deux modes de recherche.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant S as Store des rapports
    participant M as LLM (map)
    participant R as LLM (reduce)
    U->>O: Question globale
    O->>S: Charger les rapports du niveau choisi
    S-->>O: Rapports de communautés
    O->>O: Mélanger et découper en lots
    par Lots en parallèle
        O->>M: Lot 1 + question
        M-->>O: Réponse partielle + note d'utilité
    and
        O->>M: Lot N + question
        M-->>O: Réponse partielle + note d'utilité
    end
    O->>O: Écarter les notes nulles, trier, tronquer au budget
    O->>R: Réponses partielles triées + question
    R-->>O: Réponse globale
    O-->>U: Réponse avec références aux rapports
```
*Figure : recherche globale de GraphRAG — map en parallèle sur des lots de rapports de communautés, puis reduce.*

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant V as Index vectoriel
    participant G as Graphe
    participant L as LLM
    U->>O: Question sur une entité précise
    O->>V: Embedding de la question vs descriptions d'entités
    V-->>O: Entités les plus proches
    O->>G: Voisinage des entités
    G-->>O: Relations, claims, communautés
    O->>V: Text units liées aux entités
    V-->>O: Passages sources
    O->>O: Classer, répartir le budget de tokens, tronquer
    O->>L: Contexte mixte + question
    L-->>O: Réponse citant entités et passages
    O-->>U: Réponse
```
*Figure : recherche locale de GraphRAG — ancrage vectoriel sur les entités puis expansion dans le graphe.*

### Algorithme

```python
# Abstractions supposées :
#   llm(prompt) -> str ; llm_json(prompt) -> dict
#   embed(text) -> vecteur ; leiden_hierarchical(graph) -> {niveau: [communauté]}
#   chunk(doc, size) -> [str] ; count_tokens(text) -> int

def index_graphrag(documents, chunk_size, max_gleanings):
    graph = Graph()
    for doc in documents:
        for unit in chunk(doc, chunk_size):
            elements = llm_json(EXTRACT_PROMPT.format(text=unit))
            for _ in range(max_gleanings):  # relances pour améliorer le rappel
                more = llm_json(GLEAN_PROMPT.format(text=unit, already=elements))
                if not more["entities"] and not more["relations"]:
                    break
                elements = merge(elements, more)
            graph.add(elements, source=unit)
    for node in graph.nodes():  # fusion des descriptions multiples
        node.description = llm(SUMMARIZE_PROMPT.format(items=node.descriptions))
        node.vector = embed(node.description)
    levels = leiden_hierarchical(graph)
    reports = {}
    for level in sorted(levels, reverse=True):  # des feuilles vers la racine
        for community in levels[level]:
            context = community_context(community, reports)  # sous-rapports si trop long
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

### Coût et complexité

- **Indexation** : au moins un appel LLM par chunk, multiplié par (1 + nombre de gleanings), plus un appel par entité ou relation à fusionner, plus un appel par communauté et par niveau. C'est **le** poste de coût dominant. L'état de l'art du projet le qualifie de « très coûteux » en mode standard.
- **Recherche globale** : un appel *map* par lot de rapports, plus un appel *reduce*. Le coût croît avec le nombre de communautés du niveau choisi. Les appels *map* sont parallélisables, mais la latence reste supérieure à celle d'un RAG vectoriel.
- **Recherche locale** : une recherche vectorielle, quelques lectures de graphe et un seul appel LLM. Le coût est proche d'un RAG avancé.
- **Stockage** : graphe, rapports, embeddings d'entités et de text units ; modeste au regard du coût de calcul.
- **Mise à jour** : l'ajout de documents peut modifier la partition en communautés et imposer de régénérer des rapports. L'incrémental est plus délicat que dans un index vectoriel.

### Avantages

- Répond aux questions de **synthèse globale**, hors de portée du RAG vectoriel. Les auteurs rapportent des réponses plus complètes (*comprehensiveness*) et plus diversifiées que celles d'un RAG naïf, sur deux corpus de l'ordre du million de tokens, évaluées par un LLM juge [@edge2024].
- Les rapports de communauté forment une **carte navigable** du corpus, réutilisable hors RAG (exploration, audit).
- Le niveau de communauté offre un **bouton de réglage** explicite entre coût et finesse.

### Limites et risques

- **Coût d'indexation** élevé et dépendant du LLM : changer de modèle ou de prompt impose de réindexer.
- **Hallucinations d'extraction** : des entités ou relations erronées se propagent dans les résumés, puis dans les réponses, sans lien direct vers un passage source au niveau global.
- **Fusion d'entités** fragile : homonymes fusionnés à tort, alias non fusionnés.
- **Évaluation** : l'évaluation par LLM juge sur des critères qualitatifs ne garantit pas l'exactitude factuelle.
- Inadapté aux questions factuelles ponctuelles, pour lesquelles la recherche globale est coûteuse et moins précise qu'un RAG vectoriel.

### Implémentations open source

`graphrag` (Microsoft, implémentation de référence), intégrations dans RAGFlow et Kotaemon, adaptateurs dans LlamaIndex. Des réimplémentations allégées existent (nano-graphrag). Le stockage du graphe peut viser Neo4j, des fichiers Parquet ou PostgreSQL.

### Quand l'utiliser / quand l'éviter

**L'utiliser** pour des corpus narratifs ou documentaires de taille maîtrisée (rapports, transcriptions, veille) dont les utilisateurs posent des questions de **synthèse**, et quand un budget d'indexation LLM est disponible. **L'éviter** pour du code (graphe extrait par analyse statique, plus fiable), pour des corpus à forte volatilité et pour des besoins purement factuels.

## LazyGraphRAG

### Définition

LazyGraphRAG est une variante de GraphRAG présentée par Microsoft Research qui **diffère l'usage du LLM** de l'indexation vers la requête. L'index est construit par des techniques NLP légères. Le LLM n'intervient qu'au moment de répondre, sur la partie du corpus jugée pertinente [@microsoft2024lazygraphrag].

### Origine et publication

Billet de blog de Microsoft Research, « LazyGraphRAG: Setting a new standard for quality and cost », 2024 [@microsoft2024lazygraphrag]. Il n'y a **pas d'article évalué par les pairs** : c'est une annonce technique d'ingénierie. Les mécanismes ont ensuite été intégrés à la bibliothèque `graphrag` (mode d'indexation dit *fast* ou NLP).

### Problème résolu

Le coût d'indexation de GraphRAG interdit son usage sur de gros corpus, sur des corpus volatils ou pour des requêtes ponctuelles. LazyGraphRAG vise un coût d'indexation comparable à celui d'un RAG vectoriel, tout en conservant la capacité de répondre à des questions globales [@microsoft2024lazygraphrag].

### Fonctionnement détaillé

1. **Indexation sans LLM** : extraction de **groupes nominaux** (*noun phrases*) par NLP classique, qui deviennent des concepts. Les co-occurrences entre concepts forment un graphe.
2. **Structure** : le graphe de concepts est optimisé par des statistiques de graphe, puis une structure de **communautés hiérarchiques** en est extraite, comme dans GraphRAG mais sans résumé LLM.
3. **À la requête** :
   - le LLM décompose la question en sous-requêtes ;
   - on classe les text units par pertinence (similarité vectorielle), puis on explore les communautés associées en mêlant parcours en meilleur-d'abord (*best-first*) et en largeur (*breadth-first*), par approfondissement itératif ;
   - un LLM léger teste la **pertinence** des chunks rencontrés, dans la limite d'un **budget de tests de pertinence** fixé par l'utilisateur ;
   - les chunks pertinents servent à extraire des **claims** limitées au texte source, qui sont ensuite regroupées et synthétisées en réponse [@microsoft2024lazygraphrag].

Le point essentiel est que les affirmations utilisées dans la réponse proviennent **uniquement des passages sources** testés à la requête, et non de résumés pré-générés.

### Architecture

```mermaid
flowchart TB
    D["Documents"] --> C["Chunks"]
    C --> NP["Extraction NLP de groupes nominaux"]
    NP --> CG["Graphe de co-occurrence de concepts"]
    CG --> HC["Communautés hiérarchiques (sans LLM)"]
    C --> VE["Index vectoriel des chunks"]
    Q["Question"] --> SQ["LLM : sous-requêtes"]
    SQ --> EX["Exploration best-first et breadth-first"]
    VE --> EX
    HC --> EX
    EX --> RT["Tests de pertinence (budget)"]
    RT --> CL["Extraction de claims depuis les chunks"]
    CL --> SY["Synthèse LLM de la réponse"]
```
*Figure : LazyGraphRAG — index NLP bon marché, LLM réservé à la requête.*

### Déroulement d'une requête

La séquence suit la figure précédente : décomposition, exploration guidée par la structure, tests de pertinence jusqu'à épuisement du budget, extraction de claims, synthèse. Le diagramme de séquence de la recherche locale de GraphRAG s'applique, en remplaçant les rapports pré-générés par les tests de pertinence.

### Algorithme

```python
# Abstractions : noun_phrases(text) -> [str] ; vector_rank(q, chunks) -> [chunk]
#   small_llm_is_relevant(q, chunk) -> bool ; llm(prompt) -> str
#   communities_of(chunk) -> [communauté]

def lazy_query(question, index, relevance_budget):
    subqueries = llm(DECOMPOSE_PROMPT.format(q=question)).splitlines()
    claims, tested = [], 0
    for sq in subqueries:
        frontier = vector_rank(sq, index.chunks)     # meilleur-d'abord
        while frontier and tested < relevance_budget:
            chunk = frontier.pop(0)
            tested += 1
            if small_llm_is_relevant(sq, chunk):
                claims += llm(CLAIMS_PROMPT.format(q=sq, text=chunk)).splitlines()
                for comm in communities_of(chunk):     # élargissement
                    frontier += [c for c in comm.chunks if c not in frontier]
    return llm(SYNTH_PROMPT.format(q=question, claims=claims))
```

### Coût et complexité

- **Indexation** : NLP et embeddings uniquement. Le billet rapporte un coût d'indexation identique à celui d'un RAG vectoriel et de l'ordre de 0,1 % de celui de GraphRAG complet [@microsoft2024lazygraphrag].
- **Requête** : proportionnelle au **budget de tests de pertinence**, qui devient le paramètre principal de compromis coût/qualité.
- **Stockage** : graphe de concepts et index vectoriel, légers.

### Avantages

- Indexation bon marché et **reproductible** (pas de dépendance au LLM).
- Adapté aux corpus qui évoluent et aux requêtes ponctuelles (*one-off*).
- Un seul paramètre de budget règle le compromis. Le billet rapporte une qualité compétitive avec d'autres méthodes sur des questions locales et globales [@microsoft2024lazygraphrag].

### Limites et risques

- Annonce d'ingénierie, sans évaluation par les pairs : les résultats sont ceux **rapportés par Microsoft**.
- Latence de requête plus élevée qu'un RAG vectoriel, car le travail est déplacé vers la requête.
- Le graphe de co-occurrences est plus bruité qu'un graphe extrait par LLM, et les relations ne sont pas typées.

### Implémentations open source

Mécanismes intégrés à la bibliothèque `graphrag` de Microsoft (indexation NLP). Les réimplémentations tierces sont à évaluer au cas par cas.

### Quand l'utiliser / quand l'éviter

**L'utiliser** comme premier essai « graphe » sur un corpus documentaire, ou quand le corpus change souvent. **L'éviter** quand une latence de requête faible est impérative, ou quand des relations typées et explicites sont nécessaires (préférer un Knowledge Graph RAG).

## RAPTOR

### Définition

RAPTOR (*Recursive Abstractive Processing for Tree-Organized Retrieval*) construit un **arbre de résumés** au-dessus des chunks : les chunks sont regroupés par similarité, chaque groupe est résumé, puis le processus est répété sur les résumés jusqu'à la racine. La recherche s'effectue sur tous les niveaux de l'arbre [@sarthi2024].

### Origine et publication

Sarthi et al., « RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval », Stanford, ICLR 2024 [@sarthi2024].

### Problème résolu

Les chunks courts ne contiennent qu'un contexte local. Les questions qui demandent d'intégrer plusieurs parties d'un long document (« quel est l'arc narratif du personnage ? ») ne trouvent pas de passage unique. RAPTOR fournit des nœuds à **plusieurs niveaux d'abstraction**, qui peuvent être rappelés en même temps que des détails fins [@sarthi2024].

### Fonctionnement détaillé

1. **Feuilles** : le texte est découpé en chunks courts, en respectant les frontières de phrases, puis chaque chunk est encodé (les auteurs utilisent un encodeur de type SBERT [@reimers2019]).
2. **Réduction de dimension** : les embeddings sont projetés en faible dimension par **UMAP**, avec un nombre de voisins qui varie pour capter d'abord la structure globale, puis la structure locale [@sarthi2024].
3. **Clustering doux** : un **modèle de mélange gaussien** (GMM) regroupe les nœuds. Un nœud peut appartenir à plusieurs clusters (*soft clustering*), ce qui convient à un texte qui traite plusieurs sujets. Le nombre de clusters est choisi par le **critère d'information bayésien** (BIC).
4. **Re-clustering** : si un cluster dépasse la fenêtre du modèle de résumé, il est re-découpé récursivement.
5. **Résumé** : un LLM résume le contenu de chaque cluster. Le résumé devient un nœud parent, qui est encodé à son tour.
6. **Récursion** : on recommence sur les nœuds du niveau supérieur jusqu'à ce que le clustering ne soit plus possible (trop peu de nœuds).

**Deux modes de recherche** :

- **Tree traversal** : on part de la racine, on garde les *k* nœuds les plus similaires à la requête à chaque niveau, puis on descend vers leurs enfants. La proportion entre abstraction et détail est fixée par la profondeur et par *k*.
- **Collapsed tree** : on aplatit l'arbre et on traite tous les nœuds, de tous niveaux, comme un seul ensemble. On sélectionne les plus similaires jusqu'à un **budget de tokens**. La granularité s'adapte alors à la question. Les auteurs rapportent de meilleurs résultats avec ce mode [@sarthi2024].

### Architecture

```mermaid
flowchart BT
    C1["Chunk 1"] --> S1["Résumé cluster A"]
    C2["Chunk 2"] --> S1
    C3["Chunk 3"] --> S1
    C3 --> S2["Résumé cluster B"]
    C4["Chunk 4"] --> S2
    C5["Chunk 5"] --> S3["Résumé cluster C"]
    C6["Chunk 6"] --> S3
    S1 --> T1["Résumé niveau 2 (A+B)"]
    S2 --> T1
    S3 --> T2["Résumé niveau 2 (C)"]
    T1 --> R["Racine"]
    T2 --> R
```
*Figure : arbre RAPTOR ; le chunk 3 appartient à deux clusters (clustering doux par GMM).*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant I as Index de tous les nœuds
    participant L as LLM
    U->>O: Question
    O->>I: Recherche sur l'arbre aplati (collapsed tree)
    I-->>O: Nœuds triés, feuilles et résumés mêlés
    O->>O: Ajouter les nœuds jusqu'au budget de tokens
    O->>L: Question + nœuds sélectionnés
    L-->>O: Réponse
    O-->>U: Réponse
```
*Figure : requête RAPTOR en mode collapsed tree.*

### Algorithme

```python
# Abstractions : embed(text) -> vecteur ; umap(vectors, n_neighbors, dim) -> vecteurs
#   gmm_fit_bic(vectors, max_k) -> modèle (choix de k par BIC)
#   llm_summarize(texts) -> str ; count_tokens(text) -> int ; cosine(a, b) -> float

def build_raptor(chunks, threshold, max_levels):
    level = [Node(text=c, vector=embed(c), level=0) for c in chunks]
    all_nodes = list(level)
    for depth in range(1, max_levels + 1):
        if len(level) <= 2:  # plus assez de nœuds pour regrouper
            break
        low = umap([n.vector for n in level], n_neighbors=..., dim=...)
        model = gmm_fit_bic(low, max_k=len(level) // 2)
        probs = model.predict_proba(low)
        clusters = {}
        for node, p in zip(level, probs):  # appartenance multiple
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

### Coût et complexité

- **Indexation** : un appel LLM par cluster et par niveau. Comme le nombre de nœuds décroît à chaque niveau, le total reste de l'ordre d'une fraction du nombre de chunks. C'est bien moins que GraphRAG, qui fait un appel par chunk, plus les gleanings.
- **Requête** : une recherche vectorielle sur l'ensemble des nœuds (feuilles + résumés) et un appel LLM.
- **Stockage** : les nœuds de résumé s'ajoutent aux feuilles, soit un surcoût modéré.

### Avantages

- Réponses multi-granularité, sans changer l'interface de recherche (une seule recherche vectorielle en mode collapsed).
- Indexation moins coûteuse que GraphRAG.
- Les auteurs rapportent des gains sur des benchmarks de questions sur documents longs (NarrativeQA, QASPER, QuALITY) par rapport à des recherches à plat [@sarthi2024].

### Limites et risques

- Les résumés peuvent **halluciner** ou perdre des détails. La traçabilité vers les sources passe par les enfants du nœud.
- L'arbre se reconstruit mal de façon incrémentale : de nouveaux documents modifient les clusters.
- Le clustering (UMAP + GMM) est stochastique et sensible aux hyperparamètres.
- Pas de relations explicites : RAPTOR ne répond pas mieux aux questions relationnelles multi-sauts qu'un RAG vectoriel.

### Implémentations open source

Dépôt officiel des auteurs (`raptor`), packs RAPTOR dans LlamaIndex, recettes dans LangChain, option RAPTOR dans RAGFlow.

### Quand l'utiliser / quand l'éviter

**L'utiliser** pour de longs documents (rapports, livres, spécifications) interrogés à des niveaux d'abstraction variés. **L'éviter** pour des corpus très volatils et des questions purement factuelles et courtes.

## Hierarchical RAG et Tree-based Retrieval

### Définition

Le **Hierarchical RAG** désigne un ensemble de **patterns d'ingénierie** qui exploitent la **structure native** des documents (document → chapitre → section → chunk) ou une structure construite (résumés par niveau) pour une recherche en plusieurs étapes, du grossier au fin (*coarse-to-fine*). Le **Tree-based Retrieval** en est la forme où la recherche descend un arbre.

### Origine et publication

**Aucune publication fondatrice unique** n'est identifiée : c'est un pattern d'ingénierie répandu dans les frameworks. Ses éléments ont des sources distinctes :

- RAPTOR [@sarthi2024] pour l'arbre de résumés **construit** par clustering ;
- le *Parent Document Retriever* de LangChain [@langchain-parentdoc] et l'*Auto-Merging Retriever* de LlamaIndex [@llamaindex-sentencewindow] pour la remontée d'un enfant vers son parent ;
- le chunking hiérarchique fondé sur le layout (titres, sections), fourni par exemple par les chunkers de Docling [@auer2024].

L'appellation « Hierarchical RAG » recouvre aussi des usages marketing hétérogènes.

### Problème résolu

Sur un grand corpus, une recherche à plat sur des millions de chunks mélange des documents sans rapport et perd le contexte du document. Une recherche hiérarchique **restreint d'abord l'espace** (bons documents, bonnes sections), puis cherche finement, ce qui améliore la précision et rend des citations structurées (document › section › passage).

### Fonctionnement détaillé

1. **Indexation multi-niveau** : pour chaque document, on stocke :
   - un **résumé de document** (généré par LLM ou extrait : titre, résumé, mots-clés) ;
   - un **résumé par section** (ou simplement le titre et le premier paragraphe) ;
   - les **chunks** de chaque section, avec leur chemin hiérarchique en métadonnée (`doc_id`, `section_path`).
2. **Recherche niveau 1** : recherche (vectorielle ou hybride) sur les résumés de documents, top-*k₁*.
3. **Recherche niveau 2** : recherche sur les sections des documents retenus, top-*k₂*.
4. **Recherche niveau 3** : recherche sur les chunks des sections retenues, top-*k₃*, éventuellement suivie d'un reranking.
5. **Assemblage** : chaque chunk est présenté avec son fil d'Ariane (*breadcrumb*) et, si nécessaire, fusionné avec ses voisins ou remplacé par sa section parente (*auto-merging*) quand plusieurs enfants de la même section sont sélectionnés.

Une variante consiste à **préfixer** chaque chunk par son chemin hiérarchique ou par un résumé du document avant l'encodage, ce qui rapproche ce pattern du *Contextual Retrieval* [@anthropic2024contextual].

### Architecture

```mermaid
flowchart TB
    Q["Requête"] --> L1["Niveau 1 : résumés de documents"]
    L1 -->|"top-k1 documents"| L2["Niveau 2 : résumés de sections"]
    L2 -->|"top-k2 sections"| L3["Niveau 3 : chunks"]
    L3 -->|"top-k3 chunks"| RR["Reranker"]
    RR --> AM["Auto-merging vers la section parente"]
    AM --> CTX["Contexte avec fil d'Ariane"]
    CTX --> LLM["LLM générateur"]
```
*Figure : recherche hiérarchique coarse-to-fine sur trois niveaux.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant D as Index documents
    participant S as Index sections
    participant C as Index chunks
    participant L as LLM
    O->>D: Recherche sur les résumés
    D-->>O: Documents candidats
    O->>S: Recherche filtrée par doc_id
    S-->>O: Sections candidates
    O->>C: Recherche filtrée par section_path
    C-->>O: Chunks
    O->>O: Reranking et auto-merging
    O->>L: Question + chunks avec fil d'Ariane
    L-->>O: Réponse citée (document, section)
```
*Figure : séquence d'une recherche hiérarchique avec filtres successifs.*

### Algorithme

```python
# Abstractions : search(index, query, k, filter=None) -> [hit] ; rerank(q, hits) -> [hit]
#   parent_of(hit) -> section ; llm(prompt) -> str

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
            context.append(section)    # auto-merging : on remonte au parent
        else:
            context.extend(members)
    return context
```

### Coût et complexité

- **Requête** : *L* recherches successives (une par niveau) au lieu d'une seule. Chacune est plus petite grâce aux filtres. La latence ajoutée est faible.
- **Indexation** : résumés optionnels (un appel LLM par document ou par section). Sans résumés LLM, on utilise les titres et les métadonnées, pour un coût quasi nul.
- **Stockage** : quelques index supplémentaires, petits devant celui des chunks.

### Avantages

- Précision accrue sur les grands corpus hétérogènes, citations structurées.
- Exploite gratuitement la structure du document (titres Markdown, plan d'un PDF, arborescence de code).
- Compatible avec l'incrémental : un document modifié ne touche que sa propre branche.

### Limites et risques

- **Erreur en cascade** : un document écarté au niveau 1 est perdu. Atténuation : *k₁* généreux, ou recherche plate en parallèle fusionnée par RRF [@cormack2009].
- Dépend de la qualité de l'extraction de structure (PDF mal balisés).
- Les résumés générés coûtent et peuvent dériver.

### Implémentations open source

Parent Document Retriever (LangChain) [@langchain-parentdoc], Auto-Merging Retriever et Hierarchical Node Parser (LlamaIndex) [@llamaindex-sentencewindow], chunkers hiérarchiques de Docling [@auer2024], filtres de métadonnées de toutes les bases vectorielles courantes.

### Quand l'utiliser / quand l'éviter

**L'utiliser** dès que les documents sont longs et structurés (documentation technique, normes, contrats, dépôts de code). C'est un **bon défaut** pour une plateforme d'entreprise. **L'éviter** pour des corpus de petits documents sans structure (messages, tickets courts), où un index plat suffit.

## Knowledge Graph RAG

### Définition

Le **Knowledge Graph RAG** (KG-RAG) interroge un **graphe de connaissances** explicite, fait de triplets (sujet, prédicat, objet) ou d'un property graph au schéma défini, pour fournir au LLM des faits structurés. Le graphe peut préexister (Wikidata, référentiel d'entreprise, CMDB) ou être construit à partir du corpus.

### Origine et publication

Famille ancienne (question-réponse sur bases de connaissances, KBQA), renouvelée par les LLM. Le survey de Peng et al. en propose une taxonomie [@peng2024]. Deux travaux représentatifs :

- **Think-on-Graph** (ToG), Sun et al., 2023 : le LLM agit comme un agent qui explore le graphe par une recherche en faisceau (*beam search*) [@sun2023b] ;
- **G-Retriever**, He et al., 2024 : recherche de sous-graphe sur des graphes textuels, encodé par un GNN et fourni au LLM comme *soft prompt* [@he2024].

### Problème résolu

Les faits structurés (organigrammes, dépendances entre composants, nomenclatures, propriété des actifs) sont mal servis par des chunks de texte : ils sont dispersés, implicites et difficiles à agréger. Un KG fournit des **faits exacts, typés et composables**, adaptés aux questions multi-sauts et aux contraintes (« tous les services qui dépendent de X et sont hébergés en zone Y »).

### Fonctionnement détaillé

Le survey distingue trois étapes [@peng2024] :

1. **G-Indexing** : construction ou import du graphe ; indexation des nœuds et arêtes (texte, embeddings, index de graphe).
2. **G-Retrieval**, avec plusieurs stratégies :
   - **text-to-query** : le LLM traduit la question en **Cypher** (property graph) ou en **SPARQL** (RDF), exécutée sur la base. Précis, mais sensible aux erreurs de génération et au schéma ;
   - **ancrage + expansion** : on lie les entités de la question à des nœuds (*entity linking*, par similarité de noms ou d'embeddings), puis on extrait leur voisinage à *n* sauts ;
   - **exploration guidée par le LLM** (Think-on-Graph) : à chaque pas, le LLM choisit les relations puis les entités à suivre, en gardant les *N* meilleurs chemins (largeur du faisceau). Il évalue ensuite si les chemins suffisent pour répondre, sinon il continue jusqu'à une profondeur maximale [@sun2023b] ;
   - **sous-graphe optimal** (G-Retriever) : on sélectionne les nœuds et arêtes pertinents par similarité, puis on construit un sous-graphe connexe par une formulation de **Prize-Collecting Steiner Tree** (PCST), qui équilibre la pertinence des éléments et la taille du sous-graphe [@he2024].
3. **G-Generation** : le sous-graphe est fourni au LLM sous forme **textuelle** (triplets linéarisés, chemins) ou **encodée** (GNN + projection en soft prompt, comme dans G-Retriever, qui ajuste l'encodeur de graphe avec un LLM gelé [@he2024]).

Exemple de requête text-to-Cypher :

```text
Question : Quels services dépendent directement ou indirectement de la base "billing-db" ?
Cypher généré :
MATCH (s:Service)-[:DEPENDS_ON*1..3]->(d:Database {name: "billing-db"})
RETURN DISTINCT s.name
```

### Architecture

```mermaid
flowchart TB
    Q["Question"] --> EL["Entity linking"]
    Q --> T2Q["LLM : text-to-Cypher ou SPARQL"]
    EL --> EXP["Expansion n sauts"]
    EL --> TOG["Exploration LLM (Think-on-Graph)"]
    EL --> PCST["Sous-graphe PCST (G-Retriever)"]
    T2Q --> KG[("Graphe de connaissances")]
    EXP --> KG
    TOG --> KG
    PCST --> KG
    KG --> SG["Sous-graphe ou résultats"]
    SG --> LIN["Linéarisation en triplets"]
    SG --> GNN["Encodeur GNN (soft prompt)"]
    LIN --> LLM["LLM"]
    GNN --> LLM
    LLM --> A["Réponse"]
```
*Figure : stratégies de recherche d'un Knowledge Graph RAG et deux modes de génération.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant A as Agent LLM
    participant G as Graphe
    U->>A: Question multi-sauts
    A->>A: Extraire les entités de départ
    loop Jusqu'à profondeur max ou réponse suffisante
        A->>G: Relations des entités du faisceau
        G-->>A: Relations candidates
        A->>A: Élaguer, garder les N meilleures
        A->>G: Entités voisines via ces relations
        G-->>A: Entités candidates
        A->>A: Élaguer, mettre à jour les chemins
        A->>A: Évaluer si les chemins suffisent
    end
    A-->>U: Réponse + chemins de raisonnement
```
*Figure : boucle d'exploration de Think-on-Graph (beam search guidée par le LLM).*

### Algorithme

```python
# Abstractions : kg.relations(entity) -> [rel] ; kg.neighbors(entity, rel) -> [entity]
#   llm_score(question, items) -> [(item, score)] ; llm_enough(question, paths) -> bool
#   llm(prompt) -> str ; link_entities(question) -> [entity]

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
        paths = top(llm_score(question, candidates), width)  # faisceau
        if llm_enough(question, paths):
            break
    return llm(ANSWER_PROMPT.format(q=question, paths=linearize(paths)))
```

### Coût et complexité

- **Text-to-query** : un ou deux appels LLM (génération, éventuelle correction après erreur), puis une requête en base. C'est rapide.
- **Think-on-Graph** : de l'ordre de *largeur × profondeur × 2* appels LLM d'élagage, plus les évaluations. C'est coûteux et lent.
- **G-Retriever** : recherche k-NN, résolution PCST, passage dans le GNN. Il faut **entraîner** l'encodeur de graphe (et éventuellement des adaptateurs LoRA), donc un GPU à l'entraînement [@he2024].
- **Construction du KG** : nulle si le graphe préexiste, élevée s'il faut l'extraire par LLM.

### Avantages

- Faits exacts et **explicables** : le chemin de raisonnement est une preuve.
- Agrégations et contraintes impossibles en vectoriel pur.
- Réutilise des référentiels existants (CMDB, inventaires, ontologies).

### Limites et risques

- Coût de construction et de **maintenance du schéma** ; couverture incomplète.
- Text-to-Cypher fragile : erreurs de syntaxe, mauvaise lecture du schéma. Une validation et des requêtes paramétrées en lecture seule sont nécessaires.
- **Sécurité** : une requête générée par LLM doit s'exécuter avec un compte en **lecture seule**, avec un délai maximal et une limite de profondeur, faute de quoi elle peut provoquer un déni de service.
- Les approches entraînées (G-Retriever) sont spécifiques au domaine.

### Implémentations open source

Intégrations Neo4j de LangChain et LlamaIndex (`KnowledgeGraphIndex`, `PropertyGraphIndex`, chaînes text-to-Cypher), dépôts officiels de Think-on-Graph et de G-Retriever, Apache AGE pour du Cypher dans PostgreSQL, moteurs RDF compatibles SPARQL.

### Quand l'utiliser / quand l'éviter

**L'utiliser** quand un référentiel structuré existe déjà ou quand les questions portent sur des relations et des agrégats. **L'éviter** quand les connaissances sont essentiellement narratives et non structurées, où un graphe extrait automatiquement est bruité et coûteux.

## LightRAG

### Définition

LightRAG est un RAG fondé sur un graphe d'entités et de relations extrait par LLM, avec une **recherche à double niveau** (entités précises et thèmes larges) et une **mise à jour incrémentale** qui évite de reconstruire l'index [@guo2024].

### Origine et publication

Guo et al., « LightRAG: Simple and Fast Retrieval-Augmented Generation », université de Hong Kong (HKU), arXiv, 2024 [@guo2024].

### Problème résolu

GraphRAG est coûteux à construire, et surtout à **mettre à jour**, puisque les communautés et leurs rapports sont à régénérer. Sa recherche globale consomme beaucoup d'appels LLM. LightRAG cherche un compromis : garder les bénéfices du graphe, mais sans communautés, avec une recherche par mots-clés plus légère et des ajouts incrémentaux [@guo2024].

### Fonctionnement détaillé

1. **Indexation fondée sur le graphe** :
   - extraction par LLM des **entités** et des **relations** de chaque chunk ;
   - **profilage** (*LLM profiling*) : pour chaque entité et chaque relation, le LLM génère une paire **clé-valeur**. La clé est un ou plusieurs mots-clés d'indexation ; la valeur est un paragraphe de description. Pour les relations, les clés peuvent inclure des **thèmes globaux** ;
   - **déduplication** des entités et relations identiques issues de chunks différents [@guo2024].
2. **Recherche à double niveau** :
   - le LLM extrait de la question des **mots-clés locaux** (entités précises) et des **mots-clés globaux** (thèmes, concepts) ;
   - **bas niveau** : les mots-clés locaux sont appariés, par recherche vectorielle, aux **entités** ;
   - **haut niveau** : les mots-clés globaux sont appariés aux **relations** (via leurs clés thématiques) ;
   - **intégration du voisinage** : on ajoute les nœuds voisins à un saut des éléments trouvés pour enrichir le contexte [@guo2024].
3. **Génération** : les descriptions d'entités et de relations, ainsi que les extraits de chunks associés, sont fournis au LLM.
4. **Mise à jour incrémentale** : un nouveau document passe par la même extraction. Le sous-graphe obtenu est **uni** au graphe existant (union des nœuds et des arêtes), sans recalcul global [@guo2024].

L'implémentation de référence propose plusieurs modes de requête (naïf, local, global, hybride, et un mode mixte combinant graphe et vectoriel).

### Architecture

```mermaid
flowchart TB
    D["Documents"] --> C["Chunks"]
    C --> X["LLM : entités et relations"]
    X --> P["Profilage clé-valeur"]
    P --> DD["Déduplication"]
    DD --> G[("Graphe")]
    DD --> VE["Index vectoriel des entités"]
    DD --> VR["Index vectoriel des relations"]
    Q["Question"] --> KW["LLM : mots-clés locaux et globaux"]
    KW -->|"locaux"| VE
    KW -->|"globaux"| VR
    VE --> NB["Voisins à un saut"]
    VR --> NB
    G --> NB
    NB --> L["LLM générateur"]
    ND["Nouveau document"] -.->|"union incrémentale"| G
```
*Figure : LightRAG — indexation clé-valeur, recherche à double niveau et ajout incrémental.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant L as LLM
    participant E as Index entités
    participant R as Index relations
    participant G as Graphe
    U->>O: Question
    O->>L: Extraire mots-clés locaux et globaux
    L-->>O: Mots-clés
    par Bas niveau
        O->>E: Mots-clés locaux
        E-->>O: Entités
    and Haut niveau
        O->>R: Mots-clés globaux
        R-->>O: Relations
    end
    O->>G: Voisinage à un saut
    G-->>O: Nœuds et arêtes voisins + chunks
    O->>L: Contexte + question
    L-->>O: Réponse
    O-->>U: Réponse
```
*Figure : recherche à double niveau de LightRAG.*

### Algorithme

```python
# Abstractions : llm_json(prompt) -> dict ; vsearch(index, texts, k) -> [élément]
#   graph.neighbors(x, hops) -> [élément] ; llm(prompt) -> str

def lightrag_query(question, store, k=20):
    kw = llm_json(KEYWORDS_PROMPT.format(q=question))
    entities = vsearch(store.entity_index, kw["low_level"], k)    # précis
    relations = vsearch(store.relation_index, kw["high_level"], k)  # thématique
    context = set(entities) | set(relations)
    for item in list(context):
        context |= set(store.graph.neighbors(item, hops=1))
    return llm(ANSWER_PROMPT.format(q=question, ctx=render(context)))

def lightrag_insert(doc, store):
    sub = extract_and_profile(doc)  # même pipeline que l'indexation initiale
    store.graph.union(dedupe(sub, store.graph))
    store.entity_index.upsert(sub.entities)
    store.relation_index.upsert(sub.relations)
```

### Coût et complexité

- **Indexation** : un appel LLM d'extraction et de profilage par chunk, sans rapports de communautés. C'est moins que GraphRAG, mais ce coût reste dépendant du LLM (voir l'état de l'art du projet).
- **Requête** : un appel pour extraire les mots-clés, deux recherches vectorielles, une lecture de graphe et un appel de génération. Les auteurs rapportent un coût de requête nettement inférieur à celui de la recherche globale de GraphRAG [@guo2024].
- **Mise à jour** : proportionnelle au document ajouté.

### Avantages

- Incrémental natif : adapté aux corpus vivants.
- Couvre à la fois les questions précises et les questions thématiques.
- Les auteurs rapportent, sur plusieurs jeux de données et avec un LLM juge, des résultats favorables face à des RAG naïfs et à GraphRAG [@guo2024].

### Limites et risques

- Même fragilité d'extraction que GraphRAG (entités erronées, fusion approximative).
- Pas de synthèse hiérarchique : sur des questions de type « vue d'ensemble du corpus », la couverture dépend du *top-k* des relations.
- La suppression ou la modification d'un document demande de retirer proprement ses contributions au graphe, ce que l'union incrémentale ne règle pas d'elle-même.

### Implémentations open source

Dépôt officiel `LightRAG` (HKU), avec plusieurs backends de stockage (fichiers, Neo4j, PostgreSQL, bases vectorielles). Des intégrations tierces existent dans des interfaces RAG.

### Quand l'utiliser / quand l'éviter

**L'utiliser** comme alternative « graphe » plus légère à GraphRAG, sur des corpus qui évoluent. **L'éviter** si le budget d'indexation LLM est nul (préférer LazyGraphRAG ou la recherche hiérarchique) ou si le corpus est du code.

## HippoRAG

### Définition

HippoRAG est un cadre de RAG inspiré de la **théorie de l'indexation hippocampique** de la mémoire humaine. Il construit un graphe de connaissances sans schéma à partir du corpus, puis le parcourt par un **PageRank personnalisé** (PPR) amorcé sur les concepts de la question, ce qui permet une recherche multi-sauts **en une seule étape** [@gutierrez2024].

### Origine et publication

Gutiérrez et al., « HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models », Ohio State University, NeurIPS 2024 [@gutierrez2024].

### Problème résolu

Les méthodes de recherche multi-sauts itératives (alterner recherche et raisonnement, comme IRCoT [@trivedi2022]) sont lentes et coûteuses, car elles demandent plusieurs appels LLM et plusieurs recherches. HippoRAG cherche à **intégrer les connaissances de plusieurs passages** en un seul parcours de graphe [@gutierrez2024].

### Fonctionnement détaillé

Les auteurs associent chaque composant à une région du cerveau : le LLM joue le rôle du **néocortex**, les encodeurs de recherche celui des **régions parahippocampiques**, et le graphe celui de l'**index hippocampique** [@gutierrez2024].

1. **Indexation hors ligne** :
   - un LLM effectue une **extraction ouverte d'information** (OpenIE) sur chaque passage et produit des triplets. Les groupes nominaux deviennent des nœuds, les relations des arêtes ;
   - un encodeur de recherche ajoute des arêtes de **synonymie** entre nœuds dont les embeddings sont très proches (au-delà d'un seuil) ;
   - on conserve une matrice nœuds × passages (quel nœud apparaît dans quel passage).
2. **Recherche en ligne** :
   - le LLM extrait les **entités nommées** de la question (*query named entities*) ;
   - chacune est liée au nœud le plus proche du graphe par l'encodeur (*query nodes*) ;
   - un **PageRank personnalisé** est lancé avec une distribution de redémarrage concentrée sur ces nœuds. La probabilité se diffuse dans le voisinage, ce qui fait ressortir les nœuds au carrefour de plusieurs concepts de la question ;
   - la **spécificité des nœuds** (inverse du nombre de passages contenant le nœud, analogue à l'IDF) pondère les nœuds de départ ;
   - les probabilités des nœuds sont agrégées sur les passages via la matrice nœuds × passages pour obtenir un classement de passages [@gutierrez2024].

PageRank personnalisé, en notation texte : `p = (1 - α) · s + α · Mᵀ · p`, où `s` est le vecteur de redémarrage (non nul seulement sur les nœuds de la question), `M` la matrice de transition normalisée et `α` le facteur d'amortissement. On itère jusqu'à convergence.

### Architecture

```mermaid
flowchart TB
    P["Passages"] --> OIE["LLM : OpenIE (triplets)"]
    OIE --> KG[("Graphe sans schéma")]
    ENC["Encodeur de recherche"] --> SYN["Arêtes de synonymie"]
    SYN --> KG
    OIE --> MAT["Matrice nœuds x passages"]
    Q["Question"] --> NER["LLM : entités de la question"]
    NER --> LINK["Liaison aux nœuds (encodeur)"]
    LINK --> PPR["PageRank personnalisé"]
    KG --> PPR
    PPR --> AGG["Agrégation sur les passages"]
    MAT --> AGG
    AGG --> TOP["Top-k passages"]
    TOP --> GEN["LLM générateur"]
```
*Figure : HippoRAG — indexation OpenIE, puis PageRank personnalisé à la requête.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant L as LLM
    participant E as Encodeur
    participant G as Graphe
    O->>L: Extraire les entités de la question
    L-->>O: Entités nommées
    O->>E: Encoder les entités
    E-->>O: Nœuds du graphe les plus proches
    O->>G: PPR amorcé sur ces nœuds
    G-->>O: Distribution de probabilité sur les nœuds
    O->>O: Agréger sur les passages et trier
    O->>L: Question + top-k passages
    L-->>O: Réponse
```
*Figure : recherche multi-sauts en une étape avec HippoRAG.*

### Algorithme

```python
# Abstractions : llm_entities(text) -> [str] ; nearest_node(graph, text) -> node
#   personalized_pagerank(graph, restart: dict, alpha) -> dict[node, float]
#   graph.passages_of(node) -> [passage_id]

def hipporag_retrieve(question, graph, n_passages_of, alpha=0.5, k=10):
    seeds = [nearest_node(graph, e) for e in llm_entities(question)]
    restart = {n: 1.0 / max(1, n_passages_of[n]) for n in seeds}  # spécificité
    total = sum(restart.values()) or 1.0
    restart = {n: v / total for n, v in restart.items()}
    node_prob = personalized_pagerank(graph, restart, alpha)
    passage_score = {}
    for node, p in node_prob.items():
        for pid in graph.passages_of(node):
            passage_score[pid] = passage_score.get(pid, 0.0) + p
    return sorted(passage_score, key=passage_score.get, reverse=True)[:k]
```

### Coût et complexité

- **Indexation** : un appel LLM d'OpenIE par passage, plus les embeddings de tous les nœuds et un calcul de synonymie (k-NN sur les nœuds).
- **Requête** : un appel LLM pour extraire les entités, un PPR (itérations de produits matrice creuse × vecteur, rapide sur CPU pour des graphes de taille moyenne) et un appel de génération. Les auteurs rapportent une recherche nettement moins coûteuse et plus rapide que la recherche itérative IRCoT, pour des performances comparables ou supérieures sur des benchmarks multi-sauts [@gutierrez2024].

### Avantages

- Multi-sauts **sans boucle** d'appels LLM.
- Le PPR est un algorithme classique, déterministe, explicable et peu coûteux.
- L'ajout de passages est simple : nouveaux triplets et nouveaux nœuds, sans clustering global.

### Limites et risques

- Dépend de la qualité de l'OpenIE et de l'extraction d'entités de la question : une entité manquée n'amorce pas le PPR.
- Les arêtes de synonymie par seuil peuvent fusionner à tort des concepts proches.
- Gain limité sur les questions simples à un saut, ou sur les questions de synthèse globale.

### Implémentations open source

Dépôt officiel `HippoRAG` (OSU-NLP-Group), qui comprend des versions ultérieures du cadre. Le PPR est disponible dans les bibliothèques de graphes courantes (NetworkX, igraph) et dans les bases orientées graphe.

### Quand l'utiliser / quand l'éviter

**L'utiliser** pour des questions multi-sauts sur des corpus de faits dispersés (encyclopédique, juridique, scientifique) quand la latence compte. **L'éviter** si les questions sont surtout de synthèse globale (préférer GraphRAG ou RAPTOR) ou si le budget d'indexation LLM est nul.

## Entity-centric Retrieval

### Définition

L'**Entity-centric Retrieval** organise la recherche autour des **entités** (personnes, organisations, produits, composants, symboles de code) plutôt qu'autour des passages. On identifie les entités de la question, puis on collecte tout ce que le corpus dit d'elles : fiche consolidée, passages mentionnant l'entité, relations.

### Origine et publication

**Pattern d'ingénierie sans publication fondatrice unique** dans le contexte RAG. Il s'appuie sur des briques anciennes de la recherche d'information et du TAL : reconnaissance d'entités nommées (NER), liaison d'entités (*entity linking*), recherche orientée entités. On le retrouve dans la recherche locale de GraphRAG [@edge2024], dans le bas niveau de LightRAG [@guo2024] et dans l'amorçage de HippoRAG [@gutierrez2024].

### Problème résolu

Une question du type « que sait-on de X ? » ou « quels incidents concernent le service X ? » demande une **couverture exhaustive** des mentions de X. Une recherche vectorielle *top-k* n'en renvoie qu'une partie et mélange des homonymes.

### Fonctionnement détaillé

1. **Indexation** : NER sur chaque chunk, puis normalisation et liaison vers un identifiant canonique (dictionnaire d'alias, référentiel, base de connaissances). On construit un **index inversé** entité → chunks et, en option, une **fiche d'entité** (description consolidée, attributs).
2. **Requête** : NER sur la question, puis liaison des entités. On récupère les fiches et les chunks associés, filtrés éventuellement par type de relation ou par date.
3. **Classement** : dans l'ensemble restreint aux mentions de l'entité, on classe les chunks par similarité avec la question, puis on applique un reranking.
4. **Repli** : si aucune entité n'est reconnue, on bascule vers la recherche vectorielle standard.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> NER["NER + entity linking"]
    NER -->|"entités trouvées"| INV["Index inversé entité vers chunks"]
    NER -->|"aucune entité"| VEC["Recherche vectorielle standard"]
    INV --> CARD["Fiches d'entités"]
    INV --> RANK["Classement intra-entité + reranking"]
    CARD --> CTX["Contexte"]
    RANK --> CTX
    VEC --> CTX
    CTX --> LLM["LLM"]
```
*Figure : recherche centrée sur les entités, avec repli vectoriel.*

### Déroulement d'une requête

Séquence linéaire : reconnaissance, liaison, lecture de l'index inversé, classement, génération. Elle n'appelle pas de diagramme de séquence spécifique.

### Algorithme

```python
# Abstractions : ner(text) -> [mention] ; link(mention) -> entity_id | None
#   inverted[entity_id] -> [chunk] ; cards[entity_id] -> str
#   similarity(q, chunk) -> float ; vector_search(q, k) -> [chunk]

def entity_centric(question, inverted, cards, k=15):
    ids = {link(m) for m in ner(question)} - {None}
    if not ids:
        return vector_search(question, k)
    candidates = set().union(*(inverted[i] for i in ids))
    ranked = sorted(candidates, key=lambda c: similarity(question, c), reverse=True)
    return [cards[i] for i in ids] + ranked[:k]
```

### Coût et complexité

NER à l'indexation (modèle léger sur CPU, ou LLM si besoin d'une haute qualité) ; à la requête, une NER, une lecture d'index et un classement restreint. C'est peu coûteux. La consolidation des fiches par LLM est optionnelle.

### Avantages

- Rappel élevé sur une entité donnée, désambiguïsation des homonymes.
- Les filtres par entité sont simples à expliquer et à auditer.
- Les ACL et le *data lineage* s'appliquent facilement par entité.

### Limites et risques

- Dépend de la qualité de la NER et de la liaison, faible sur les entités rares ou les jargons internes sans dictionnaire.
- Ne répond pas aux questions thématiques sans entité.
- Les entités très fréquentes produisent des ensembles de candidats énormes : il faut un classement solide.

### Implémentations open source

spaCy, GLiNER et Flair pour la NER ; dictionnaires d'alias maison ; index inversé dans OpenSearch ou PostgreSQL ; bas niveau de LightRAG et recherche locale de GraphRAG.

### Quand l'utiliser / quand l'éviter

**L'utiliser** pour les corpus riches en entités nommées (CRM, incidents, inventaires, code avec symboles). **L'éviter** comme mécanisme unique : il complète la recherche vectorielle ou hybride.

## Multi-hop Retrieval sur graphe

### Définition

Le **Multi-hop Retrieval sur graphe** répond aux questions qui demandent de **chaîner plusieurs faits** (A → B → C) en suivant des arêtes, plutôt qu'en répétant des recherches textuelles. Le chapitre consacré au RAG agentique et itératif traite la variante textuelle (décomposition, IRCoT [@trivedi2022], Self-Ask [@press2022]).

### Origine et publication

Ce n'est pas une technique unique mais une **classe de problèmes et de méthodes**. Les approches sur graphe présentées ici en sont des instances : exploration guidée par LLM (Think-on-Graph [@sun2023b]), diffusion par PageRank personnalisé (HippoRAG [@gutierrez2024]), sous-graphe optimal (G-Retriever [@he2024]), parcours par requête Cypher ou SPARQL. Le survey de Peng et al. les classe selon leur granularité (nœuds, triplets, chemins, sous-graphes) et selon leur paradigme (une étape, itératif, multi-étapes) [@peng2024].

### Problème résolu

Dans « Qui dirige l'entreprise qui a racheté le fournisseur de X ? », le passage sur le rachat ne mentionne pas X, et celui sur la direction ne mentionne ni X ni le rachat. Une recherche unique ne trouve pas la chaîne. Le graphe matérialise les **ponts** entre passages.

### Fonctionnement détaillé

Quatre stratégies, de la plus déterministe à la plus agentique :

1. **Parcours par requête** : la question est traduite en motif de chemin (`(x)-[:FOURNIT]->(X)`, `(y)-[:RACHÈTE]->(x)`, `(p)-[:DIRIGE]->(y)`). C'est exact si le schéma couvre la question.
2. **Expansion bornée** : on part des entités de la question et on collecte le voisinage à *n* sauts, puis on élague par pertinence (similarité des arêtes avec la question). Le nombre de nœuds croît comme *d*ⁿ (*d* = degré moyen) : il faut couper tôt.
3. **Diffusion** : un PPR amorcé sur les entités fait ressortir les nœuds intermédiaires en une seule passe (HippoRAG).
4. **Exploration guidée** : un LLM choisit les arêtes à suivre pas à pas (Think-on-Graph), ce qui est plus flexible mais aussi plus coûteux.

Dans tous les cas, on renvoie au LLM les **chemins** (preuves) ainsi que les passages sources des arêtes, pour permettre la citation.

### Architecture

```mermaid
flowchart TB
    Q["Question multi-sauts"] --> E["Entités de départ"]
    E --> S1["Saut 1 : voisins pertinents"]
    S1 --> P1{"Élagage"}
    P1 --> S2["Saut 2 : voisins pertinents"]
    S2 --> P2{"Élagage"}
    P2 --> S3["Saut n"]
    S3 --> CH["Chemins candidats"]
    CH --> SRC["Passages sources des arêtes"]
    SRC --> LLM["LLM : réponse + chemin de preuve"]
```
*Figure : expansion multi-sauts bornée avec élagage à chaque saut.*

### Déroulement d'une requête

Voir le diagramme de séquence de Think-on-Graph (section Knowledge Graph RAG) pour la variante guidée par LLM, et celui de HippoRAG pour la variante par diffusion.

### Algorithme

```python
# Abstractions : graph.edges(node) -> [(rel, voisin, passage_id)]
#   edge_score(question, rel, voisin) -> float ; llm(prompt) -> str

def bounded_multihop(question, seeds, graph, hops=3, beam=10):
    paths = [[s] for s in seeds]
    complete = []
    for _ in range(hops):
        expanded = []
        for path in paths:
            for rel, nxt, pid in graph.edges(path[-1]):
                if nxt in path:
                    continue  # évite les cycles
                expanded.append(path + [(rel, nxt, pid)])
        expanded.sort(key=lambda p: edge_score(question, *p[-1][:2]), reverse=True)
        paths = expanded[:beam]  # élagage en faisceau
        complete += paths
    evidence = {step[2] for p in complete for step in p[1:]}
    return llm(PROMPT.format(q=question, paths=complete, passages=evidence))
```

### Coût et complexité

Dépend de la stratégie : une requête en base (parcours), *O(beam × degré × hops)* évaluations de score (expansion), un PPR (diffusion), ou *O(beam × hops)* appels LLM (exploration guidée). Il faut toujours borner la profondeur et la largeur.

### Avantages

- Résout des questions inaccessibles à une recherche unique.
- Les chemins fournissent une **justification** lisible.

### Limites et risques

- Explosion combinatoire, nœuds très connectés (*hubs*) qui dominent le parcours.
- Une arête manquante dans le graphe brise la chaîne : la complétude du graphe est critique.
- Les erreurs s'accumulent à chaque saut.

### Implémentations open source

Moteurs Cypher ou SPARQL ; NetworkX ou igraph pour l'expansion et le PPR ; dépôts de Think-on-Graph, HippoRAG et G-Retriever ; intégrations graphe de LlamaIndex et LangChain.

### Quand l'utiliser / quand l'éviter

**L'utiliser** quand une part importante des questions est relationnelle et qu'un graphe fiable existe ou peut être extrait. **L'éviter** quand la décomposition textuelle itérative suffit et qu'aucun graphe n'est disponible.

## Tableaux de synthèse

*Tableau : comparaison des approches structurées (coût LLM à l'indexation et à la requête).*

| Approche | Structure | LLM à l'indexation | LLM à la requête | Incrémental | Questions cibles |
|---|---|---|---|---|---|
| GraphRAG | Graphe + communautés + rapports | Très élevé | Élevé (global), faible (local) | Difficile | Synthèse globale |
| LazyGraphRAG | Graphe de concepts NLP | Nul | Selon le budget | Facile | Locales et globales |
| RAPTOR | Arbre de résumés | Modéré | Un appel | Difficile | Documents longs |
| Hierarchical RAG | Structure native | Nul à faible | Un appel | Facile | Grands corpus structurés |
| KG RAG | Graphe typé | Nul si existant | Un à plusieurs dizaines | Selon la source | Relations, agrégats |
| LightRAG | Graphe clé-valeur | Élevé | Deux appels | Natif | Précises et thématiques |
| HippoRAG | Graphe OpenIE + PPR | Élevé | Deux appels | Facile | Multi-sauts |

*Tableau : critères de choix rapides.*

| Si la question type est… | Commencer par | Alternative |
|---|---|---|
| « Quels sont les thèmes du corpus ? » | GraphRAG (global) | LazyGraphRAG, RAPTOR |
| « Que dit le chapitre 4 sur X ? » | Hierarchical RAG | RAPTOR |
| « Quels services dépendent de X ? » | KG RAG (Cypher) | Multi-hop borné |
| « Quel lien entre A et C ? » | HippoRAG | Think-on-Graph |
| « Tout sur le client X » | Entity-centric | LightRAG (bas niveau) |
| Corpus qui change chaque jour | LightRAG, LazyGraphRAG | Hierarchical RAG |

## Chronologie

```mermaid
timeline
    title RAG structuré : jalons cités dans ce chapitre
    2023 : Think-on-Graph
    2024 : GraphRAG (Microsoft) : RAPTOR : G-Retriever : HippoRAG : LightRAG : LazyGraphRAG : Survey Graph RAG (Peng et al.)
```
*Figure : chronologie des publications citées (année de première diffusion de l'article ou du billet).*
