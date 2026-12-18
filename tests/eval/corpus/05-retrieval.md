# Recherche : dense, sparse, hybride, reranking, late interaction

Ce chapitre décrit l'étage de *retrieval* (recherche d'information) d'un système RAG : la fonction qui, à partir d'une requête, renvoie une liste ordonnée de passages candidats. Toute la qualité de la génération en dépend : un passage absent du top-k ne peut pas être cité, quelle que soit la qualité du LLM.

On distingue quatre grandes familles de modèles de pertinence, qui ne s'excluent pas :

- la recherche **lexicale** ou *sparse* (BM25, SPLADE), fondée sur un index inversé ;
- la recherche **dense** (DPR, E5, BGE-M3), fondée sur la similarité entre vecteurs ;
- l'**interaction tardive** (*late interaction*, ColBERT), qui compare des vecteurs de tokens ;
- l'**interaction complète** (*cross-encoder*), réservée au reranking car trop coûteuse en premier étage.

Les moteurs qui portent ces index (Qdrant, pgvector, Tantivy, OpenSearch, Zoekt…) et les algorithmes d'index approximatif (HNSW [@malkov2016], IVF, Product Quantization [@jegou2011], DiskANN [@subramanya2019]) sont comparés dans l'état de l'art (`docs/research/01-ETAT_DE_L_ART.md`, sections « Bases vectorielles » et « Recherche plein texte »). Ce chapitre ne reprend pas ces comparaisons ; il se concentre sur les **modèles de pertinence** et leur **composition**.

```mermaid
flowchart LR
    Q["Requête utilisateur"] --> S["Sparse : BM25 / SPLADE"]
    Q --> D["Dense : bi-encoder"]
    Q --> L["Late interaction : ColBERT"]
    S --> F["Fusion : RRF ou combinaison linéaire"]
    D --> F
    L --> F
    F --> R["Reranking : cross-encoder ou LLM"]
    R --> C["Contexte top-n pour le LLM"]
```
*Figure : Vue d'ensemble des étages de recherche étudiés dans ce chapitre.*

## Rappels de vocabulaire et de notation

- `q` : requête ; `d` : document ou passage (*chunk*) ; `D` : corpus de `N` passages.
- **Premier étage** (*first-stage retrieval*, *candidate generation*) : recherche sur tout le corpus, doit être sous-linéaire grâce à un index.
- **Second étage** (*reranking*) : rescoring précis de `k` candidats, coût linéaire en `k`.
- **Bi-encoder** : requête et passage sont encodés **séparément** ; les vecteurs de passages sont précalculés à l'indexation.
- **Cross-encoder** : la paire `(q, d)` est encodée **conjointement** ; rien n'est précalculable.
- Métriques usuelles : `Recall@k` (proportion des passages pertinents présents dans le top-k), `MRR@k` (inverse du rang du premier pertinent), `nDCG@k` (gain cumulé actualisé normalisé, sensible aux niveaux de pertinence).

## Dense Retrieval

### Définition

La recherche dense représente requête et passage par des vecteurs continus de dimension fixe (quelques centaines à quelques milliers de composantes), produits par un encodeur neuronal. La pertinence est approximée par un produit scalaire ou une similarité cosinus, et le top-k est obtenu par recherche de plus proches voisins (*k-NN*, en pratique approximative : *ANN*).

### Origine et publication

- **Sentence-BERT** (Reimers et Gurevych, 2019) [@reimers2019] : réseau siamois sur BERT, *mean pooling*, entraîné pour produire des embeddings de phrases comparables par cosinus. Il rend les bi-encoders praticables pour la similarité sémantique.
- **ORQA** (Lee et al., 2019) [@lee2019] et **REALM** (Guu et al., 2020) [@guu2020] : retrievers denses appris conjointement avec un lecteur.
- **DPR** (Karpukhin et al., 2020) [@karpukhin2020] : dual encoder BERT pour le question-answering en domaine ouvert, entraîné par contraste avec négatifs *in-batch* et négatifs difficiles issus de BM25. C'est la publication de référence du dense retrieval moderne.
- **E5** (Wang et al., 2022) [@wang2022] : pré-entraînement contrastif faiblement supervisé sur de grandes quantités de paires texte, puis fine-tuning ; introduit l'usage systématique de préfixes asymétriques `query:` / `passage:`.
- **BGE-M3** (Chen et al., 2024) [@chen2024] : un seul modèle multilingue produisant trois représentations (dense, sparse lexicale, multi-vecteur), sur des entrées longues.

### Problème résolu

La recherche lexicale échoue lorsque requête et passage n'emploient pas les mêmes mots (*vocabulary mismatch*) : synonymes, paraphrases, questions formulées dans une autre langue que le document. Un encodeur appris projette des formulations sémantiquement proches dans des régions voisines de l'espace vectoriel.

### Fonctionnement détaillé

1. **Encodage hors ligne** : chaque passage `d` est encodé `E_P(d) ∈ R^h`, éventuellement normalisé (norme L2 = 1), puis inséré dans un index ANN.
2. **Encodage en ligne** : la requête est encodée `E_Q(q)`. Avec un modèle asymétrique, on préfixe le texte (par exemple `query: ` pour la requête et `passage: ` pour le document chez E5 [@wang2022]) ; omettre le préfixe dégrade la qualité sans erreur visible.
3. **Score** : `s(q, d) = E_Q(q) · E_P(d)` (produit scalaire) ou cosinus si les vecteurs sont normalisés.
4. **Recherche** : l'index ANN renvoie les `k` vecteurs de score maximal, avec filtrage de métadonnées (ACL, collection) pendant le parcours.

**Entraînement contrastif.** Pour un lot de `B` paires `(q_i, d_i^+)`, la perte InfoNCE s'écrit :

```text
L = - (1/B) Σ_i log [ exp(s(q_i, d_i+)/τ) / ( exp(s(q_i, d_i+)/τ) + Σ_{d- ∈ N_i} exp(s(q_i, d-)/τ) ) ]
```

- `τ` est une température ;
- `N_i` contient les **négatifs in-batch** (les passages positifs des autres requêtes du lot, gratuits à calculer) et éventuellement des **négatifs difficiles** (*hard negatives*) : passages proches lexicalement mais non pertinents, typiquement tirés de BM25 dans DPR [@karpukhin2020].
- Plus le lot est grand, plus il y a de négatifs : c'est pourquoi ces modèles sont entraînés avec de très grands lots ou des files de négatifs.

**Pooling.** Le vecteur de passage est soit l'état du token `[CLS]` (DPR), soit la moyenne des états des tokens (*mean pooling*, Sentence-BERT, E5), soit l'état du dernier token pour les encodeurs dérivés de LLM décodeurs.

**Asymétrie.** Une requête courte et un passage long n'ont pas la même distribution. Les préfixes (ou les instructions de tâche) indiquent au modèle de quel côté il se trouve. Il faut appliquer **exactement** la convention du modèle, documentée dans sa fiche.

### Architecture

```mermaid
flowchart LR
    subgraph Indexation
        P["Passages"] --> EP["Encodeur passage"]
        EP --> N["Normalisation L2"]
        N --> IDX["Index ANN : HNSW, IVF-PQ"]
    end
    subgraph Requête
        Q["Requête + préfixe"] --> EQ["Encodeur requête"]
        EQ --> NQ["Normalisation L2"]
    end
    NQ --> SEARCH["Recherche k-NN + filtre ACL"]
    IDX --> SEARCH
    SEARCH --> TOPK["Top-k passages et scores"]
```
*Figure : Architecture bi-encoder ; les vecteurs de passages sont calculés une fois à l'indexation.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Client
    participant API as Service de recherche
    participant ENC as Serveur d'embeddings
    participant VDB as Base vectorielle
    U->>API: requête texte et filtres
    API->>ENC: encoder "query: texte"
    ENC-->>API: vecteur de dimension h
    API->>VDB: search k, filtre ACL
    VDB-->>API: identifiants, scores, payload
    API-->>U: top-k passages
```
*Figure : Séquence d'une recherche dense ; un seul appel au modèle d'embedding par requête.*

### Algorithme

```python
# Abstractions supposées :
#   embed(texts: list[str]) -> list[list[float]]   # encodeur du modèle choisi
#   ann_index.add(ids, vectors, payloads) ; ann_index.search(vector, k, filter)
#   normalize(v) -> v / ||v||
QUERY_PREFIX, PASSAGE_PREFIX = "query: ", "passage: "   # convention E5, à adapter au modèle

def index_passages(passages):
    vectors = embed([PASSAGE_PREFIX + p.text for p in passages])
    ann_index.add([p.id for p in passages],
                  [normalize(v) for v in vectors],
                  [p.metadata for p in passages])

def dense_search(query, k, acl_filter):
    qv = normalize(embed([QUERY_PREFIX + query])[0])
    return ann_index.search(qv, k=k, filter=acl_filter)   # [(id, cosinus), ...]
```

### Coût et complexité

- **Indexation** : un passage avant par passage ; coût GPU dominant de l'ingestion. Stockage : `N × h × octets`, par exemple 1 million de passages en dimension 1024 en float32 = 4,1 Go bruts (calcul direct), avant quantification.
- **Requête** : un appel d'encodeur (quelques millisecondes sur GPU), puis une recherche ANN sous-linéaire.
- **Appels LLM** : aucun.
- **Changement de modèle** : réindexation complète obligatoire, les espaces vectoriels de deux modèles n'étant pas comparables.

### Avantages

- Robuste aux paraphrases, aux synonymes et, avec un modèle multilingue, aux requêtes inter-langues.
- Latence faible et prévisible ; passages encodés une seule fois.
- Large offre de modèles ouverts, comparables sur MTEB [@muennighoff2022].

### Limites et risques

- Faible sur les **termes rares et exacts** : identifiants, codes d'erreur, noms de fonctions, références réglementaires.
- Généralisation hors domaine variable : sur BEIR, des retrievers denses ne dépassaient pas systématiquement BM25 en zéro-shot, selon les auteurs du benchmark [@thakur2021].
- Fenêtre d'entrée limitée : le texte au-delà est tronqué silencieusement.
- Opacité : un mauvais résultat est difficile à expliquer.
- Erreurs de configuration silencieuses (préfixes, normalisation, métrique cosinus vs produit scalaire).

### Implémentations open source

sentence-transformers, FlagEmbedding (BGE), Text Embeddings Inference, Infinity, llama.cpp en mode embedding ; index : FAISS [@douze2024], Qdrant, pgvector, LanceDB, Milvus.

### Quand l'utiliser / quand l'éviter

- **Utiliser** pour des questions en langage naturel sur de la prose, de la documentation, des tickets, des échanges multilingues.
- **Éviter seul** sur du code, des logs ou des référentiels d'identifiants : le combiner avec un étage lexical (voir Hybrid RAG).

## Sparse Retrieval

### Définition

La recherche *sparse* représente un texte par un vecteur de la taille du vocabulaire dont presque toutes les composantes sont nulles. Le score est un produit scalaire calculé efficacement grâce à un **index inversé** (terme → liste de documents). Deux sous-familles : les modèles **statistiques** (TF-IDF, BM25) et les modèles **appris** (SPLADE).

### Origine et publication

- **BM25** est l'aboutissement du *Probabilistic Relevance Framework* ; la synthèse de référence est celle de Robertson et Zaragoza (2009) [@robertson2009].
- **SPLADE** (Formal et al., 2021) [@formal2021] : modèle sparse appris qui exploite la tête de *masked language modeling* de BERT pour pondérer les termes et **étendre** la requête et le document à des termes absents du texte.

### Problème résolu

BM25 fournit une pertinence lexicale robuste, sans entraînement, interprétable et très rapide. SPLADE conserve l'infrastructure de l'index inversé tout en réduisant le *vocabulary mismatch* par expansion apprise.

### Fonctionnement détaillé

**BM25.** Pour une requête de termes `t` :

```text
score(d, q) = Σ_{t ∈ q} IDF(t) · tf(t,d) · (k1 + 1) / ( tf(t,d) + k1 · (1 − b + b · |d| / avgdl) )
IDF(t)      = log( (N − df(t) + 0.5) / (df(t) + 0.5) + 1 )
```

- `tf(t,d)` : fréquence du terme dans le passage ; `df(t)` : nombre de passages qui le contiennent ;
- `k1` règle la **saturation** de la fréquence (au-delà de quelques occurrences, un terme n'apporte presque plus rien) ;
- `b` règle la **normalisation de longueur** (`b = 0` : aucune ; `b = 1` : complète) ;
- les valeurs usuelles (`k1` entre 1,2 et 2,0, `b = 0,75`) sont rappelées dans l'état de l'art. Plusieurs variantes de la formule d'IDF coexistent selon les moteurs, d'où des scores non identiques entre Lucene, Tantivy et les bibliothèques Python.

La qualité de BM25 dépend autant de l'**analyseur** que de la formule : tokenisation, minuscules, racinisation (*stemming*) par langue, mots vides, découpage du `camelCase` et du `snake_case` pour le code.

**SPLADE.** Pour chaque token `i` de l'entrée et chaque terme `j` du vocabulaire, la tête MLM donne un logit `w_ij`. Le poids du terme `j` est :

```text
w_j = agrégation_i  log(1 + ReLU(w_ij))
```

L'agrégation sur les tokens est une somme dans la version initiale [@formal2021] ; SPLADE v2 utilise un maximum [@formal2021b]. Une régularisation de parcimonie (pénalité de type FLOPS) force la plupart des `w_j` à zéro afin que l'index inversé reste efficace. Le vecteur obtenu contient des termes **absents** du texte (expansion).

### Architecture

```mermaid
flowchart LR
    subgraph Indexation
        T["Passages"] --> A["Analyseur : tokenisation, stemming"]
        A --> II["Index inversé : terme vers postings"]
        T --> SP["Encodeur SPLADE optionnel"]
        SP --> II
    end
    Q["Requête"] --> AQ["Même analyseur ou encodeur"]
    AQ --> W["Parcours WAND / Block-Max WAND"]
    II --> W
    W --> K["Top-k scores BM25 ou SPLADE"]
```
*Figure : Recherche sparse sur index inversé, statistique ou apprise.*

### Déroulement d'une requête

Identique à la recherche dense, l'encodeur étant remplacé par l'analyseur (BM25, aucun appel de modèle) ou par l'encodeur SPLADE (un passage avant). Le moteur parcourt les listes de postings des termes de la requête et maintient un tas des `k` meilleurs scores.

### Algorithme

```python
# Abstractions supposées :
#   analyze(text) -> list[str]                   # tokenisation + normalisation identiques à l'indexation
#   postings(term) -> list[(doc_id, tf)]         # lecture de l'index inversé
#   df(term), doc_len(doc_id), N, avgdl          # statistiques de collection
import math, heapq
from collections import defaultdict

def bm25_search(query, k, k1=1.2, b=0.75):
    scores = defaultdict(float)
    for t in set(analyze(query)):
        idf = math.log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
        for doc_id, tf in postings(t):
            norm = k1 * (1 - b + b * doc_len(doc_id) / avgdl)
            scores[doc_id] += idf * tf * (k1 + 1) / (tf + norm)
    return heapq.nlargest(k, scores.items(), key=lambda x: x[1])
```

Les moteurs réels évitent de parcourir toutes les listes grâce à WAND / Block-Max WAND, qui sautent les documents ne pouvant pas entrer dans le top-k.

### Coût et complexité

- **BM25** : aucun GPU ; index compact (souvent une fraction de la taille du texte) ; latence de l'ordre de la milliseconde sur un nœud pour des corpus de taille moyenne ; mise à jour incrémentale native.
- **SPLADE** : un passage avant d'encodeur par passage à l'indexation et par requête ; index plus gros que BM25 à cause de l'expansion ; latence de parcours dépendant de la parcimonie obtenue.
- **Appels LLM** : aucun.

### Avantages

- Correspondance **exacte** des termes rares, identifiants, codes, versions, noms propres.
- Explicable : on peut afficher les termes qui ont contribué au score.
- Zéro-shot robuste : BM25 reste une base de comparaison difficile à battre hors domaine selon BEIR [@thakur2021].
- Faible empreinte, pas de réindexation lors d'un changement de modèle d'embedding.

### Limites et risques

- BM25 ignore synonymes et paraphrases ; sensible aux fautes de frappe.
- Analyseur à régler par langue et par type de contenu ; un mauvais découpage du code ruine la recherche de symboles.
- SPLADE est lié à un vocabulaire et à une langue d'entraînement ; ses poids d'expansion sont moins lisibles que BM25.

### Implémentations open source

Lucene (via OpenSearch, Solr), Tantivy, SQLite FTS5, Pyserini, rank_bm25, bm25s ; SPLADE : dépôt naver/splade, sentence-transformers (`SparseEncoder`), vecteurs sparse de Qdrant ; BGE-M3 fournit aussi des poids lexicaux [@chen2024].

### Quand l'utiliser / quand l'éviter

- **Toujours** comme composant d'un système hybride, et comme base de comparaison en évaluation.
- **Éviter seul** pour des requêtes conversationnelles très reformulées ou multilingues.

## BM25 RAG

### Définition

Un « BM25 RAG » est un pipeline RAG dont l'unique retriever est lexical : les passages renvoyés par BM25 sont injectés tels quels dans le prompt. C'est la forme la plus simple de RAG après le *Naive RAG* dense, et la plus ancienne : les systèmes de question-answering en domaine ouvert utilisaient un retriever TF-IDF/bigrammes avant l'arrivée des retrievers denses, comme DrQA [@chen2017].

### Origine et publication

Il ne s'agit pas d'une technique publiée sous ce nom, mais d'un **pattern d'ingénierie** combinant BM25 [@robertson2009] et un lecteur génératif. DrQA [@chen2017] en est un ancêtre (retriever lexical + lecteur extractif). L'appellation « BM25 RAG » figure dans des classifications de vulgarisation [@rajacsp-rag20].

### Problème résolu

Fournir un RAG fonctionnel **sans modèle d'embedding** ni GPU, avec des résultats explicables, ou répondre à des besoins dominés par la correspondance exacte.

### Fonctionnement détaillé

1. Analyser et indexer les passages dans un index inversé.
2. Optionnellement, faire réécrire la requête par le LLM en **mots-clés** (les questions en langage naturel contiennent beaucoup de termes peu discriminants).
3. Récupérer le top-k BM25.
4. Construire le prompt avec les passages et leurs références, puis générer.

**Cas où BM25 bat le dense** (constat d'ingénierie courant, cohérent avec les résultats zéro-shot de BEIR [@thakur2021]) :

- identifiants : `ERR_CONN_RESET`, `CVE-…`, numéros de ticket, références d'articles ;
- symboles de code : noms de fonctions, de classes, de variables de configuration ;
- termes rares ou néologismes absents du corpus d'entraînement de l'encodeur ;
- nombres, versions, codes produits, adresses IP ;
- domaines très spécialisés (juridique, biomédical) où l'encodeur généraliste n'a pas appris le vocabulaire.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> RW["Réécriture en mots-clés, optionnelle"]
    RW --> BM["Index BM25"]
    BM --> P["Prompt avec top-k passages"]
    Q --> P
    P --> LLM["LLM"]
    LLM --> A["Réponse citée"]
```
*Figure : Pipeline RAG purement lexical.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant L as LLM
    participant B as Moteur BM25
    U->>O: question
    O->>L: extraire des mots-clés, optionnel
    L-->>O: mots-clés
    O->>B: recherche top-k
    B-->>O: passages et scores
    O->>L: prompt avec contexte
    L-->>O: réponse
    O-->>U: réponse et citations
```
*Figure : Séquence d'un BM25 RAG avec réécriture optionnelle des mots-clés.*

### Algorithme

```python
# Abstractions supposées : llm(prompt) -> str ; bm25_search(query, k) -> [(doc, score)]
def bm25_rag(question, k=8, rewrite=True):
    query = llm(f"Liste les mots-clés de recherche pour : {question}") if rewrite else question
    hits = bm25_search(query, k)
    context = "\n\n".join(f"[{i+1}] {d.text}" for i, (d, _) in enumerate(hits))
    return llm(f"Réponds en citant [n].\nContexte :\n{context}\nQuestion : {question}")
```

### Coût et complexité

Zéro ou un appel LLM avant la recherche, un appel de génération ; aucun GPU pour la recherche ; index de faible taille ; mise à jour en continu.

### Avantages

Simplicité, coût minimal, explicabilité, excellent sur les identifiants et le code, pas de dépendance à un modèle d'embedding.

### Limites et risques

Rappel faible sur les questions paraphrasées ; dépendance forte à l'analyseur de langue ; la réécriture par LLM peut ajouter des termes erronés.

### Implémentations open source

Tout moteur plein texte (Tantivy, Lucene/OpenSearch, SQLite FTS5) ; LangChain `BM25Retriever`, LlamaIndex `BM25Retriever`, Haystack `InMemoryBM25Retriever`.

### Quand l'utiliser / quand l'éviter

- **Utiliser** comme profil minimal (machine sans GPU), pour des corpus d'identifiants ou de logs, ou comme repli quand le service d'embeddings est indisponible.
- **Éviter** comme unique retriever pour une base documentaire en prose consultée en langage naturel.

## Hybrid RAG

### Définition

Le *Hybrid RAG* exécute au moins deux retrievers de natures différentes, typiquement lexical (BM25 ou SPLADE) et dense, puis **fusionne** leurs listes en un classement unique avant la génération.

### Origine et publication

La fusion de résultats de plusieurs systèmes (*data fusion*, *rank fusion*) est un thème ancien de la recherche d'information ; RRF [@cormack2009] en est la méthode de référence. La combinaison BM25 + dense est une pratique d'ingénierie généralisée, sans publication fondatrice unique sous le nom « Hybrid RAG » ; le survey de Gao et al. la classe parmi les optimisations du RAG avancé [@gao2023].

### Problème résolu

Les erreurs du lexical (paraphrases) et du dense (termes exacts) sont **peu corrélées** : la fusion augmente le rappel au-delà de chaque composant pris isolément.

### Fonctionnement détaillé

1. Exécuter en parallèle les retrievers `R_1 … R_m`, chacun avec un `k_i` (souvent plus grand que le `k` final, par exemple quelques dizaines).
2. Fusionner :

**a) Combinaison linéaire de scores normalisés**

```text
s(d) = α · norm(s_dense(d)) + (1 − α) · norm(s_bm25(d))
min-max : norm(x) = (x − min) / (max − min)       sur la liste renvoyée
z-score : norm(x) = (x − μ) / σ                   sur la liste renvoyée
```

Un document absent d'une liste reçoit une valeur par défaut (0 en min-max), ce qui est en soi un choix arbitraire.

**b) Fusion par rangs (RRF)** : voir section suivante ; seule la position compte.

**Problèmes de la normalisation des scores** :

- les distributions sont incomparables : BM25 est non borné et dépend de la longueur de la requête ; le cosinus d'un modèle donné vit souvent dans un intervalle étroit ;
- min-max dépend du **min et du max de la liste tronquée**, donc de `k` et de la requête ; un écart minuscule entre cosinus est étiré sur `[0, 1]` ;
- z-score suppose une distribution à peu près normale et devient instable pour de petits `k` ;
- `α` doit être appris sur un jeu annoté et dérive quand le corpus ou le modèle change.

*Exemple illustratif (valeurs inventées pour le calcul)* : BM25 renvoie 18,2 / 12,1 / 3,0 et le dense 0,82 / 0,80 / 0,79. Après min-max, BM25 donne 1 / 0,40 / 0 et le dense 1 / 0,33 / 0 : un écart de cosinus de 0,02 devient un écart de 0,67, aussi influent que l'écart BM25 de 6,1.

### Architecture

```mermaid
flowchart LR
    Q["Requête"] --> BM["BM25 top-k1"]
    Q --> DE["Dense top-k2"]
    Q --> SP["SPLADE top-k3, optionnel"]
    BM --> FU["Fusion RRF ou linéaire"]
    DE --> FU
    SP --> FU
    FU --> DD["Déduplication par identifiant de chunk"]
    DD --> RR["Reranking optionnel"]
    RR --> G["Génération"]
```
*Figure : Hybrid RAG à fusion de plusieurs retrievers.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant E as Serveur d'embeddings
    participant V as Index vectoriel
    participant B as Index BM25
    O->>E: encoder la requête
    par recherche parallèle
        O->>B: BM25 top-k1
        B-->>O: liste lexicale
    and
        E-->>O: vecteur requête
        O->>V: k-NN top-k2
        V-->>O: liste dense
    end
    O->>O: fusion et déduplication
```
*Figure : Les retrievers sont interrogés en parallèle ; la latence est celle du plus lent.*

### Algorithme

```python
# Abstractions supposées : bm25_search(q, k), dense_search(q, k) -> [(doc_id, score)] triés
def minmax(hits):
    if not hits: return {}
    lo, hi = min(s for _, s in hits), max(s for _, s in hits)
    return {d: (s - lo) / (hi - lo) if hi > lo else 1.0 for d, s in hits}

def hybrid_linear(query, k=10, alpha=0.5, k_each=50):
    a = minmax(dense_search(query, k_each))
    b = minmax(bm25_search(query, k_each))
    fused = {d: alpha * a.get(d, 0.0) + (1 - alpha) * b.get(d, 0.0) for d in a.keys() | b.keys()}
    return sorted(fused.items(), key=lambda x: -x[1])[:k]
```

### Coût et complexité

Somme des coûts des retrievers en calcul, maximum en latence s'ils sont parallèles ; fusion en `O(k1 + k2)` ; double stockage (index inversé + index vectoriel) sauf moteur unifié (vecteurs sparse et denses dans la même collection).

### Avantages

Gain de rappel robuste, peu de réglages avec RRF, dégradation gracieuse si un retriever tombe.

### Limites et risques

Deux index à maintenir cohérents (mêmes chunks, mêmes ACL, mêmes suppressions) ; la combinaison linéaire exige un réglage par corpus ; la fusion augmente le nombre de candidats à reranker.

### Implémentations open source

Qdrant (API Query, fusion RRF et DBSF), Weaviate (hybride natif), OpenSearch (pipelines de normalisation et RRF), Milvus, Vespa, LanceDB ; LangChain `EnsembleRetriever`, LlamaIndex `QueryFusionRetriever`, Haystack.

### Quand l'utiliser / quand l'éviter

- **Utiliser par défaut** sur tout corpus mixte (documentation + code + tickets).
- **Éviter** seulement sous contrainte extrême de ressources (le BM25 seul est alors préférable) ou si une évaluation montre qu'un composant n'apporte rien.

## Reciprocal Rank Fusion

### Définition

*Reciprocal Rank Fusion* (RRF) fusionne plusieurs classements en attribuant à chaque document la somme des inverses de ses rangs, décalés par une constante `k`. Elle ignore les valeurs de score.

### Origine et publication

Cormack, Clarke et Büttcher, SIGIR 2009 [@cormack2009]. Les auteurs y comparent RRF à Condorcet et à des méthodes d'apprentissage de classement et utilisent `k = 60`, valeur reprise par défaut par la plupart des moteurs.

### Problème résolu

Fusionner des listes dont les scores ne sont pas comparables, **sans normalisation ni apprentissage**.

### Fonctionnement détaillé

```text
RRF(d) = Σ_{r ∈ R}  1 / (k + rang_r(d))        rang commençant à 1
```

- Un document absent d'une liste ne reçoit rien de cette liste.
- `k` amortit l'écart entre les premiers rangs : avec `k = 60`, le rang 1 vaut 1/61 ≈ 0,0164 et le rang 10 vaut 1/70 ≈ 0,0143. Un `k` petit favorise les têtes de liste ; un `k` grand récompense surtout la présence dans plusieurs listes.
- Variante pondérée : `Σ w_r / (k + rang_r(d))`, pour privilégier un retriever.

**Exemple chiffré** (calcul effectué pour ce document, `k = 60`) :

*Tableau : Listes d'entrée de l'exemple RRF.*

| Rang | BM25 | Dense |
|---|---|---|
| 1 | d1 | d2 |
| 2 | d3 | d1 |
| 3 | d2 | d4 |

*Tableau : Calcul des scores RRF avec k = 60.*

| Doc | Contribution BM25 | Contribution dense | RRF | Rang final |
|---|---|---|---|---|
| d1 | 1/61 = 0,016393 | 1/62 = 0,016129 | 0,032522 | 1 |
| d2 | 1/63 = 0,015873 | 1/61 = 0,016393 | 0,032266 | 2 |
| d3 | 1/62 = 0,016129 | — | 0,016129 | 3 |
| d4 | — | 1/63 = 0,015873 | 0,015873 | 4 |

Lecture : d1 (1er et 2e) devance d2 (3e et 1er) car `1/61 + 1/62 > 1/63 + 1/61`. Les documents présents dans les deux listes dominent largement ceux qui n'apparaissent qu'une fois, même en tête de liste.

### Architecture

```mermaid
flowchart LR
    L1["Liste 1 : rangs"] --> ACC["Accumulateur : somme de 1 / (k + rang)"]
    L2["Liste 2 : rangs"] --> ACC
    L3["Liste m : rangs"] --> ACC
    ACC --> SORT["Tri décroissant"]
    SORT --> TOP["Top-k fusionné"]
```
*Figure : RRF n'utilise que les rangs de chaque liste.*

### Déroulement d'une requête

Pas d'interaction externe : RRF est un calcul local exécuté par l'orchestrateur ou par le moteur de recherche (voir la séquence du Hybrid RAG).

### Algorithme

```python
from collections import defaultdict

def rrf(ranked_lists, k=60, weights=None, top=10):
    """ranked_lists : list[list[doc_id]], chaque liste triée du meilleur au moins bon."""
    weights = weights or [1.0] * len(ranked_lists)
    scores = defaultdict(float)
    for w, lst in zip(weights, ranked_lists):
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] += w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])[:top]

# rrf([["d1", "d3", "d2"], ["d2", "d1", "d4"]]) -> d1, d2, d3, d4 (cf. tableau)
```

### Coût et complexité

`O(Σ k_i)` en temps, négligeable ; aucun appel de modèle ; aucune donnée d'entraînement.

### Avantages

Sans paramètre à apprendre (hormis `k`), robuste aux échelles de scores, simple à expliquer et à tester, disponible nativement dans plusieurs moteurs.

### Limites et risques

Perd l'information de confiance : un document très nettement en tête d'une liste n'est pas distingué d'un premier « par défaut » ; sensible à la profondeur `k_i` de chaque liste ; un retriever médiocre ajoute du bruit avec le même poids.

### Implémentations open source

Qdrant, OpenSearch, Weaviate, Elasticsearch, Milvus, LangChain `EnsembleRetriever`, LlamaIndex ; RAG-Fusion l'utilise pour fusionner plusieurs reformulations [@raudaschl2023ragfusion; @rackauckas2024].

### Quand l'utiliser / quand l'éviter

- **Utiliser** comme fusion par défaut de retrievers hétérogènes.
- **Préférer la combinaison linéaire** seulement si l'on dispose d'un jeu annoté pour régler `α` et que l'évaluation montre un gain.

## Re-Ranking RAG

### Définition

Le *Re-Ranking RAG* ajoute un **second étage** qui réordonne les `k` candidats du premier étage avec un modèle plus précis et plus coûteux, puis ne transmet au LLM que les `n` meilleurs (`n < k`).

### Origine et publication

- **monoBERT** (Nogueira et Cho, 2019) [@nogueira2019] : cross-encoder BERT qui classe la paire `[CLS] q [SEP] d` comme pertinente ou non, appliqué aux candidats BM25.
- **monoT5** (Nogueira et al., 2020) [@nogueira2020] : modèle séquence-à-séquence T5 auquel on demande de générer « true » ou « false » pour un gabarit requête-document ; la probabilité de « true » sert de score.
- **RankGPT** (Sun et al., 2023) [@sun2023] : un LLM généraliste produit directement une **permutation** d'une liste de passages (approche *listwise*), avec une fenêtre glissante pour traiter plus de candidats que le contexte n'en contient.
- Le survey de Gao et al. classe le reranking parmi les optimisations post-retrieval du RAG avancé [@gao2023].

### Problème résolu

Les bi-encoders compressent un passage en un seul vecteur **sans voir la requête**. Le cross-encoder applique l'attention entre tous les tokens de la requête et du passage, ce qui capte négations, contraintes et relations fines. On ne peut pas l'appliquer à tout le corpus, mais on peut l'appliquer à quelques dizaines de candidats.

### Fonctionnement détaillé

1. Premier étage (hybride de préférence) : `k` candidats, typiquement quelques dizaines.
2. Second étage, au choix :
   - **pointwise** (monoBERT, monoT5, rerankers BGE) : un score par paire `(q, d_i)`, puis tri ;
   - **pairwise** (duoBERT, duoT5) : comparaison de paires de documents, coût quadratique ;
   - **listwise** (RankGPT) : le LLM reçoit `q` et une fenêtre de passages numérotés et répond par un ordre ; la fenêtre glisse de la fin vers le début de la liste.
3. Seuil optionnel : ne garder que les passages dont le score dépasse une valeur calibrée (évite d'injecter du bruit quand rien n'est pertinent).
4. Garder les `n` meilleurs pour le prompt.

**Modèle de coût.** Avec un cross-encoder, `k` passages avant par requête (regroupables en lots) : `latence ≈ ceil(k / batch) × t_forward(longueur q + d)`. Le coût croît **linéairement en k** et quadratiquement en longueur de séquence (attention). Un reranker listwise LLM coûte un ou plusieurs appels de génération par fenêtre, nettement plus cher et plus lent.

### Architecture

```mermaid
flowchart LR
    Q["Requête"] --> S1["Premier étage hybride, top-k"]
    S1 --> CE["Cross-encoder : k passages avant"]
    Q --> CE
    CE --> TH["Tri et seuil de score"]
    TH --> N["Top-n vers le prompt"]
    S1 -. "alternative" .-> LW["Reranker listwise LLM"]
    LW --> TH
```
*Figure : Pipeline retrieve-then-rerank à deux étages.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant R as Retriever hybride
    participant X as Reranker
    participant L as LLM
    O->>R: recherche top-k
    R-->>O: k candidats
    O->>X: paires requête-passage par lots
    X-->>O: k scores
    O->>O: tri, seuil, top-n
    O->>L: prompt avec n passages
    L-->>O: réponse
```
*Figure : Le reranker s'insère entre la recherche et la génération.*

### Algorithme

```python
# Abstractions supposées :
#   hybrid_search(q, k) -> [doc]
#   cross_encoder(pairs: list[(str, str)]) -> list[float]   # score de pertinence par paire
#   llm(prompt) -> str
def rerank_rag(question, k=50, n=6, min_score=None, batch=16):
    candidates = hybrid_search(question, k)
    scores = []
    for i in range(0, len(candidates), batch):
        chunk = candidates[i:i + batch]
        scores += cross_encoder([(question, d.text) for d in chunk])
    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
    if min_score is not None:
        ranked = [(d, s) for d, s in ranked if s >= min_score]
    context = "\n\n".join(f"[{i+1}] {d.text}" for i, (d, _) in enumerate(ranked[:n]))
    return llm(f"Contexte :\n{context}\n\nQuestion : {question}")
```

### Coût et complexité

- Cross-encoder : `O(k)` passages avant, GPU fortement recommandé ; c'est souvent l'étage le plus long d'un pipeline sans LLM agentique.
- Listwise LLM : `O(k / pas)` appels de génération ; coût en tokens élevé.
- Stockage : aucun index supplémentaire.

### Avantages

Gain de précision en tête de liste, contexte plus court donc génération moins chère et moins sujette au *lost in the middle* [@liu2023] ; indépendant du premier étage, donc ajoutable sans réindexation.

### Limites et risques

Latence et coût GPU ; borné par le rappel du premier étage (un document non récupéré ne peut pas être remonté) ; troncature des passages longs à la fenêtre du reranker ; scores de reranker mal calibrés entre requêtes, d'où des seuils fragiles ; rerankers LLM sensibles à l'ordre initial et non déterministes.

### Implémentations open source

sentence-transformers `CrossEncoder`, FlagEmbedding (rerankers BGE), Text Embeddings Inference, Infinity, llama.cpp en mode reranking, bibliothèque rerankers, RankLLM, PyGaggle (monoBERT/monoT5) ; intégrations LangChain, LlamaIndex, Haystack.

### Quand l'utiliser / quand l'éviter

- **Utiliser** dès qu'un GPU est disponible et que la précision prime ; indispensable quand le LLM a une petite fenêtre de contexte.
- **Éviter** ou réduire `k` sous forte contrainte de latence CPU ; préférer alors une late interaction ou un hybride bien réglé.

## Late Interaction Retrieval et ColBERT

### Définition

L'interaction tardive encode requête et passage **séparément** (comme un bi-encoder) mais conserve **un vecteur par token**. La pertinence est calculée par l'opérateur MaxSim : pour chaque token de la requête, on cherche le token du passage le plus similaire, puis on somme.

### Origine et publication

- **ColBERT** (Khattab et Zaharia, SIGIR 2020) [@khattab2020] : introduit la late interaction et MaxSim, avec des vecteurs de tokens projetés en faible dimension.
- **ColBERTv2** (Santhanam et al., 2021) [@santhanam2021] : supervision par distillation depuis un cross-encoder et **compression résiduelle** des vecteurs de tokens.
- **PLAID** : moteur de recherche des mêmes auteurs pour ColBERTv2, fondé sur l'élagage par centroïdes [@santhanam2022].
- Le principe a été étendu aux images de pages par ColPali [@faysse2024] et ColQwen2 [@colqwen2024], et BGE-M3 fournit un mode multi-vecteur [@chen2024].

### Problème résolu

Approcher la finesse d'un cross-encoder (correspondance terme à terme contextualisée) tout en gardant des représentations de passages **précalculables**, donc utilisables en premier étage ou en reranking peu coûteux.

### Fonctionnement détaillé

```text
s(q, d) = Σ_{i ∈ tokens(q)}  max_{j ∈ tokens(d)}  E_q[i] · E_d[j]
```

1. **Indexation** : chaque passage donne une matrice `|d| × h'` (ColBERT projette en faible dimension, de l'ordre de la centaine) de vecteurs normalisés.
2. **Requête** : la requête est encodée en `|q|` vecteurs ; ColBERT complète la requête par des tokens `[MASK]` jusqu'à une longueur fixe (*query augmentation*) [@khattab2020].
3. **Recherche candidate** : pour chaque vecteur de requête, une recherche ANN sur l'ensemble des vecteurs de tokens donne des passages candidats.
4. **Scoring exact** : MaxSim complet sur les candidats.

**Compression résiduelle (ColBERTv2)** [@santhanam2021] : chaque vecteur de token est représenté par l'identifiant de son centroïde le plus proche plus un **résidu quantifié** sur 1 ou 2 bits par dimension. La décompression reconstitue une approximation suffisante pour MaxSim.

**Coût de stockage (calcul illustratif)** : `octets ≈ N × L_moy × h' × octets_par_composante`. Pour 1 million de passages de 100 tokens en dimension 128 :

- float16 : 10^6 × 100 × 128 × 2 = 25,6 Go ;
- résidus 2 bits + identifiant de centroïde sur 4 octets : 128 × 2 / 8 + 4 = 36 octets par token, soit 3,6 Go ;
- à comparer à un index dense mono-vecteur 1024 × float32 : 4,1 Go, ou 128 × float16 : 0,26 Go.

### Architecture

```mermaid
flowchart LR
    subgraph Indexation
        P["Passage"] --> EP["Encodeur : un vecteur par token"]
        EP --> CMP["Compression : centroïde + résidu"]
        CMP --> IX["Index multi-vecteurs"]
    end
    Q["Requête"] --> EQ["Encodeur : vecteurs de tokens"]
    EQ --> CAND["Génération de candidats par centroïdes"]
    IX --> CAND
    CAND --> MS["Scoring MaxSim exact"]
    MS --> TOP["Top-k"]
```
*Figure : Late interaction de type ColBERTv2.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant E as Encodeur ColBERT
    participant I as Index multi-vecteurs
    O->>E: encoder la requête
    E-->>O: matrice de vecteurs de tokens
    O->>I: candidats par vecteur de requête
    I-->>O: identifiants de passages
    O->>I: charger et décompresser les vecteurs
    I-->>O: matrices des candidats
    O->>O: MaxSim et tri
```
*Figure : Séquence d'une recherche par interaction tardive.*

### Algorithme

```python
# Abstractions supposées :
#   encode_tokens(text, is_query) -> array[n_tokens, dim]   (lignes normalisées)
#   candidate_ids(query_matrix, ncand) -> set[doc_id]       (ANN sur les vecteurs de tokens)
#   load_matrix(doc_id) -> array[n_tokens, dim]             (décompressée)
import numpy as np

def maxsim(Q, D):
    return float(np.max(Q @ D.T, axis=1).sum())   # max par token de requête, puis somme

def colbert_search(query, k=10, ncand=1000):
    Q = encode_tokens(query, is_query=True)
    scored = [(d, maxsim(Q, load_matrix(d))) for d in candidate_ids(Q, ncand)]
    return sorted(scored, key=lambda x: -x[1])[:k]
```

### Coût et complexité

- Indexation : un passage avant par passage (comme le dense) mais stockage multiplié par le nombre de tokens, réduit par la compression.
- Requête : un encodage, `|q|` recherches de candidats, puis `O(ncand × |q| × |d| × h')` pour MaxSim ; plus lent qu'un dense mono-vecteur, beaucoup plus rapide qu'un cross-encoder sur le même nombre de candidats.
- Aucun appel LLM.

### Avantages

Bonne qualité zéro-shot rapportée par les auteurs [@santhanam2021], interprétabilité (on voit quels tokens ont apparié), réutilisable comme reranker sans réindexer le premier étage, extension naturelle au visuel (ColPali).

### Limites et risques

Stockage et RAM importants ; infrastructure moins standard (toutes les bases vectorielles ne gèrent pas les multi-vecteurs, voir l'état de l'art) ; mises à jour incrémentales plus délicates avec une compression à centroïdes appris ; peu de modèles multilingues.

### Implémentations open source

Dépôt ColBERT de Stanford (stanford-futuredata), RAGatouille, PyLate, FlagEmbedding (mode multi-vecteur BGE-M3), Qdrant, Vespa, Weaviate, LanceDB, Milvus (multi-vecteurs), byaldi (ColPali).

### Quand l'utiliser / quand l'éviter

- **Utiliser** quand le reranking cross-encoder est trop lent mais que le dense mono-vecteur manque de finesse, ou pour la recherche visuelle de pages.
- **Éviter** sur de très gros corpus avec RAM limitée, ou si la base vectorielle choisie ne gère pas les multi-vecteurs.

## Évaluer un étage de recherche

- **BEIR** [@thakur2021] : benchmark hétérogène de recherche **zéro-shot** (questions-réponses, vérification de faits, biomédical, argumentation…), métrique principale nDCG@10. Il montre que la performance d'un retriever entraîné sur un domaine ne se transfère pas automatiquement ; BM25 y est une référence robuste selon les auteurs.
- **MTEB** [@muennighoff2022] : benchmark d'embeddings multi-tâches (retrieval, classification, clustering, STS, reranking…), avec un classement public. Le score moyen agrège des tâches hétérogènes : il faut regarder la **colonne retrieval** et les langues du corpus visé.
- **Évaluation interne** : un jeu de quelques centaines de requêtes annotées sur le corpus réel vaut mieux que tout classement public. Mesurer `Recall@k` du premier étage (borne supérieure de tout reranking), puis `nDCG@n` après reranking. L'évaluation de bout en bout (fidélité, pertinence de la réponse) est traitée avec RAGAS [@es2023] dans le chapitre consacré à l'évaluation.
- **Domaines spécifiques** : CodeRAG-Bench [@wang2024b] pour le code, MIRAGE [@xiong2024] pour le médical.

## Comparaison des approches

*Tableau : Comparaison des familles de recherche.*

| Approche | Étage | Stockage | GPU requête | Termes exacts | Paraphrases | Explicabilité |
|---|---|---|---|---|---|---|
| BM25 | 1er | Faible | Non | Excellent | Faible | Élevée |
| SPLADE | 1er | Moyen | Utile | Bon | Bon | Moyenne |
| Dense bi-encoder | 1er | Moyen | Utile | Faible | Excellent | Faible |
| Hybride + RRF | 1er | Somme | Utile | Bon | Bon | Moyenne |
| ColBERT | 1er ou 2e | Élevé | Utile | Bon | Bon | Moyenne |
| Cross-encoder | 2e | Nul | Recommandé | Bon | Excellent | Faible |
| Listwise LLM | 2e | Nul | Indispensable | Bon | Excellent | Faible |

*Tableau : Coût marginal par requête (ordres de grandeur qualitatifs).*

| Approche | Appels de modèle | Appels LLM | Latence relative |
|---|---|---|---|
| BM25 | 0 | 0 | Très faible |
| Dense | 1 encodage | 0 | Faible |
| Hybride + RRF | 1 encodage | 0 | Faible |
| ColBERT | 1 encodage + MaxSim | 0 | Moyenne |
| Cross-encoder top-k | k passages avant | 0 | Moyenne à élevée |
| Listwise LLM | — | Plusieurs | Élevée |

## Pipeline recommandé par défaut

Le pipeline par défaut de la plateforme combine les forces des familles précédentes. Il s'agit d'une recommandation d'ingénierie de ce document, à confirmer par évaluation sur le corpus cible.

1. Filtres de métadonnées et d'ACL appliqués **dans** chaque retriever.
2. BM25 (analyseur adapté à la langue et au code) et dense (modèle multilingue) en parallèle, quelques dizaines de candidats chacun.
3. Fusion RRF avec `k = 60` [@cormack2009], déduplication par identifiant de chunk.
4. Reranking cross-encoder des candidats fusionnés, en lots sur GPU ; repli sans reranker sur le profil CPU minimal.
5. Seuil de score et top-n (quelques passages) ; ordre de présentation qui place les meilleurs passages en début et en fin de contexte [@liu2023].

```mermaid
flowchart TB
    Q["Requête + identité utilisateur"] --> F["Filtres ACL et métadonnées"]
    F --> BM["BM25 top-k1"]
    F --> DE["Dense top-k2"]
    BM --> RRF["RRF, k = 60"]
    DE --> RRF
    RRF --> DD["Déduplication"]
    DD --> CE["Cross-encoder"]
    CE --> TH["Seuil de score"]
    TH --> TN["Top-n ordonné"]
    TN --> P["Prompt avec citations"]
    P --> LLM["LLM"]
```
*Figure : Pipeline de recherche recommandé par défaut : BM25 + dense, RRF, cross-encoder, top-n.*
