# Paradigmes fondamentaux : Naive, Advanced et Modular RAG

Ce chapitre pose la grille de lecture utilisée dans toute la suite de la documentation. Le survey de référence de Gao et al. [@gao2023] organise l'évolution du *Retrieval-Augmented Generation* (génération augmentée par la recherche d'information) en trois paradigmes de maturité croissante : **Naive RAG**, **Advanced RAG** et **Modular RAG**. Le troisième paradigme a ensuite été formalisé dans un article dédié qui décrit les systèmes RAG comme des assemblages reconfigurables de modules et d'opérateurs, à la manière de briques LEGO [@gao2024].

Il est important de préciser la nature de cette taxonomie :

- il s'agit d'une **grille d'analyse académique**, proposée par un survey, et non d'une norme ni d'une spécification ;
- les trois paradigmes ne sont pas exclusifs : un système en production est souvent un *Advanced RAG* implémenté avec une architecture *Modular RAG* ;
- le terme « RAG » lui-même provient de Lewis et al. [@lewis2020], dont le modèle couple un *retriever* dense différentiable et un générateur seq2seq entraînés conjointement. Le « Naive RAG » actuel, fondé sur un LLM figé et un prompt augmenté, est une simplification d'ingénierie de cette idée initiale.

## Évolution des paradigmes

La figure suivante résume la filiation entre les approches. Les dates correspondent aux publications citées ; les paradigmes « Naive » et « Advanced » sont des catégories rétrospectives du survey [@gao2023], pas des articles fondateurs datés.

```mermaid
timeline
    title Filiation des paradigmes RAG
    2017 : DrQA, retriever plus lecteur pour la QA ouverte
    2020 : REALM, pré-entraînement augmenté par la recherche
         : RAG de Lewis et al., retriever dense et générateur seq2seq
    2022-2023 : LLM figés et prompt augmenté, pratique qualifiée de Naive RAG
              : Optimisations pré et post-retrieval, Advanced RAG
    2023 : Survey de Gao et al., taxonomie Naive, Advanced, Modular
    2024 : Modular RAG, modules, opérateurs et flux reconfigurables
```
*Figure : Filiation historique des paradigmes RAG, de la QA en domaine ouvert au Modular RAG.*

Les jalons 2017 et 2020 renvoient respectivement à DrQA [@chen2017], REALM [@guu2020] et RAG [@lewis2020]. La période 2022-2023 regroupe une pratique d'ingénierie diffuse, sans article fondateur unique.

```mermaid
flowchart LR
    N["Naive RAG<br/>indexer, chercher, générer"] --> A["Advanced RAG<br/>pré et post-retrieval"]
    A --> M["Modular RAG<br/>modules et opérateurs"]
    N -. "limites de précision et de rappel" .-> A
    A -. "rigidité du pipeline linéaire" .-> M
    M --> P1["Flux linéaire"]
    M --> P2["Flux conditionnel"]
    M --> P3["Flux à branches"]
    M --> P4["Flux en boucle"]
```
*Figure : Évolution des trois paradigmes et motivations de chaque transition.*

## Naive RAG

### Définition

Le **Naive RAG** est la forme minimale du RAG : un pipeline linéaire en trois étapes, *indexing* (indexation), *retrieval* (recherche) et *generation* (génération), sans aucune étape d'optimisation intermédiaire. Gao et al. le décrivent comme un cadre *Retrieve-Read* [@gao2023].

### Origine et publication

- **Concept** : le couplage recherche + génération est introduit par Lewis et al. [@lewis2020], qui entraînent conjointement un retriever dense (DPR [@karpukhin2020]) et un générateur BART.
- **Appellation « Naive RAG »** : introduite rétrospectivement par le survey de Gao et al. [@gao2023] pour désigner la pratique, devenue courante avec les LLM généralistes, consistant à injecter des passages récupérés dans le prompt d'un modèle **figé**.
- Il n'existe donc **pas de publication fondatrice unique** du Naive RAG tel qu'il est pratiqué aujourd'hui : c'est un pattern d'ingénierie, nommé a posteriori.

### Problème résolu

Un LLM ne connaît que ce qu'il a vu à l'entraînement. Le Naive RAG répond à trois besoins :

1. **Connaissances privées** : documents internes, code source, tickets, jamais vus par le modèle.
2. **Fraîcheur** : informations postérieures à la date de coupure du modèle.
3. **Traçabilité** : possibilité de citer les passages qui fondent la réponse.

Il le fait sans réentraînement, ce qui le distingue du *fine-tuning* ; la comparaison entre les deux modes d'injection de connaissances est étudiée par Ovadia et al. [@ovadia2023].

### Fonctionnement détaillé

1. **Chargement et nettoyage** : extraction du texte depuis les formats sources (PDF, HTML, Markdown, code…).
2. **Découpage (*chunking*)** : segmentation en *chunks* de taille fixe, souvent avec un recouvrement (*overlap*).
3. **Encodage** : chaque chunk est transformé en vecteur dense `v = E(chunk)` par un modèle d'*embedding*, par exemple de type bi-encodeur [@reimers2019].
4. **Indexation** : les vecteurs sont stockés dans un index de plus proches voisins approché (ANN), par exemple HNSW [@malkov2016] ou un index FAISS [@douze2024].
5. **Encodage de la requête** : `q = E(question)` avec le même modèle.
6. **Recherche top-k** : sélection des `k` chunks maximisant une similarité, typiquement le cosinus `sim(q, v) = (q · v) / (‖q‖ ‖v‖)`.
7. **Augmentation** : concaténation des chunks dans un gabarit de prompt (`contexte + question + consignes`).
8. **Génération** : le LLM produit la réponse à partir du prompt augmenté.

### Architecture

```mermaid
flowchart LR
    subgraph Indexation["Indexation hors ligne"]
        D["Documents"] --> L["Chargement et nettoyage"]
        L --> C["Chunking taille fixe"]
        C --> E1["Modèle d'embedding"]
        E1 --> V[("Index vectoriel")]
    end
    subgraph Requete["Chemin de requête en ligne"]
        Q["Question"] --> E2["Modèle d'embedding"]
        E2 --> R["Recherche top-k"]
        V --> R
        R --> P["Prompt augmenté"]
        Q --> P
        P --> G["LLM générateur"]
        G --> A["Réponse"]
    end
```
*Figure : Architecture du Naive RAG, avec une phase d'indexation hors ligne et un chemin de requête linéaire.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant E as Embedder
    participant V as Index vectoriel
    participant L as LLM
    U->>O: question
    O->>E: encoder la question
    E-->>O: vecteur q
    O->>V: recherche top-k de q
    V-->>O: k chunks et scores
    O->>O: construire le prompt augmenté
    O->>L: prompt
    L-->>O: réponse générée
    O-->>U: réponse et sources
```
*Figure : Séquence d'une requête Naive RAG, un seul appel au retrieval et un seul appel au LLM.*

### Algorithme

```python
# Abstractions supposées :
#   embed(text) -> list[float]               : modèle d'embedding
#   index.search(vector, k) -> list[Chunk]   : index ANN (HNSW, IVF...)
#   llm(prompt) -> str                       : LLM figé
#   split_fixed(text, size, overlap) -> list[str]

def build_index(documents, index, size=512, overlap=64):
    for doc in documents:
        for chunk in split_fixed(doc.text, size, overlap):
            index.add(vector=embed(chunk), payload={"text": chunk, "source": doc.uri})

PROMPT = """Réponds à la question en t'appuyant uniquement sur le contexte.
Contexte :
{context}
Question : {question}
Réponse :"""

def naive_rag(question, index, k=5):
    hits = index.search(embed(question), k=k)          # 1 appel au retrieval
    context = "\n\n".join(h.payload["text"] for h in hits)
    answer = llm(PROMPT.format(context=context, question=question))  # 1 appel LLM
    return answer, [h.payload["source"] for h in hits]
```

### Coût et complexité

*Tableau : Coût par requête du Naive RAG.*

| Poste | Valeur | Commentaire |
|---|---|---|
| Appels LLM | 1 | génération seule |
| Appels embedding | 1 | encodage de la question |
| Appels retrieval | 1 | top-k ANN, sous-linéaire en N avec HNSW |
| Latence relative | référence (1×) | dominée par la génération |
| Stockage | N × d × 4 octets | vecteurs float32, hors index et métadonnées |
| GPU | optionnel | utile pour l'embedding et le LLM |

### Avantages

- Simplicité : quelques dizaines de lignes, peu de composants, facile à déboguer.
- Latence et coût minimaux.
- Aucun entraînement requis.
- Base de référence (*baseline*) indispensable pour mesurer les gains des variantes avancées.

### Limites et risques

Gao et al. regroupent les défaillances du Naive RAG en trois catégories [@gao2023], détaillées dans la section « Modes de défaillance du Naive RAG » ci-dessous. En résumé : recherche imprécise ou incomplète, génération hallucinée ou hors sujet, augmentation redondante ou incohérente.

### Implémentations open source

LangChain, LlamaIndex, Haystack, txtai et la plupart des bases vectorielles (Qdrant, Chroma, Weaviate, Milvus, pgvector) fournissent un exemple de pipeline « retrieve-then-read » qui correspond au Naive RAG.

### Quand l'utiliser / quand l'éviter

- **L'utiliser** : prototype, corpus petit et homogène, questions factuelles courtes, baseline d'évaluation.
- **L'éviter** : corpus hétérogène (code + documents), questions multi-étapes, exigences fortes de précision ou de citation, requêtes utilisateur ambiguës.

## Modes de défaillance du Naive RAG

Cette section détaille les catégories de défaillances décrites par Gao et al. [@gao2023]. Elle sert de « carte des symptômes » : chaque technique présentée dans les chapitres suivants vise un ou plusieurs de ces symptômes.

```mermaid
flowchart TD
    F["Défaillances du Naive RAG"] --> R["Retrieval"]
    F --> G["Génération"]
    F --> A["Augmentation"]
    R --> R1["Précision faible"]
    R --> R2["Rappel faible"]
    R --> R3["Informations obsolètes"]
    G --> G1["Hallucination"]
    G --> G2["Réponse hors sujet"]
    G --> G3["Toxicité ou biais"]
    A --> A1["Redondance"]
    A --> A2["Incohérence"]
    A --> A3["Sur-dépendance au contexte"]
```
*Figure : Arbre des modes de défaillance du Naive RAG, regroupés par étape du pipeline.*

### Défaillances du retrieval

- **Précision faible** (*low precision*) : une partie des chunks renvoyés n'est pas pertinente. Causes typiques : chunks trop longs mélangeant plusieurs sujets, embedding généraliste mal adapté au domaine (code, juridique), requête ambiguë. Conséquence : du bruit dans le contexte, qui peut détourner le générateur.
- **Rappel faible** (*low recall*) : des passages pertinents existent dans le corpus mais ne sont pas renvoyés. Causes : écart lexical entre question et document (*vocabulary mismatch*), identifiants exacts (noms de fonctions, codes d'erreur) mal capturés par l'embedding dense, `k` trop petit, information répartie sur plusieurs chunks.
- **Informations obsolètes** : l'index n'est pas resynchronisé avec les sources, ou plusieurs versions d'un même document coexistent sans métadonnées de date. Le système répond alors avec assurance à partir d'un état périmé.

### Défaillances de la génération

- **Hallucination** : le modèle produit une affirmation non étayée par le contexte, soit parce que le contexte est insuffisant, soit parce que ses connaissances paramétriques prennent le dessus.
- **Réponse hors sujet** (*irrelevance*) : la réponse est correcte en soi mais ne traite pas la question posée, souvent parce que le contexte récupéré portait sur un sujet voisin.
- **Toxicité ou biais** : le contenu récupéré ou les connaissances du modèle introduisent un contenu inapproprié ; le Naive RAG n'a aucun garde-fou.

### Défaillances de l'augmentation

- **Redondance** : plusieurs chunks quasi identiques (doublons, versions successives) occupent la fenêtre de contexte sans apport d'information.
- **Incohérence** : des passages contradictoires ou de styles différents sont juxtaposés ; le modèle doit arbitrer sans critère.
- **Sur-dépendance au contexte** : le modèle recopie le contexte au lieu de synthétiser, ou le suit même lorsqu'il est faux.
- **Position dans le contexte** : Liu et al. montrent que les LLM exploitent moins bien une information placée au milieu d'un long contexte qu'au début ou à la fin, phénomène nommé *lost in the middle* [@liu2023]. L'ordre de concaténation naïf (par score décroissant) n'en tient pas compte.

*Tableau : Correspondance entre symptômes et familles de remèdes.*

| Symptôme | Étape | Remèdes typiques | Chapitre |
|---|---|---|---|
| Précision faible | Retrieval | reranking, filtrage par métadonnées | Advanced RAG |
| Rappel faible | Retrieval | hybrid search, query expansion, HyDE | Optimisation requête |
| Obsolescence | Indexation | indexation incrémentale, métadonnées de date | Advanced RAG |
| Hallucination | Génération | contexte compressé, consignes de citation | Advanced RAG |
| Hors sujet | Génération | query rewriting, routing | Optimisation requête |
| Redondance | Augmentation | déduplication, compression | Advanced RAG |
| Lost in the middle | Augmentation | réordonnancement du contexte | Advanced RAG |

## Advanced RAG

### Définition

L'**Advanced RAG** conserve la structure linéaire *retrieve-then-read* mais ajoute des étapes d'optimisation **avant** la recherche (*pre-retrieval*) et **après** la recherche (*post-retrieval*), ainsi qu'une meilleure stratégie d'indexation [@gao2023].

### Origine et publication

Comme le Naive RAG, l'appellation provient du survey de Gao et al. [@gao2023]. Chaque optimisation regroupée sous ce terme possède en revanche sa propre publication : par exemple HyDE [@gao2022] et Query2doc [@wang2023] côté requête, le reranking par cross-encodeur [@nogueira2019], la compression RECOMP [@xu2023] et LongLLMLingua [@jiang2023] côté contexte. L'Advanced RAG est donc une **catégorie englobante**, pas une méthode unique.

### Problème résolu

Il cible directement les défaillances du Naive RAG : améliorer la précision et le rappel du retrieval, réduire le bruit et la redondance injectés dans le prompt, et limiter l'effet *lost in the middle* [@liu2023].

### Fonctionnement détaillé

L'Advanced RAG agit à trois niveaux.

#### Optimisation de l'indexation

1. **Granularité des données** : choisir la taille des chunks selon le type de contenu (fonction ou classe pour le code, section pour un document structuré).
2. **Chunking structurel** : découper selon la structure (titres, AST du code) plutôt qu'en taille fixe.
3. **Enrichissement par métadonnées** : chemin du fichier, langage, date, auteur, version, permettant un filtrage préalable.
4. **Structures d'index hiérarchiques** : petits chunks pour la recherche, chunks parents pour le contexte (voir le *Parent Document Retriever* [@langchain-parentdoc] et le *Sentence Window Retriever* [@llamaindex-sentencewindow]).
5. **Alignement** : indexer des questions hypothétiques ou des résumés à côté du texte brut.

#### Optimisation pré-retrieval (requête)

1. **Réécriture de la requête** (*query rewriting*) : reformuler une question conversationnelle ou ambiguë.
2. **Expansion** : enrichir la requête, par exemple avec un pseudo-document généré (Query2doc [@wang2023], HyDE [@gao2022]).
3. **Décomposition** : découper une question complexe en sous-questions.
4. **Routage** : choisir l'index ou la stratégie adaptés.

Ces techniques sont détaillées dans le chapitre « Optimisation côté requête ».

#### Optimisation post-retrieval (contexte)

1. **Reranking** : un modèle plus coûteux (cross-encodeur [@nogueira2019], modèle seq2seq [@nogueira2020] ou LLM [@sun2023]) re-score les `k` candidats et ne garde que les `k' < k` meilleurs.
2. **Compression du contexte** :
   - *extractive* : sélectionner les phrases utiles (compresseur extractif de RECOMP [@xu2023]) ;
   - *abstractive* : résumer les documents en fonction de la question (compresseur abstractif de RECOMP [@xu2023]) ;
   - *au niveau des tokens* : supprimer les tokens peu informatifs selon une mesure de perplexité, sensible à la question (LongLLMLingua [@jiang2023]).
3. **Déduplication et filtrage** : supprimer les chunks quasi identiques (similarité au-dessus d'un seuil) et ceux sous un score minimal.
4. **Réordonnancement du contexte** : placer les passages les plus pertinents aux extrémités du prompt pour contrer l'effet *lost in the middle* [@liu2023]. Pour une liste triée `d1 > d2 > … > dn`, un ordre courant est `d1, d3, d5, …, d6, d4, d2` : les meilleurs aux bords, les plus faibles au centre. Cette heuristique est un **pattern d'ingénierie** dérivé de l'observation de Liu et al., pas une méthode publiée par ces auteurs.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> PR["Pré-retrieval<br/>réécriture, expansion, routage"]
    PR --> RET["Retrieval top-k<br/>dense ou hybride"]
    IDX[("Index enrichi<br/>métadonnées, hiérarchie")] --> RET
    RET --> RR["Reranking<br/>cross-encodeur"]
    RR --> DD["Déduplication et filtrage"]
    DD --> CP["Compression<br/>extractive ou abstractive"]
    CP --> OR["Réordonnancement<br/>anti lost-in-the-middle"]
    OR --> P["Prompt augmenté"]
    P --> G["LLM"]
    G --> A["Réponse citée"]
```
*Figure : Architecture de l'Advanced RAG, pipeline linéaire enrichi d'étapes pré et post-retrieval.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant L as LLM
    participant R as Retriever
    participant K as Reranker
    participant C as Compresseur
    U->>O: question
    O->>L: réécrire la question
    L-->>O: requête optimisée
    O->>R: recherche top-k (k grand)
    R-->>O: k candidats
    O->>K: re-scorer (question, candidat)
    K-->>O: k' meilleurs
    O->>C: compresser selon la question
    C-->>O: contexte réduit
    O->>O: réordonner le contexte
    O->>L: prompt final
    L-->>O: réponse
    O-->>U: réponse et citations
```
*Figure : Séquence d'une requête Advanced RAG avec réécriture, reranking, compression et réordonnancement.*

### Algorithme

```python
# Abstractions supposées :
#   llm(prompt) -> str
#   retrieve(query, k) -> list[Doc]          : dense ou hybride, Doc a .text et .score
#   rerank(question, docs) -> list[Doc]      : cross-encodeur, renvoie les docs triés
#   compress(question, docs) -> list[Doc]    : extractif ou abstractif
#   near_duplicate(a, b) -> bool             : similarité au-dessus d'un seuil

def rewrite(question, history=()):
    return llm(f"Reformule en requête de recherche autonome.\nHistorique: {history}\nQuestion: {question}")

def dedup(docs):
    kept = []
    for d in docs:
        if not any(near_duplicate(d, k) for k in kept):
            kept.append(d)
    return kept

def edges_first(docs):
    """Meilleurs passages aux extrémités, plus faibles au centre."""
    head, tail = [], []
    for i, d in enumerate(docs):              # docs triés par pertinence décroissante
        (head if i % 2 == 0 else tail).append(d)
    return head + tail[::-1]

def advanced_rag(question, history=(), k=50, k_final=6, min_score=0.0):
    query = rewrite(question, history)                     # +1 appel LLM
    candidates = retrieve(query, k=k)                      # k large : favorise le rappel
    ranked = rerank(question, candidates)[:k_final]        # k' petit : favorise la précision
    ranked = [d for d in dedup(ranked) if d.score >= min_score]
    context = edges_first(compress(question, ranked))
    prompt = "Contexte :\n" + "\n---\n".join(d.text for d in context) + f"\nQuestion : {question}\nCite tes sources."
    return llm(prompt)                                     # 1 appel LLM final
```

### Coût et complexité

*Tableau : Coût par requête de l'Advanced RAG comparé au Naive RAG.*

| Poste | Naive RAG | Advanced RAG |
|---|---|---|
| Appels LLM | 1 | 1 à 3 (réécriture, compression abstractive, génération) |
| Appels retrieval | 1 | 1 (ou plusieurs si expansion multiple) |
| Inférences reranker | 0 | k (une par paire question-candidat) |
| Latence relative | 1× | sensiblement plus élevée, dépend surtout du reranker et des appels LLM |
| Tokens du prompt final | k chunks | réduits par la compression |
| GPU | optionnel | recommandé pour le reranker |

Le reranking par cross-encodeur est en `O(k)` inférences d'un transformeur sur la paire concaténée ; il est donc appliqué à quelques dizaines de candidats, jamais au corpus entier.

### Avantages

- Gains de précision et de rappel sans changer de modèle génératif.
- Moins de tokens injectés grâce à la compression, donc coût de génération réduit.
- Chaque étape est mesurable séparément (rappel@k avant et après reranking).

### Limites et risques

- Latence supplémentaire cumulée à chaque étape.
- La réécriture peut dériver du sens initial de la question.
- La compression peut supprimer une information décisive.
- Le pipeline reste **linéaire et figé** : une question simple paie le coût de toutes les étapes, une question complexe n'obtient pas d'itération supplémentaire. C'est la motivation principale du Modular RAG.

### Implémentations open source

- Rerankers : modèles cross-encodeurs de la famille Sentence-Transformers, rerankers BGE, intégrations LangChain, LlamaIndex et Haystack.
- Compression : LLMLingua et LongLLMLingua (dépôt Microsoft), RECOMP (code des auteurs).
- Retrievers hiérarchiques : *ParentDocumentRetriever* de LangChain [@langchain-parentdoc], *SentenceWindowNodeParser* et *AutoMergingRetriever* de LlamaIndex [@llamaindex-sentencewindow].

### Quand l'utiliser / quand l'éviter

- **L'utiliser** : production avec exigence de qualité, corpus volumineux ou bruité, questions variées mais majoritairement à une seule étape.
- **L'éviter** : contraintes de latence très fortes (complétion de code en ligne), ou besoins de raisonnement multi-étapes qui exigent des boucles (préférer un flux Modular itératif ou agentique).

## Modular RAG

### Définition

Le **Modular RAG** considère un système RAG comme un graphe de **modules** interchangeables, eux-mêmes composés d'**opérateurs**, orchestrés par des mécanismes de **routage**, d'**ordonnancement** (*scheduling*) et de **fusion** [@gao2024]. Naive et Advanced RAG en deviennent des cas particuliers : des flux linéaires à composition fixe.

### Origine et publication

- Le paradigme est esquissé dans le survey de Gao et al. [@gao2023].
- Il est formalisé par Gao, Xiong, Wang et Wang dans *Modular RAG: Transforming RAG Systems into LEGO-like Reconfigurable Frameworks* [@gao2024], qui propose une organisation en trois niveaux (modules, sous-modules, opérateurs) et identifie des **patterns de flux** typiques.

### Problème résolu

1. **Rigidité** : le pipeline linéaire ne peut ni sauter le retrieval pour une question triviale ni itérer pour une question complexe.
2. **Couplage** : changer de retriever ou de reranker impose de réécrire l'orchestration.
3. **Hétérogénéité** : un même système doit interroger du code, de la documentation et des bases structurées avec des stratégies différentes.
4. **Intégration des variantes récentes** : les méthodes adaptatives, itératives ou auto-réflexives (Self-RAG [@asai2023], FLARE [@jiang2023b], Adaptive-RAG [@jeong2024]) s'expriment naturellement comme des flux conditionnels ou en boucle.

### Fonctionnement détaillé

#### Trois niveaux de décomposition

Selon Gao et al. [@gao2024] :

1. **Modules** : grandes étapes du processus, par exemple indexation, pré-retrieval, retrieval, post-retrieval, génération et orchestration.
2. **Sous-modules** : raffinements fonctionnels au sein d'un module (dans le retrieval : sélection du retriever, fine-tuning du retriever…).
3. **Opérateurs** : unités fonctionnelles élémentaires (un découpeur, une réécriture de requête, un reranker, un compresseur).

#### Orchestration

- **Routage** (*routing*) : choisir, pour une requête, le chemin d'exécution ou la source (index de code, index documentaire, pas de recherche). Le routeur peut être fondé sur des règles, une similarité d'embedding avec des descriptions de routes, un classifieur (comme le classifieur de complexité d'Adaptive-RAG [@jeong2024]) ou un LLM.
- **Ordonnancement** (*scheduling*) : décider **quand** déclencher le retrieval et **quand** s'arrêter. Exemples : seuil de confiance sur les tokens générés (FLARE [@jiang2023b]), jetons de réflexion produits par le modèle (Self-RAG [@asai2023]), jugement par LLM ou nombre maximal d'itérations.
- **Fusion** : combiner les résultats de plusieurs branches, soit au niveau des **classements** (Reciprocal Rank Fusion [@cormack2009]), soit au niveau des **réponses** (sélection ou synthèse par LLM), soit au niveau des **probabilités** de sortie.

#### Patterns de flux

Gao et al. [@gao2024] identifient plusieurs motifs récurrents :

1. **Linéaire** (*linear*) : séquence fixe de modules ; c'est l'Advanced RAG.
2. **Conditionnel** (*conditional*) : un routeur choisit un pipeline parmi plusieurs selon la requête.
3. **À branches** (*branching*) : plusieurs pipelines s'exécutent en parallèle, puis leurs sorties sont fusionnées. La branche peut intervenir avant la recherche (plusieurs requêtes) ou après (plusieurs générations).
4. **En boucle** (*loop*) : retrieval et génération sont répétés. Trois sous-familles : **itérative** (nombre d'itérations fixé ou borné, par exemple ITER-RETGEN [@shao2023]), **récursive** (approfondissement ou décomposition progressive, par exemple IRCoT [@trivedi2022]) et **adaptative** (le système décide lui-même quand chercher, par exemple FLARE [@jiang2023b] ou Self-RAG [@asai2023]).

Un cinquième motif, **avec ajustement** (*tuning*), couvre l'entraînement conjoint ou séparé du retriever et du générateur [@gao2024] ; il relève davantage de l'entraînement que de l'orchestration en ligne.

### Architecture

Le diagramme de classes suivant représente une architecture Modular RAG minimale où chaque module respecte une interface commune et peut être remplacé sans modifier l'orchestrateur.

```mermaid
classDiagram
    class Operator {
        <<interface>>
        +name str
        +run(state) State
    }
    class State {
        +question str
        +queries list
        +documents list
        +answer str
        +trace list
    }
    class QueryRewriter {
        +run(state) State
    }
    class Retriever {
        <<interface>>
        +run(state) State
    }
    class DenseRetriever
    class BM25Retriever
    class Reranker {
        +top_k int
        +run(state) State
    }
    class Compressor {
        +run(state) State
    }
    class Generator {
        +run(state) State
    }
    class Router {
        +routes dict
        +choose(state) str
    }
    class Fusion {
        +k int
        +merge(rankings) list
    }
    class Scheduler {
        +max_iter int
        +should_continue(state) bool
    }
    class Flow {
        +nodes dict
        +execute(question) State
    }
    Operator <|.. QueryRewriter
    Operator <|.. Retriever
    Operator <|.. Reranker
    Operator <|.. Compressor
    Operator <|.. Generator
    Retriever <|.. DenseRetriever
    Retriever <|.. BM25Retriever
    Flow o-- Operator
    Flow --> Router
    Flow --> Scheduler
    Flow --> Fusion
    Operator ..> State
```
*Figure : Diagramme de classes d'un Modular RAG, opérateurs interchangeables orchestrés par un flux, un routeur, un ordonnanceur et un module de fusion.*

```mermaid
flowchart TD
    Q["Requête"] --> RT{"Routeur"}
    RT -->|"triviale"| G0["Génération directe"]
    RT -->|"documentaire"| B1["Branche dense"]
    RT -->|"code"| B2["Branche lexicale et AST"]
    RT -->|"complexe"| B1
    RT -->|"complexe"| B2
    B1 --> F["Fusion RRF"]
    B2 --> F
    F --> RR["Reranking"]
    RR --> G["Génération"]
    G --> J{"Juge ou scheduler"}
    J -->|"suffisant"| OUT["Réponse"]
    J -->|"insuffisant"| RW["Réécriture"]
    RW --> RT
    G0 --> OUT
```
*Figure : Flux Modular RAG combinant routage conditionnel, branches parallèles, fusion et boucle de correction.*

### Déroulement d'une requête

Le diagramme d'états suivant décrit l'exécution d'un flux combinant routage et boucle. Chaque état correspond à un module ; les transitions sont décidées par le routeur et l'ordonnanceur.

```mermaid
stateDiagram-v2
    [*] --> Routage
    state "Routage" as Routage
    state "Génération directe" as Direct
    state "Recherche simple" as Simple
    state "Recherche multi-branches" as Multi
    state "Fusion des classements" as Fusion
    state "Post-traitement" as Post
    state "Génération" as Gen
    state "Évaluation" as Eval
    state "Réécriture de la requête" as Rewrite
    Routage --> Direct : pas de recherche
    Routage --> Simple : question factuelle
    Routage --> Multi : question complexe
    Multi --> Fusion
    Fusion --> Post
    Simple --> Post
    Post --> Gen
    Gen --> Eval
    Eval --> [*] : réponse étayée
    Eval --> Rewrite : contexte insuffisant et budget restant
    Eval --> [*] : budget épuisé
    Rewrite --> Routage
    Direct --> [*]
```
*Figure : Diagramme d'états du routage et de la boucle d'un Modular RAG, avec condition d'arrêt par budget d'itérations.*

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant F as Flow
    participant RT as Routeur
    participant D as Retriever dense
    participant S as Retriever BM25
    participant FU as Fusion
    participant G as Générateur
    participant SC as Scheduler
    U->>F: question
    F->>RT: choisir une route
    RT-->>F: route multi-branches
    par Branches parallèles
        F->>D: recherche dense
        D-->>F: classement A
    and
        F->>S: recherche lexicale
        S-->>F: classement B
    end
    F->>FU: fusionner A et B
    FU-->>F: classement fusionné
    F->>G: générer avec le contexte
    G-->>F: brouillon
    F->>SC: continuer ?
    SC-->>F: arrêt
    F-->>U: réponse
```
*Figure : Séquence d'une requête Modular RAG à branches parallèles avec fusion et décision d'arrêt.*

### Algorithme

```python
# Abstractions supposées :
#   State : dataclass mutable (question, queries, documents, answer, trace, iteration)
#   Operator : objet avec run(state) -> state
#   router.choose(state) -> str              : nom de route
#   scheduler.should_continue(state) -> bool : décision de boucle
#   rrf(rankings, k=60) -> list[Doc]         : Reciprocal Rank Fusion
from concurrent.futures import ThreadPoolExecutor

class Flow:
    def __init__(self, routes, router, scheduler, post, generator, rewriter, max_iter=3):
        self.routes = routes          # dict : nom -> liste de branches (chaque branche = liste d'opérateurs)
        self.router, self.scheduler = router, scheduler
        self.post, self.generator, self.rewriter = post, generator, rewriter
        self.max_iter = max_iter

    def _run_branch(self, ops, state):
        s = state.copy()
        for op in ops:
            s = op.run(s)
        return s.documents

    def execute(self, question):
        state = State(question=question, iteration=0)
        while True:
            route = self.router.choose(state)                    # flux conditionnel
            state.trace.append(route)
            branches = self.routes[route]
            if not branches:                                     # route « pas de recherche »
                return self.generator.run(state)
            with ThreadPoolExecutor() as pool:                   # flux à branches
                rankings = list(pool.map(lambda b: self._run_branch(b, state), branches))
            state.documents = rrf(rankings, k=60) if len(rankings) > 1 else rankings[0]
            for op in self.post:                                 # reranking, compression...
                state = op.run(state)
            state = self.generator.run(state)
            state.iteration += 1
            if state.iteration >= self.max_iter or not self.scheduler.should_continue(state):
                return state                                     # condition d'arrêt du flux en boucle
            state = self.rewriter.run(state)                     # nouvelle requête pour l'itération suivante
```

### Coût et complexité

*Tableau : Coût d'un Modular RAG selon le pattern de flux.*

| Pattern | Appels LLM | Appels retrieval | Latence relative |
|---|---|---|---|
| Linéaire | identique à l'Advanced RAG | 1 | référence Advanced |
| Conditionnel | +1 si routeur LLM, 0 si règles ou classifieur | 0 ou 1 | peut être inférieure (route directe) |
| À branches | +b si génération par branche | b en parallèle | proche du maximum des branches |
| En boucle | ×n itérations | ×n | proportionnelle à n |

Avec `b` le nombre de branches et `n` le nombre d'itérations. Le coût moyen dépend fortement de la distribution des requêtes : un routeur qui envoie les questions simples vers la route directe peut **réduire** le coût moyen par rapport à un Advanced RAG uniforme, ce qui est l'argument central d'Adaptive-RAG [@jeong2024].

### Avantages

- Composants remplaçables et testables isolément (tests unitaires par opérateur).
- Adaptation du coût à la difficulté de la requête.
- Expression unifiée des variantes itératives, adaptatives et agentiques.
- Traçabilité : l'état et la trace de routage peuvent être journalisés à chaque étape.

### Limites et risques

- Complexité d'orchestration et de débogage accrue (chemins multiples, non-déterminisme du routeur LLM).
- Risque de boucles coûteuses sans budget explicite d'itérations ou de tokens.
- Erreurs de routage : une mauvaise route dégrade plus la qualité qu'un pipeline uniforme.
- Évaluation plus difficile : il faut mesurer chaque route et le routeur lui-même (voir le chapitre sur l'évaluation, par exemple Ragas [@es2023]).

### Implémentations open source

LangGraph (graphes d'états), LlamaIndex (*Query Pipelines*, *Workflows*, *RouterQueryEngine*), Haystack (pipelines à composants et branches), DSPy (modules composables), FlashRAG (boîte à outils de recherche qui implémente plusieurs flux).

### Quand l'utiliser / quand l'éviter

- **L'utiliser** : plateforme multi-corpus (code + documents), requêtes de complexité très variable, besoin d'expérimenter et de comparer des stratégies, exposition via MCP à des clients différents.
- **L'éviter** : cas d'usage unique et stable où un Advanced RAG linéaire suffit ; équipe sans capacité d'observabilité pour suivre les routes.

## Comparaison des trois paradigmes

*Tableau : Comparaison synthétique des paradigmes Naive, Advanced et Modular RAG.*

| Critère | Naive RAG | Advanced RAG | Modular RAG |
|---|---|---|---|
| Structure | linéaire fixe | linéaire enrichie | graphe reconfigurable |
| Étapes ajoutées | aucune | pré et post-retrieval | routage, scheduling, fusion |
| Appels LLM | 1 | 1 à 3 | variable, de 1 à n |
| Adaptation à la requête | aucune | faible | forte |
| Complexité d'implémentation | faible | moyenne | élevée |
| Observabilité requise | faible | moyenne | élevée |
| Source | pratique nommée par [@gao2023] | catégorie de [@gao2023] | formalisé par [@gao2024] |

*Tableau : Correspondance entre paradigmes et défaillances traitées.*

| Défaillance | Naive RAG | Advanced RAG | Modular RAG |
|---|---|---|---|
| Précision faible | non traitée | reranking | reranking et routage |
| Rappel faible | non traité | expansion, hybride | branches et fusion |
| Question multi-étapes | non traitée | partiellement (décomposition) | boucles itératives |
| Question triviale surcoûteuse | non concernée | oui, coût fixe | route directe |
| Redondance du contexte | non traitée | déduplication, compression | idem, par opérateur |
| Lost in the middle | non traité | réordonnancement | idem, par opérateur |

## Lien avec le reste de la documentation

- Le chapitre « Optimisation côté requête » détaille les opérateurs du module pré-retrieval.
- Les chapitres consacrés au retrieval, au reranking et aux variantes adaptatives (Self-RAG, CRAG, FLARE, Adaptive-RAG) peuvent être lus comme des instanciations de modules et de patterns de flux du Modular RAG.
- L'architecture de la plateforme locale décrite dans cette documentation suit le paradigme Modular : chaque opérateur est un composant configurable, et le serveur MCP expose les routes comme des outils.
