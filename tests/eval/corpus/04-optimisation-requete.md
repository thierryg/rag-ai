# Optimisation côté requête

La qualité d'un système RAG est bornée par celle de sa recherche, et la recherche est bornée par la requête qu'on lui fournit. Or la question d'un utilisateur est rarement une bonne requête de recherche : elle peut être conversationnelle (« et pour la version précédente ? »), ambiguë, trop courte, formulée dans un vocabulaire différent de celui du corpus, ou composée de plusieurs sous-questions. Les techniques de ce chapitre constituent le module **pré-retrieval** de l'Advanced RAG et du Modular RAG [@gao2023; @gao2024] : elles transforment la question **avant** l'appel au retriever.

On distingue quatre catégories de transformations :

- **reformuler** : une requête en sortie, de meilleure qualité (*query rewriting*, abstraction de type *step-back*) ;
- **enrichir** : une requête plus riche, ou un pseudo-document (*query expansion*, Query2doc, HyDE) ;
- **multiplier** : plusieurs requêtes dont les résultats sont fusionnés ou enchaînés (*multi-query*, RAG-Fusion, décomposition) ;
- **aiguiller** : choisir la source ou la stratégie (*query routing*).

```mermaid
flowchart LR
    Q["Question utilisateur"] --> T{"Transformation"}
    T -->|"reformuler"| RW["Query Rewriting<br/>Step-back"]
    T -->|"enrichir"| EX["Query Expansion<br/>Query2doc, HyDE"]
    T -->|"multiplier"| MQ["Multi-Query<br/>RAG-Fusion<br/>Décomposition"]
    T -->|"aiguiller"| RO["Query Routing"]
    RW --> R["Retriever"]
    EX --> R
    MQ --> R
    RO --> R
    R --> C["Contexte pour la génération"]
```
*Figure : Les quatre catégories de transformation de la requête avant le retrieval.*

## Query Rewriting

### Définition

La **réécriture de requête** (*query rewriting*) consiste à transformer la question de l'utilisateur en une requête de recherche **autonome, explicite et adaptée au retriever**, généralement à l'aide d'un LLM. La sortie est une requête unique qui remplace la question pour l'étape de retrieval ; la question originale reste utilisée pour la génération.

### Origine et publication

- La reformulation de requêtes est une problématique ancienne de la recherche d'information.
- Dans le contexte des LLM, l'idée d'insérer une étape explicite *rewrite* avant le schéma *retrieve-then-read*, connue sous le nom **Rewrite-Retrieve-Read**, a fait l'objet d'une publication dédiée, qui propose aussi d'entraîner un petit modèle réécrivain [@ma2023].
- En contexte conversationnel, la reformulation de la question en requête autonome est étudiée notamment dans le cadre de la QA conversationnelle en domaine ouvert [@qu2020].
- La variante **step-back**, qui reformule la question en une question plus générale et abstraite avant de chercher, a été proposée sous le nom de *step-back prompting* [@zheng2023stepback]. Elle est traitée ici comme un pattern de réécriture.

### Problème résolu

1. **Dépendance au dialogue** : les pronoms et ellipses (« et celle-là ? ») rendent la question inexploitable seule.
2. **Bruit** : formules de politesse, contexte personnel, consignes de format qui polluent l'embedding.
3. **Écart de style** : question familière contre corpus technique.
4. **Questions trop spécifiques** : la variante step-back cherche des principes généraux quand la question porte sur un cas particulier absent du corpus.

### Fonctionnement détaillé

1. Collecter la question et, en mode conversationnel, les `h` derniers tours de dialogue.
2. Appeler un LLM avec une consigne de réécriture : résoudre les références, supprimer le bruit, conserver les identifiants exacts (noms de fonctions, codes d'erreur, chemins).
3. Optionnellement, produire aussi une version *step-back* plus générale.
4. Lancer le retrieval avec la ou les requêtes réécrites.
5. Générer la réponse avec la **question originale** et le contexte récupéré.

### Architecture

```mermaid
flowchart LR
    H["Historique du dialogue"] --> RW["LLM réécrivain"]
    Q["Question"] --> RW
    RW --> Q1["Requête autonome"]
    RW -. "option step-back" .-> Q2["Requête abstraite"]
    Q1 --> R["Retriever"]
    Q2 --> R
    R --> G["LLM générateur"]
    Q --> G
    G --> A["Réponse"]
```
*Figure : Architecture Rewrite-Retrieve-Read, avec option step-back.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant L as LLM
    participant R as Retriever
    U->>O: et pour la version 2 ?
    O->>L: réécrire avec l'historique
    L-->>O: procédure de migration vers la version 2 du module X
    O->>R: recherche avec la requête réécrite
    R-->>O: passages
    O->>L: question originale et passages
    L-->>O: réponse
    O-->>U: réponse
```
*Figure : Séquence d'une réécriture conversationnelle avant recherche.*

### Algorithme

```python
# Abstractions supposées :
#   llm(prompt) -> str
#   retrieve(query, k) -> list[Doc]
#   generate(question, docs) -> str

REWRITE = """Tu transformes une question en requête de recherche autonome.
- Résous les pronoms à l'aide de l'historique.
- Supprime le bruit (politesse, consignes de format).
- Conserve à l'identique les identifiants techniques (fonctions, chemins, codes d'erreur).
Historique :
{history}
Question : {question}
Requête :"""

STEP_BACK = "Formule une question plus générale dont la réponse aiderait à répondre à : {question}"

def rewrite_retrieve_read(question, history, k=8, step_back=False):
    query = llm(REWRITE.format(history="\n".join(history[-6:]), question=question)).strip()
    docs = retrieve(query, k=k)
    if step_back:
        docs += retrieve(llm(STEP_BACK.format(question=question)), k=k // 2)
    return generate(question, docs)          # la génération voit la question originale
```

### Coût et complexité

- Appels LLM supplémentaires : 1 (2 avec step-back).
- Appels retrieval : 1 (2 avec step-back).
- Latence : un appel LLM court en plus, généralement modeste si le réécrivain est un petit modèle local.
- Aucun stockage supplémentaire.

### Avantages

- Gain direct sur les conversations multi-tours.
- Simple à ajouter à un pipeline existant.
- Un petit modèle suffit souvent pour cette tâche.

### Limites et risques

- **Dérive sémantique** : le réécrivain peut changer le sens ou ajouter une hypothèse.
- **Perte d'identifiants** : un LLM peut « corriger » un nom de symbole ou une casse, ce qui ruine une recherche lexicale.
- Latence systématique, même quand la question était déjà bonne.

### Implémentations open source

LangChain (chaînes de condensation de question pour la conversation), LlamaIndex (*CondenseQuestionChatEngine*, transformations de requête), Haystack (composants de prompt pour la réécriture).

### Quand l'utiliser / quand l'éviter

- **L'utiliser** : chat multi-tours, questions longues et bruitées, corpus au vocabulaire très technique.
- **L'éviter** : requêtes déjà formulées comme des recherches (identifiant exact, chemin de fichier) ; budgets de latence très serrés.

## Query Expansion

### Définition

L'**expansion de requête** (*query expansion*) enrichit la requête avec des termes ou du texte supplémentaires afin d'augmenter le **rappel**, en comblant l'écart lexical entre la question et les documents pertinents. Deux familles existent : l'expansion **classique** par retour de pertinence, et l'expansion **générative** par LLM, dont Query2doc est le représentant de référence [@wang2023].

### Origine et publication

- **Pseudo-relevance feedback (PRF)** : concept classique de la recherche d'information. On suppose pertinents les premiers documents d'une première recherche, on en extrait des termes discriminants, puis on relance une recherche enrichie. L'algorithme de Rocchio et les modèles de pertinence en sont des formes historiques (source à ajouter).
- **Query2doc** : Wang, Yang et Wei [@wang2023] proposent de faire générer par un LLM, en *few-shot*, un pseudo-document répondant à la question, puis de le concaténer à la requête. Les auteurs rapportent des gains sur des retrievers lexicaux (BM25) comme denses, sans fine-tuning [@wang2023].

### Problème résolu

- **Vocabulary mismatch** : l'utilisateur dit « plantage », la documentation dit « segmentation fault ».
- **Requêtes très courtes** : deux ou trois mots fournissent trop peu de signal, en particulier à BM25 [@robertson2009].

### Fonctionnement détaillé

#### Expansion par pseudo-relevance feedback

1. Recherche initiale avec la requête `q`, top-`m` documents supposés pertinents.
2. Extraction des termes les plus discriminants de ces documents (pondération de type TF-IDF).
3. Construction de `q' = q + termes ajoutés`, éventuellement pondérés.
4. Seconde recherche avec `q'`.

#### Expansion générative (Query2doc)

1. Prompt few-shot : quelques paires (requête, passage) puis la nouvelle requête.
2. Le LLM génère un pseudo-document `d'`.
3. Pour un retriever lexical, la requête est **répétée** plusieurs fois avant concaténation, afin que ses termes ne soient pas noyés par ceux du pseudo-document : `q+ = concat(q × n, d')` [@wang2023].
4. Pour un retriever dense, on concatène simplement `q` et `d'` avec un séparateur [@wang2023].
5. Recherche avec `q+`.

### Architecture

```mermaid
flowchart LR
    Q["Requête q"] --> L["LLM few-shot"]
    L --> D["Pseudo-document d'"]
    Q --> CAT["Concaténation"]
    D --> CAT
    CAT --> R["Retriever BM25 ou dense"]
    Q -. "variante PRF" .-> R0["Recherche initiale"]
    R0 -. "termes extraits" .-> CAT
    R --> OUT["Documents"]
```
*Figure : Expansion générative de type Query2doc et variante par pseudo-relevance feedback.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant L as LLM
    participant R as Retriever
    O->>L: exemples few-shot et requête q
    L-->>O: pseudo-document d'
    O->>O: construire q+ = q répétée et d'
    O->>R: recherche avec q+
    R-->>O: documents
```
*Figure : Séquence de l'expansion Query2doc.*

### Algorithme

```python
# Abstractions supposées :
#   llm(prompt) -> str
#   bm25_search(text, k) -> list[Doc]
#   top_terms(docs, n) -> list[str]   : termes discriminants (TF-IDF par ex.)

FEW_SHOT = "Écris un passage qui répond à la requête.\n{examples}\nRequête : {q}\nPassage :"

def query2doc(q, examples, n_repeat=5, k=20):
    pseudo = llm(FEW_SHOT.format(examples=examples, q=q))
    expanded = " ".join([q] * n_repeat) + " " + pseudo   # pondération implicite de q pour BM25
    return bm25_search(expanded, k=k)

def prf_expansion(q, m=5, n_terms=10, k=20):
    feedback = bm25_search(q, k=m)                          # documents supposés pertinents
    return bm25_search(q + " " + " ".join(top_terms(feedback, n_terms)), k=k)
```

### Coût et complexité

- Query2doc : 1 appel LLM génératif (plus long qu'une réécriture, puisqu'il produit un passage) et 1 recherche.
- PRF : 0 appel LLM, 2 recherches.
- La requête étendue est plus longue : le coût d'une recherche BM25 croît avec le nombre de termes distincts.

### Avantages

- Gain de rappel, particulièrement pour les retrievers lexicaux.
- PRF : aucun LLM, très peu coûteux.
- Query2doc : exploite les connaissances paramétriques du LLM pour introduire le vocabulaire du domaine.

### Limites et risques

- **Dérive de requête** (*query drift*) : si les premiers résultats (PRF) ou le pseudo-document (Query2doc) sont hors sujet, l'expansion amplifie l'erreur.
- Hallucinations du pseudo-document : sans conséquence directe sur la réponse, mais elles peuvent attirer des documents trompeurs.
- Sur un corpus privé très spécifique (code interne), le LLM ne connaît pas le vocabulaire et l'apport diminue.

### Implémentations open source

Pyserini et Anserini (RM3, forme classique de PRF), Elasticsearch et OpenSearch (requêtes « more like this »), modules de transformation de requête de LlamaIndex et Haystack.

### Quand l'utiliser / quand l'éviter

- **L'utiliser** : recherche BM25 ou hybride, requêtes courtes, domaine couvert par les connaissances générales du LLM.
- **L'éviter** : recherche d'identifiants exacts ; corpus propriétaire au jargon inconnu du LLM.

## HyDE

### Définition

**HyDE** (*Hypothetical Document Embeddings*) remplace l'embedding de la question par l'embedding d'un **document hypothétique** généré par un LLM : on cherche les documents réels proches de ce document fictif, et non de la question [@gao2022].

### Origine et publication

Gao, Ma, Lin et Callan, *Precise Zero-Shot Dense Retrieval without Relevance Labels* [@gao2022]. L'article vise le **retrieval dense zero-shot**, sans données de pertinence annotées : un LLM suivant des instructions génère le document, et un encodeur contrastif non supervisé l'encode. Les auteurs rapportent des performances compétitives par rapport à des retrievers affinés sur des données de pertinence, sur plusieurs tâches et langues [@gao2022].

### Problème résolu

- **Asymétrie question-document** : une question courte et un paragraphe de documentation n'occupent pas la même région de l'espace d'embedding. Un document hypothétique a la **forme** d'un document et se rapproche donc davantage des documents cibles.
- **Absence de données d'entraînement** pour adapter le retriever au domaine.

### Fonctionnement détaillé

1. Prompt : « Écris un passage qui répond à la question ».
2. Générer `N` documents hypothétiques `d'_1 … d'_N` (échantillonnage à température non nulle).
3. Encoder chaque document : `v_i = E(d'_i)`.
4. Moyenner, en incluant éventuellement la question : `v = (E(q) + Σ v_i) / (N + 1)` [@gao2022].
5. Recherche des plus proches voisins de `v` dans l'index **des documents réels**.

L'idée clé est que l'encodeur agit comme un **goulot d'étranglement** : les détails faux du document hypothétique sont en partie filtrés, seule sa « direction sémantique » est conservée [@gao2022].

### Architecture

```mermaid
flowchart LR
    Q["Question q"] --> L["LLM"]
    L --> H1["Document hypothétique 1"]
    L --> H2["Document hypothétique N"]
    H1 --> E["Encodeur"]
    H2 --> E
    Q --> E
    E --> AVG["Moyenne des vecteurs"]
    AVG --> ANN["Recherche ANN"]
    IDX[("Index des documents réels")] --> ANN
    ANN --> DOCS["Documents réels"]
```
*Figure : Architecture HyDE, recherche par l'embedding moyen de documents hypothétiques.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant L as LLM
    participant E as Encodeur
    participant V as Index vectoriel
    O->>L: écrire N passages répondant à q
    L-->>O: N documents hypothétiques
    O->>E: encoder q et les N documents
    E-->>O: N+1 vecteurs
    O->>O: moyenne v
    O->>V: top-k de v
    V-->>O: documents réels
```
*Figure : Séquence d'une recherche HyDE.*

### Algorithme

```python
# Abstractions supposées :
#   llm(prompt, temperature) -> str
#   embed(text) -> numpy.ndarray
#   index.search(vector, k) -> list[Doc]
import numpy as np

HYDE = "Écris un court passage technique qui répond à la question.\nQuestion : {q}\nPassage :"

def hyde(q, index, n=4, k=10, include_query=True):
    hypotheticals = [llm(HYDE.format(q=q), temperature=0.7) for _ in range(n)]  # parallélisable
    vectors = [embed(h) for h in hypotheticals]
    if include_query:
        vectors.append(embed(q))
    v = np.mean(vectors, axis=0)
    return index.search(v / np.linalg.norm(v), k=k)
```

### Coût et complexité

- Appels LLM : `N` générations (ou un appel avec `N` échantillons), chacune produisant un passage entier ; c'est le poste dominant.
- Embeddings : `N + 1`.
- Retrieval : 1.
- Latence : nettement supérieure au retrieval direct ; à réserver si le gain de rappel est mesuré.

### Avantages

- Aucun entraînement ni annotation.
- Compatible avec n'importe quel index dense existant.
- Efficace quand les questions et les documents ont des formes très différentes.

### Limites et risques

- Si le LLM ignore le sujet (code interne, terminologie maison), le document hypothétique oriente mal la recherche.
- Coût et latence de génération.
- Les embeddings récents entraînés sur des paires question-passage réduisent l'asymétrie que HyDE corrige ; le gain est donc à remesurer sur chaque corpus.

### Implémentations open source

Code des auteurs (dépôt HyDE), *HypotheticalDocumentEmbedder* de LangChain, *HyDEQueryTransform* de LlamaIndex, composants HyDE de Haystack.

### Quand l'utiliser / quand l'éviter

- **L'utiliser** : retriever dense généraliste sans fine-tuning, questions courtes sur une documentation rédigée, domaine connu du LLM.
- **L'éviter** : recherche dans le code par identifiant, corpus confidentiel au vocabulaire propre, latence critique.

## Query Decomposition

### Définition

La **décomposition de requête** découpe une question complexe en **sous-questions** plus simples, chacune faisant l'objet d'une recherche, puis combine les réponses intermédiaires. Elle répond aux questions **multi-hop** (multi-sauts), dont la réponse exige plusieurs faits situés dans des documents différents.

### Origine et publication

La décomposition dans les RAG s'inspire de deux travaux sur le *prompting* :

- **Least-to-Most prompting** de Zhou et al. [@zhou2022] : une première phase décompose le problème en sous-problèmes ordonnés du plus simple au plus difficile, une seconde les résout séquentiellement, chaque réponse alimentant les suivantes.
- **Self-Ask** de Press et al. [@press2022] : le modèle se pose explicitement des questions de suivi (« Follow up: ») avant la réponse finale ; les auteurs montrent que ces questions de suivi peuvent être déléguées à un **moteur de recherche**. Ils introduisent aussi la notion d'*écart de compositionnalité* (*compositionality gap*) : un modèle peut connaître chaque fait sans savoir les composer [@press2022].

Des travaux voisins entrelacent raisonnement et recherche à chaque étape (IRCoT [@trivedi2022], ReAct [@yao2022]) ; ils relèvent des flux en boucle et sont traités avec les approches itératives et agentiques.

### Problème résolu

- Une seule recherche pour « Quelle bibliothèque utilisée par le module d'authentification a changé de licence ? » ne renvoie ni la liste des dépendances ni l'historique de licence.
- L'embedding d'une question composite est une moyenne de plusieurs intentions et ne se rapproche bien d'aucun document.

### Fonctionnement détaillé

Deux modes :

1. **Parallèle** : les sous-questions sont indépendantes (« comparer A et B ») ; elles sont recherchées en parallèle et les contextes sont réunis.
2. **Séquentiel** : chaque sous-question dépend de la réponse précédente (multi-hop) :
   1. décomposer `q` en `[q1, q2, …]` (ou générer une seule question de suivi à la fois, comme Self-Ask) ;
   2. pour chaque `qi`, substituer les réponses précédentes, chercher, répondre brièvement ;
   3. accumuler les paires (sous-question, réponse) ;
   4. générer la réponse finale à partir de la question initiale et des réponses intermédiaires.

### Architecture

```mermaid
flowchart TD
    Q["Question complexe"] --> D["LLM décomposeur"]
    D --> S1["Sous-question 1"]
    D --> S2["Sous-question 2"]
    D --> S3["Sous-question 3"]
    S1 --> R1["Retrieve et répondre"]
    R1 -->|"réponse injectée"| S2
    S2 --> R2["Retrieve et répondre"]
    R2 -->|"réponse injectée"| S3
    S3 --> R3["Retrieve et répondre"]
    R1 --> AGG["Synthèse finale"]
    R2 --> AGG
    R3 --> AGG
    Q --> AGG
    AGG --> A["Réponse"]
```
*Figure : Décomposition séquentielle de type least-to-most, chaque réponse intermédiaire alimentant la sous-question suivante.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant L as LLM
    participant R as Retriever
    O->>L: question complexe, faut-il une question de suivi ?
    L-->>O: Follow up, sous-question 1
    O->>R: recherche sous-question 1
    R-->>O: passages
    O->>L: réponse intermédiaire 1 ?
    L-->>O: réponse 1
    O->>L: question de suivi suivante ?
    L-->>O: Follow up, sous-question 2
    O->>R: recherche sous-question 2
    R-->>O: passages
    O->>L: réponse intermédiaire 2 ?
    L-->>O: réponse 2
    O->>L: plus de question de suivi ?
    L-->>O: So the final answer is ...
```
*Figure : Séquence de type Self-Ask, où chaque question de suivi est déléguée au retriever.*

### Algorithme

```python
# Abstractions supposées :
#   llm(prompt) -> str
#   retrieve(query, k) -> list[Doc]
#   parse_list(text) -> list[str]
from concurrent.futures import ThreadPoolExecutor

def decompose(q):
    return parse_list(llm(f"Découpe en sous-questions minimales, de la plus simple à la plus difficile :\n{q}"))

def answer_with(q, docs, facts=()):
    ctx = "\n".join(d.text for d in docs)
    return llm(f"Faits établis : {list(facts)}\nContexte : {ctx}\nQuestion : {q}\nRéponse brève :")

def decomposition_sequential(q, k=5, max_steps=4):
    facts = []
    for sub in decompose(q)[:max_steps]:
        sub = llm(f"Réécris la question en y substituant les faits connus {facts} : {sub}")
        facts.append((sub, answer_with(sub, retrieve(sub, k), facts)))
    return llm(f"Question : {q}\nRéponses intermédiaires : {facts}\nRéponse finale :")

def decomposition_parallel(q, k=5):
    subs = decompose(q)
    with ThreadPoolExecutor() as pool:
        contexts = list(pool.map(lambda s: retrieve(s, k), subs))
    docs = [d for ctx in contexts for d in ctx]
    return answer_with(q, docs)
```

### Coût et complexité

- Séquentiel : `1 + 2s + 1` appels LLM environ pour `s` sous-questions (décomposition, substitution et réponse par étape, synthèse) et `s` recherches ; latence **proportionnelle** à `s`.
- Parallèle : `2` appels LLM et `s` recherches parallèles ; latence proche d'une seule recherche plus deux appels LLM.

### Avantages

- Rend possibles les questions multi-hop et comparatives.
- Chaque sous-requête a un embedding « pur », meilleur pour le retrieval.
- Les réponses intermédiaires constituent une trace explicable.

### Limites et risques

- Propagation d'erreurs : une mauvaise réponse intermédiaire fausse toute la chaîne.
- Sur-décomposition des questions simples, qui ajoute coût et bruit.
- Nécessite un LLM capable de planifier ; les petits modèles locaux décomposent moins bien.

### Implémentations open source

*SubQuestionQueryEngine* et *MultiStepQueryEngine* de LlamaIndex, prompts de décomposition de LangChain, code des auteurs de Self-Ask, DSPy (programmes multi-hop).

### Quand l'utiliser / quand l'éviter

- **L'utiliser** : questions comparatives, multi-hop, analyse d'impact dans un dépôt de code (« qui appelle X et quels tests le couvrent »).
- **L'éviter** : questions factuelles simples ; à combiner avec un routeur qui n'active la décomposition que pour les questions détectées comme complexes, comme le propose Adaptive-RAG [@jeong2024].

## Multi-Query Retrieval

### Définition

Le **Multi-Query Retrieval** génère plusieurs **reformulations** de la même question (mêmes intentions, formulations différentes), lance une recherche par reformulation et prend l'**union** dédupliquée des résultats.

### Origine et publication

Il s'agit d'un **pattern d'ingénierie** popularisé par les frameworks d'orchestration (notamment le *MultiQueryRetriever* de LangChain). **Aucune publication fondatrice** n'est identifiée pour ce pattern ; il s'apparente aux techniques classiques de variation de requête. Sa version avec fusion des classements par RRF est RAG-Fusion (section suivante).

### Problème résolu

La recherche dense est sensible à la formulation : deux paraphrases peuvent renvoyer des top-k très différents. Multiplier les formulations rend le rappel plus **robuste** à cette variance.

### Fonctionnement détaillé

1. Demander au LLM `n` reformulations (typiquement 3 à 5) couvrant différents angles.
2. Lancer `n` recherches en parallèle (plus la question originale).
3. Union des résultats, déduplication par identifiant de chunk.
4. Optionnellement, reranking sur l'union.

La différence avec la **décomposition** : ici chaque requête vise la **même** information ; dans la décomposition, chaque sous-question vise une information **différente**.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> L["LLM paraphraseur"]
    L --> Q1["Variante 1"]
    L --> Q2["Variante 2"]
    L --> Q3["Variante 3"]
    Q --> R0["Recherche"]
    Q1 --> R1["Recherche"]
    Q2 --> R2["Recherche"]
    Q3 --> R3["Recherche"]
    R0 --> U["Union dédupliquée"]
    R1 --> U
    R2 --> U
    R3 --> U
    U --> RR["Reranking optionnel"]
```
*Figure : Multi-Query Retrieval, recherches parallèles sur des paraphrases puis union.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant L as LLM
    participant R as Retriever
    O->>L: générer n reformulations
    L-->>O: n variantes
    par Recherches parallèles
        O->>R: variante 1
        R-->>O: résultats 1
    and
        O->>R: variante n
        R-->>O: résultats n
    end
    O->>O: union et déduplication
```
*Figure : Séquence d'un Multi-Query Retrieval.*

### Algorithme

```python
# Abstractions supposées :
#   llm(prompt) -> str ; parse_list(text) -> list[str]
#   retrieve(query, k) -> list[Doc]   (Doc.id unique)
from concurrent.futures import ThreadPoolExecutor

def multi_query(q, n=4, k=10):
    variants = [q] + parse_list(llm(f"Donne {n} reformulations variées de : {q}"))[:n]
    with ThreadPoolExecutor() as pool:
        results = pool.map(lambda v: retrieve(v, k), variants)
    seen, union = set(), []
    for docs in results:
        for d in docs:
            if d.id not in seen:
                seen.add(d.id)
                union.append(d)
    return union          # à reranker : l'ordre d'union n'est pas un classement fiable
```

### Coût et complexité

- 1 appel LLM, `n + 1` recherches parallèles.
- La taille de l'union atteint jusqu'à `(n + 1) × k` documents ; un reranker ou une troncature est nécessaire avant la génération.

### Avantages

- Gain de rappel robuste, simple à mettre en œuvre.
- Parallélisable : la latence ajoutée est surtout celle de l'appel LLM.

### Limites et risques

- Sans fusion ni reranking, l'union perd l'information de classement.
- Les paraphrases d'un LLM peuvent être trop proches entre elles (faible diversité) ou dériver.
- Charge multipliée sur la base vectorielle.

### Implémentations open source

*MultiQueryRetriever* de LangChain, transformations multi-étapes de LlamaIndex, pipelines Haystack avec branches parallèles.

### Quand l'utiliser / quand l'éviter

- **L'utiliser** : questions ouvertes, rappel prioritaire, présence d'un reranker en aval.
- **L'éviter** : base vectorielle déjà saturée, requêtes d'identifiants exacts.

## RAG-Fusion

### Définition

**RAG-Fusion** combine la génération de requêtes multiples avec une fusion des classements par **Reciprocal Rank Fusion** (RRF) [@cormack2009], puis génère la réponse à partir du classement fusionné [@raudaschl2023ragfusion; @rackauckas2024].

### Origine et publication

- Le pattern a été proposé par Adrian Raudaschl sous forme d'un dépôt de code et d'un article de blog intitulé « Forget RAG, the Future is RAG-Fusion » [@raudaschl2023ragfusion] : il s'agit d'un **pattern d'ingénierie**.
- Zackary Rackauckas en a publié une évaluation dans un contexte industriel (assistant de support produit) dans *RAG-Fusion: a New Take on Retrieval-Augmented Generation* [@rackauckas2024]. L'auteur rapporte des réponses jugées plus complètes, mais aussi des réponses parfois hors sujet lorsque les requêtes générées s'écartent de la question initiale [@rackauckas2024].
- La méthode de fusion RRF provient de la recherche d'information : Cormack, Clarke et Büttcher [@cormack2009].

### Problème résolu

Le Multi-Query Retrieval produit plusieurs listes classées, mais l'union les aplatit. RAG-Fusion conserve un **classement global** qui favorise les documents bien classés par **plusieurs** requêtes, signe de pertinence robuste.

### Fonctionnement détaillé

1. Générer `n` requêtes à partir de la question.
2. Pour chaque requête `i`, obtenir une liste classée `L_i`.
3. Calculer pour chaque document `d` le score RRF.
4. Trier par score décroissant, garder le top-`k`.
5. Générer la réponse avec la question originale et les documents fusionnés.

#### Reciprocal Rank Fusion

Pour un ensemble de classements `R = {L_1, …, L_n}` :

```text
score_RRF(d) = Σ_{i : d ∈ L_i}  1 / (k + rang_i(d))
```

- `rang_i(d)` est le rang de `d` dans la liste `L_i`, à partir de 1 ;
- un document absent d'une liste ne reçoit **aucune** contribution de cette liste ;
- `k` est une constante de lissage, fixée à **60** dans l'article original [@cormack2009].

Propriétés utiles :

1. **Insensible à l'échelle des scores** : seule la position compte. C'est ce qui permet de fusionner des scores hétérogènes (cosinus dense, score BM25, scores de requêtes différentes) sans normalisation. RRF est d'ailleurs la méthode de fusion la plus courante pour la recherche hybride dense + lexicale.
2. **Rôle de `k`** : il atténue l'écart entre les tout premiers rangs. Avec `k = 60`, le premier rang vaut `1/61 ≈ 0,0164` et le dixième `1/70 ≈ 0,0143` : un document classé 10ᵉ par trois listes (`≈ 0,0429`) dépasse un document classé 1ᵉʳ par une seule liste (`≈ 0,0164`). Le **consensus** l'emporte sur un pic isolé.
3. **Score maximal** : `n / (k + 1)` pour un document premier dans toutes les listes.

Exemple avec deux listes et `k = 60` :

*Tableau : Exemple de calcul RRF sur deux classements, k = 60.*

| Document | Rang liste A | Rang liste B | Score RRF |
|---|---|---|---|
| d1 | 1 | 3 | 1/61 + 1/63 ≈ 0,0323 |
| d2 | 2 | absent | 1/62 ≈ 0,0161 |
| d3 | 3 | 1 | 1/63 + 1/61 ≈ 0,0323 |
| d4 | absent | 2 | 1/62 ≈ 0,0161 |

`d1` et `d3`, présents dans les deux listes, dominent les documents présents dans une seule liste. Le chapitre consacré au retrieval hybride reprend RRF pour la fusion dense + BM25.

Une variante pondérée attribue un poids `w_i` à chaque liste : `score(d) = Σ w_i / (k + rang_i(d))`, par exemple pour donner plus de poids à la question originale. C'est une extension d'ingénierie, non issue de l'article original.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> L["LLM générateur de requêtes"]
    L --> Q1["Requête 1"]
    L --> Q2["Requête 2"]
    L --> Q3["Requête n"]
    Q1 --> R1["Liste classée 1"]
    Q2 --> R2["Liste classée 2"]
    Q3 --> R3["Liste classée n"]
    R1 --> F["Reciprocal Rank Fusion<br/>k = 60"]
    R2 --> F
    R3 --> F
    F --> TOP["Top-k fusionné"]
    TOP --> G["LLM générateur"]
    Q --> G
    G --> A["Réponse"]
```
*Figure : Architecture RAG-Fusion, requêtes multiples, fusion RRF et génération.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant L as LLM
    participant R as Retriever
    U->>O: question
    O->>L: générer n requêtes
    L-->>O: n requêtes
    par Recherches parallèles
        O->>R: requête 1
        R-->>O: liste 1
    and
        O->>R: requête n
        R-->>O: liste n
    end
    O->>O: score RRF et tri
    O->>L: question originale et top-k fusionné
    L-->>O: réponse
    O-->>U: réponse
```
*Figure : Séquence d'une requête RAG-Fusion.*

### Algorithme

```python
# Abstractions supposées :
#   llm(prompt) -> str ; parse_list(text) -> list[str]
#   retrieve(query, k) -> list[Doc]   (liste triée, Doc.id unique)
#   generate(question, docs) -> str
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

def rrf(rankings, k=60, weights=None):
    """Reciprocal Rank Fusion : score(d) = Σ w_i / (k + rang_i(d)), rang à partir de 1."""
    weights = weights or [1.0] * len(rankings)
    scores, by_id = defaultdict(float), {}
    for w, ranking in zip(weights, rankings):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc.id] += w / (k + rank)
            by_id[doc.id] = doc
    return [by_id[i] for i in sorted(scores, key=scores.get, reverse=True)]

def rag_fusion(question, n=4, k_retrieve=20, k_final=8):
    queries = [question] + parse_list(llm(f"Génère {n} requêtes de recherche liées à : {question}"))[:n]
    with ThreadPoolExecutor() as pool:
        rankings = list(pool.map(lambda q: retrieve(q, k_retrieve), queries))
    fused = rrf(rankings, k=60)[:k_final]
    return generate(question, fused)
```

### Coût et complexité

- Appels LLM : 2 (génération des requêtes, réponse).
- Recherches : `n + 1`, parallèles.
- Fusion RRF : `O(Σ |L_i|)` pour l'accumulation, plus un tri `O(m log m)` sur les `m` documents distincts ; négligeable devant le reste.
- Latence : environ un appel LLM de plus que le Naive RAG, plus la recherche la plus lente.

### Avantages

- Classement robuste par consensus, sans normalisation des scores.
- Fusion sans paramètre à apprendre (`k = 60` fonctionne comme valeur par défaut).
- Combinable avec le retrieval hybride : chaque requête peut produire une liste dense et une liste BM25, toutes fusionnées par RRF.

### Limites et risques

- Les requêtes générées peuvent s'éloigner de l'intention, ce que relève l'évaluation de Rackauckas [@rackauckas2024].
- Coût multiplié côté base vectorielle.
- RRF ignore l'amplitude des scores : un document très largement en tête d'une seule liste peut être dépassé par un document médiocre mais présent partout.

### Implémentations open source

Dépôt RAG-Fusion de l'auteur [@raudaschl2023ragfusion], *EnsembleRetriever* de LangChain (fusion RRF pondérée), *QueryFusionRetriever* de LlamaIndex (mode reciprocal rerank), fusion RRF native dans Elasticsearch, OpenSearch, Qdrant, Weaviate et Milvus pour la recherche hybride.

### Quand l'utiliser / quand l'éviter

- **L'utiliser** : questions ouvertes, besoin de rappel robuste, combinaison de plusieurs retrievers hétérogènes.
- **L'éviter** : questions précises à réponse unique, où les requêtes supplémentaires ajoutent surtout du bruit ; budget de latence serré.

## Query Routing

### Définition

Le **routage de requête** (*query routing*) dirige chaque requête vers la **collection**, l'**index**, le **retriever** ou la **stratégie de pipeline** la plus adaptée. C'est le mécanisme central du flux **conditionnel** du Modular RAG [@gao2024].

### Origine et publication

- Le routage est un **pattern d'architecture** du Modular RAG décrit par Gao et al. [@gao2024].
- Une forme apprise de routage par complexité est proposée par Adaptive-RAG [@jeong2024] : un petit classifieur estime la complexité de la question et choisit entre aucune recherche, une recherche unique et une stratégie multi-étapes.
- Les routeurs à base de règles, d'embeddings ou de LLM implémentés dans les frameworks sont des **patterns d'ingénierie** sans publication fondatrice unique.

### Problème résolu

- **Hétérogénéité des sources** : code, documentation, tickets et données structurées exigent des index et des retrievers différents.
- **Coût** : interroger toutes les sources pour chaque requête est inutilement coûteux et injecte du bruit.
- **Complexité variable** : une question simple n'a pas besoin d'une décomposition.

### Fonctionnement détaillé

Le routeur prend la requête et renvoie une ou plusieurs routes. Quatre familles d'implémentation :

1. **Règles** : expressions régulières et heuristiques (présence d'un chemin de fichier ou d'un nom de symbole → index de code ; présence d'un numéro de ticket → base de tickets). Déterministe, gratuit, fragile.
2. **Routage sémantique par embedding** : chaque route est décrite par quelques exemples ; on calcule la similarité entre l'embedding de la requête et le centroïde des exemples de chaque route : `route = argmax_r cos(E(q), c_r)`, avec un seuil minimal sous lequel une route par défaut est choisie.
3. **Classifieur entraîné** : petit modèle (comme dans Adaptive-RAG [@jeong2024]) entraîné sur des requêtes étiquetées.
4. **LLM routeur** : le LLM reçoit la description des routes et produit un choix structuré (JSON, appel d'outil). Il peut renvoyer **plusieurs** routes, ce qui déclenche un flux à branches puis une fusion RRF.

Le routage peut porter sur :

- la **source** : collection de code, documentation, tickets ;
- la **méthode** : dense, BM25, hybride, recherche par graphe ;
- la **stratégie** : pas de recherche, Naive, décomposition, boucle itérative ;
- les **filtres** : extraction de métadonnées depuis la requête (langage, période, dépôt) pour un pré-filtrage, souvent appelée *self-query*.

### Architecture

```mermaid
flowchart TD
    Q["Requête"] --> RU{"Règles"}
    RU -->|"identifiant détecté"| CODE[("Index de code<br/>BM25 et symboles")]
    RU -->|"aucune règle"| SEM{"Routeur sémantique<br/>ou LLM"}
    SEM -->|"documentation"| DOC[("Index documentaire<br/>dense")]
    SEM -->|"tickets"| TIC[("Base de tickets")]
    SEM -->|"plusieurs sources"| MULTI["Branches parallèles"]
    SEM -->|"connaissance générale"| NONE["Pas de recherche"]
    MULTI --> CODE
    MULTI --> DOC
    CODE --> FU["Fusion RRF"]
    DOC --> FU
    TIC --> FU
    FU --> G["Génération"]
    NONE --> G
```
*Figure : Routage en cascade, règles déterministes puis routeur sémantique ou LLM, avec branches et fusion.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant RT as Routeur
    participant C as Index code
    participant D as Index docs
    participant L as LLM
    O->>RT: requête
    RT->>RT: règles, puis similarité aux routes
    RT-->>O: routes code et docs, filtre langage python
    par
        O->>C: recherche filtrée
        C-->>O: liste code
    and
        O->>D: recherche
        D-->>O: liste docs
    end
    O->>O: fusion RRF
    O->>L: génération
    L-->>O: réponse
```
*Figure : Séquence d'une requête routée vers deux sources avec filtre de métadonnées.*

### Algorithme

```python
# Abstractions supposées :
#   embed(text) -> numpy.ndarray (normalisé)
#   llm_json(prompt) -> dict                 : sortie structurée
#   SOURCES : dict nom -> objet avec search(query, k, filters)
#   rrf(rankings, k=60) -> list[Doc]
import re
import numpy as np

SYMBOL = re.compile(r"\b[\w.]+\(\)|\b\w+\.(py|go|rs|ts|java)\b|\b[A-Z][a-z]+[A-Z]\w+\b")

class SemanticRouter:
    def __init__(self, examples, threshold=0.45, default="docs"):
        # examples : dict route -> liste de requêtes représentatives
        self.centroids = {r: np.mean([embed(e) for e in ex], axis=0) for r, ex in examples.items()}
        self.threshold, self.default = threshold, default

    def route(self, q):
        v = embed(q)
        scores = {r: float(v @ c / np.linalg.norm(c)) for r, c in self.centroids.items()}
        best = max(scores, key=scores.get)
        return best if scores[best] >= self.threshold else self.default

def route_query(q, semantic_router, use_llm=False):
    if SYMBOL.search(q):                                   # 1. règles déterministes
        return {"routes": ["code"], "filters": {}}
    if use_llm:                                            # 4. routeur LLM, multi-routes possible
        return llm_json(f"Choisis parmi {list(SOURCES)} et extrais des filtres pour : {q}")
    return {"routes": [semantic_router.route(q)], "filters": {}}   # 2. routage sémantique

def routed_retrieve(q, semantic_router, k=10):
    decision = route_query(q, semantic_router)
    rankings = [SOURCES[r].search(q, k=k, filters=decision["filters"])
                for r in decision["routes"] if r in SOURCES]
    if not rankings:
        return []                                          # route « pas de recherche »
    return rrf(rankings, k=60) if len(rankings) > 1 else rankings[0]
```

### Coût et complexité

*Tableau : Coût des familles de routeurs.*

| Routeur | Appels LLM | Latence ajoutée | Entraînement | Robustesse |
|---|---|---|---|---|
| Règles | 0 | négligeable | non | fragile hors cas prévus |
| Sémantique | 0 | un embedding | exemples par route | bonne si routes distinctes |
| Classifieur | 0 | une inférence légère | données étiquetées | bonne sur la distribution apprise |
| LLM | 1 | un appel LLM court | non | élevée, mais non déterministe |

### Avantages

- Réduit coût moyen et bruit en n'interrogeant que les sources utiles.
- Permet de spécialiser index, embeddings et chunking par type de contenu (code et documents).
- Point d'extension naturel pour ajouter une source sans modifier le reste.

### Limites et risques

- Une erreur de routage écarte d'emblée la bonne source : c'est un point de défaillance unique.
- Les routes doivent être sémantiquement distinctes ; des descriptions qui se recouvrent rendent le routeur instable.
- Le routeur doit être évalué séparément (matrice de confusion des routes).
- Mitigation courante : route de repli (*fallback*) multi-sources lorsque la confiance est faible.

### Implémentations open source

*RouterQueryEngine* et sélecteurs de LlamaIndex, routage par *RunnableBranch* et sortie structurée dans LangChain, *ConditionalRouter* et routeurs de Haystack, bibliothèque semantic-router (routage par embedding), *SelfQueryRetriever* de LangChain pour l'extraction de filtres.

### Quand l'utiliser / quand l'éviter

- **L'utiliser** : plusieurs collections hétérogènes (cas d'une plateforme indexant code et documents), distribution de complexité très variable, contrainte de coût.
- **L'éviter** : corpus unique et homogène, où le routeur n'apporte qu'un risque d'erreur supplémentaire.

## Comparaison des techniques

*Tableau : Comparaison des techniques d'optimisation côté requête.*

| Technique | Appels LLM supplémentaires | Latence | Gain visé | Risque |
|---|---|---|---|---|
| Query Rewriting | 1 (2 avec step-back) | faible | précision, conversation | dérive sémantique |
| Query Expansion PRF | 0 | faible | rappel lexical | dérive de requête |
| Query2doc | 1, génération longue | moyenne | rappel | pseudo-document trompeur |
| HyDE | N générations | élevée | rappel dense zero-shot | domaine inconnu du LLM |
| Décomposition | 2 à 2s+2 | élevée si séquentielle | questions multi-hop | propagation d'erreurs |
| Multi-Query | 1 | moyenne | robustesse du rappel | union non classée |
| RAG-Fusion | 1 | moyenne | rappel et classement | requêtes hors sujet |
| Query Routing | 0 ou 1 | faible | précision, coût | mauvaise route |

*Tableau : Techniques et défaillances du Naive RAG ciblées.*

| Technique | Rappel faible | Précision faible | Multi-hop | Conversation |
|---|---|---|---|---|
| Query Rewriting | partiel | oui | non | oui |
| Query Expansion | oui | non | non | non |
| HyDE | oui | partiel | non | non |
| Décomposition | partiel | partiel | oui | non |
| Multi-Query | oui | non | non | non |
| RAG-Fusion | oui | partiel | non | non |
| Query Routing | partiel | oui | via stratégie | non |

Ces techniques se **composent** : un pipeline courant enchaîne réécriture conversationnelle, routage, puis RAG-Fusion sur la ou les sources choisies, avant reranking. Chaque étape doit être justifiée par une mesure (rappel@k, précision, latence p95) sur un jeu d'évaluation représentatif, et non ajoutée par principe.

## Choisir une technique

```mermaid
flowchart TD
    S["Nouvelle requête"] --> C1{"Dépend de l'historique ?"}
    C1 -->|"oui"| RW["Query Rewriting"]
    C1 -->|"non"| C2{"Plusieurs sources hétérogènes ?"}
    RW --> C2
    C2 -->|"oui"| RO["Query Routing"]
    C2 -->|"non"| C3{"Question multi-hop ou comparative ?"}
    RO --> C3
    C3 -->|"oui"| DEC["Décomposition"]
    C3 -->|"non"| C4{"Identifiant exact ?"}
    C4 -->|"oui"| LEX["Recherche lexicale directe"]
    C4 -->|"non"| C5{"Rappel insuffisant mesuré ?"}
    C5 -->|"non"| DIR["Requête directe"]
    C5 -->|"oui"| C6{"Budget de latence ?"}
    C6 -->|"serré"| EXP["Expansion PRF ou Multi-Query"]
    C6 -->|"confortable"| C7{"Domaine connu du LLM ?"}
    C7 -->|"oui"| HY["HyDE ou Query2doc"]
    C7 -->|"non"| RF["RAG-Fusion"]
```
*Figure : Arbre de décision pour choisir une technique d'optimisation de la requête.*

Points de vigilance pour une plateforme locale :

- les appels LLM de transformation peuvent être confiés à un **petit modèle local** distinct du générateur principal, ce qui réduit fortement leur coût ;
- les identifiants de code doivent être **protégés** de toute réécriture : extraire les symboles avant transformation et les réinjecter tels quels ;
- toutes les requêtes générées doivent être **journalisées** avec la trace de routage, afin de diagnostiquer les dérives.
