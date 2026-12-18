# RAG avec auto-correction

Les chaînes RAG « naïves » exécutent toujours la même séquence : une recherche, une injection de contexte, une génération. Elles supposent implicitement que le *retrieval* (la recherche documentaire) a ramené les bons passages et que le modèle saura les exploiter. Ces deux hypothèses sont fausses dans une proportion non négligeable des requêtes réelles : la recherche échoue silencieusement, ramène des passages hors sujet, ou n'était tout simplement pas nécessaire.

Ce chapitre regroupe les techniques qui ajoutent une **boucle de contrôle** autour de la recherche ou de la génération. Leur point commun est de rendre le système capable de répondre à trois questions avant de produire sa réponse finale :

1. Faut-il chercher (et quand, pendant la génération) ?
2. Ce qui a été trouvé est-il pertinent et suffisant ?
3. La réponse produite est-elle effectivement soutenue par les sources ?

Le survey de référence classe ces approches dans la catégorie du *retrieval* adaptatif et itératif de l'Advanced et du Modular RAG [@gao2023; @gao2024]. On distingue ici :

- des **concepts académiques** avec publication fondatrice : CRAG [@yan2024], Self-RAG [@asai2023], Adaptive-RAG [@jeong2024], FLARE [@jiang2023b], DRAGIN [@su2024], Speculative RAG [@wang2024], Chain-of-Note [@yu2023] ;
- un **pattern d'ingénierie** sans publication fondatrice unique : le *Confidence-based Retrieval*, qui généralise le déclenchement de la recherche par un signal de confiance.

Dans le contexte de la plateforme décrite par cette documentation (serveur local, modèles quantifiés, aucune dépendance à un service distant), chaque technique est évaluée sous l'angle de sa **compatibilité avec un modèle local** : accès aux log-probabilités des tokens, besoin d'un modèle ré-entraîné, nombre d'appels LLM supplémentaires.

```mermaid
flowchart LR
    Q["Question"] --> D1{"Chercher ?"}
    D1 -- "non" --> G["Génération directe"]
    D1 -- "oui" --> R["Retrieval"]
    R --> D2{"Passages pertinents ?"}
    D2 -- "oui" --> GEN["Génération ancrée"]
    D2 -- "non" --> FB["Repli : corpus secondaire ou abstention"]
    FB --> GEN
    GEN --> D3{"Réponse soutenue ?"}
    D3 -- "oui" --> OUT["Réponse finale"]
    D3 -- "non" --> R
    G --> OUT
```
*Figure : les trois points de contrôle communs aux RAG auto-correctifs (avant, pendant et après la génération).*

## Corrective RAG (CRAG)

### Définition

Corrective Retrieval-Augmented Generation (CRAG) est une méthode qui insère, entre le *retriever* et le générateur, un **évaluateur de pertinence léger**. Celui-ci juge la qualité globale des documents récupérés et déclenche l'une de trois actions : *Correct*, *Incorrect* ou *Ambiguous*. Les documents jugés utiles sont ensuite raffinés par une procédure de décomposition puis recomposition, avant d'être fournis au générateur.

### Origine et publication

CRAG a été proposé par Yan et al. en 2024 [@yan2024]. Les auteurs le présentent comme une méthode *plug-and-play* : elle ne modifie ni le *retriever* ni le générateur et peut se greffer sur une chaîne RAG existante, y compris sur Self-RAG.

### Problème résolu

Une chaîne RAG classique fait une confiance aveugle au *retriever*. Lorsqu'il échoue, le générateur reçoit un contexte inexact, qu'il a tendance à reprendre à son compte : l'erreur de recherche devient une hallucination « sourcée ». CRAG traite deux défauts :

- **l'échec de la recherche** : aucun document pertinent n'a été trouvé ;
- **le bruit dans les documents pertinents** : un passage utile contient aussi beaucoup de texte sans rapport, qui dilue l'attention du modèle.

### Fonctionnement détaillé

1. **Recherche initiale** : le *retriever* renvoie k documents pour la question q.
2. **Évaluation** : un évaluateur léger, affiné pour noter la pertinence d'une paire (question, document), produit un score pour chaque document. Les auteurs utilisent un modèle de petite taille de la famille T5, bien plus léger que le générateur [@yan2024].
3. **Décision** à partir de deux seuils, haut et bas :
   - si au moins un document dépasse le seuil haut → action **Correct** ;
   - si tous les documents sont sous le seuil bas → action **Incorrect** ;
   - sinon → action **Ambiguous**.
4. **Action Correct — raffinement des connaissances** (*decompose-then-recompose*) :
   - découper chaque document retenu en « bandes » de connaissance (*knowledge strips*), de quelques phrases ;
   - noter chaque bande avec l'évaluateur ;
   - éliminer les bandes non pertinentes ;
   - concaténer dans l'ordre les bandes restantes pour former la connaissance interne.
5. **Action Incorrect — recherche externe** : les documents sont écartés. La question est réécrite en mots-clés, puis soumise à une recherche web. Les résultats sont ensuite raffinés de la même manière.
6. **Action Ambiguous** : les deux sources sont combinées, connaissance interne raffinée et connaissance externe.
7. **Génération** : le générateur reçoit la question et la connaissance retenue.

**Adaptation à une plateforme souveraine.** Le repli sur une recherche web est incompatible avec une plateforme locale, qui ne doit pas émettre de requête vers Internet et dont le corpus peut être confidentiel. Dans ce cadre, l'action *Incorrect* doit être remplacée par l'une des stratégies suivantes, au choix de l'exploitant :

- interroger un **corpus local secondaire** : documentation de référence miroir, base de connaissances élargie, autre index, ou autre stratégie de recherche comme BM25 seul si la recherche initiale était dense ;
- **reformuler** la requête et relancer la recherche locale une seule fois ;
- **s'abstenir explicitement** : renvoyer « je ne sais pas » ou « aucune source pertinente dans le corpus indexé », avec la liste des documents examinés.

L'abstention explicite est préférable à une génération non ancrée. C'est aussi un signal précieux pour l'exploitant, car elle révèle des trous dans le corpus.

### Architecture

```mermaid
flowchart TB
    Q["Question q"] --> RET["Retriever local"]
    RET --> DOCS["k documents"]
    DOCS --> EV["Évaluateur léger"]
    EV --> DEC{"Score vs seuils"}
    DEC -- "Correct" --> REF["Raffinement : découper, noter, filtrer, recomposer"]
    DEC -- "Ambiguous" --> REF
    DEC -- "Ambiguous" --> ALT
    DEC -- "Incorrect" --> ALT["Repli : réécriture + corpus secondaire"]
    ALT --> REF2["Raffinement du repli"]
    DEC -- "Incorrect, sans repli" --> ABS["Abstention explicite"]
    REF --> GEN["Générateur LLM"]
    REF2 --> GEN
    GEN --> A["Réponse + citations"]
```
*Figure : architecture de CRAG adaptée à une plateforme locale, sans recherche web.*

```mermaid
stateDiagram-v2
    [*] --> Retrieval
    state "Recherche initiale" as Retrieval
    state "Évaluation des documents" as Evaluation
    state "Raffinement interne" as Refine
    state "Recherche de repli locale" as Fallback
    state "Combinaison" as Combine
    state "Génération" as Generate
    state "Abstention" as Abstain
    Retrieval --> Evaluation
    Evaluation --> Refine : Correct
    Evaluation --> Fallback : Incorrect
    Evaluation --> Combine : Ambiguous
    Combine --> Refine
    Combine --> Fallback
    Fallback --> Refine : résultats pertinents
    Fallback --> Abstain : rien de pertinent
    Refine --> Generate
    Generate --> [*]
    Abstain --> [*]
```
*Figure : boucle de contrôle de CRAG sous forme d'automate à états.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant R as Retriever
    participant E as Évaluateur
    participant S as Corpus secondaire
    participant L as LLM
    U->>O: question
    O->>R: search(q, k)
    R-->>O: k documents
    O->>E: score(q, doc) pour chaque document
    E-->>O: scores
    alt Correct
        O->>E: score(q, bande) pour chaque bande
        E-->>O: bandes pertinentes
    else Incorrect
        O->>L: réécrire q en mots-clés
        L-->>O: q'
        O->>S: search(q')
        S-->>O: documents de repli
    else Ambiguous
        O->>S: search(q')
        S-->>O: documents de repli
    end
    O->>L: générer(q, connaissance raffinée)
    L-->>O: réponse
    O-->>U: réponse et sources, ou abstention
```
*Figure : séquence d'une requête CRAG, avec les trois branches de décision.*

### Algorithme

```python
# Abstractions supposées :
#   retrieve(query, k) -> list[Doc]          recherche dans l'index principal
#   retrieve_secondary(query, k) -> list[Doc] corpus local de repli (peut être vide)
#   evaluator(query, text) -> float          score de pertinence dans [-1, 1]
#   split_strips(doc) -> list[str]           découpage en bandes de quelques phrases
#   llm(prompt) -> str                       appel au générateur
UPPER, LOWER = 0.5, -0.5                     # seuils à calibrer sur un jeu de validation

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
        keywords = llm(f"Réécris en mots-clés de recherche : {query}")
        fallback = retrieve_secondary(keywords, k)
        knowledge = refine(query, fallback)
        if not knowledge:
            return "Je ne sais pas : aucune source pertinente dans le corpus indexé."
    else:                                                # Ambiguous
        internal = refine(query, docs)
        keywords = llm(f"Réécris en mots-clés de recherche : {query}")
        external = refine(query, retrieve_secondary(keywords, k))
        knowledge = "\n".join(x for x in (internal, external) if x)

    return llm(f"Contexte :\n{knowledge}\n\nQuestion : {query}\n"
               "Réponds uniquement à partir du contexte et cite les sources.")
```

### Coût et complexité

- **Appels LLM** : un appel de génération, plus un appel de réécriture dans les branches *Incorrect* et *Ambiguous*.
- **Appels à l'évaluateur** : k appels pour les documents, puis un appel par bande. Le nombre de bandes est proportionnel à la longueur des documents retenus. L'évaluateur étant petit, ces appels peuvent être regroupés en lots, sur CPU ou GPU.
- **Retrieval** : un ou deux appels.
- **Latence relative** : modérée. Le raffinement par bandes est la partie la plus coûteuse quand les documents sont longs.
- **Entraînement** : l'évaluateur doit être affiné sur des paires (question, passage) annotées. À défaut, on peut le remplacer par un *cross-encoder* de reranking existant, ce qui constitue une approximation et non la méthode publiée.

### Avantages

- Se greffe sur une chaîne existante sans modifier le générateur.
- Réduit l'exposition du générateur aux documents non pertinents.
- Rend l'échec de recherche observable : chaque décision peut être journalisée et mesurée.
- Compatible avec un générateur local quantifié, car aucune log-probabilité n'est requise.

### Limites et risques

- La qualité dépend entièrement de l'évaluateur et du calibrage des seuils, qui varient selon le domaine et le corpus.
- Le découpage en bandes peut casser des raisonnements répartis sur plusieurs phrases, ainsi que le code source. Pour du code, découper par unité syntaxique (fonction, classe) plutôt que par phrase.
- La version publiée suppose un accès au web. Sans adaptation, elle est inutilisable en environnement isolé, et une adaptation naïve pourrait provoquer des fuites de requêtes confidentielles.
- Le repli peut masquer un problème d'indexation au lieu de le révéler : il faut suivre le taux de décisions *Incorrect*.

### Implémentations open source

- Dépôt de recherche des auteurs (code de l'article).
- Exemples et tutoriels LangGraph et LlamaIndex, qui reprennent le principe sous forme de graphe d'états ou de *query pipeline*.
- Les implémentations de framework remplacent souvent l'évaluateur affiné par un LLM juge (*LLM-as-a-judge*), ce qui augmente le coût et s'écarte de l'article.

### Quand l'utiliser / quand l'éviter

- **Utiliser** quand le corpus est hétérogène et que la recherche échoue sur une part notable des requêtes, ou quand l'abstention vaut mieux qu'une réponse fausse (support, conformité, documentation d'exploitation).
- **Éviter** quand la latence est critique et que la recherche est déjà très fiable, ou quand aucun jeu de validation ne permet de calibrer les seuils.

## Self-RAG

### Définition

Self-RAG (*Self-Reflective Retrieval-Augmented Generation*) est un cadre dans lequel **un seul modèle de langage** apprend à décider quand chercher, à juger la pertinence des passages, à vérifier que sa propre production est soutenue par ces passages et à évaluer l'utilité globale de sa réponse. Ces décisions sont exprimées par des **tokens de réflexion** (*reflection tokens*) spéciaux, ajoutés au vocabulaire et générés comme n'importe quel autre token.

### Origine et publication

Self-RAG a été proposé par Asai et al. en 2023 [@asai2023]. Les auteurs ont publié des modèles entraînés de la famille Llama 2, le code d'entraînement et le code d'inférence.

### Problème résolu

Le RAG classique récupère un nombre fixe de passages, qu'ils soient utiles ou non. Il n'a pas non plus de mécanisme pour vérifier que la génération reste fidèle aux sources. Self-RAG vise :

- la **recherche à la demande**, seulement quand le modèle en a besoin ;
- la **fidélité vérifiable** : chaque segment de la réponse est annoté par le degré de soutien des sources ;
- le **contrôle à l'inférence** : on peut privilégier la précision factuelle ou la fluidité sans réentraîner.

### Fonctionnement détaillé

**Tokens de réflexion.** Quatre familles de tokens sont définies [@asai2023] :

*Tableau : les tokens de réflexion de Self-RAG.*

| Token | Entrée évaluée | Valeurs | Rôle |
|---|---|---|---|
| Retrieve | question, génération en cours | yes, no, continue | Décider s'il faut chercher |
| IsRel | question, passage | relevant, irrelevant | Pertinence du passage |
| IsSup | question, passage, segment | fully, partially, no support | Soutien du segment par le passage |
| IsUse | question, réponse | échelle de 1 à 5 | Utilité globale de la réponse |

**Entraînement en deux temps.**

1. **Modèle critique (*critic*)** : un LLM propriétaire puissant est sollicité pour annoter un échantillon de données avec les tokens de réflexion. Un modèle critique ouvert est ensuite affiné sur ces annotations, par distillation.
2. **Modèle générateur (*generator*)** : le critique annote hors ligne un grand corpus d'instructions. On insère dans chaque exemple les tokens de réflexion et les passages récupérés, puis on entraîne le générateur avec un objectif standard de prédiction du token suivant sur ce corpus augmenté. Les passages insérés sont masqués dans la perte. À l'inférence, le critique n'est plus nécessaire : le générateur produit lui-même les tokens de réflexion.

**Inférence.**

1. Le modèle génère la question puis prédit le token Retrieve. Si la probabilité de `Retrieve=yes` dépasse un seuil configurable, une recherche est lancée.
2. Pour chacun des passages récupérés, le modèle génère **en parallèle** un segment de réponse candidat, accompagné des tokens IsRel et IsSup.
3. **Recherche en faisceau au niveau du segment** (*segment-level beam search*) : chaque candidat reçoit un score combinant la vraisemblance du segment et une somme pondérée des probabilités normalisées des tokens de critique, de la forme `score = log p(segment) + Σ_G w_G · s_G`, où G parcourt IsRel, IsSup et IsUse. Les meilleurs candidats sont conservés.
4. On répète segment par segment jusqu'à la fin de la réponse.

Les poids w_G sont des **paramètres d'inférence** : augmenter le poids d'IsSup favorise les réponses strictement soutenues par les sources, au détriment de la fluidité ou de la complétude.

### Architecture

```mermaid
flowchart TB
    subgraph TRAIN["Entraînement hors ligne"]
        P["LLM annotateur"] --> CD["Données critiques"]
        CD --> C["Critique affiné"]
        C --> AUG["Corpus augmenté de tokens de réflexion"]
        AUG --> GTR["Entraînement du générateur"]
    end
    subgraph INF["Inférence"]
        Q["Question"] --> M["Générateur Self-RAG"]
        M --> RT{"Retrieve = yes ?"}
        RT -- "non" --> SEG["Segment sans source"]
        RT -- "oui" --> RET["Retriever"]
        RET --> PAR["Segments candidats en parallèle"]
        PAR --> CRIT["Tokens IsRel, IsSup, IsUse"]
        CRIT --> BEAM["Beam search au niveau segment"]
        BEAM --> M
        SEG --> M
    end
    GTR --> M
```
*Figure : chaîne d'entraînement et d'inférence de Self-RAG.*

```mermaid
stateDiagram-v2
    [*] --> Decide
    state "Prédire Retrieve" as Decide
    state "Recherche" as Search
    state "Générer des candidats" as Candidates
    state "Critiquer IsRel et IsSup" as Critique
    state "Sélection par faisceau" as Select
    state "Générer sans source" as NoRet
    state "Évaluer IsUse" as Utility
    Decide --> Search : yes
    Decide --> NoRet : no
    Decide --> Candidates : continue
    Search --> Candidates
    Candidates --> Critique
    Critique --> Select
    NoRet --> Select
    Select --> Decide : segment suivant
    Select --> Utility : fin de réponse
    Utility --> [*]
```
*Figure : boucle de contrôle de Self-RAG, segment par segment.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant M as Générateur Self-RAG
    participant R as Retriever
    U->>M: question
    M->>M: prédire Retrieve
    M->>R: recherche si p(yes) au-dessus du seuil
    R-->>M: passages d1 à dk
    par pour chaque passage
        M->>M: segment, IsRel, IsSup
    end
    M->>M: score pondéré et beam search
    M->>M: segment suivant ou fin
    M->>M: IsUse sur la réponse complète
    M-->>U: réponse et passages qui la soutiennent
```
*Figure : séquence d'inférence de Self-RAG.*

### Algorithme

```python
# Abstractions supposées :
#   model.next_token_probs(prefix, candidates) -> dict[str, float]
#        probabilités normalisées d'un ensemble de tokens de réflexion
#   model.generate_segment(prefix) -> tuple[str, float]   (segment, log-probabilité)
#   retrieve(query, k) -> list[str]
W = {"IsRel": 1.0, "IsSup": 1.0, "IsUse": 0.5}    # poids d'inférence, ajustables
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
                for passage in retrieve(prefix, k):            # en parallèle en pratique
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

### Coût et complexité

- **Appels LLM** : un appel par passage et par segment lorsque la recherche est déclenchée, multiplié par la largeur du faisceau. Le coût est donc nettement plus élevé qu'un RAG naïf pour les questions qui déclenchent la recherche, et proche d'une génération simple pour les autres.
- **Retrieval** : de zéro à un appel par segment.
- **Entraînement** : obligatoire. Il faut un générateur spécifiquement entraîné : on ne peut pas utiliser un modèle d'instruction quelconque.
- **Accès bas niveau** : la méthode suppose l'accès aux probabilités de tokens spécifiques, ce que ne fournissent pas toutes les API de serveurs d'inférence.

### Avantages

- Décision de recherche apprise, sans classifieur externe.
- Citations au niveau du segment, avec un indicateur de soutien.
- Arbitrage précision et fluidité réglable à l'inférence.
- Les modèles publiés par les auteurs sont ouverts et peuvent être servis localement.

### Limites et risques

- Le générateur est figé dans la famille et la taille de modèle choisies pour l'entraînement. Passer à un modèle plus récent impose de réentraîner.
- La quantification agressive peut perturber les probabilités des tokens de réflexion et donc les décisions (source à ajouter).
- Le décodage en faisceau avec appels parallèles est mal pris en charge par les API compatibles OpenAI génériques. Il requiert un accès de type bibliothèque au moteur d'inférence.
- Les annotations du critique héritent des biais du LLM annotateur.

### Implémentations open source

- Dépôt officiel des auteurs : code, données d'entraînement et modèles publiés.
- Adaptations sous forme de graphe dans LangGraph, qui **imitent** les tokens de réflexion par des appels de LLM juge successifs. Il s'agit alors d'un pattern inspiré de Self-RAG, et non de Self-RAG.

### Quand l'utiliser / quand l'éviter

- **Utiliser** quand la traçabilité segment par segment est une exigence forte et que l'équipe peut entraîner ou adopter un modèle dédié.
- **Éviter** quand la plateforme doit pouvoir changer librement de modèle de génération, ce qui est le cas de l'installateur décrit dans ce document. Préférer alors CRAG ou une imitation à base de LLM juge, en documentant l'écart avec la méthode publiée.

## Adaptive-RAG

### Définition

Adaptive-RAG est une stratégie de **routage par complexité** : un petit classifieur estime la complexité de la question et choisit entre trois stratégies, sans recherche, recherche en une étape, ou recherche itérative en plusieurs étapes.

### Origine et publication

Adaptive-RAG a été proposé par Jeong et al. en 2024 [@jeong2024].

### Problème résolu

Appliquer la même stratégie à toutes les requêtes est sous-optimal dans les deux sens :

- une stratégie multi-étapes sur une question simple gaspille du temps et du calcul ;
- une stratégie en une étape sur une question composée, dite *multi-hop*, échoue faute d'informations intermédiaires.

### Fonctionnement détaillé

1. **Trois classes** de complexité :
   - **A** : la question peut être résolue par le modèle seul, sans recherche ;
   - **B** : une seule recherche suffit ;
   - **C** : plusieurs recherches entrelacées avec le raisonnement sont nécessaires, dans l'esprit d'IRCoT [@trivedi2022].
2. **Classifieur** : un petit modèle de langage, affiné pour prédire la classe à partir du seul texte de la question.
3. **Étiquetage automatique** : faute d'annotations humaines de complexité, les auteurs construisent les étiquettes à partir des résultats des trois stratégies. On retient la stratégie la plus simple qui donne une bonne réponse. Les questions non résolues reçoivent une étiquette dérivée de la nature du jeu de données d'origine, en une étape ou multi-hop [@jeong2024].
4. **Routage** : à l'inférence, la classe prédite sélectionne la stratégie.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> CLF["Classifieur de complexité"]
    CLF -- "A" --> NR["LLM sans recherche"]
    CLF -- "B" --> SS["RAG en une étape"]
    CLF -- "C" --> MS["RAG itératif multi-étapes"]
    NR --> OUT["Réponse"]
    SS --> OUT
    MS --> OUT
```
*Figure : routage d'Adaptive-RAG selon la complexité estimée de la question.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant C as Classifieur
    participant O as Orchestrateur
    participant R as Retriever
    participant L as LLM
    U->>O: question
    O->>C: classer(question)
    C-->>O: classe C
    loop jusqu'à réponse ou budget épuisé
        O->>R: search(question + raisonnement partiel)
        R-->>O: passages
        O->>L: étape de raisonnement
        L-->>O: phrase intermédiaire
    end
    O-->>U: réponse finale
```
*Figure : traitement d'une question classée multi-étapes par Adaptive-RAG.*

### Algorithme

```python
# Abstractions supposées :
#   classifier(question) -> str                    "A", "B" ou "C"
#   retrieve(query, k) -> list[str]
#   llm(prompt) -> str
#   iterative_rag(question, max_steps) -> str      par exemple IRCoT
def adaptive_rag(question):
    level = classifier(question)
    if level == "A":
        return llm(question)
    if level == "B":
        ctx = "\n".join(retrieve(question, k=5))
        return llm(f"Contexte :\n{ctx}\n\nQuestion : {question}")
    return iterative_rag(question, max_steps=4)
```

### Coût et complexité

- **Classifieur** : un appel à un petit modèle, négligeable devant le générateur.
- **Appels LLM** : un seul pour A et B, plusieurs pour C.
- **Gain** : il dépend directement de la distribution des requêtes. Plus la part de questions simples est grande, plus le gain est important.
- **Entraînement** : celui du classifieur, avec des données étiquetées produites automatiquement sur le corpus cible.

### Avantages

- Concept simple, facile à intégrer dans un routeur de Modular RAG [@gao2024].
- Le générateur reste inchangé, ce qui le rend compatible avec n'importe quel modèle local.
- Les décisions sont observables et faciles à surveiller.

### Limites et risques

- Une erreur du classifieur se propage : une question complexe classée A sera traitée sans source.
- Les étiquettes automatiques dépendent du générateur et du *retriever* utilisés pendant l'étiquetage. Changer de modèle peut invalider le classifieur.
- La classe A est risquée sur un corpus privé : le modèle ne connaît pas les documents internes. Sur la plateforme locale, il est recommandé de **réserver la classe A aux questions génériques**, ou de la désactiver.

### Implémentations open source

- Dépôt des auteurs.
- Tutoriels LangGraph de routage adaptatif, qui utilisent souvent un LLM comme classifieur, ce qui en fait une variante.

### Quand l'utiliser / quand l'éviter

- **Utiliser** quand le trafic mélange questions simples et questions composées, et que la latence moyenne compte.
- **Éviter** quand toutes les questions portent sur un corpus privé que le modèle ignore : la classe A n'a alors pas de sens, et un simple routage B/C suffit.

## FLARE (Active RAG)

### Définition

FLARE (*Forward-Looking Active REtrieval augmented generation*) est une méthode de **recherche active pendant la génération**. Le modèle génère provisoirement la phrase suivante. Si cette phrase contient des tokens de faible confiance, il l'utilise pour formuler une requête, récupère des documents, puis régénère la phrase.

### Origine et publication

FLARE a été proposé par Jiang et al. en 2023, sous le titre *Active Retrieval Augmented Generation* [@jiang2023b].

### Problème résolu

Pour une génération longue, comme un rapport, une synthèse ou une explication de code sur plusieurs fichiers, une recherche unique au début est insuffisante. Les besoins d'information évoluent au fil du texte. Chercher à intervalle fixe, tous les n tokens, est aveugle : on cherche parfois inutilement, et parfois trop tard.

### Fonctionnement détaillé

1. Récupérer éventuellement des documents à partir de la question initiale.
2. **Génération anticipée** : générer une phrase temporaire ŝ, sans l'accepter.
3. **Test de confiance** : si tous les tokens de ŝ ont une probabilité supérieure au seuil θ, accepter ŝ et passer à la phrase suivante.
4. Sinon, **formuler une requête** à partir de ŝ, selon l'une de deux variantes [@jiang2023b] :
   - **requête masquée** (implicite) : retirer de ŝ les tokens de faible probabilité, pour éviter de chercher avec une information potentiellement fausse ;
   - **question générée** (explicite) : demander au LLM de produire une question ciblant chaque segment incertain.
5. Récupérer des documents avec cette requête, puis **régénérer** la phrase avec ce nouveau contexte.
6. Répéter jusqu'à la fin de la génération.

Les auteurs décrivent aussi une variante **FLARE-instruct**, où le modèle est incité par instruction à émettre lui-même des requêtes de recherche dans son texte. La variante fondée sur la confiance est appelée **FLARE-direct**.

### Architecture

```mermaid
flowchart TB
    Q["Question + texte accepté"] --> TMP["Générer une phrase temporaire"]
    TMP --> CONF{"Tous les tokens au-dessus de θ ?"}
    CONF -- "oui" --> ACC["Accepter la phrase"]
    CONF -- "non" --> QF["Formuler la requête"]
    QF --> MASK["Variante masquée"]
    QF --> GQ["Variante question générée"]
    MASK --> RET["Retriever"]
    GQ --> RET
    RET --> REGEN["Régénérer la phrase avec les documents"]
    REGEN --> ACC
    ACC --> FIN{"Fin du texte ?"}
    FIN -- "non" --> Q
    FIN -- "oui" --> OUT["Réponse"]
```
*Figure : boucle de génération anticipée de FLARE.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant L as LLM
    participant R as Retriever
    O->>L: générer la phrase suivante avec log-probs
    L-->>O: phrase temporaire et probabilités
    alt un token sous le seuil θ
        O->>O: masquer les tokens incertains
        O->>R: search(requête masquée)
        R-->>O: documents
        O->>L: régénérer la phrase avec les documents
        L-->>O: phrase révisée
    end
    O->>O: accepter la phrase
```
*Figure : une itération de FLARE-direct.*

### Algorithme

```python
# Abstractions supposées :
#   llm_with_logprobs(prompt, stop=".") -> list[tuple[str, float]]  tokens et probabilités
#   llm(prompt) -> str
#   retrieve(query, k) -> list[str]
THETA = 0.4

def flare(question, max_sentences=12, variant="masked"):
    accepted, docs = "", retrieve(question, k=3)
    for _ in range(max_sentences):
        ctx = "\n".join(docs)
        tokens = llm_with_logprobs(f"{ctx}\n\nQ : {question}\nR : {accepted}", stop=".")
        sentence = "".join(t for t, _ in tokens)
        if not sentence.strip():
            break
        if min(p for _, p in tokens) < THETA:
            if variant == "masked":
                query = "".join(t for t, p in tokens if p >= THETA)
            else:
                uncertain = " ".join(t for t, p in tokens if p < THETA)
                query = llm(f"Pose une question sur « {uncertain} » dans : {sentence}")
            docs = retrieve(question + " " + query, k=3)
            ctx = "\n".join(docs)
            sentence = llm(f"{ctx}\n\nQ : {question}\nR : {accepted}")  # régénération
        accepted += sentence
    return accepted
```

### Coût et complexité

- **Appels LLM** : au moins un par phrase, deux quand la recherche est déclenchée, trois dans la variante question générée.
- **Retrieval** : de zéro à un par phrase.
- **Latence** : élevée pour les réponses longues, car les phrases sont produites séquentiellement.
- **Prérequis** : accès aux log-probabilités des tokens. Les serveurs d'inférence locaux courants les exposent généralement via un paramètre `logprobs`, mais il faut le vérifier pour chaque moteur.

### Avantages

- Recherche ciblée exactement là où le modèle hésite.
- Aucun entraînement nécessaire.
- Adapté aux générations longues.

### Limites et risques

- Les probabilités des tokens sont un indicateur imparfait : un modèle peut se tromper avec assurance. Inversement, un mot rare peut avoir une faible probabilité sans être faux.
- La quantification modifie la distribution des probabilités. Le seuil θ doit donc être recalibré pour chaque modèle et chaque niveau de quantification.
- Le flux de sortie (*streaming*) est perturbé, car une phrase peut être régénérée après avoir été produite.

### Implémentations open source

- Dépôt des auteurs.
- Module FLARE dans LangChain (chaîne historique) et équivalents dans LlamaIndex.

### Quand l'utiliser / quand l'éviter

- **Utiliser** pour des réponses longues et factuelles, sur un serveur exposant les log-probabilités.
- **Éviter** pour des questions courtes, où une recherche unique suffit, ou quand le *streaming* fluide est une exigence d'interface.

## DRAGIN

### Définition

DRAGIN (*Dynamic Retrieval Augmented Generation based on the real-time Information Needs of LLMs*) est une méthode de recherche dynamique qui affine FLARE sur deux points : **quand chercher** et **quoi chercher**. Les deux décisions sont prises à partir de signaux internes du modèle (incertitude, attention, importance sémantique) plutôt qu'à partir de la seule probabilité des tokens.

### Origine et publication

DRAGIN a été proposé par Su et al. en 2024 [@su2024].

### Problème résolu

Les méthodes de recherche dynamique antérieures déclenchent la recherche selon des règles statiques, et formulent la requête à partir de la dernière phrase ou des derniers tokens. La requête ignore donc une partie du contexte qui a conduit au besoin d'information.

### Fonctionnement détaillé

1. **RIND** (*Real-time Information Needs Detection*) : pour chaque token généré, on combine :
   - l'**incertitude**, mesurée par l'entropie de la distribution de probabilité ;
   - l'**influence** du token sur les tokens suivants, mesurée par l'attention qu'ils lui portent ;
   - la **signification sémantique**, qui exclut les mots vides.

   Si le score combiné d'un token dépasse un seuil, la recherche est déclenchée.
2. **QFS** (*Query Formulation based on Self-attention*) : au lieu de prendre la dernière phrase, on sélectionne dans **tout** le contexte généré les tokens qui reçoivent le plus d'attention de la part du token déclencheur, et on en fait la requête.
3. On tronque la génération au point de déclenchement, on injecte les documents, et on reprend.

### Architecture

```mermaid
flowchart LR
    GEN["Génération token par token"] --> RIND["RIND : entropie x attention x sémantique"]
    RIND -- "sous le seuil" --> GEN
    RIND -- "au-dessus du seuil" --> QFS["QFS : tokens les plus attendus du contexte"]
    QFS --> RET["Retriever"]
    RET --> INJ["Troncature et injection des documents"]
    INJ --> GEN
```
*Figure : détection du besoin d'information (RIND) et formulation de requête (QFS) dans DRAGIN.*

### Déroulement d'une requête

Le déroulement est identique à celui de FLARE, à ceci près que la décision et la requête proviennent de RIND et QFS. Aucun diagramme de séquence spécifique n'est donc fourni.

### Algorithme

```python
# Abstractions supposées (accès interne au modèle requis) :
#   model.step(prefix) -> (token, entropy, attention_matrix)
#   is_content_word(token) -> bool
#   retrieve(query, k) -> list[str]
def dragin(question, threshold=1.2, top_n=6, max_tokens=512):
    tokens, docs = [], []
    while len(tokens) < max_tokens:
        tok, entropy, attn = model.step(build_prompt(question, docs, tokens))
        # influence : attention maximale reçue par les tokens précédents (simplifié)
        influence = attn[:, -1].max()
        score = entropy * influence * (1.0 if is_content_word(tok) else 0.0)
        if score > threshold:
            weights = attn[-1, :len(tokens)]
            best = sorted(range(len(tokens)), key=lambda i: weights[i], reverse=True)[:top_n]
            query = " ".join(tokens[i] for i in sorted(best))
            docs = retrieve(query, k=3)
            continue                       # reprendre sans accepter le token incertain
        tokens.append(tok)
        if tok == "</s>":
            break
    return "".join(tokens)
```

Ce pseudocode simplifie la combinaison des signaux. Le calcul exact figure dans l'article [@su2024].

### Coût et complexité

- **Appels** : génération pas à pas, avec accès à l'attention.
- **Prérequis forts** : accès aux matrices d'attention, ce qui exclut les serveurs exposés uniquement par API HTTP et impose d'exécuter le modèle dans le même processus (bibliothèque de type Transformers).
- **Latence** : élevée et peu compatible avec les moteurs optimisés à base de *batching* continu.

### Avantages

- Requêtes plus riches que la seule dernière phrase.
- Déclenchement mieux ciblé que le seuil de probabilité brut.
- Aucun entraînement.

### Limites et risques

- Exige un accès interne au modèle, ce qui est incompatible avec la plupart des moteurs de service quantifiés.
- Les attentions optimisées, comme les noyaux d'attention fusionnés, ne matérialisent pas la matrice d'attention, ce qui pénalise fortement les performances.
- Recherche essentiellement académique.

### Implémentations open source

- Dépôt des auteurs.

### Quand l'utiliser / quand l'éviter

- **Utiliser** pour la recherche et l'expérimentation sur la recherche dynamique.
- **Éviter** en production sur un serveur d'inférence quantifié : préférer FLARE ou un déclenchement par confiance plus simple.

## Speculative RAG

### Définition

Speculative RAG est une méthode en deux niveaux. Un **petit modèle spécialisé** (*drafter*) rédige en parallèle plusieurs brouillons de réponse, chacun à partir d'un sous-ensemble différent des documents récupérés. Un **grand modèle généraliste** (*verifier*) évalue ensuite ces brouillons et choisit le meilleur, sans relire l'ensemble des documents.

### Origine et publication

Speculative RAG a été proposé par Wang et al. en 2024 [@wang2024]. Le nom fait écho au décodage spéculatif, mais le mécanisme opère au niveau des réponses entières et non des tokens.

### Problème résolu

Injecter de nombreux documents dans le contexte d'un grand modèle est coûteux : la latence de pré-remplissage croît avec la longueur du contexte. Le modèle souffre en outre de l'effet *lost in the middle*, qui fait négliger les passages placés au milieu d'un long contexte [@liu2023]. Speculative RAG répartit la lecture des documents entre plusieurs petits appels parallèles, et ne soumet au grand modèle que des brouillons courts.

### Fonctionnement détaillé

1. **Recherche** : récupérer un ensemble de documents.
2. **Partitionnement** : regrouper les documents par similarité d'embedding en plusieurs groupes, puis former m sous-ensembles en tirant un document par groupe. Chaque sous-ensemble couvre ainsi des perspectives variées en limitant la redondance.
3. **Rédaction parallèle** : le *drafter*, petit modèle affiné pour cette tâche, produit pour chaque sous-ensemble un brouillon de réponse accompagné d'une **justification** (*rationale*).
4. **Vérification** : le *verifier*, modèle généraliste non affiné, calcule pour chaque brouillon un score combinant :
   - la probabilité du brouillon selon le *drafter* ;
   - un score d'**auto-cohérence**, soit la probabilité que le verifier attribue au couple (brouillon, justification) étant donné la question ;
   - un score d'**auto-réflexion**, soit la probabilité qu'il réponde « oui » à une question du type « la justification soutient-elle la réponse ? ».
5. **Sélection** : le brouillon de score maximal est renvoyé.

### Architecture

```mermaid
flowchart TB
    Q["Question"] --> RET["Retriever"]
    RET --> CL["Regroupement par embedding"]
    CL --> S1["Sous-ensemble 1"]
    CL --> S2["Sous-ensemble 2"]
    CL --> S3["Sous-ensemble m"]
    S1 --> D1["Drafter : brouillon 1 + justification"]
    S2 --> D2["Drafter : brouillon 2 + justification"]
    S3 --> D3["Drafter : brouillon m + justification"]
    D1 --> V["Verifier généraliste"]
    D2 --> V
    D3 --> V
    V --> BEST["Meilleur brouillon"]
```
*Figure : rédaction parallèle par un petit modèle et vérification par un grand modèle dans Speculative RAG.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant R as Retriever
    participant D as Drafter
    participant V as Verifier
    O->>R: search(q)
    R-->>O: documents
    O->>O: regrouper et échantillonner m sous-ensembles
    par brouillons parallèles
        O->>D: q + sous-ensemble 1
        D-->>O: brouillon 1, justification, probabilité
    and
        O->>D: q + sous-ensemble m
        D-->>O: brouillon m, justification, probabilité
    end
    O->>V: scorer chaque brouillon et justification
    V-->>O: scores de cohérence et de réflexion
    O-->>O: retenir le meilleur brouillon
```
*Figure : séquence de Speculative RAG.*

### Algorithme

```python
# Abstractions supposées :
#   retrieve(query, k) -> list[Doc]
#   kmeans(vectors, m) -> list[list[Doc]]
#   drafter(question, docs) -> (answer, rationale, logprob)
#   verifier_logprob(prompt, continuation) -> float
import random

def speculative_rag(question, k=10, m=4):
    docs = retrieve(question, k)
    clusters = kmeans([d.vector for d in docs], m)
    subsets = [[random.choice(c) for c in clusters] for _ in range(m)]
    drafts = [drafter(question, s) for s in subsets]          # parallélisable
    best, best_score = None, float("-inf")
    for answer, rationale, p_draft in drafts:
        p_consistency = verifier_logprob(f"Q : {question}", f"{answer}\n{rationale}")
        p_reflect = verifier_logprob(
            f"Q : {question}\nR : {answer}\nJustification : {rationale}\n"
            "La justification soutient-elle la réponse ?", "Oui")
        score = p_draft + p_consistency + p_reflect
        if score > best_score:
            best, best_score = answer, score
    return best
```

### Coût et complexité

- **Appels LLM** : m appels au petit modèle, en parallèle, puis m évaluations courtes par le grand modèle, sans génération longue.
- **GPU** : deux modèles à charger simultanément, ce qui alourdit l'empreinte mémoire sur un serveur unique.
- **Latence** : selon les auteurs, la méthode réduit la latence par rapport à un RAG standard qui fait lire tous les documents au grand modèle, tout en améliorant la précision sur les jeux de données évalués [@wang2024].
- **Entraînement** : seul le *drafter* est affiné.

### Avantages

- Exploite le parallélisme et le *batching* des serveurs d'inférence.
- Contexte court pour le grand modèle.
- Diversité des perspectives grâce au partitionnement.

### Limites et risques

- Deux modèles à maintenir, dont un spécifiquement entraîné.
- Le *verifier* ne lit pas les documents : il évalue la cohérence interne du brouillon, pas sa fidélité aux sources. Un brouillon cohérent mais faux peut être retenu.
- Le score suppose l'accès aux log-probabilités du *verifier*.

### Implémentations open source

- Implémentations de recherche et réimplémentations communautaires (source à ajouter). Pas d'intégration de référence identifiée dans les principaux frameworks à la date de rédaction.

### Quand l'utiliser / quand l'éviter

- **Utiliser** quand la recherche ramène de nombreux documents, que la latence du grand modèle est le goulet d'étranglement, et que le serveur dispose d'assez de VRAM pour deux modèles.
- **Éviter** sur une machine mono-GPU modeste, ou quand l'exigence de fidélité stricte aux sources prime : il faut alors ajouter une étape de vérification contre les documents.

## Confidence-based Retrieval

### Définition

Le *Confidence-based Retrieval* désigne le **pattern général** consistant à conditionner la recherche, ou sa répétition, à un **signal de confiance** sur la réponse : probabilités des tokens, cohérence entre plusieurs échantillons, ou verdict d'un vérificateur.

### Origine et publication

**Aucune publication fondatrice unique** n'existe pour ce pattern. Il s'agit d'une généralisation d'ingénierie qui regroupe des mécanismes présents dans FLARE [@jiang2023b], DRAGIN [@su2024], Self-RAG [@asai2023] et Adaptive-RAG [@jeong2024]. L'expression est employée dans des guides et blogs, sans définition normalisée.

### Problème résolu

Il permet d'éviter les recherches inutiles, qui coûtent en latence et peuvent introduire du bruit, et de déclencher une recherche, ou une recherche supplémentaire, quand le modèle « ne sait pas ».

### Fonctionnement détaillé

Trois familles de signaux, combinables entre elles :

1. **Probabilités des tokens** : probabilité minimale, moyenne des log-probabilités ou entropie sur la réponse ou sur une phrase. C'est le signal le moins cher, mais il exige l'option `logprobs`.
2. **Auto-cohérence** (*self-consistency*) : générer n réponses avec une température non nulle et mesurer leur accord, par correspondance exacte, similarité d'embedding ou vote. Un faible accord est un signal d'incertitude. Ce signal fonctionne avec n'importe quelle API, mais coûte n générations.
3. **Vérificateur** : un modèle juge, de reranking ou de NLI (*Natural Language Inference*, inférence en langage naturel), évalue si la réponse est soutenue par les sources. Si ce n'est pas le cas, une nouvelle recherche est lancée, ou le système s'abstient.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> G0["Réponse sans recherche ou avec recherche minimale"]
    G0 --> SIG["Signaux : log-probs, cohérence, vérificateur"]
    SIG --> AGG{"Confiance suffisante ?"}
    AGG -- "oui" --> OUT["Réponse"]
    AGG -- "non" --> RET["Recherche ou recherche élargie"]
    RET --> G1["Nouvelle génération ancrée"]
    G1 --> SIG2{"Budget restant ?"}
    SIG2 -- "oui" --> SIG
    SIG2 -- "non" --> ABS["Abstention explicite"]
```
*Figure : pattern générique de recherche conditionnée par la confiance.*

### Déroulement d'une requête

Le déroulement est celui de la figure précédente. Une séquence détaillée n'apporte rien de plus que celles de FLARE et de CRAG.

### Algorithme

```python
# Abstractions supposées :
#   llm(prompt, temperature=0.0, logprobs=False) -> (text, token_probs | None)
#   retrieve(query, k) -> list[str]
#   verifier(question, answer, docs) -> float    probabilité que la réponse soit soutenue
#   similarity(a, b) -> float
def confidence(question, answer, probs, samples, docs):
    s_tok = min(probs) if probs else 1.0
    s_cons = sum(similarity(answer, s) for s in samples) / max(len(samples), 1)
    s_ver = verifier(question, answer, docs) if docs else 0.0
    return 0.3 * s_tok + 0.3 * s_cons + 0.4 * s_ver      # pondération à calibrer

def confidence_rag(question, budget=2, threshold=0.7):
    docs, k = [], 0
    for attempt in range(budget + 1):
        prompt = build_prompt(question, docs)
        answer, probs = llm(prompt, logprobs=True)
        samples = [llm(prompt, temperature=0.8)[0] for _ in range(3)]
        if confidence(question, answer, probs, samples, docs) >= threshold:
            return answer
        k += 5
        docs = retrieve(question, k)                     # élargir la recherche
    return "Je ne sais pas : confiance insuffisante après recherche."
```

### Coût et complexité

- Il dépend des signaux retenus : quasi nul pour les log-probabilités, de n générations supplémentaires pour l'auto-cohérence, d'un appel au modèle juge pour le vérificateur.
- L'implémentation est simple dans un orchestrateur.

### Avantages

- Fonctionne avec n'importe quel modèle, en choisissant les signaux disponibles.
- Fournit naturellement un mécanisme d'abstention.
- Les signaux sont exportables comme métriques de supervision.

### Limites et risques

- Les modèles de langage sont souvent mal calibrés : une confiance élevée ne garantit pas une réponse exacte (source à ajouter).
- Les seuils dépendent du modèle, de la quantification et du domaine.
- L'auto-cohérence multiplie le coût d'inférence.

### Implémentations open source

- Pas de projet de référence. Le pattern se construit avec les primitives des orchestrateurs, comme les graphes LangGraph ou les *query pipelines* LlamaIndex, et avec l'option `logprobs` des serveurs compatibles OpenAI.

### Quand l'utiliser / quand l'éviter

- **Utiliser** comme garde-fou générique peu coûteux, notamment pour décider de l'abstention.
- **Éviter** comme unique mécanisme de qualité sur un domaine critique : le combiner avec un vérificateur ancré sur les sources.

## Chain-of-Note

### Définition

Chain-of-Note (CoN) est une méthode dans laquelle le modèle rédige, **avant de répondre**, une **note de lecture** pour chaque document récupéré. Il y évalue la pertinence du document vis-à-vis de la question, puis répond à partir de ces notes, ou déclare ne pas savoir.

### Origine et publication

Chain-of-Note a été proposé par Yu et al. en 2023 [@yu2023].

### Problème résolu

Les modèles RAG ont deux faiblesses de robustesse :

- **le bruit** : ils se laissent tromper par des documents non pertinents ou trompeurs ;
- **l'inconnu** : quand ni les documents ni leurs connaissances ne contiennent la réponse, ils inventent au lieu de répondre « inconnu ».

### Fonctionnement détaillé

1. Récupérer k documents.
2. Pour chaque document, rédiger une note qui résume ce qu'il apporte à la question.
3. Les auteurs distinguent trois situations types [@yu2023] :
   - un document contient directement la réponse : la réponse est formulée à partir de ce document ;
   - les documents ne répondent pas directement, mais fournissent un contexte utile : le modèle combine ce contexte avec ses connaissances ;
   - les documents ne sont pas pertinents et le modèle ne connaît pas la réponse : il répond « inconnu ».
4. Produire la réponse finale à partir de la chaîne de notes.

Les auteurs entraînent un modèle ouvert sur des notes générées par un LLM propriétaire, afin d'obtenir ce comportement sans dépendre d'un modèle fermé. Le schéma peut aussi être approché par simple *prompting* sur un modèle d'instruction, avec une efficacité qui reste à mesurer localement.

### Architecture

```mermaid
flowchart LR
    Q["Question"] --> RET["Retriever"]
    RET --> D1["Doc 1"]
    RET --> D2["Doc 2"]
    RET --> D3["Doc k"]
    D1 --> N1["Note 1 : pertinence et apport"]
    D2 --> N2["Note 2"]
    D3 --> N3["Note k"]
    N1 --> SYN["Synthèse des notes"]
    N2 --> SYN
    N3 --> SYN
    SYN --> OUT["Réponse ou inconnu"]
```
*Figure : génération de notes de lecture par document dans Chain-of-Note.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant O as Orchestrateur
    participant R as Retriever
    participant L as LLM
    O->>R: search(q)
    R-->>O: documents d1 à dk
    O->>L: question, documents, consigne de notes
    L-->>O: note 1, note 2, note k, puis réponse ou inconnu
    O->>O: extraire la réponse et journaliser les notes
```
*Figure : Chain-of-Note réalisé en un seul appel de génération.*

### Algorithme

```python
# Abstractions supposées :
#   retrieve(query, k) -> list[str]
#   llm(prompt) -> str
PROMPT = """Pour chaque document, écris une note : résume ce qu'il apporte à la question
et indique s'il est pertinent. Ensuite, réponds à la question en t'appuyant sur les notes.
Si aucune note ne permet de répondre, réponds exactement : inconnu.

Question : {q}
{docs}
Notes puis réponse :"""

def chain_of_note(question, k=5):
    docs = retrieve(question, k)
    numbered = "\n".join(f"Document {i + 1} : {d}" for i, d in enumerate(docs))
    out = llm(PROMPT.format(q=question, docs=numbered))
    notes, _, answer = out.rpartition("Réponse :")
    return answer.strip() or "inconnu", notes
```

### Coût et complexité

- **Appels LLM** : un seul, mais la sortie est plus longue d'une note par document, ce qui augmente la latence de décodage proportionnellement à k.
- **Retrieval** : un appel.
- **Entraînement** : optionnel. Il est utilisé par les auteurs, mais pas obligatoire pour une approximation par *prompting*.

### Avantages

- Mécanisme d'abstention explicite (« inconnu »).
- Notes lisibles et journalisables, utiles pour l'audit et le débogage du *retrieval*.
- Fonctionne avec n'importe quel modèle d'instruction, y compris quantifié.

### Limites et risques

- La sortie s'allonge avec k : il faut limiter k ou reranker avant.
- Les petits modèles quantifiés peuvent produire des notes superficielles ou ignorer la consigne d'abstention : à valider sur le jeu de test local.
- Les notes ne sont pas une preuve de fidélité : un modèle peut écrire une note correcte et répondre quand même de façon erronée.

### Implémentations open source

- Le schéma est implémentable par *prompt* dans tout orchestrateur. Pas de bibliothèque de référence dédiée identifiée.

### Quand l'utiliser / quand l'éviter

- **Utiliser** quand les documents récupérés sont souvent bruités et que l'abstention doit être explicite, par exemple pour une base documentaire hétérogène ou un historique de tickets.
- **Éviter** quand k est grand ou que la latence de décodage est critique.

## Comparaison des approches

*Tableau : comparaison des RAG auto-correctifs selon leur déclencheur, leur coût et leurs prérequis.*

| Technique | Déclencheur de recherche | Appels LLM par requête | Entraînement requis ? | Compatible modèle local quantifié ? | Risques principaux |
|---|---|---|---|---|---|
| CRAG | Toujours, puis évaluateur | 1 à 2 | Évaluateur léger | Oui | Seuils mal calibrés |
| Self-RAG | Token Retrieve | Plusieurs par segment | Générateur et critique | Oui, modèle dédié | Modèle figé |
| Adaptive-RAG | Classifieur de complexité | 1 à plusieurs | Classifieur | Oui | Classe A sur corpus privé |
| FLARE | Probabilité des tokens | 1 à 3 par phrase | Non | Oui, avec logprobs | Seuil sensible à la quantification |
| DRAGIN | Entropie et attention | 1 par étape | Non | Difficile | Accès interne au modèle |
| Speculative RAG | Toujours | m petits et m vérifications | Drafter | Oui, si deux modèles tiennent en VRAM | Pas de vérification contre les sources |
| Confidence-based | Signal de confiance | 1 à n | Non | Oui | Mauvaise calibration |
| Chain-of-Note | Toujours | 1, sortie longue | Optionnel | Oui | Notes superficielles |

*Tableau : prérequis techniques côté serveur d'inférence.*

| Technique | Log-probabilités | Attention interne | Deux modèles | API compatible OpenAI suffit |
|---|---|---|---|---|
| CRAG | Non | Non | Évaluateur séparé | Oui |
| Self-RAG | Oui, tokens ciblés | Non | Non | Partiellement |
| Adaptive-RAG | Non | Non | Classifieur séparé | Oui |
| FLARE | Oui | Non | Non | Oui, si `logprobs` |
| DRAGIN | Oui | Oui | Non | Non |
| Speculative RAG | Oui | Non | Oui | Partiellement |
| Confidence-based | Selon le signal | Non | Selon le signal | Oui |
| Chain-of-Note | Non | Non | Non | Oui |

### Recommandation pour la plateforme locale

Pour un serveur local servant des modèles quantifiés interchangeables, l'analyse conduit à la combinaison suivante :

1. **Adaptive-RAG simplifié**, avec un routage B/C seulement, pour éviter les itérations inutiles.
2. **CRAG avec repli local**, et l'abstention comme issue par défaut.
3. **Chain-of-Note par prompt** pour les corpus bruités, activable par collection.
4. **Signaux de confiance** exportés comme métriques : taux d'abstention, taux de décisions *Incorrect*, score moyen de l'évaluateur.

Self-RAG, DRAGIN et Speculative RAG restent des options avancées, à réserver aux déploiements qui acceptent un modèle dédié ou un accès bas niveau au moteur d'inférence.

## Chronologie

```mermaid
timeline
    title RAG auto-correctifs
    2023 : FLARE, recherche active
         : Self-RAG, tokens de réflexion
         : Chain-of-Note, notes de lecture
    2024 : CRAG, évaluateur et actions correctives
         : Adaptive-RAG, routage par complexité
         : DRAGIN, besoins d'information en temps réel
         : Speculative RAG, brouillons et vérification
```
*Figure : chronologie des principales publications sur le RAG auto-correctif.*
