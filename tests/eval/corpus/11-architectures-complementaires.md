# Architectures et techniques complémentaires

Les chapitres précédents décrivent des pipelines où un *retriever* (composant de recherche) sélectionne des passages au moment de la requête, puis un LLM génère une réponse conditionnée par ces passages. Autour de ce noyau gravitent des techniques souvent rangées sous l'étiquette « RAG » par les blogs et les listes de « familles » [@rajacsp-rag20], alors qu'elles relèvent de l'entraînement, de la gestion de mémoire, du cache ou de la gouvernance des données. Ce chapitre les présente avec le même gabarit, en signalant à chaque fois ce qui est de la *retrieval-augmented generation* au sens strict et ce qui ne l'est pas.

## RAG au sens strict et techniques complémentaires

### Critère de démarcation

On retient ici la définition opérationnelle issue de l'article fondateur [@lewis2020] et du survey de référence [@gao2023] :

> Un système est un **RAG au sens strict** si, **au moment de l'inférence**, il interroge une source de connaissances **externe aux poids du modèle**, sélectionne une partie de cette source en fonction de la requête, et **conditionne la génération** sur le résultat de cette sélection.

Trois conditions sont donc nécessaires :

1. **Recherche à l'inférence** : la sélection a lieu pour chaque requête (ou pendant la génération), pas une fois pour toutes à l'entraînement.
2. **Connaissance non paramétrique** : la source peut être modifiée sans réentraîner le modèle.
3. **Conditionnement** : le résultat de la recherche influence effectivement les tokens générés (contexte du prompt, attention croisée, interpolation de distributions…).

### Classement des techniques du chapitre

*Tableau : position des techniques complémentaires par rapport à la définition stricte.*

| Technique | Recherche à l'inférence | Connaissance externe | Nature |
|---|---|---|---|
| RAFT | Oui (à l'usage) | Oui | Entraînement pour le RAG |
| CAG | Non | Préchargée en contexte | Alternative au RAG |
| Fine-tuning + RAG | Oui | Oui + paramétrique | Combinaison |
| REALM, RETRO, Atlas, kNN-LM | Oui | Oui | RAG intégré au modèle |
| Memory-Augmented RAG | Oui | Mémoire écrite par l'agent | Extension |
| Cache sémantique | Partielle | Réponses mémorisées | Pattern d'ingénierie |
| Graph-enhanced RAG | Oui | Graphe | Variante de RAG |
| Federated RAG | Oui | Silos distincts | Variante d'architecture |
| Domain-Specific RAG | Oui | Corpus métier | Spécialisation |

```mermaid
flowchart LR
    Q["Requête"] --> D{"Recherche à l'inférence ?"}
    D -- "non" --> N1["CAG, fine-tuning seul, cache exact"]
    D -- "oui" --> E{"Source modifiable sans réentraîner ?"}
    E -- "non" --> N2["Connaissance paramétrique"]
    E -- "oui" --> F{"Où agit la recherche ?"}
    F -- "prompt" --> R1["RAG classique, RAFT, fédéré, métier"]
    F -- "couches internes" --> R2["RETRO, Atlas, REALM"]
    F -- "distribution de sortie" --> R3["kNN-LM"]
```
*Figure : arbre de décision pour qualifier une technique de RAG au sens strict.*

Ce découpage n'est pas une hiérarchie de valeur : un système de production combine souvent un RAG strict, un cache sémantique et un modèle affiné. Il sert à **raisonner sur les coûts et les risques**, qui diffèrent fortement selon que la connaissance vit dans les poids, dans le cache KV ou dans un index.

## RAFT — Retrieval-Augmented Fine-Tuning

### Définition

RAFT est une recette de **fine-tuning supervisé** qui entraîne un LLM à répondre à partir d'un ensemble de documents récupérés **contenant des distracteurs**, en produisant une réponse argumentée (*chain-of-thought*) qui cite textuellement les passages utiles [@zhang2024]. C'est une technique d'entraînement ; le modèle obtenu est ensuite utilisé dans un pipeline RAG classique.

### Origine et publication

Zhang et al., « RAFT: Adapting Language Model to Domain Specific RAG », 2024 [@zhang2024]. Les auteurs le présentent par analogie avec un examen « à livre ouvert » dans un domaine connu à l'avance.

### Problème résolu

Un modèle généraliste utilisé en RAG souffre de deux défauts : il se laisse distraire par des passages non pertinents remontés par le retriever, et il ne sait pas toujours extraire la phrase décisive d'un document technique. Le fine-tuning classique (sans documents) n'apprend pas à lire un contexte ; le RAG seul n'adapte pas le modèle au domaine. RAFT vise l'intersection : **domaine fixe, retriever imparfait**.

### Fonctionnement détaillé

1. Pour chaque question `Q` du jeu d'entraînement, on dispose d'un ou plusieurs **documents oracles** `D*` (qui contiennent la réponse) et on échantillonne `k` **documents distracteurs** `D_i` du même corpus.
2. Pour une fraction `P` des exemples, le contexte d'entraînement est `D* + D_1..D_k` (ordre mélangé) ; pour la fraction `1 − P`, le contexte ne contient **que des distracteurs**. Ce second cas force le modèle à conserver une connaissance du domaine plutôt qu'à dépendre exclusivement du contexte.
3. La réponse cible est une **chaîne de raisonnement** qui cite les passages pertinents de `D*` entre marqueurs, puis conclut.
4. Le modèle est affiné (fine-tuning complet ou adaptateurs de type LoRA) sur ces triplets `(Q, contexte, réponse CoT)`.
5. À l'inférence, il est branché sur le retriever du domaine comme dans un RAG standard.

### Architecture

```mermaid
flowchart LR
    C["Corpus du domaine"] --> G["Génération des questions"]
    G --> O["Sélection des documents oracles"]
    C --> X["Échantillonnage de distracteurs"]
    O --> M{"Tirage avec probabilité P"}
    X --> M
    M -- "P" --> A["Contexte : oracle + distracteurs"]
    M -- "1 - P" --> B["Contexte : distracteurs seuls"]
    A --> T["Réponse CoT avec citations"]
    B --> T
    T --> F["Fine-tuning du LLM"]
    F --> R["Modèle RAFT dans un pipeline RAG"]
```
*Figure : construction du jeu d'entraînement RAFT et intégration dans un pipeline RAG.*

### Déroulement d'une requête

À l'inférence, le déroulement est identique à celui d'un RAG naïf : recherche des top-k passages, construction du prompt, génération. Seul le comportement du générateur change : il cite, ignore les distracteurs et peut répondre avec sa connaissance du domaine si le contexte est vide de signal.

### Algorithme

```python
# Abstractions : sample(corpus, k), shuffle(list), teacher_llm(prompt) -> str,
# finetune(model, dataset) -> model
def build_raft_dataset(questions, corpus, k=4, p_oracle=0.8):
    dataset = []
    for q in questions:
        oracle = q.oracle_docs                      # documents contenant la réponse
        distractors = sample(corpus.excluding(oracle), k)
        if random() < p_oracle:
            context = shuffle(oracle + distractors)
        else:
            context = shuffle(distractors)          # pas d'oracle : connaissance du domaine
        # Réponse cible : raisonnement citant les passages, rédigé par un modèle enseignant
        target = teacher_llm(
            f"Question : {q.text}\nDocuments : {context}\n"
            "Raisonne étape par étape, cite les phrases utiles entre ##begin_quote## "
            "et ##end_quote##, puis donne la réponse finale.")
        dataset.append({"question": q.text, "context": context, "answer": target})
    return dataset

model = finetune(base_model, build_raft_dataset(questions, corpus))
```

Les valeurs `k = 4` et `p_oracle = 0.8` sont des valeurs d'illustration, à régler sur le domaine.

### Coût et complexité

- **Hors ligne** : génération des réponses CoT (un appel au modèle enseignant par exemple), puis un fine-tuning (GPU, heures à jours selon la taille).
- **En ligne** : identique à un RAG classique (un appel retriever, un appel LLM) ; les réponses CoT sont plus longues, donc la latence de génération augmente.
- **Maintenance** : le modèle est lié au domaine ; un changement profond de corpus peut demander un nouvel entraînement, alors que de simples mises à jour de documents n'en demandent pas.

### Avantages

- Robustesse aux distracteurs, défaut majeur des retrievers réels.
- Réponses traçables grâce aux citations textuelles.
- Compatible avec n'importe quel retriever existant.

### Limites et risques

- Exige des paires question/oracle, souvent générées synthétiquement, avec risque de biais du modèle enseignant.
- Spécialise le modèle : régression possible hors domaine.
- Les citations produites ne sont pas garanties exactes ; il faut les vérifier contre le contexte en post-traitement.

### Implémentations open source

Le code de référence des auteurs (dépôt Gorilla de l'université de Berkeley) ; des recettes équivalentes sont reproductibles avec les outils de fine-tuning usuels (TRL, Axolotl, Unsloth, LLaMA-Factory).

### Quand l'utiliser / quand l'éviter

À utiliser quand le domaine est stable, que l'on dispose de GPU d'entraînement et que l'analyse des erreurs montre un générateur trompé par les distracteurs. À éviter quand le problème vient du **rappel** du retriever (RAFT n'invente pas le document manquant) ou quand le corpus change de nature fréquemment.

## CAG — Cache-Augmented Generation

### Définition

La *Cache-Augmented Generation* remplace la recherche par le **préchargement de toute la base de connaissances** dans la fenêtre de contexte d'un modèle à long contexte, avec **précalcul du KV cache** (les tenseurs clés/valeurs de l'attention) réutilisé à chaque requête [@chan2024]. Ce n'est **pas** un RAG au sens strict : il n'y a aucune sélection dépendant de la requête.

### Origine et publication

Chan et al., « Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks », 2024 [@chan2024]. L'idée prolonge les travaux comparant RAG et contexte long [@xu2023b].

### Problème résolu

Le RAG introduit une latence de recherche, des erreurs de sélection (document pertinent non remonté) et une complexité d'exploitation (index, embeddings, reranker). Pour une base **petite et stable** qui tient dans la fenêtre de contexte, ces coûts peuvent être évités.

### Fonctionnement détaillé

1. **Préchargement** : concaténer les documents `D` en un préfixe `P`.
2. **Précalcul** : exécuter une passe *prefill* sur `P` et conserver le KV cache `C_P` (en mémoire GPU, en RAM ou sur disque).
3. **Inférence** : pour chaque requête `q`, charger `C_P`, ajouter les tokens de `q`, générer.
4. **Réinitialisation** : tronquer le cache à la longueur de `P` pour supprimer les tokens de la requête et de la réponse, sans recalculer le préfixe.

**Mémoire du KV cache.** Pour un transformeur décodeur, la taille du cache par token vaut :

```text
octets_par_token = 2 × n_couches × n_têtes_kv × dim_tête × octets_par_élément
                   ^ clés et valeurs
taille_cache     = octets_par_token × n_tokens × n_séquences_simultanées
```

Exemple purement illustratif (configuration hypothétique) : 32 couches, 8 têtes KV (*grouped-query attention*), dimension de tête 128, précision 16 bits (2 octets) donne 2 × 32 × 8 × 128 × 2 = 131 072 octets, soit 128 Kio par token. Un préfixe de 100 000 tokens occupe alors environ 12,2 Gio **par séquence** si le cache n'est pas partagé. Les moteurs qui partagent les préfixes entre requêtes (PagedAttention [@kwon2023], RadixAttention dans SGLang [@zheng2023]) évitent de dupliquer ce préfixe.

### Architecture

```mermaid
flowchart LR
    D["Base de connaissances complète"] --> P["Prefill unique"]
    P --> K[("KV cache du préfixe")]
    Q["Requête utilisateur"] --> G["Décodage"]
    K --> G
    G --> R["Réponse"]
    G --> T["Troncature du cache à la longueur du préfixe"]
    T --> K
```
*Figure : CAG, un prefill unique puis la réutilisation du KV cache pour chaque requête.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant S as Serveur d'inférence
    participant K as Stockage du KV cache
    Note over S,K: Phase hors ligne
    S->>S: prefill de la base complète
    S->>K: sauvegarde du cache
    Note over U,K: Phase en ligne
    U->>S: question
    S->>K: chargement ou réutilisation du préfixe
    S->>S: prefill des seuls tokens de la question
    S->>U: réponse générée
    S->>S: troncature du cache
```
*Figure : séquence d'une requête CAG, sans aucun appel à un retriever.*

### Algorithme

```python
# Abstractions : llm.prefill(tokens) -> kv, llm.generate(kv, tokens) -> (text, kv),
# kv.truncate(n), tokenize(text)
def build_cache(documents):
    prefix = tokenize("\n\n".join(documents))
    kv = llm.prefill(prefix)
    return kv, len(prefix)

def answer(kv, prefix_len, question):
    text, kv = llm.generate(kv, tokenize(question))
    kv.truncate(prefix_len)          # retour à l'état « base chargée »
    return text
```

### Coût et complexité

- **Appels** : zéro appel au retriever, un appel LLM par requête.
- **Calcul** : un prefill coûteux (quadratique en longueur pour l'attention) payé une fois ; ensuite, chaque requête paie le décodage avec une attention sur tout le préfixe, plus cher qu'un prompt RAG court.
- **Mémoire** : dominée par le KV cache (formule ci-dessus) ; c'est le principal facteur limitant sur un GPU local.
- **Stockage** : sérialiser un cache peut représenter plusieurs gigaoctets par base.

### Avantages

- Aucune erreur de sélection : tout le corpus est visible.
- Architecture simple (pas d'index, pas d'embeddings).
- Latence faible après préchauffage si le cache reste résident.

### Limites et risques

- **Taille** : borné par la fenêtre de contexte et par la mémoire du KV cache.
- **Fraîcheur** : toute modification du corpus impose de recalculer le prefill (au moins à partir du premier document modifié).
- **Qualité en contexte long** : les modèles exploitent mal l'information placée au milieu d'un long contexte [@liu2023].
- **Contrôle d'accès** : un cache unique expose tout le corpus à chaque utilisateur ; il faut un cache par périmètre de droits.
- **Citations** : sans unité de recherche, la traçabilité des sources doit être demandée au modèle et vérifiée.

### Implémentations open source

Le code des auteurs ; les mécanismes de *prefix caching* de vLLM, SGLang et llama.cpp (sauvegarde et rechargement d'état de slot) suffisent à reproduire le pattern.

### Quand l'utiliser / quand l'éviter

À utiliser pour un corpus de quelques documents de référence (manuel, politique interne, spécification) stable et consulté intensivement. À éviter pour un dépôt de code, une base documentaire qui évolue chaque jour ou un corpus soumis à des droits d'accès différenciés.

## Fine-tuning et RAG

### Définition

Combinaison d'un modèle **affiné sur le domaine** (connaissance paramétrique, style, format) et d'un **RAG** (connaissance non paramétrique, fraîche et citée). La question sous-jacente est celle de l'**injection de connaissances** : faut-il apprendre des faits dans les poids ou les fournir dans le contexte ?

### Origine et publication

Ovadia et al., « Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs », 2023 [@ovadia2023]. Il n'existe pas de publication fondatrice de la combinaison elle-même : c'est une pratique d'ingénierie, dont RAFT est une variante formalisée.

### Problème résolu

Choisir où placer la connaissance. Les auteurs rapportent que, dans leurs expériences, le RAG surpasse de façon constante le fine-tuning non supervisé, aussi bien pour des connaissances déjà vues à l'entraînement que pour des connaissances nouvelles, et que les LLM apprennent difficilement de nouveaux faits par fine-tuning non supervisé ; exposer le modèle à de nombreuses reformulations d'un même fait aide [@ovadia2023].

### Fonctionnement détaillé

1. **Fine-tuning de forme** : apprendre le format de sortie, le jargon, les conventions de citation, le refus hors périmètre.
2. **RAG pour les faits** : tout fait susceptible de changer ou devant être cité reste dans l'index.
3. **Optionnel** : affiner le retriever (embeddings du domaine) et le reranker sur des paires du domaine.
4. **Évaluation séparée** : mesurer le retrieval (rappel@k) et la génération (fidélité au contexte) indépendamment [@es2023].

### Architecture

```mermaid
flowchart LR
    subgraph OFF ["Hors ligne"]
        DS["Exemples du domaine"] --> FT["Fine-tuning ou LoRA"]
        CO["Corpus"] --> IX["Indexation"]
    end
    FT --> M["Modèle adapté"]
    IX --> I[("Index")]
    Q["Requête"] --> R["Retriever"]
    I --> R
    R --> M
    M --> A["Réponse citée"]
```
*Figure : répartition des rôles entre fine-tuning (forme) et RAG (faits).*

### Déroulement d'une requête

Identique à un RAG avancé ; la différence porte sur le comportement du générateur. Un diagramme de séquence n'apporterait rien de spécifique.

### Algorithme

```python
# Abstractions : retrieve(q, k), adapted_llm(prompt), verify_citations(answer, ctx)
def answer(question):
    ctx = retrieve(question, k=8)
    out = adapted_llm(build_prompt(question, ctx))   # modèle affiné : format et refus
    return verify_citations(out, ctx)
```

### Coût et complexité

Coût d'entraînement ponctuel (GPU) plus coût d'exploitation du RAG. Un adaptateur LoRA se charge à chaud dans la plupart des moteurs d'inférence et n'impose pas un second modèle complet.

### Avantages

- Connaissance fraîche et traçable par le RAG, comportement maîtrisé par le fine-tuning.
- Permet d'utiliser un modèle plus petit pour une qualité de format équivalente.

### Limites et risques

- Le fine-tuning peut dégrader des capacités générales ou la sécurité du modèle.
- Les faits appris dans les poids ne sont pas citables et vieillissent.
- Double chaîne de MLOps (versions de modèles et versions d'index).

### Implémentations open source

TRL, PEFT, Axolotl, Unsloth, LLaMA-Factory pour l'entraînement ; Sentence-Transformers [@reimers2019] pour affiner les embeddings.

### Quand l'utiliser / quand l'éviter

À utiliser quand le RAG fournit le bon contexte mais que le modèle répond dans un mauvais format ou ignore les conventions métier. À éviter comme moyen d'« apprendre la documentation » au modèle : c'est le rôle de l'index.

## Modèles de langage augmentés par la recherche entraînés de bout en bout

### Définition

Famille de modèles où le retriever fait partie de l'architecture et participe à l'**entraînement** (pré-entraînement ou fine-tuning conjoint). C'est le « côté pré-entraînement » du RAG : la recherche est un mécanisme interne du modèle, et non une étape d'orchestration autour d'un LLM figé.

### Origine et publication

- **REALM** (Guu et al., 2020) : pré-entraînement par modèle de langage masqué avec un retriever latent appris conjointement [@guu2020], dans la lignée d'ORQA [@lee2019].
- **RAG** (Lewis et al., 2020) : retriever DPR [@karpukhin2020] et générateur seq2seq affinés ensemble [@lewis2020].
- **kNN-LM** (Khandelwal et al., 2019) : interpolation de la distribution du LM avec une distribution issue des plus proches voisins dans une base de contextes [@khandelwal2019].
- **RETRO** (Borgeaud et al., 2021) : attention croisée par chunks sur des voisins récupérés dans une base de très grande taille [@borgeaud2021].
- **Atlas** (Izacard et al., 2022) : retriever dense et lecteur Fusion-in-Decoder [@izacard2020] entraînés conjointement, orientés apprentissage *few-shot* [@izacard2022].

### Problème résolu

Découpler la **connaissance** (dans un index) de la **compétence linguistique** (dans les poids) dès l'entraînement, pour obtenir des modèles plus petits à connaissance égale et une connaissance remplaçable sans réentraînement complet.

### Fonctionnement détaillé

1. **REALM** : pour un texte masqué `x`, le retriever calcule `p(z|x)` sur les documents `z` par produit scalaire d'embeddings ; le modèle prédit les tokens masqués selon `p(y|x) = Σ_z p(y|x,z)·p(z|x)`. Le gradient traverse le retriever ; l'index des documents est rafraîchi de façon asynchrone, car les embeddings changent pendant l'entraînement [@guu2020].
2. **kNN-LM** : on stocke des paires (représentation du contexte → token suivant) pour tout un corpus. À l'inférence, `p(y|x) = λ·p_kNN(y|x) + (1 − λ)·p_LM(y|x)`, où `p_kNN` agrège les voisins selon leur distance [@khandelwal2019]. Aucun réentraînement du LM n'est requis ; la base est cependant très volumineuse (une entrée par token).
3. **RETRO** : l'entrée est découpée en chunks ; pour chaque chunk, les voisins sont récupérés avec un encodeur figé, et des couches d'**attention croisée par chunks** intègrent ces voisins dans le décodeur [@borgeaud2021].
4. **Atlas** : retriever dense et lecteur FiD, où chaque passage est encodé séparément avec la question puis fusionné dans le décodeur ; les auteurs étudient plusieurs objectifs d'entraînement conjoint du retriever [@izacard2022].

### Architecture

```mermaid
flowchart TB
    X["Entrée"] --> E["Encodeur de requête"]
    E --> S["Recherche MIPS dans l'index"]
    I[("Index de documents ou de contextes")] --> S
    S --> Z["Voisins récupérés"]
    Z --> F{"Point d'intégration"}
    F -- "contexte d'entrée" --> A1["REALM, RAG, Atlas"]
    F -- "attention croisée par chunks" --> A2["RETRO"]
    F -- "interpolation des distributions" --> A3["kNN-LM"]
    A1 --> Y["Prédiction"]
    A2 --> Y
    A3 --> Y
    Y -. "gradient si entraînement conjoint" .-> E
```
*Figure : trois points d'intégration de la recherche dans un modèle de langage.*

### Déroulement d'une requête

Pour l'utilisateur final, la requête ressemble à celle d'un RAG : encodage, recherche, génération. La différence est interne : la recherche peut être répétée **à chaque chunk** (RETRO) ou **à chaque token** (kNN-LM), ce qui multiplie les accès à l'index.

### Algorithme

```python
# Abstractions : encode(text) -> vecteur, index.search(vec, k) -> [(dist, token)],
# lm(context) -> distribution sur le vocabulaire, softmax, normalize
def knn_lm_next_token_dist(context, lam=0.25, k=1024, temperature=1.0):
    h = encode(context)                          # représentation du contexte
    neighbours = index.search(h, k)              # paires (distance, token suivant)
    p_knn = normalize({tok: sum(softmax_weight(-d / temperature)
                                for d, t in neighbours if t == tok)
                       for _, tok in neighbours})
    p_lm = lm(context)
    return {y: lam * p_knn.get(y, 0.0) + (1 - lam) * p_lm[y] for y in p_lm}
```

Les valeurs de `lam`, `k` et `temperature` sont illustratives.

### Coût et complexité

- **Entraînement** : très coûteux (REALM, RETRO, Atlas), avec rafraîchissement d'index pendant l'apprentissage.
- **Inférence** : kNN-LM interroge l'index à chaque token ; RETRO à chaque chunk.
- **Stockage** : l'index peut dépasser largement la taille du modèle, en particulier pour kNN-LM.

### Avantages

- Connaissance remplaçable (échange d'index) sans réentraînement complet.
- Base théorique claire : recherche et génération optimisées pour le même objectif.

### Limites et risques

- Peu de modèles de ce type sont distribués prêts à l'emploi ; l'écosystème s'est concentré sur des LLM génériques utilisés avec un RAG externe.
- Couplage fort entre encodeur et index : changer d'encodeur impose de réindexer.
- Impossible à greffer sur un modèle local déjà distribué sans entraînement.

### Implémentations open source

Les dépôts de recherche des auteurs (Atlas, kNN-LM), des réimplémentations communautaires de RETRO, les classes RAG de la bibliothèque Transformers, et Faiss [@douze2024] pour la recherche de voisins.

### Quand l'utiliser / quand l'éviter

Sujet de recherche ou de pré-entraînement maison. Pour une plateforme locale fondée sur des modèles ouverts existants, il faut les connaître pour comprendre l'histoire du RAG, mais un RAG d'orchestration est le choix pragmatique.

## Memory-Augmented RAG

### Définition

Extension du RAG où le système **écrit** dans sa propre source de connaissances : historique de conversation, faits sur l'utilisateur, résultats intermédiaires, résumés. On distingue :

- la **mémoire épisodique** : événements datés (« le 3, l'utilisateur a demandé X ») ;
- la **mémoire sémantique** : faits consolidés et généralisés (« l'utilisateur travaille sur le noyau ») ;
- la **mémoire de travail** : le contexte courant du modèle.

### Origine et publication

- **MemGPT** (Packer et al., 2023) transpose la hiérarchie mémoire d'un système d'exploitation au LLM : un contexte principal limité et des stockages externes, gérés par appels de fonctions émis par le modèle lui-même [@packer2023].
- **MemoRAG** (Qian et al., 2024) construit une **mémoire globale** compressée de la base, avec un modèle léger à long contexte, qui produit des indices de réponse servant à guider la recherche ; un modèle plus puissant génère ensuite la réponse [@qian2024].
- **HippoRAG** s'inspire de la mémoire hippocampique pour indexer la connaissance sous forme de graphe [@gutierrez2024].

La mémoire utilisateur à long terme des assistants grand public relève davantage du produit que d'une publication fondatrice unique.

### Problème résolu

Une fenêtre de contexte finie ne permet pas de conserver une conversation longue ni des préférences durables ; un RAG statique ignore ce que l'utilisateur a dit la veille. Pour des questions globales ou implicites (« quel est le fil conducteur de ce rapport ? »), une requête littérale ne permet pas non plus de trouver les bons passages.

### Fonctionnement détaillé

1. **Écriture** : après chaque échange, un extracteur (LLM ou règles) produit des souvenirs candidats, puis les déduplique, les horodate et les rattache à un utilisateur.
2. **Consolidation** : des souvenirs épisodiques répétés sont résumés en faits sémantiques ; les faits contredits sont invalidés.
3. **Lecture** : à chaque requête, recherche hybride dans la mémoire (similarité, récence, importance) en plus de la recherche documentaire.
4. **Pagination** (MemGPT) : quand le contexte approche de la limite, le modèle déplace des éléments vers le stockage externe et peut les rappeler plus tard par un appel de fonction.
5. **Indices globaux** (MemoRAG) : la mémoire globale génère des « clues », c'est-à-dire des brouillons ou des sous-questions, utilisés comme requêtes de recherche.

### Architecture

```mermaid
flowchart LR
    U["Utilisateur"] --> A["Agent LLM"]
    A --> WM["Mémoire de travail : contexte"]
    A <--> EP[("Mémoire épisodique")]
    A <--> SE[("Mémoire sémantique")]
    A --> R["Retriever documentaire"]
    R --> DOC[("Index des documents")]
    EP --> C["Consolidation périodique"]
    C --> SE
```
*Figure : mémoire épisodique, sémantique et documentaire autour d'un agent.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant A as Agent
    participant M as Mémoire
    participant R as Retriever
    U->>A: question
    A->>M: recherche des souvenirs pertinents
    M-->>A: faits et épisodes récents
    A->>R: requête enrichie par la mémoire
    R-->>A: passages
    A->>U: réponse
    A->>M: écriture des nouveaux souvenirs
```
*Figure : lecture puis écriture de la mémoire autour d'une recherche documentaire.*

### Algorithme

```python
# Abstractions : memory.search(q, user, k), memory.write(item), retrieve(q, k),
# llm(prompt), extract_memories(dialogue) -> list, now()
def turn(user, question, history):
    mems = memory.search(question, user=user, k=5)       # score = sim + récence + importance
    query = llm(f"Réécris la question avec ce contexte : {mems}\nQ : {question}")
    docs = retrieve(query, k=8)
    answer = llm(build_prompt(question, docs, mems, history[-6:]))
    for m in extract_memories(history + [question, answer]):
        memory.write({**m, "user": user, "ts": now()})   # épisodique, horodaté
    return answer
```

### Coût et complexité

Un ou deux appels LLM supplémentaires par tour (réécriture, extraction), une recherche supplémentaire dans la mémoire, un stockage qui croît avec l'usage, et des tâches périodiques de consolidation.

### Avantages

- Personnalisation et continuité entre sessions.
- Meilleure gestion des questions implicites ou globales (cas de MemoRAG).

### Limites et risques

- **Vie privée** : la mémoire est une donnée personnelle ; elle exige droit d'effacement, chiffrement et cloisonnement par utilisateur.
- **Empoisonnement** : un contenu malveillant peut s'inscrire en mémoire et influencer les sessions futures.
- **Dérive** : des faits faux consolidés deviennent persistants ; il faut des dates et une possibilité de révision.

### Implémentations open source

Letta (successeur de MemGPT), le dépôt MemoRAG, Mem0, Zep/Graphiti, ainsi que les modules mémoire de LangGraph et LlamaIndex.

### Quand l'utiliser / quand l'éviter

À utiliser pour des assistants personnels ou d'équipe utilisés sur la durée. À éviter, ou à désactiver par défaut, pour un service multi-utilisateur sans gouvernance des données personnelles.

## Cache-Augmented RAG et cache sémantique

### Définition

Pattern d'ingénierie qui **mémorise des résultats** (réponses finales, résultats de recherche, embeddings de requêtes, KV cache de préfixes) et les réutilise lorsqu'une nouvelle requête est **identique ou sémantiquement proche** d'une requête déjà traitée. À ne pas confondre avec la CAG [@chan2024], qui précharge un corpus.

### Origine et publication

**Aucune publication fondatrice identifiée** : il s'agit d'un pattern d'ingénierie issu des passerelles LLM et des bibliothèques de cache. Le cache de préfixes côté moteur repose en revanche sur des travaux publiés [@kwon2023; @zheng2023].

### Problème résolu

Les requêtes réelles sont redondantes (FAQ, questions répétées par une équipe). Recalculer embeddings, recherche, reranking et génération pour chaque reformulation gaspille du GPU et ajoute de la latence.

### Fonctionnement détaillé

Quatre niveaux de cache, du plus sûr au plus risqué :

1. **Cache d'embeddings** : clé = hash(modèle, texte) → vecteur. Sans risque sémantique.
2. **Cache de préfixe KV** : prompt système et contexte récurrent partagés par le moteur d'inférence.
3. **Cache de retrieval** : clé = hash(requête normalisée, filtres, version de l'index) → liste de chunks.
4. **Cache sémantique de réponses** : on calcule l'embedding de la requête ; si un voisin dépasse un seuil de similarité `τ` **et** partage le même périmètre (utilisateur, droits, collection, version de l'index), on renvoie la réponse mémorisée.

L'invalidation se fait par **version d'index** : toute réindexation d'une collection incrémente sa version, ce qui rend les entrées dépendantes obsolètes.

### Architecture

```mermaid
flowchart LR
    Q["Requête"] --> N["Normalisation et embedding"]
    N --> C{"Voisin au-delà du seuil τ, même périmètre et même version ?"}
    C -- "oui" --> H["Réponse en cache"]
    C -- "non" --> RC{"Résultat de retrieval en cache ?"}
    RC -- "oui" --> G["Génération"]
    RC -- "non" --> R["Retrieval et reranking"]
    R --> G
    G --> W["Écriture dans les caches"]
    W --> A["Réponse"]
    H --> A
```
*Figure : cache sémantique à deux niveaux devant un pipeline RAG.*

### Déroulement d'une requête

La séquence se réduit à deux chemins : « hit », où l'on répond en quelques millisecondes sans appel au LLM, et « miss », qui suit le pipeline complet puis écrit dans le cache. Le diagramme d'architecture ci-dessus suffit à la décrire.

### Algorithme

```python
# Abstractions : embed(text), cache.nearest(vec, scope) -> (entry, sim) | None,
# cache.put(...), rag_pipeline(q) -> (answer, sources), index_version(collection)
def cached_answer(question, user_scope, collection, tau=0.95):
    scope = (user_scope, collection, index_version(collection))
    vec = embed(normalize(question))
    hit = cache.nearest(vec, scope=scope)
    if hit and hit.sim >= tau:
        return hit.entry.answer, hit.entry.sources
    answer, sources = rag_pipeline(question)
    cache.put(vec, scope=scope, answer=answer, sources=sources, ttl=86400)
    return answer, sources
```

Le seuil `tau` et la durée de vie (`ttl`) sont illustratifs ; ils se calibrent sur un jeu de paires de requêtes annotées « équivalentes » ou « différentes ».

### Coût et complexité

Un embedding et une recherche de plus proche voisin par requête ; gain important en cas de hit. Le stockage reste modeste (vecteurs et textes de réponse).

### Avantages

- Réduction de la latence et de la charge GPU.
- Stabilité des réponses à des questions répétées.

### Limites et risques

- **Faux positifs** : deux questions proches en embedding peuvent différer sur un détail décisif (« version 5 » contre « version 6 », négation).
- **Fuite entre utilisateurs** si le périmètre de droits n'entre pas dans la clé.
- **Obsolescence** si l'invalidation par version d'index est oubliée.

### Implémentations open source

GPTCache, les caches sémantiques des passerelles LLM (LiteLLM), RedisVL ; le *prefix caching* de vLLM, SGLang et llama.cpp pour le niveau KV.

### Quand l'utiliser / quand l'éviter

Utile pour un trafic répétitif (support, FAQ). Pour le code ou des données sensibles, se limiter aux caches d'embeddings, de préfixe et de retrieval, et n'activer le cache de réponses qu'avec un seuil strict et un périmètre complet.

## Graph-enhanced RAG

### Définition

Famille de RAG où la connaissance est structurée en **graphe** (entités, relations, communautés) et où la recherche exploite cette structure (parcours, sous-graphes, résumés de communautés). Elle est traitée en détail dans le chapitre consacré au GraphRAG.

### Origine et publication

Survey de référence [@peng2024] ; travaux représentatifs : GraphRAG [@edge2024], LightRAG [@guo2024], HippoRAG [@gutierrez2024], G-Retriever [@he2024], Think-on-Graph [@sun2023b].

### Problème résolu

Questions relationnelles, *multi-hop* ou globales (« quels thèmes traversent le corpus ? ») mal servies par des chunks isolés.

### Fonctionnement détaillé

1. Extraction d'entités et de relations, par LLM ou par analyse statique pour le code.
2. Construction du graphe, détection de communautés, résumés.
3. Recherche locale (voisinage d'entités) ou globale (résumés de communautés).

### Architecture

```mermaid
flowchart LR
    D["Documents"] --> X["Extraction d'entités et de relations"]
    X --> G[("Graphe")]
    Q["Requête"] --> L["Entités de la requête"]
    L --> G
    G --> S["Sous-graphe et résumés"]
    S --> M["LLM"]
```
*Figure : schéma minimal d'un Graph-enhanced RAG.*

### Déroulement d'une requête

Voir le chapitre consacré au GraphRAG.

### Algorithme

```python
# Abstractions : link_entities(q), graph.neighbourhood(nodes, hops), summarize, llm
def graph_rag(question):
    seeds = link_entities(question)
    sub = graph.neighbourhood(seeds, hops=2)
    return llm(build_prompt(question, summarize(sub)))
```

### Coût et complexité

Indexation coûteuse lorsque l'extraction passe par un LLM ; requêtes globales coûteuses ; la variante LazyGraphRAG reporte une partie du coût à la requête [@microsoft2024lazygraphrag].

### Avantages

Raisonnement relationnel et vue d'ensemble du corpus.

### Limites et risques

Qualité dépendante de l'extraction ; maintenance incrémentale du graphe délicate.

### Implémentations open source

Microsoft GraphRAG, LightRAG, HippoRAG, Neo4j GraphRAG ; pour le code, Joern (graphe de propriétés de code) traité au chapitre suivant.

### Quand l'utiliser / quand l'éviter

À utiliser quand les questions portent sur des relations ; à éviter pour des recherches factuelles ponctuelles.

## Federated RAG

### Définition

Architecture où la recherche est **répartie sur plusieurs silos de données gouvernés séparément** (départements, filiales, partenaires, sites géographiques) : la requête est diffusée (*fan-out*) vers des retrievers locaux qui appliquent leurs propres droits et ne renvoient que des résultats autorisés, puis un orchestrateur fusionne les résultats.

### Origine et publication

Le terme est employé dans les typologies de blogs et de survols ; aucune publication de la bibliographie de ce document ne le fonde (source à ajouter). La recherche fédérée (*federated search*) est une notion ancienne de la recherche d'information, mais sa référence n'est pas non plus disponible ici (source à ajouter).

### Problème résolu

Centraliser tous les documents dans un index unique est parfois interdit (souveraineté, secret industriel, réglementation sur les données de santé ou personnelles) ou peu pratique (volumes, fraîcheur). Le Federated RAG laisse les données là où elles sont.

### Fonctionnement détaillé

1. **Routage** : l'orchestrateur choisit les silos pertinents (métadonnées de catalogue, classifieur, ou diffusion à tous).
2. **Fan-out** : requêtes parallèles avec délai maximal par silo ; l'identité de l'appelant est propagée (jeton délégué) pour que chaque silo applique ses ACL.
3. **Recherche locale** : chaque silo utilise son propre retriever (BM25, dense, hybride) et renvoie top-k, scores et métadonnées, éventuellement des extraits plutôt que des documents complets.
4. **Fusion** : les scores de silos hétérogènes ne sont pas comparables ; on utilise une fusion par rangs comme RRF [@cormack2009], puis un **reranker central** sur les extraits.
5. **Génération** centrale, ou locale dans chaque silo si même les extraits ne doivent pas sortir (on ne fédère alors que des réponses partielles).
6. **Traçabilité** : chaque citation porte l'identifiant du silo.

### Architecture

```mermaid
flowchart TB
    U["Utilisateur authentifié"] --> O["Orchestrateur"]
    O --> RT["Routage des silos"]
    RT --> S1["Silo A : retriever local et ACL"]
    RT --> S2["Silo B : retriever local et ACL"]
    RT --> S3["Silo C : retriever local et ACL"]
    S1 --> F["Fusion RRF"]
    S2 --> F
    S3 --> F
    F --> RR["Reranker central"]
    RR --> G["LLM"]
    G --> U
```
*Figure : Federated RAG, avec fan-out vers des silos gouvernés et fusion par rangs.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant A as Silo A
    participant B as Silo B
    participant L as LLM
    U->>O: question et jeton d'identité
    par Fan-out
        O->>A: requête et jeton délégué
        A-->>O: top-k autorisés
    and
        O->>B: requête et jeton délégué
        B-->>O: top-k autorisés ou délai dépassé
    end
    O->>O: fusion RRF et reranking
    O->>L: prompt avec extraits étiquetés par silo
    L-->>O: réponse
    O->>U: réponse citée avec silo et document
```
*Figure : requête fédérée avec appels parallèles et tolérance aux silos lents.*

### Algorithme

```python
# Abstractions : route(q) -> [silo], silo.search(q, token, k, timeout) -> [hit],
# rrf(rankings, k), rerank(q, hits), llm(prompt), delegate(token, silo)
async def federated_answer(question, user_token, k=10, timeout=2.0):
    silos = route(question)
    results = await gather_with_timeout(
        [s.search(question, delegate(user_token, s), k, timeout) for s in silos])
    rankings = [r for r in results if r is not None]          # silos en échec ignorés
    fused = rrf(rankings, k=60)
    top = rerank(question, fused)[:8]
    answer = llm(build_prompt(question, top))                 # chaque extrait porte son silo
    return answer, [(h.silo, h.doc_id, h.span) for h in top]
```

### Coût et complexité

La latence est celle du silo le plus lent admis (d'où le délai maximal), plus le reranking central. Le coût réseau est proportionnel au nombre de silos interrogés. Aucun index central n'est nécessaire.

### Avantages

- Respect de la souveraineté et des droits propres à chaque silo.
- Fraîcheur : chaque silo indexe à son rythme.

### Limites et risques

- Qualité hétérogène des retrievers locaux ; scores non comparables.
- Fuite par inférence : même des extraits peuvent révéler des informations ; l'orchestrateur doit être de confiance ou la génération doit rester locale.
- Exploitation complexe (contrats d'interface, supervision, délais).

### Implémentations open source

Aucun projet de référence établi n'est retenu ici ; le pattern se construit avec un orchestrateur maison et des serveurs MCP (un serveur par silo) [@anthropic2024mcp], ce qui correspond à l'architecture de cette plateforme.

### Quand l'utiliser / quand l'éviter

À utiliser quand la centralisation est interdite ou trop coûteuse. À éviter si un index central avec filtrage par ACL est acceptable : c'est plus simple et généralement de meilleure qualité.

## Domain-Specific RAG

### Définition

RAG dont chaque composant est adapté à un **domaine** : corpus, découpage, embeddings, vocabulaire, reranker, prompt et évaluation. Médical, juridique, industriel et code logiciel (chapitre suivant) en sont les exemples typiques.

### Origine et publication

Pas de publication fondatrice unique. Pour le médical, Xiong et al. proposent un benchmark (MIRAGE) et une boîte à outils (MedRAG) qui comparent systématiquement corpus, retrievers et LLM dans ce domaine [@xiong2024]. RAFT [@zhang2024] traite l'adaptation du générateur.

### Problème résolu

Les embeddings et les retrievers généralistes connaissent mal le jargon (abréviations médicales, références d'articles de loi, codes de pièces industrielles), et les questions de ces domaines exigent une traçabilité forte.

### Fonctionnement détaillé

1. **Corpus de référence** : sources faisant autorité, versionnées et datées (pour le juridique, la version en vigueur à une date donnée).
2. **Découpage selon la structure du domaine** : article/alinéa en juridique, section de notice en médical, nomenclature en industriel.
3. **Vocabulaire** : expansion par thésaurus ou ontologie, normalisation des abréviations, recherche lexicale renforcée sur les codes et identifiants.
4. **Embeddings du domaine** : modèle spécialisé ou affiné ; évaluation sur un jeu du domaine plutôt que sur un benchmark générique [@muennighoff2022; @thakur2021].
5. **Combinaison de corpus et de retrievers** : Xiong et al. étudient l'effet de la combinaison de plusieurs corpus et retrievers sur leur benchmark médical [@xiong2024].
6. **Garde-fous** : refus hors périmètre, avertissements, citation obligatoire.

### Architecture

```mermaid
flowchart LR
    Q["Question métier"] --> V["Normalisation du vocabulaire"]
    V --> H["Recherche hybride"]
    T[("Thésaurus ou ontologie")] --> V
    C1[("Corpus de référence")] --> H
    C2[("Corpus secondaire")] --> H
    H --> R["Reranker du domaine"]
    R --> G["LLM et prompt métier"]
    G --> GF["Garde-fous et citations"]
```
*Figure : composants adaptés au domaine dans un pipeline RAG.*

### Déroulement d'une requête

Identique à un RAG avancé, avec une étape de normalisation du vocabulaire avant la recherche et une validation de conformité après la génération.

### Algorithme

```python
# Abstractions : expand(q, thesaurus), hybrid_search(q, corpora, k),
# domain_rerank(q, hits), llm(prompt), check_policy(answer, hits)
def domain_rag(question):
    q = expand(question, thesaurus)            # synonymes, abréviations, codes
    hits = hybrid_search(q, corpora=["reference", "secondary"], k=40)
    top = domain_rerank(question, hits)[:8]
    answer = llm(domain_prompt(question, top))
    return check_policy(answer, top)           # citation obligatoire, refus hors périmètre
```

### Coût et complexité

Le coût d'exploitation est proche d'un RAG avancé. L'effort se concentre sur la constitution du corpus, des jeux d'évaluation du domaine et, éventuellement, sur l'affinage des modèles.

### Avantages

Qualité et traçabilité adaptées aux exigences réglementaires du domaine.

### Limites et risques

Coût d'expertise métier ; responsabilité en cas d'erreur (médical, juridique) ; nécessité d'une évaluation par des experts du domaine.

### Implémentations open source

Le toolkit MedRAG des auteurs [@xiong2024] ; pour les autres domaines, les frameworks généralistes configurés avec des composants spécialisés.

### Quand l'utiliser / quand l'éviter

Dès que le domaine possède un vocabulaire propre et des exigences de preuve. À éviter si un RAG généraliste bien évalué atteint déjà la qualité attendue.

## Synthèse comparative

*Tableau : comparaison des architectures et techniques complémentaires.*

| Technique | RAG au sens strict ? | Entraînement requis | Coût | Cas d'usage |
|---|---|---|---|---|
| RAFT | Oui, à l'usage | Fine-tuning du générateur | Élevé hors ligne | Domaine stable, distracteurs |
| CAG | Non | Aucun | Mémoire KV élevée | Petit corpus stable |
| Fine-tuning + RAG | Oui | Fine-tuning de forme | Moyen | Format et jargon métier |
| REALM, RETRO, Atlas, kNN-LM | Oui, interne | Pré-entraînement ou entraînement conjoint | Très élevé | Recherche, modèles maison |
| Memory-Augmented RAG | Oui | Aucun | Appels LLM en plus | Assistants persistants |
| Cache sémantique | Partiel | Aucun | Faible | Requêtes répétitives |
| Graph-enhanced RAG | Oui | Aucun | Indexation élevée | Questions relationnelles |
| Federated RAG | Oui | Aucun | Latence réseau | Silos gouvernés |
| Domain-Specific RAG | Oui | Optionnel | Expertise métier | Médical, juridique, industriel |
