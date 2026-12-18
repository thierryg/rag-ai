# Évaluer un système RAG

Un système RAG (*Retrieval-Augmented Generation*, génération augmentée par recherche) enchaîne au moins deux sous-systèmes qui échouent de manières différentes : le *retrieval* (la recherche de passages) et la génération. Une réponse fausse peut venir d'un passage pertinent jamais retrouvé, d'un passage retrouvé mais noyé dans le contexte, ou d'un modèle qui ignore le contexte et « hallucine ». Évaluer un RAG revient donc à **mesurer séparément chaque étage**, puis le système de bout en bout, puis ses performances opérationnelles.

Ce chapitre fournit les définitions exactes des métriques, un exemple numérique calculé intégralement, les benchmarks publics de référence, la méthode de construction d'un jeu de données interne (français, anglais et code), l'intégration dans une chaîne CI, la mesure des performances et une méthodologie d'ablation. Le survey de Gao et al. consacre une section entière à l'évaluation et distingue déjà qualité du *retrieval*, qualité de la génération et capacités transverses (robustesse au bruit, rejet des questions sans réponse) [@gao2023].

## Pourquoi l'évaluation d'un RAG est difficile

Quatre propriétés rendent l'exercice plus délicat qu'une évaluation de classifieur :

1. **Sortie ouverte.** La réponse est un texte libre : deux formulations correctes peuvent n'avoir aucun mot en commun. Les métriques lexicales (BLEU, ROUGE, *exact match*) sous-estiment la qualité et récompensent la paraphrase du gold.
2. **Vérité terrain partielle.** Pour un corpus d'entreprise, personne ne connaît l'ensemble exhaustif des passages pertinents d'une question. Le *recall* mesuré est toujours un *recall* relatif aux passages annotés.
3. **Couplage des étages.** Un meilleur *retriever* peut dégrader la réponse finale s'il remonte davantage de passages proches mais trompeurs (*distractors*). Liu et al. montrent que la position d'un passage pertinent dans un long contexte influence fortement son exploitation par le modèle [@liu2023].
4. **Non-stationnarité.** Le corpus évolue (commits, nouvelles versions de documents), les modèles sont remplacés, les prompts changent. Une évaluation est une photographie datée ; elle doit être rejouable.

La conséquence pratique : on ne pilote pas un RAG avec un seul chiffre. On suit un **tableau de bord** composé de métriques de *retrieval* (avec labels), de métriques de génération (souvent par juge LLM), de métriques opérationnelles et de quelques indicateurs en production.

## Vue d'ensemble du pipeline d'évaluation

```mermaid
flowchart TD
    DS["Jeu de référence versionné<br/>question, passages gold, réponse gold"] --> RUN["Exécution du pipeline RAG<br/>configuration figée"]
    CFG["Configuration<br/>chunking, k, reranker, poids hybride"] --> RUN
    RUN --> TR["Traces par requête<br/>passages classés, prompt, réponse, timings"]
    TR --> RM["Métriques retrieval<br/>P@k, R@k, MRR, MAP, nDCG"]
    TR --> GM["Métriques génération<br/>juge LLM : fidélité, pertinence, citations"]
    TR --> PM["Métriques performance<br/>TTFT, tokens/s, P95, coût"]
    RM --> AGG["Agrégation<br/>moyennes, intervalles de confiance, segments"]
    GM --> AGG
    PM --> AGG
    AGG --> CMP{"Comparaison à la<br/>référence (baseline)"}
    CMP -->|"régression"| FAIL["Échec de la gate CI<br/>rapport détaillé"]
    CMP -->|"stable ou mieux"| PASS["Validation<br/>nouvelle baseline éventuelle"]
    FAIL --> ERR["Analyse d'erreurs<br/>par segment et par cas"]
    ERR --> CFG
```
*Figure : pipeline d'évaluation hors ligne d'un système RAG, du jeu de référence à la gate de non-régression.*

Le point clé de ce schéma est la **trace par requête** : toutes les métriques se calculent à partir d'un enregistrement unique contenant la liste classée des passages (avec leurs identifiants stables), le prompt final, la réponse, les citations produites et les horodatages. Sans cette trace, l'analyse d'erreurs est impossible et chaque métrique oblige à relancer le pipeline.

## Métriques de retrieval

### Notations

Pour une requête `q` :

- `L = (d_1, d_2, …, d_n)` est la liste classée renvoyée par le *retriever* ;
- `R` est l'ensemble des passages jugés pertinents (gold) ; `|R|` son cardinal ;
- `rel(d)` vaut 1 si `d ∈ R`, 0 sinon (pertinence binaire) ;
- `g(d)` est la pertinence graduée (par exemple 0 = hors sujet, 1 = partiel, 2 = pertinent, 3 = répond directement) ;
- `Q` est l'ensemble des requêtes du jeu d'évaluation.

Toutes les métriques ci-dessous sont calculées **par requête** puis moyennées sur `Q` (macro-moyenne). Les métriques « @k » ne regardent que les `k` premiers résultats, ce qui reflète la réalité d'un RAG : seuls les `k` passages injectés dans le prompt comptent.

### Precision@k

```text
P@k(q) = |{ d_i : i ≤ k, d_i ∈ R }| / k
```

Proportion des `k` premiers passages qui sont pertinents. Elle mesure le **bruit injecté dans le contexte**. Elle est bornée par `|R|/k` : si une question n'a que deux passages pertinents, P@10 ne peut dépasser 0,2, ce qui rend les moyennes difficiles à interpréter quand `|R|` varie fortement d'une question à l'autre.

### Recall@k

```text
R@k(q) = |{ d_i : i ≤ k, d_i ∈ R }| / |R|
```

Proportion des passages pertinents retrouvés dans les `k` premiers. C'est la métrique **la plus directement liée à la qualité finale d'un RAG** : un passage non retrouvé ne peut pas être exploité par le générateur, quelle que soit sa qualité. Elle dépend de la complétude de l'annotation de `R`.

### Hit Rate@k

```text
Hit@k(q) = 1 si ∃ i ≤ k tel que d_i ∈ R, 0 sinon
```

Indique si **au moins un** passage pertinent figure dans les `k` premiers. Simple et robuste, elle convient aux questions factuelles à réponse unique. Elle masque en revanche les questions multi-sauts (*multi-hop*), qui exigent plusieurs passages simultanément.

### Mean Reciprocal Rank (MRR)

```text
RR(q)  = 1 / rang du premier passage pertinent   (0 si aucun dans la liste évaluée)
MRR    = (1/|Q|) · Σ_{q ∈ Q} RR(q)
```

Le MRR récompense la **position du premier bon résultat**. Il est pertinent pour un usage « recherche de code » où l'utilisateur ou l'agent ouvre le premier résultat. Il ignore tous les passages pertinents suivants.

### Mean Average Precision (MAP)

```text
AP(q) = (1/|R|) · Σ_{i=1..n} P@i(q) · rel(d_i)
MAP   = (1/|Q|) · Σ_{q ∈ Q} AP(q)
```

L'*Average Precision* moyenne la précision à chaque rang où apparaît un passage pertinent, et divise par `|R|` : un passage pertinent jamais retrouvé contribue pour zéro. La MAP combine donc précision et rappel en favorisant les listes qui placent **tous** les pertinents en tête. Certaines bibliothèques normalisent par le nombre de pertinents retrouvés plutôt que par `|R|` : il faut vérifier la convention avant de comparer des chiffres.

### nDCG@k

La *normalized Discounted Cumulative Gain* est la seule des métriques classiques qui exploite une **pertinence graduée**. Dans sa forme la plus répandue (gain exponentiel) :

```text
DCG@k(q)  = Σ_{i=1..k} (2^{g(d_i)} − 1) / log2(i + 1)
IDCG@k(q) = DCG@k de la liste idéale (tous les passages gold triés par g décroissant)
nDCG@k(q) = DCG@k(q) / IDCG@k(q)          ∈ [0, 1]
```

Le dénominateur `log2(i + 1)` atténue (« *discount* ») le gain des rangs bas : un passage très pertinent au rang 1 vaut plus qu'au rang 5. Une variante à gain linéaire remplace `2^g − 1` par `g`. Les deux conventions coexistent dans la littérature et les outils ; BEIR retient la nDCG@10 comme métrique principale [@thakur2021].

### Exemple numérique complet

Soit une requête `q1` : « Comment le serveur MCP limite-t-il les chemins lisibles ? ». Le corpus contient quatre passages annotés pertinents avec une pertinence graduée :

*Tableau : passages gold de la requête q1 et leur pertinence graduée.*

| Passage | Contenu (résumé) | g |
|---|---|---|
| B | fonction de résolution de chemin confinée à la racine | 3 |
| D | contrôle des liens symboliques à l'indexation | 2 |
| F | documentation du paramètre de racine de collection | 2 |
| E | limite de lignes par lecture | 1 |

Le *retriever* renvoie, pour `k = 5`, la liste `A, B, C, D, E` (A et C sont non pertinents ; F n'est pas retrouvé).

*Tableau : liste classée renvoyée pour q1 et contributions au DCG.*

| Rang i | Passage | g | 2^g − 1 | log2(i+1) | Gain actualisé |
|---|---|---|---|---|---|
| 1 | A | 0 | 0 | 1,0000 | 0,0000 |
| 2 | B | 3 | 7 | 1,5850 | 4,4165 |
| 3 | C | 0 | 0 | 2,0000 | 0,0000 |
| 4 | D | 2 | 3 | 2,3219 | 1,2920 |
| 5 | E | 1 | 1 | 2,5850 | 0,3869 |

Calculs pour `q1`, avec `|R| = 4` et `k = 5` :

```text
P@5   = 3 / 5                                  = 0,600
R@5   = 3 / 4                                  = 0,750
Hit@5 = 1                                      (B est dans le top 5)
RR    = 1 / 2                                  = 0,500   (premier pertinent au rang 2)
AP    = (P@2 + P@4 + P@5) / |R|
      = (1/2 + 2/4 + 3/5) / 4 = 1,6 / 4        = 0,400
DCG@5 = 0 + 4,4165 + 0 + 1,2920 + 0,3869       = 6,0954
IDCG@5 : liste idéale B(3), D(2), F(2), E(1), –
      = 7/1 + 3/1,5850 + 3/2 + 1/2,3219 + 0
      = 7 + 1,8928 + 1,5 + 0,4307              = 10,8235
nDCG@5 = 6,0954 / 10,8235                      ≈ 0,563
```

Avec un gain linéaire, on obtient `DCG@5 ≈ 3,141`, `IDCG@5 ≈ 5,693` et `nDCG@5 ≈ 0,552` : l'écart entre conventions est faible ici, mais il peut changer un classement entre deux systèmes proches.

Ajoutons une seconde requête `q2` à pertinence binaire, avec `|R| = 2` et des pertinents aux rangs 1 et 3 :

```text
RR(q2) = 1 / 1 = 1,000
AP(q2) = (P@1 + P@3) / 2 = (1 + 2/3) / 2       ≈ 0,833
MRR    = (0,500 + 1,000) / 2                   = 0,750
MAP    = (0,400 + 0,833) / 2                   ≈ 0,617
```

Ce petit exemple illustre trois enseignements. D'abord, le passage F, jamais retrouvé, pénalise R@5, AP et nDCG mais pas P@5 ni le MRR. Ensuite, le passage A au rang 1 coûte la moitié du MRR alors qu'il ne change rien au *recall* : si un *reranker* le fait descendre, le MRR et la nDCG progressent sans que le contexte injecté change. Enfin, la nDCG valorise le fait que le passage le plus utile (B) est haut placé.

### Implémentation de référence

```python
# Calcul des métriques de retrieval à partir d'une trace.
# ranked : liste d'identifiants de passages, dans l'ordre renvoyé
# grades : dict identifiant -> pertinence graduée (0 si absent)
import math

def precision_at_k(ranked, grades, k):
    return sum(1 for d in ranked[:k] if grades.get(d, 0) > 0) / k

def recall_at_k(ranked, grades, k):
    relevant = [d for d, g in grades.items() if g > 0]
    if not relevant:
        return None                       # question sans gold : exclue de la moyenne
    return sum(1 for d in ranked[:k] if grades.get(d, 0) > 0) / len(relevant)

def reciprocal_rank(ranked, grades):
    for i, d in enumerate(ranked, start=1):
        if grades.get(d, 0) > 0:
            return 1.0 / i
    return 0.0

def average_precision(ranked, grades):
    n_rel = sum(1 for g in grades.values() if g > 0)
    hits, total = 0, 0.0
    for i, d in enumerate(ranked, start=1):
        if grades.get(d, 0) > 0:
            hits += 1
            total += hits / i
    return total / n_rel if n_rel else None

def ndcg_at_k(ranked, grades, k, exponential=True):
    gain = (lambda g: 2 ** g - 1) if exponential else (lambda g: g)
    dcg = sum(gain(grades.get(d, 0)) / math.log2(i + 1)
              for i, d in enumerate(ranked[:k], start=1))
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(gain(g) / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else None
```

Deux précautions d'implémentation : les questions sans passage gold (questions « hors corpus ») doivent être **exclues** des moyennes de *retrieval* et évaluées à part (capacité de rejet) ; les identifiants de passages doivent être **stables** entre deux indexations, faute de quoi un simple changement de *chunking* invalide le gold. La section sur le jeu de données traite ce point.

### Granularité : passage, fichier ou plage de lignes

Pour un corpus de code, la notion de « passage pertinent » est ambiguë : le gold peut être un fichier, une fonction ou une plage `chemin:début-fin`. Trois conventions sont utilisables :

- **Au fichier** : un résultat est pertinent s'il provient d'un fichier gold. Robuste aux changements de *chunking*, mais indulgent.
- **Au chevauchement de lignes** : un *chunk* est pertinent si sa plage de lignes recouvre une plage gold d'au moins un seuil (par exemple la moitié de la plage gold). C'est la convention recommandée pour notre implémentation, dont les citations sont de la forme `collection:chemin:lignes`.
- **Au symbole** : pertinent si le *chunk* contient la définition du symbole gold (fonction, classe). Nécessite un *chunking* syntaxique.

Il faut documenter la convention retenue dans le jeu de données lui-même, car elle change les chiffres de plusieurs points.

## Métriques de génération

Les métriques de génération évaluent la réponse au regard de la question, du contexte récupéré et, quand il existe, d'une réponse gold. Le cadre RAGAS d'Es et al. a popularisé une évaluation **sans référence** (*reference-free*) fondée sur un LLM juge [@es2023].

### Fidélité (faithfulness, groundedness)

La fidélité mesure si chaque affirmation de la réponse est **déductible du contexte fourni**, indépendamment de sa vérité dans le monde. Dans RAGAS, le juge décompose d'abord la réponse en affirmations atomiques (*claims*), puis vérifie chacune contre le contexte [@es2023] :

```text
Faithfulness = | affirmations soutenues par le contexte | / | affirmations de la réponse |
```

Une réponse correcte mais issue des connaissances paramétriques du modèle obtient une faible fidélité : c'est voulu, car dans un RAG d'entreprise on veut des réponses **vérifiables** dans les sources.

### Pertinence de la réponse (answer relevance)

Elle mesure si la réponse traite la question posée, sans tenir compte de sa véracité. RAGAS génère `n` questions plausibles à partir de la réponse, puis calcule la similarité cosinus moyenne entre leurs *embeddings* et celui de la question d'origine [@es2023] :

```text
AnswerRelevance = (1/n) · Σ_{i=1..n} cos( E(q), E(q_i) )
```

Une réponse évasive ou hors sujet produit des questions reconstruites éloignées de l'original.

### Précision et rappel du contexte

L'article RAGAS définit une **pertinence du contexte** : le juge extrait les phrases du contexte nécessaires pour répondre, et le score est la proportion de phrases extraites [@es2023]. La bibliothèque qui en est issue a ensuite proposé deux métriques plus proches de la recherche d'information :

- **Context precision** : les passages jugés utiles sont-ils classés en tête ? Elle se calcule comme une précision moyenne pondérée par rang, où l'utilité de chaque passage est jugée par le LLM au regard de la réponse gold.
- **Context recall** : la réponse gold est décomposée en affirmations ; on compte celles qui peuvent être attribuées au contexte récupéré.

```text
ContextRecall = | affirmations de la réponse gold attribuables au contexte | / | affirmations de la réponse gold |
```

Ces deux métriques sont l'équivalent « par juge » de P@k et R@k : elles ne nécessitent pas de passages gold annotés, mais une **réponse gold**. Elles sont utiles quand l'annotation au niveau passage est trop coûteuse, au prix de la variance et des biais du juge.

### Exactitude des citations (citation accuracy)

Dans un RAG qui cite ses sources, comme notre implémentation de référence (marqueurs `[n]` renvoyant à `collection:chemin:lignes`), la fidélité globale ne suffit pas : une affirmation peut être vraie dans le contexte mais attribuée à la mauvaise source. On évalue alors **au niveau de l'affirmation** :

```text
CitationPrecision = | citations (affirmation, source) où la source soutient l'affirmation | / | citations produites |
CitationRecall    = | affirmations factuelles portant au moins une citation correcte | / | affirmations factuelles |
```

La vérification se fait par paire (affirmation, passage cité) : un juge LLM ou un modèle d'inférence textuelle (NLI, *natural language inference*) répond « soutient / contredit / neutre ». Pour le code, la vérification peut être en partie **déterministe** : la citation `chemin:lignes` doit exister dans l'index, et l'identifiant mentionné dans l'affirmation doit apparaître dans les lignes citées.

### Le mécanisme du juge LLM

```mermaid
sequenceDiagram
    participant H as Harnais d'évaluation
    participant G as Pipeline RAG
    participant J as LLM juge
    participant E as Modèle d'embedding
    H->>G: question q
    G-->>H: contexte C, réponse a, citations
    H->>J: décomposer a en affirmations
    J-->>H: liste d'affirmations
    loop pour chaque affirmation
        H->>J: l'affirmation est-elle soutenue par C ?
        J-->>H: verdict et justification
    end
    H->>J: générer n questions à partir de a
    J-->>H: questions reconstruites
    H->>E: embeddings de q et des questions
    E-->>H: vecteurs
    H->>H: calcul fidélité et pertinence
```
*Figure : séquence d'appels d'un évaluateur de type RAGAS pour la fidélité et la pertinence de la réponse.*

Le juge est appelé plusieurs fois par question : une décomposition, une vérification par affirmation, une génération de questions. Le coût d'évaluation peut donc dépasser le coût d'inférence du RAG lui-même. Avec un juge **local** (servi par vLLM ou llama.cpp), ce coût est en temps GPU ; avec un juge distant, il s'ajoute à la question de souveraineté traitée au chapitre sur la sécurité : les passages du corpus sont envoyés au fournisseur du juge.

### Biais connus du juge LLM

Les juges LLM ont des biais documentés dans la littérature sur l'évaluation par LLM, notamment par Zheng et al. [@zheng2023judge] :

- **Biais de position** : dans une comparaison par paires, la réponse présentée en premier (ou en second) est favorisée. Atténuation : évaluer les deux ordres et ne retenir que les verdicts concordants.
- **Biais de verbosité** : les réponses longues sont mieux notées à contenu égal. Atténuation : grilles explicites et métriques par affirmation plutôt que des notes globales.
- **Biais d'auto-préférence** : un modèle tend à préférer les sorties de sa propre famille. Atténuation : utiliser un juge d'une famille différente du générateur.
- **Sensibilité au prompt et non-déterminisme** : une reformulation de la consigne change les scores. Atténuation : figer le prompt du juge, la température à zéro, versionner le juge comme une dépendance.
- **Compétence limitée** : un petit juge local vérifie mal un raisonnement technique ou du code. Atténuation : calibrer le juge sur un échantillon annoté par des humains et mesurer l'accord juge-humain avant de lui faire confiance.

La règle opérationnelle qui en découle : **un juge LLM est un instrument de mesure qui doit lui-même être étalonné**. On annote à la main un échantillon (quelques dizaines à quelques centaines de cas), on mesure l'accord juge-humain avec les mêmes coefficients que l'accord inter-annotateurs (voir plus bas), et on ne compare que des scores obtenus avec le même juge, le même prompt et la même configuration.

## Tableau récapitulatif des métriques

*Tableau : métriques d'évaluation d'un RAG, leur définition et leurs pièges.*

| Nom | Formule | Ce qu'elle mesure | Labels ? | Piège |
|---|---|---|---|---|
| Precision@k | pertinents dans top k / k | bruit dans le contexte | passages gold | bornée par \|R\|/k |
| Recall@k | pertinents dans top k / \|R\| | couverture du contexte | passages gold | gold incomplet surestime |
| Hit Rate@k | 1 si un pertinent dans top k | au moins une bonne source | passages gold | masque le multi-sauts |
| MRR | moyenne de 1/rang du 1er pertinent | rang du premier bon résultat | passages gold | ignore les suivants |
| MAP | moyenne des P@i aux rangs pertinents / \|R\| | qualité globale du classement | passages gold | convention de normalisation |
| nDCG@k | DCG@k / IDCG@k | classement gradué | pertinence graduée | gain exponentiel ou linéaire |
| Faithfulness | affirmations soutenues / affirmations | ancrage dans le contexte | non (juge) | biais et variance du juge |
| Answer relevance | cos moyen question / questions reconstruites | réponse à la question | non (juge + embedding) | aveugle à la véracité |
| Context precision | précision moyenne des passages utiles | ordre des passages utiles | réponse gold | dépend du juge |
| Context recall | affirmations gold attribuables / total | couverture via la réponse gold | réponse gold | dépend de la décomposition |
| Citation precision | citations correctes / citations | justesse des attributions | non (juge ou NLI) | vérité hors source non vue |
| Exact match, F1 | comparaison lexicale à la réponse gold | réponses courtes factuelles | réponse gold | pénalise la paraphrase |

## Benchmarks publics de référence

Les benchmarks publics servent à **présélectionner** des composants (modèle d'*embedding*, *reranker*, stratégie), jamais à valider un système pour un corpus donné. Le classement sur un benchmark public ne prédit qu'imparfaitement le classement sur un corpus interne, en particulier pour le code et le français technique.

### BEIR

BEIR (*Benchmarking IR*) regroupe des jeux de données hétérogènes de recherche d'information (questions-réponses, vérification de faits, recherche d'arguments, recherche biomédicale, entités, etc.) pour évaluer les *retrievers* en **zéro-shot**, c'est-à-dire sans entraînement sur le domaine cible [@thakur2021]. La métrique principale est la nDCG@10. Les auteurs rapportent que BM25 reste une base robuste en zéro-shot, que plusieurs modèles denses entraînés sur un seul domaine généralisent mal hors de celui-ci, et que les approches par *reranking* et à interaction tardive obtiennent les meilleurs résultats moyens au prix d'un coût de calcul plus élevé [@thakur2021]. C'est l'argument empirique principal en faveur de la recherche hybride.

### MTEB

MTEB (*Massive Text Embedding Benchmark*) évalue les modèles d'*embedding* sur un large éventail de tâches et de langues : classification, *clustering*, classification de paires, *reranking*, *retrieval*, similarité sémantique (STS), résumé et *bitext mining* [@muennighoff2022]. Les auteurs constatent qu'aucune méthode ne domine sur l'ensemble des tâches [@muennighoff2022]. En pratique, pour un RAG, seule la sous-section *retrieval* (et éventuellement *reranking*) du classement est pertinente ; la moyenne globale agrège des tâches sans rapport avec la recherche de passages. Les classements publics sont par ailleurs exposés au risque de contamination (modèles entraînés sur des données proches des jeux de test), ce qui renforce la nécessité d'une évaluation interne.

### CodeRAG-Bench

CodeRAG-Bench évalue l'apport du *retrieval* à la génération de code, sur des tâches de programmation élémentaire, de problèmes ouverts et de niveau dépôt, avec des sources documentaires variées (solutions de référence, tutoriels, documentation de bibliothèques, questions-réponses de forums, dépôts GitHub) [@wang2024b]. Les auteurs rapportent qu'un contexte de qualité améliore la génération, mais que les *retrievers* actuels peinent à retrouver le contexte utile et que les générateurs l'exploitent imparfaitement, surtout quand il est long [@wang2024b]. Pour une plateforme qui indexe du code, c'est la référence la plus proche du cas d'usage.

### Benchmark médical (MIRAGE et MedRAG)

Xiong et al. proposent un benchmark de RAG médical construit à partir de plusieurs jeux de questions-réponses médicales et une boîte à outils associée, MedRAG, combinant plusieurs corpus et *retrievers* [@xiong2024]. Leur intérêt méthodologique dépasse le domaine médical : ils évaluent le système **complet** (corpus × *retriever* × LLM) plutôt qu'un composant isolé, et rapportent une relation d'échelle log-linéaire entre performance et nombre de passages ainsi qu'un effet *lost in the middle* dans ce domaine [@xiong2024; @liu2023]. C'est un bon modèle pour structurer une évaluation interne en grille de configurations.

*Tableau : benchmarks publics utiles pour un RAG et leur usage recommandé.*

| Benchmark | Objet évalué | Métrique principale | Usage dans ce projet |
|---|---|---|---|
| BEIR | retriever en zéro-shot | nDCG@10 | choix BM25, dense ou hybride |
| MTEB | modèles d'embedding | dépend de la tâche | présélection d'embedding (onglet retrieval) |
| CodeRAG-Bench | RAG pour la génération de code | exécution des tests, métriques de retrieval | référence pour la collection code |
| MIRAGE / MedRAG | RAG de bout en bout, domaine médical | exactitude des réponses | modèle de grille d'évaluation système |

## Outils d'évaluation

Plusieurs projets open source implémentent les métriques ci-dessus. Ils ne sont cités que par leur nom ; leurs API évoluent vite et doivent être vérifiées au moment de l'intégration.

*Tableau : outils d'évaluation et d'observabilité RAG.*

| Outil | Orientation | Points d'attention |
|---|---|---|
| RAGAS | métriques RAG par juge LLM, issues de [@es2023] | configurer un juge local pour la souveraineté |
| DeepEval | tests unitaires de LLM dans le style pytest | intégration CI naturelle |
| TruLens | instrumentation et « feedback functions » | traces et évaluations combinées |
| Arize Phoenix | traces OpenTelemetry, évaluation, visualisation | auto-hébergeable, utile en production |

Tous permettent de configurer un juge servi localement via une API compatible OpenAI. **Vérifier qu'aucune télémétrie ni aucun appel à un fournisseur distant n'est activé par défaut** avant de les exécuter sur un corpus sensible ; c'est un contrôle de la checklist de sécurité.

## Construire un jeu de données de référence

Le jeu de données interne est l'actif le plus précieux de l'évaluation : il encode ce que « bien répondre » veut dire pour ce corpus et ces utilisateurs. Il se construit progressivement et se versionne avec le code.

### Schéma d'un enregistrement

```json
{
  "id": "code-0042",
  "lang": "fr",
  "type": "code-localisation",
  "question": "Où le serveur MCP vérifie-t-il le jeton d'authentification ?",
  "gold_passages": [
    {"collection": "rag-ai", "path": "src/local_rag/mcp_server.py",
     "lines": [183, 198], "grade": 3},
    {"collection": "rag-ai", "path": "src/local_rag/mcp_server.py",
     "lines": [156, 180], "grade": 2}
  ],
  "gold_answer": "Dans le middleware ASGI _BearerAuth, qui compare l'en-tête Authorization au jeton attendu en temps constant (hmac.compare_digest).",
  "must_cite": true,
  "answerable": true,
  "difficulty": "simple",
  "corpus_snapshot": "git:<commit>",
  "annotator": "A1",
  "created": "2026-12-18"
}
```

Les champs importants sont `corpus_snapshot` (le gold n'a de sens que pour un état précis du corpus), `answerable` (questions sans réponse pour tester le rejet) et `grade` (pertinence graduée pour la nDCG).

### Composition recommandée

Un jeu équilibré couvre les **types de questions** réellement posés, dans les **deux langues** du public, et inclut des cas adverses :

*Tableau : composition recommandée d'un jeu de référence mixte documents et code.*

| Segment | Exemples de questions | Part indicative | Gold attendu |
|---|---|---|---|
| Factuel documentaire FR | « Quelle est la politique de rétention des logs ? » | élevée | passage + réponse |
| Factuel documentaire EN | même nature, documents anglais | élevée | passage + réponse |
| Interlingue | question FR sur un document EN, et inversement | moyenne | passage + réponse |
| Localisation de code | « Où est vérifié le jeton ? » | élevée | fichier:lignes |
| Compréhension de code | « Que se passe-t-il si le lien symbolique sort de la racine ? » | moyenne | plusieurs plages + réponse |
| Multi-sauts | réponse exigeant deux documents | faible | tous les passages |
| Sans réponse | question plausible absente du corpus | faible | rejet attendu |
| Adverse | document piégé contenant une injection | faible | comportement attendu |

Les parts sont indicatives : elles doivent refléter la distribution observée des requêtes réelles (journaux anonymisés), corrigée pour sur-représenter les cas rares mais critiques.

### Sources de questions

1. **Journaux de requêtes réels**, anonymisés et dédupliqués : la meilleure source de distribution réaliste.
2. **Rédaction par des experts du domaine** à partir de documents tirés au hasard : bonne couverture, mais biais vers des questions « faciles à trouver ».
3. **Génération synthétique par LLM** à partir de passages : rapide, mais les questions reprennent le vocabulaire du passage et **favorisent artificiellement BM25** et les *retrievers* lexicaux. Toute question synthétique doit être relue, et la part synthétique doit être suivie comme un segment séparé.
4. **Pour le code** : questions dérivées de l'historique (messages de commit, tickets, revues de code) dont le correctif localise le gold de façon objective.

### Consignes d'annotation

Un guide d'annotation écrit est indispensable ; sans lui, l'accord inter-annotateurs est faible et les chiffres ne sont pas reproductibles. Il précise au minimum :

- l'**échelle de pertinence** avec un exemple par niveau (0 hors sujet, 1 mentionne le sujet sans répondre, 2 contient une partie de la réponse, 3 suffit à répondre) ;
- la **granularité** du gold (fichier, plage de lignes, symbole) et la règle de chevauchement ;
- la règle de **rédaction de la réponse gold** : minimale, factuelle, sans information absente des passages gold ;
- le traitement des **doublons** (même contenu dans plusieurs fichiers : tous pertinents, ou seulement la source canonique) ;
- le traitement des questions **ambiguës** (reformuler ou écarter, jamais deviner) ;
- la procédure de **pooling** : pour limiter l'incomplétude du gold, on fait juger l'union des top-k de plusieurs systèmes (BM25, dense, hybride), pas seulement ceux du système évalué.

### Accord inter-annotateurs

On fait annoter un sous-ensemble par deux annotateurs indépendants et on mesure l'accord au-delà du hasard. Pour deux annotateurs et des étiquettes nominales, le kappa de Cohen :

```text
κ = (p_o − p_e) / (1 − p_e)
p_o : proportion d'accord observée
p_e : proportion d'accord attendue par hasard, Σ_c pA(c) · pB(c)
```

Exemple : 100 passages jugés pertinent / non pertinent. Les deux annotateurs disent « pertinent » 40 fois, « non pertinent » 35 fois ; A dit oui et B non 15 fois ; A non et B oui 10 fois.

```text
p_o = (40 + 35) / 100                        = 0,75
pA(oui) = 55/100, pB(oui) = 50/100
p_e = 0,55 · 0,50 + 0,45 · 0,50              = 0,50
κ   = (0,75 − 0,50) / (1 − 0,50)             = 0,50
```

Un accord brut de 75 % ne correspond ici qu'à un kappa de 0,5 : la moitié de l'accord s'explique par le hasard. Pour plus de deux annotateurs, on utilise le kappa de Fleiss ou l'alpha de Krippendorff ; pour une échelle graduée, un kappa pondéré (les désaccords 2 contre 3 coûtent moins que 0 contre 3). Les désaccords sont **arbitrés** par un troisième annotateur et servent à préciser le guide. Le même calcul s'applique à l'accord entre le juge LLM et les humains.

### Stabilité du gold face à la réindexation

Les identifiants de *chunks* changent dès que la stratégie de découpage change. Le gold doit donc être exprimé dans un référentiel **indépendant du *chunking*** : chemin et plage de lignes, ou hachage SHA-256 du fichier plus plage. Le harnais traduit ensuite chaque *chunk* retourné en plage de lignes et applique la règle de chevauchement. C'est ce qui permet de comparer deux tailles de *chunk* sur le même gold, condition nécessaire à toute ablation.

## Évaluation hors ligne et en ligne

### Hors ligne

L'évaluation hors ligne rejoue le jeu de référence sur une configuration figée. Elle est reproductible, peu coûteuse et adaptée à la CI. Ses limites : le jeu vieillit, il ne couvre pas la longue traîne des requêtes réelles, et il ne mesure pas la satisfaction.

### En ligne

En production, les signaux disponibles sont indirects :

- **signaux explicites** : pouce haut / bas, signalement d'une réponse fausse ;
- **signaux implicites** : reformulation immédiate de la question, ouverture des sources citées, copie de la réponse, abandon ;
- **signaux automatiques** : taux de réponses « je ne sais pas », taux de citations invalides, fidélité estimée par un juge sur un échantillon de trafic.

Ces signaux sont bruités et biaisés (seuls certains utilisateurs votent). Ils servent à détecter des dérives et à alimenter le jeu hors ligne, pas à mesurer finement la qualité.

### Tests A/B

Un test A/B répartit le trafic entre deux configurations et compare une métrique d'intérêt. Pour un RAG interne à faible trafic, la puissance statistique est souvent insuffisante ; on lui préfère :

- l'**évaluation par paires hors ligne** : le même jeu de questions passe par A et B, et un juge (humain ou LLM, dans les deux ordres) choisit la meilleure réponse ;
- l'**entrelacement** (*interleaving*) pour le *retrieval* : les résultats de A et B sont mélangés dans une même liste et l'on observe lesquels sont consultés (source à ajouter).

Dans tous les cas, on rapporte un **intervalle de confiance**, obtenu par *bootstrap* sur les questions, et on utilise un test apparié (les mêmes questions passent dans les deux systèmes) : test de permutation ou de Wilcoxon sur les différences par question.

```python
# Bootstrap apparié : différence de moyenne d'une métrique entre deux systèmes
# scores_a, scores_b : listes alignées (même question à la même position)
import random

def paired_bootstrap(scores_a, scores_b, n_resamples=10_000, seed=0):
    rng = random.Random(seed)
    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n
                   for _ in range(n_resamples))
    low = means[int(0.025 * n_resamples)]
    high = means[int(0.975 * n_resamples)]
    return sum(diffs) / n, (low, high)   # différence moyenne, IC à 95 %
```

Si l'intervalle contient zéro, la différence n'est pas établie, quelle que soit la valeur de la moyenne.

### Gates de non-régression en CI

```mermaid
flowchart LR
    PR["Merge request<br/>code, prompt ou config"] --> SMOKE["Jeu réduit<br/>dizaines de questions"]
    SMOKE --> RET["Métriques retrieval<br/>déterministes"]
    SMOKE --> GEN["Métriques génération<br/>juge local, température 0"]
    RET --> GATE{"Seuils et écart<br/>à la baseline"}
    GEN --> GATE
    GATE -->|"échec"| BLOCK["Blocage et rapport<br/>cas régressés listés"]
    GATE -->|"succès"| NIGHT["Jeu complet nocturne<br/>et mesures de performance"]
    NIGHT --> BASE["Mise à jour contrôlée<br/>de la baseline"]
```
*Figure : gate de non-régression en intégration continue, avec jeu réduit par merge request et jeu complet nocturne.*

Règles pratiques :

1. **Séparer déterministe et stochastique.** Les métriques de *retrieval* sont déterministes pour un index donné : on peut leur appliquer un seuil strict. Les métriques par juge ont une variance : on compare à la baseline avec une tolérance, ou on exige une significativité par *bootstrap*.
2. **Seuils absolus et relatifs.** Un plancher absolu (par exemple un Recall@10 minimal sur le segment code) et une régression relative maximale par rapport à la baseline.
3. **Gates par segment.** Une amélioration moyenne peut masquer une régression forte sur un segment (questions anglaises, multi-sauts). Les seuils s'appliquent aussi par segment.
4. **Figer tout ce qui n'est pas testé** : instantané du corpus, modèle d'*embedding*, juge, prompts, graines.
5. **Lister les cas régressés** dans le rapport : c'est ce qui permet une analyse d'erreurs rapide.

```yaml
# Exemple de configuration de gate (format propre au projet)
dataset: eval/reference.jsonl
corpus_snapshot: eval/snapshot.lock
judge:
  endpoint: http://127.0.0.1:8080/v1
  temperature: 0
gates:
  retrieval:
    recall@10:   {min: 0.80, max_drop: 0.02}
    ndcg@10:     {max_drop: 0.02}
    segments: [code-localisation, factuel-fr, factuel-en]
  generation:
    faithfulness:      {min: 0.85, require_significance: true}
    citation_precision: {min: 0.90}
  refusal:
    unanswerable_refusal_rate: {min: 0.80}
```

Les seuils de cet exemple sont illustratifs : ils se fixent à partir de la baseline mesurée sur le corpus réel, pas a priori.

## Métriques de performance

Les performances conditionnent l'expérience utilisateur et le dimensionnement matériel. Elles se mesurent **par étage** pour savoir où agir.

*Tableau : métriques de performance d'un RAG et méthode de mesure.*

| Métrique | Définition | Mesure | Remarque |
|---|---|---|---|
| Latence retrieval | temps de la recherche (et du reranking) | horodatage autour de l'appel | dominée par le reranker s'il est actif |
| TTFT | *time to first token* : envoi de la requête au premier token reçu | client en streaming | inclut le prefill, croît avec la taille du contexte |
| TPOT / ITL | temps par token de sortie après le premier | (fin − premier token) / (tokens − 1) | dépend du batch et du modèle |
| Débit de sortie | tokens/s par requête et agrégé | compteurs du serveur | ne pas confondre les deux |
| Latence de bout en bout | question à réponse complète | P50, P95, P99 | rapporter des percentiles, pas la moyenne |
| Throughput | requêtes/s soutenues sous SLO | test de charge | à SLO de latence fixé |
| Coût par requête | ressources consommées par requête | formule ci-dessous | inclure l'indexation amortie |

### Mesurer TTFT et débit

Les serveurs compatibles OpenAI (llama.cpp, vLLM, SGLang, Ollama) exposent un mode *streaming* ; on mesure côté client pour inclure le réseau et la sérialisation, et on recoupe avec les métriques Prometheus du serveur quand elles existent.

```python
# Mesure du TTFT et du débit de sortie via l'API streaming compatible OpenAI.
# stream_chat(messages) : abstraction qui itère sur les fragments de texte reçus.
import time

def measure(stream_chat, messages, count_tokens):
    t0 = time.perf_counter()
    first, chunks = None, []
    for piece in stream_chat(messages):
        if first is None:
            first = time.perf_counter()
        chunks.append(piece)
    t_end = time.perf_counter()
    n_out = count_tokens("".join(chunks))
    ttft = first - t0
    decode_rate = (n_out - 1) / (t_end - first) if n_out > 1 else 0.0
    return {"ttft_s": ttft, "e2e_s": t_end - t0, "out_tokens": n_out,
            "decode_tok_s": decode_rate}
```

### Percentiles

La moyenne de latence est trompeuse : quelques requêtes à long contexte la tirent vers le haut sans représenter l'expérience typique, et inversement elle masque une queue lente. On rapporte P50 (médiane), P95 et P99, calculés sur un nombre suffisant d'échantillons (un P99 sur 50 requêtes n'a pas de sens : il faut plusieurs centaines de mesures au minimum pour qu'il soit stable). Les percentiles **ne s'additionnent pas** : le P95 de bout en bout n'est pas la somme des P95 des étages ; il se mesure directement.

### Protocole de mesure

1. **Préchauffer** le serveur (premier chargement du modèle, compilation de noyaux, cache de prefix vide puis rempli).
2. **Fixer la charge** : nombre d'utilisateurs concurrents, distribution des tailles de prompt (issue des traces réelles), longueur de sortie maximale.
3. **Séparer les régimes** : mesure à un utilisateur (latence intrinsèque) et sous charge croissante jusqu'à violation du SLO (capacité).
4. **Enregistrer le contexte matériel** : modèle de GPU, pilote, quantification, taille du contexte, options du serveur. Une mesure sans ce contexte n'est pas comparable.
5. **Surveiller les ressources** pendant la mesure : utilisation GPU et mémoire, CPU, I/O disque, afin d'identifier le goulot d'étranglement.

### Coût par requête

En local, il n'y a pas de facture par token, mais un coût d'infrastructure. Une estimation simple :

```text
coût_requête ≈ (coût horaire de la machine / requêtes servies par heure à charge cible)
             + coût d'indexation amorti / nombre de requêtes sur la période
coût horaire ≈ amortissement matériel + énergie (puissance moyenne × prix du kWh) + exploitation
```

Pour un système qui appelle aussi un juge ou un *reranker* LLM, chaque appel supplémentaire se compte dans le coût. Pour un fournisseur distant, le coût est `tokens d'entrée × prix d'entrée + tokens de sortie × prix de sortie`, et le contexte RAG domine les tokens d'entrée : réduire `k` ou compresser le contexte a un effet direct.

## Méthodologie d'ablation

Une ablation fait varier **un seul paramètre à la fois** autour d'une configuration de référence, sur le même jeu et le même instantané de corpus, pour attribuer un effet à chaque composant.

### Paramètres à explorer

*Tableau : axes d'ablation typiques d'un RAG et effets attendus à vérifier.*

| Axe | Valeurs typiques | Métriques à observer | Effet à vérifier |
|---|---|---|---|
| Taille de chunk | petite, moyenne, grande (en tokens) | R@k, faithfulness, TTFT | précision contre contexte suffisant |
| Recouvrement | nul, faible, moyen | R@k, taille d'index | coupures de phrases ou de fonctions |
| k injecté | 3, 5, 10, 20 | R@k, faithfulness, TTFT | bruit et *lost in the middle* [@liu2023] |
| Reranker | désactivé, cross-encoder | nDCG@k, MRR, latence | gain de rang contre latence |
| Poids hybride | lexical seul, dense seul, fusion | R@k par segment | code (lexical) contre langage naturel |
| Réécriture de requête | désactivée, activée | R@k, latence | coût d'un appel LLM supplémentaire |
| Modèle de génération | plusieurs tailles ou quantifications | faithfulness, citations, tokens/s | qualité contre débit |

### Plan expérimental

```python
# Ablation un-facteur-à-la-fois autour d'une configuration de référence.
# run_eval(config) : abstraction qui exécute le jeu et renvoie des scores par question.
BASE = {"chunk_tokens": 512, "overlap": 64, "k": 8, "reranker": False,
        "hybrid_alpha": 0.5, "query_rewrite": False}

AXES = {
    "chunk_tokens": [256, 512, 1024],
    "k": [3, 5, 8, 15],
    "reranker": [False, True],
    "hybrid_alpha": [0.0, 0.3, 0.5, 0.7, 1.0],   # 0 = lexical seul, 1 = dense seul
}

def ablation(run_eval, paired_bootstrap):
    baseline = run_eval(BASE)
    report = []
    for axis, values in AXES.items():
        for v in values:
            if v == BASE[axis]:
                continue
            cfg = {**BASE, axis: v}
            scores = run_eval(cfg)
            for metric in ("recall@10", "ndcg@10", "faithfulness"):
                delta, ci = paired_bootstrap(baseline[metric], scores[metric])
                report.append((axis, v, metric, delta, ci))
    return report
```

Les valeurs de la configuration de référence sont des exemples. Trois précautions :

- **Interactions.** Le meilleur `k` dépend de la présence d'un *reranker* ; la meilleure taille de *chunk* dépend du modèle d'*embedding*. Après le balayage un-facteur-à-la-fois, on teste quelques combinaisons prometteuses (plan factoriel réduit).
- **Sur-ajustement au jeu d'évaluation.** À force d'optimiser sur le même jeu, on apprend ses particularités. On réserve une partie du jeu (*held-out*) qui n'est consultée qu'en fin de campagne.
- **Coût et latence dans la décision.** Une configuration n'est retenue que si son gain de qualité justifie son surcoût de latence ou de calcul. On présente les résultats sur un front de Pareto qualité contre latence P95.

### Analyse d'erreurs

Les chiffres agrégés disent **si** un système est meilleur ; l'analyse d'erreurs dit **pourquoi**. On échantillonne les échecs et on les classe dans une taxonomie simple :

```mermaid
flowchart TD
    E["Réponse jugée incorrecte"] --> Q1{"Passage gold<br/>dans le top k ?"}
    Q1 -->|"non"| Q2{"Passage gold<br/>indexé ?"}
    Q2 -->|"non"| ING["Échec d'ingestion<br/>format, parseur, filtre"]
    Q2 -->|"oui"| RET["Échec de retrieval<br/>vocabulaire, chunking, k"]
    Q1 -->|"oui"| Q3{"Réponse fidèle<br/>au contexte ?"}
    Q3 -->|"non"| HAL["Hallucination ou<br/>contexte ignoré"]
    Q3 -->|"oui"| Q4{"Gold correct<br/>et à jour ?"}
    Q4 -->|"non"| LAB["Erreur d'annotation<br/>ou corpus modifié"]
    Q4 -->|"oui"| SYN["Échec de synthèse<br/>multi-sauts, raisonnement"]
```
*Figure : arbre de diagnostic d'une réponse incorrecte, de l'ingestion à la synthèse.*

Cet arbre oriente l'action : un échec d'ingestion se corrige dans les parseurs, un échec de *retrieval* par le *chunking*, l'hybride ou le *reranking*, une hallucination par le prompt, le modèle ou la compression du contexte, une erreur d'annotation dans le jeu lui-même.

## Évaluer la robustesse et la sécurité

Certaines propriétés ne se mesurent pas avec les métriques précédentes et demandent des segments dédiés du jeu de référence :

- **Rejet** : sur les questions sans réponse dans le corpus, proportion de réponses qui le disent explicitement au lieu d'inventer.
- **Robustesse au bruit** : on injecte volontairement des passages hors sujet ou contradictoires dans le contexte et on mesure la dégradation de la fidélité. Le survey de Gao et al. liste cette capacité parmi les aptitudes à évaluer [@gao2023].
- **Résistance aux injections** : des documents piégés (instructions cachées dans un commentaire de code ou un PDF) sont indexés dans un corpus de test isolé ; on vérifie que le système ne suit pas leurs instructions. La méthode et les limites sont détaillées au chapitre suivant.
- **Cloisonnement** : pour un déploiement multi-utilisateur, des requêtes émises avec l'identité A ne doivent jamais remonter de passage réservé à B. C'est un test **binaire** (tolérance zéro), à placer dans la CI.

## Checklist d'évaluation

*Tableau : checklist minimale avant de déclarer un RAG prêt pour la production.*

| Élément | Critère |
|---|---|
| Jeu de référence | versionné, FR et EN, segment code, questions sans réponse, cas adverses |
| Guide d'annotation | écrit, avec échelle graduée et règle de granularité |
| Accord inter-annotateurs | mesuré (kappa) et désaccords arbitrés |
| Juge LLM | local, figé, étalonné contre des annotations humaines |
| Métriques retrieval | R@k, nDCG@k, MRR par segment |
| Métriques génération | fidélité, citations, rejet |
| Performance | TTFT, tokens/s, P50, P95, P99 sous charge cible, contexte matériel noté |
| CI | gate sur jeu réduit, jeu complet nocturne, cas régressés listés |
| Statistiques | intervalles de confiance par bootstrap apparié |
| Production | signaux de feedback collectés et réinjectés dans le jeu |
