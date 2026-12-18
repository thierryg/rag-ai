# Fondamentaux

Ce chapitre pose les bases nécessaires à la lecture du reste de l'ouvrage. On y décrit successivement le modèle de langage (LLM) et ses limites, les représentations vectorielles (*embeddings*) et la similarité, la recherche approximative de plus proches voisins (ANN), la recherche lexicale (BM25) et apprise (SPLADE), puis le pipeline RAG générique. Le chapitre se termine par un vocabulaire commun et un modèle objet de référence.

Les familles de RAG proprement dites (Naive, Advanced, Modular, Graph, Agentic…) sont traitées dans les chapitres suivants. Ici, on ne décrit que les briques qu'elles partagent toutes.

## Le modèle de langage et ses limites

### Tokens et vocabulaire

Un LLM ne manipule pas des caractères ni des mots, mais des **tokens** : des unités sous-lexicales produites par un *tokenizer* (BPE, WordPiece, Unigram…). Un mot fréquent tient souvent en un seul token, un identifiant de code ou un mot rare en plusieurs. Toutes les grandeurs opérationnelles d'un système RAG s'expriment en tokens : taille des *chunks*, budget de contexte, coût d'inférence, débit.

Conséquences pratiques :

- le ratio caractères/tokens dépend de la langue et du domaine. Le code source, les journaux système et les identifiants techniques « coûtent » plus de tokens que la prose anglaise ;
- un chunk dimensionné en caractères n'a pas de taille fixe en tokens. Il faut donc mesurer avec le tokenizer du modèle d'embedding (pour l'indexation) **et** avec celui du LLM (pour le budget de contexte) ;
- deux modèles différents n'ont en général pas le même tokenizer. Une limite de « 512 tokens » pour l'encodeur et une fenêtre de « N tokens » pour le générateur ne se comparent pas directement.

### Fenêtre de contexte

La **fenêtre de contexte** (*context window*) est le nombre maximal de tokens que le modèle peut prendre en compte en une seule passe : instructions système, historique de conversation, passages récupérés, question, **et** tokens générés. En RAG, c'est la ressource rare que le *retriever* doit remplir au mieux. Le budget se décompose ainsi :

```text
budget_contexte = prompt_système + historique + Σ passages_injectés + question + max_tokens_réponse
```

Un dépassement provoque une troncature (souvent silencieuse côté serveur d'inférence) ou une erreur. Le dimensionnement de `top_k × taille_chunk` est donc une contrainte dure et non un simple réglage de qualité.

### Décodage autorégressif

Un LLM de type *decoder-only* est **autorégressif** : il modélise `P(x_t | x_1, …, x_{t-1})` et génère un token à la fois. Chaque token produit est réinjecté en entrée pour produire le suivant. L'inférence se décompose en deux phases au profil très différent :

1. **Prefill** : le prompt complet (dont les passages RAG) est traité en parallèle. Cette phase est limitée par le calcul (*compute-bound*) et son coût croît avec la longueur du prompt (quadratiquement pour l'attention standard).
2. **Decode** : les tokens de sortie sont produits un par un. Cette phase est limitée par la bande passante mémoire (*memory-bound*), car à chaque pas les poids et le KV cache sont relus.

Pour un système RAG, cela signifie que **chaque passage injecté augmente la latence du premier token** (*time to first token*, TTFT). Injecter vingt chunks « au cas où » n'est pas gratuit.

La stratégie d'échantillonnage (glouton, température, *top-p*, *top-k* d'échantillonnage — à ne pas confondre avec le *top-k* du retriever) influence la fidélité au contexte. Pour des réponses ancrées, une température basse est l'usage courant (analyse, sans source chiffrée).

### KV cache

Pour éviter de recalculer les projections clé/valeur de l'attention à chaque pas de décodage, le serveur conserve le **KV cache**. Sa taille, pour une séquence, est d'ordre :

```text
taille_KV ≈ 2 × n_couches × n_têtes_kv × d_tête × octets_par_valeur × longueur_séquence
```

Le facteur 2 correspond aux clés et aux valeurs. Les variantes GQA/MQA (*grouped/multi-query attention*) réduisent `n_têtes_kv`. Cette mémoire s'ajoute aux poids du modèle et croît **linéairement** avec la longueur du contexte et le nombre de requêtes simultanées. C'est souvent elle, et non les poids, qui limite la concurrence d'un serveur RAG à contexte long. La gestion paginée du KV cache introduite par vLLM (*PagedAttention*) réduit la fragmentation de cette mémoire [@kwon2023]. Le partage de préfixes de prompt entre requêtes (*prefix caching*, *RadixAttention* [@zheng2023]) est particulièrement utile en RAG, car le prompt système et les instructions sont identiques d'une requête à l'autre. Le KV cache est aussi la base de la *Cache-Augmented Generation* (CAG) [@chan2024], qui précalcule le cache de tout un corpus au lieu de faire une recherche.

### Pourquoi les LLM hallucinent

On appelle **hallucination** la production d'un énoncé plausible mais non fondé, que ce soit sur les faits ou sur le contexte fourni. Les causes suivantes relèvent de l'analyse et non d'un résultat chiffré :

- **objectif d'entraînement** : le modèle est entraîné à produire la continuation la plus probable, pas la plus vraie. Il n'existe pas de signal natif « je ne sais pas » ;
- **compression des connaissances** : les faits sont stockés de manière diffuse dans les poids. Les faits rares, récents, privés ou postérieurs à la date de coupure des données (*knowledge cutoff*) sont mal ou pas du tout représentés ;
- **décodage** : l'échantillonnage peut choisir un token peu probable, puis le modèle reste cohérent avec cette erreur (propagation autorégressive) ;
- **contexte défaillant** : en RAG, un passage hors sujet, contradictoire ou mal placé dans le prompt peut induire le modèle en erreur. Un passage pertinent peut aussi être ignoré (voir la section sur le *lost in the middle*).

Le RAG ne supprime pas les hallucinations. Il en change la nature : le risque principal devient l'**infidélité au contexte** (*unfaithfulness*), qu'on peut mesurer avec des métriques dédiées [@es2023].

### Mémoire paramétrique et mémoire non paramétrique

L'article fondateur du RAG [@lewis2020] distingue deux mémoires :

- la **mémoire paramétrique** : la connaissance encodée dans les poids du générateur (un modèle seq2seq pré-entraîné dans l'article d'origine). Elle est implicite, coûteuse à mettre à jour (réentraînement ou *fine-tuning*) et non attribuable ;
- la **mémoire non paramétrique** : un index dense de passages (Wikipedia dans l'article), interrogé par un *retriever* neuronal. Elle est explicite, modifiable sans réentraînement et permet de citer la source.

Le RAG combine les deux : le retriever sélectionne des documents dans la mémoire non paramétrique, le générateur conditionne sa sortie sur ces documents et sur sa mémoire paramétrique. Lewis et al. proposent deux variantes : *RAG-Sequence*, qui utilise le même ensemble de documents pour toute la séquence générée, et *RAG-Token*, qui peut marginaliser sur des documents différents à chaque token [@lewis2020]. Le chapitre historique retrace la lignée de cette idée.

*Tableau : comparaison des deux mémoires d'un système RAG.*

| Propriété | Mémoire paramétrique | Mémoire non paramétrique |
|---|---|---|
| Support | Poids du LLM | Index (vecteurs, texte) |
| Mise à jour | Entraînement, *fine-tuning* | Ajout ou suppression de documents |
| Traçabilité | Aucune | Citation du passage source |
| Contrôle d'accès | Impossible par document | Filtrage par métadonnées (ACL) |
| Coût marginal | Nul à l'inférence | Recherche + tokens de contexte |
| Échec typique | Hallucination | Passage manquant ou non pertinent |

La comparaison entre *fine-tuning* et retrieval pour injecter de la connaissance a été étudiée par Ovadia et al., qui rapportent un avantage du RAG pour les connaissances nouvelles comme pour les connaissances déjà vues à l'entraînement [@ovadia2023].

## Embeddings et similarité vectorielle

### Définition

Un **embedding** est une fonction `f : texte → ℝ^d` qui associe à un texte un vecteur dense de dimension `d` (de quelques centaines à quelques milliers), de sorte que des textes sémantiquement proches donnent des vecteurs proches. En RAG, on encode les chunks une fois à l'indexation et la requête à chaque interrogation, puis on cherche les vecteurs de chunks les plus proches du vecteur de requête.

### Mesures de similarité

Soient deux vecteurs `q` et `d` de dimension `n` :

```text
produit scalaire   : dot(q, d)   = Σ_i q_i · d_i
norme L2           : ‖q‖         = sqrt(Σ_i q_i²)
cosinus            : cos(q, d)   = dot(q, d) / (‖q‖ · ‖d‖)        ∈ [-1, 1]
distance L2        : L2(q, d)    = sqrt(Σ_i (q_i − d_i)²)
relation (normés)  : L2(q, d)²   = 2 − 2 · cos(q, d)    si ‖q‖ = ‖d‖ = 1
```

Conséquence importante : **si les vecteurs sont normalisés à la norme 1**, le produit scalaire, le cosinus et la distance L2 produisent **le même classement**. On normalise donc presque toujours les embeddings à l'indexation et on utilise le produit scalaire, l'opération la moins coûteuse. Le choix de la métrique n'est cependant pas libre : il doit correspondre à celle utilisée pour entraîner le modèle. Certains modèles sont entraînés pour le produit scalaire non normalisé (c'est le cas de DPR [@karpukhin2020]). Les normaliser change alors le classement.

*Tableau : métriques de similarité et usage.*

| Métrique | Plage | Sens | Usage courant |
|---|---|---|---|
| Produit scalaire | ℝ | Plus grand = plus proche | Vecteurs normalisés, MIPS |
| Cosinus | [-1, 1] | Plus grand = plus proche | Modèles de phrases |
| Distance L2 | [0, +∞[ | Plus petit = plus proche | Index IVF/PQ, FAISS |
| Hamming | [0, n] | Plus petit = plus proche | Vecteurs binarisés |

### Bi-encodeurs

Un **bi-encodeur** encode la requête et le document **séparément**, avec le même réseau ou deux réseaux distincts, puis compare les deux vecteurs. C'est ce qui rend possible le pré-calcul hors ligne des vecteurs du corpus et la recherche sublinéaire. Jalons principaux :

- **Sentence-BERT** : réseau BERT siamois fine-tuné pour produire des embeddings de phrases comparables par cosinus. Les auteurs montrent que le passage d'un cross-encodeur BERT à un bi-encodeur rend la recherche de paires similaires dans une collection de phrases praticable, avec une réduction du temps de calcul de plusieurs ordres de grandeur [@reimers2019].
- **DPR** (*Dense Passage Retrieval*) : deux encodeurs BERT (question et passage), entraînés par contraste avec des négatifs *in-batch* et des négatifs difficiles issus de BM25, comparés par produit scalaire. Les auteurs rapportent un gain net de précision top-20 par rapport à BM25 en question-réponse ouverte [@karpukhin2020].
- **E5** : pré-entraînement contrastif faiblement supervisé sur de grandes quantités de paires de textes, avec des préfixes d'instruction `query: ` et `passage: ` qui distinguent les deux rôles [@wang2022].
- **M3-Embedding (BGE-M3)** : un seul modèle multilingue qui produit simultanément un vecteur dense, des poids lexicaux *sparse* et une représentation multi-vecteurs, sur des entrées longues [@chen2024].

L'entraînement contrastif typique minimise une perte InfoNCE :

```text
L = − log( exp(sim(q, d⁺)/τ) / ( exp(sim(q, d⁺)/τ) + Σ_j exp(sim(q, d⁻_j)/τ) ) )
```

où `d⁺` est le passage positif, `d⁻_j` des négatifs (*in-batch* ou difficiles) et `τ` une température. La qualité des négatifs difficiles est déterminante [@karpukhin2020].

La comparaison des modèles d'embeddings se fait sur des bancs d'essai hétérogènes comme BEIR (retrieval *zero-shot*) [@thakur2021] et MTEB (tâches d'embeddings multiples) [@muennighoff2022]. Le choix concret des modèles est traité dans le chapitre consacré au catalogue de modèles.

### Bonnes pratiques d'encodage

- Respecter le **préfixe d'instruction** attendu par le modèle (requête ou passage). L'omettre dégrade le retrieval, sans aucune erreur visible.
- Respecter la **longueur maximale** de l'encodeur. Au-delà, le texte est tronqué silencieusement.
- **Versionner** le modèle d'embedding avec l'index : changer de modèle impose de réindexer tout le corpus, car deux espaces vectoriels ne sont pas comparables.
- Encoder par lots (*batching*) à l'indexation, et en unitaire à faible latence à la requête.

## Recherche approximative de plus proches voisins

### Recherche exacte

La recherche exacte (*flat*, *brute force*) compare la requête à tous les vecteurs :

```text
coût_temps    = O(N · d)     par requête
coût_mémoire  = N · d · b    octets  (b = 4 en float32, 2 en float16)
```

Exemple de calcul : 10 millions de vecteurs de dimension 1024 en float32 occupent 10⁷ × 1024 × 4 ≈ 41 Go, avant tout index. La recherche exacte est le **rappel de référence** (*ground truth*) pour mesurer un index approché. Elle reste parfaitement adaptée jusqu'à quelques centaines de milliers de vecteurs, surtout sur GPU [@johnson2017].

### Principe de l'ANN

Un index **ANN** (*Approximate Nearest Neighbour*) accepte de manquer certains vrais voisins en échange d'un temps de recherche sublinéaire. On le caractérise par le compromis **rappel@k / latence / mémoire / temps de construction**. Trois grandes familles coexistent : les graphes (HNSW, Vamana/DiskANN), le partitionnement (IVF) et la compression (PQ, quantification scalaire ou binaire), souvent combinés.

### HNSW

**HNSW** (*Hierarchical Navigable Small World*) construit un graphe de proximité multicouche [@malkov2016] :

1. chaque vecteur reçoit un niveau maximal tiré selon une loi exponentiellement décroissante, de sorte que les couches hautes sont très clairsemées ;
2. à l'insertion, on descend glouton depuis le point d'entrée de la couche la plus haute, puis on connecte le nouveau nœud à ses `M` meilleurs voisins à chaque couche (heuristique de sélection qui favorise la diversité) ;
3. à la recherche, on descend de même, puis on explore la couche 0 avec une liste de candidats de taille `ef` (`ef ≥ k`).

Les auteurs rapportent une complexité de recherche de type logarithmique en `N` [@malkov2016]. Paramètres :

- `M` : degré du graphe (la couche 0 utilise typiquement `2·M`). Plus `M` est grand, meilleurs sont le rappel et la robustesse, mais plus la mémoire augmente ;
- `ef_construction` : largeur de recherche à l'insertion (qualité du graphe contre temps de construction) ;
- `ef_search` : largeur de recherche à la requête, le levier principal du compromis rappel/latence, réglable à chaud.

Ordre de grandeur mémoire (vecteurs non compressés) :

```text
mémoire_HNSW ≈ N · d · b  +  N · 2M · 4 octets (liens couche 0)  +  surcoût des couches hautes
```

HNSW donne un excellent rappel, mais exige de garder graphe **et** vecteurs en RAM, et supporte mal les suppressions massives (il faut reconstruire ou marquer les nœuds comme supprimés).

### IVF

L'**IVF** (*Inverted File*) partitionne l'espace par k-means en `nlist` cellules. Chaque vecteur est rangé dans la liste de son centroïde le plus proche. À la requête, on ne parcourt que les `nprobe` cellules les plus proches :

```text
coût_recherche ≈ nlist · d  (choix des cellules)  +  (nprobe / nlist) · N · d  (parcours)
```

Le compromis se règle par `nprobe`. La combinaison IVF + PQ (IVFADC) est décrite dans l'article fondateur de la quantification produit [@jegou2011].

### Product Quantization

La **PQ** (*Product Quantization*) découpe chaque vecteur de dimension `d` en `m` sous-vecteurs de dimension `d/m`. Chaque sous-espace est quantifié par un k-means de `k*` centroïdes, en général 256, soit 1 octet par sous-vecteur [@jegou2011] :

```text
taille_code        = m · log2(k*) / 8  octets   (m octets si k* = 256)
taux_compression   = (d · 4) / m                 (par rapport au float32)
distance asymétrique (ADC) : ‖q − c(x)‖² ≈ Σ_j ‖q_j − c_j(x_j)‖²  (tables pré-calculées par requête)
```

Exemple : `d = 1024`, `m = 64` donne un code de 64 octets contre 4096 en float32, soit une compression d'un facteur 64. La perte de précision se compense par un *re-scoring* des meilleurs candidats sur les vecteurs complets, stockés sur disque si nécessaire.

### DiskANN

**DiskANN** construit un graphe de voisinage (algorithme *Vamana*) stocké sur SSD et conserve en RAM uniquement des codes PQ compressés pour guider la recherche. Les auteurs rapportent l'indexation et la recherche d'un milliard de points sur un seul nœud à mémoire limitée [@subramanya2019]. C'est l'option de référence quand le corpus dépasse la RAM disponible.

### FAISS

**FAISS** est la bibliothèque de référence de Meta pour la recherche de similarité. Elle implémente les index *flat*, IVF, PQ, HNSW et leurs combinaisons, sur CPU et GPU [@johnson2017; @douze2024]. Ses chaînes de fabrique (`"IVF4096,PQ64"`, `"HNSW32"`) sont devenues une notation commune pour décrire un index. FAISS est une bibliothèque et non une base de données : la persistance, le filtrage par métadonnées et la concurrence restent à la charge de l'appelant.

*Tableau : comparaison des familles d'index vectoriels.*

| Index | Recherche | Mémoire | Construction | Rappel | Cas d'usage |
|---|---|---|---|---|---|
| Flat | O(N·d) | N·d·b | Nulle | Exact | Petit corpus, vérité terrain |
| HNSW | ~log N | Élevée | Lente | Très bon | Cas général en RAM |
| IVF-Flat | ∝ nprobe/nlist | N·d·b | k-means | Bon | Gros corpus, GPU |
| IVF-PQ | ∝ nprobe/nlist | N·m octets | k-means ×2 | Moyen | Très gros corpus en RAM |
| DiskANN | ~log N + E/S | PQ en RAM | Lente | Très bon | Corpus > RAM, SSD |

### Filtrage par métadonnées

En RAG d'entreprise, chaque recherche porte un filtre (ACL, projet, type de fichier, date). Trois stratégies existent : le **pré-filtrage** (restreindre puis chercher, au risque de déconnecter le graphe HNSW si le filtre est très sélectif), le **post-filtrage** (chercher puis filtrer, au risque de renvoyer moins de `k` résultats) et le **filtrage pendant le parcours**, adopté par les moteurs modernes. Le comparatif des moteurs figure dans l'état de l'art du projet.

## Recherche lexicale

### Index inversé

Un **index inversé** associe à chaque terme du vocabulaire la liste des documents qui le contiennent (*postings list*), avec fréquences et positions. Une requête de `|q|` termes ne parcourt que `|q|` listes. Les listes sont compressées (codage delta, bit-packing) et parcourues avec des algorithmes d'élagage (WAND, Block-Max WAND) pour obtenir le top-k sans tout scorer. L'analyse du texte (tokenisation, minuscules, racinisation, mots vides) conditionne directement la qualité : pour du code, il faut par exemple découper `getUserById` en `get`, `user`, `by`, `id`.

### TF-IDF

```text
w(t, d) = tf(t, d) · log( N / df(t) )
```

`tf` est la fréquence du terme dans le document, `df` le nombre de documents contenant le terme, `N` la taille du corpus. TF-IDF pondère les termes rares, mais ne sature pas `tf` (un terme répété cent fois pèse cent fois plus) et normalise mal la longueur des documents.

### BM25

**BM25** (*Okapi BM25*) est issu du cadre probabiliste de pertinence de Robertson et Spärck Jones [@robertson2009] :

```text
score(q, d) = Σ_{t ∈ q}  IDF(t) · ( tf(t,d) · (k1 + 1) ) / ( tf(t,d) + k1 · (1 − b + b · |d| / avgdl) )

IDF(t)      = log( (N − n(t) + 0.5) / (n(t) + 0.5) )            (forme de Robertson–Spärck Jones)
IDF_lucene  = log( 1 + (N − n(t) + 0.5) / (n(t) + 0.5) )        (variante toujours positive, courante en pratique)
```

avec :

- `tf(t,d)` : fréquence du terme `t` dans `d` ;
- `|d|` : longueur de `d` en termes, `avgdl` : longueur moyenne dans la collection ;
- `n(t)` : nombre de documents contenant `t`, `N` : nombre total de documents ;
- `k1` : **saturation** de la fréquence. Avec `k1 = 0`, seule la présence compte ; plus `k1` est grand, plus la contribution de `tf` reste longtemps quasi linéaire. Valeurs usuelles entre 1,2 et 2,0 [@robertson2009] ;
- `b` : **normalisation de longueur**, entre 0 (aucune) et 1 (complète). Valeur usuelle 0,75 [@robertson2009].

La saturation de `tf` et la normalisation de longueur font de BM25 une base solide, difficile à battre en *zero-shot* hors domaine : c'est l'un des constats de BEIR [@thakur2021]. En RAG, BM25 complète les embeddings sur les **termes exacts et rares** (identifiants, codes d'erreur, noms de fonctions, numéros de CVE) que les modèles denses représentent mal.

*Tableau : effet des paramètres de BM25.*

| Paramètre | Valeur basse | Valeur haute | Réglage pour du code |
|---|---|---|---|
| `k1` | Présence binaire | `tf` quasi linéaire | Plutôt bas (répétitions fréquentes) |
| `b` | Pas de normalisation | Pénalise les longs documents | À ajuster selon la taille des chunks |

Le réglage pour du code relève de l'analyse : il doit être validé sur un jeu d'évaluation propre au corpus.

### Retrieval sparse appris : SPLADE

**SPLADE** utilise la tête de *masked language modeling* d'un encodeur BERT pour produire, pour chaque texte, un vecteur de poids **sur tout le vocabulaire**, rendu creux par régularisation [@formal2021] :

```text
w_j = Σ_{i ∈ tokens}  log( 1 + ReLU( logit_{i,j} ) )        pour chaque terme j du vocabulaire
régularisation FLOPS : pénalise Σ_j ( moyenne_batch(w_j) )²  pour forcer la parcimonie
```

Le modèle apprend à la fois la **pondération** des termes présents et l'**expansion** vers des termes absents mais pertinents (synonymes, termes liés). Le résultat se stocke dans un index inversé classique : on garde l'efficacité et l'interprétabilité du lexical, avec une partie de la robustesse sémantique du dense. BGE-M3 produit lui aussi une sortie sparse de ce type [@chen2024].

## Bi-encodeurs, cross-encodeurs et interaction tardive

Trois architectures se partagent le travail de classement. Le chapitre consacré au retrieval et au reranking les détaille. On en donne ici le principe.

- **Bi-encodeur** : `score = sim(f(q), g(d))`. Les documents sont encodés hors ligne et la recherche est sublinéaire, mais requête et document n'interagissent jamais au niveau des tokens. C'est le **premier étage** (*first-stage retrieval*).
- **Cross-encodeur** : `score = h([q ; d])`. La requête et le document sont concaténés et passent ensemble dans le transformeur, d'où une attention croisée complète. C'est nettement plus précis, mais il faut une passe par couple (requête, document) : on le réserve au **reranking** de quelques dizaines de candidats. monoBERT est l'exemple fondateur [@nogueira2019], suivi des rerankers seq2seq [@nogueira2020] puis des LLM utilisés comme rerankers [@sun2023].
- **Interaction tardive** (*late interaction*) : ColBERT conserve un embedding **par token** et calcule `score = Σ_{i∈q} max_{j∈d} sim(q_i, d_j)` (opérateur *MaxSim*) [@khattab2020]. Le résultat se situe entre les deux précédents en qualité comme en coût. ColBERTv2 compresse ces représentations résiduelles [@santhanam2021], et ColPali applique le principe aux images de pages [@faysse2024].

*Tableau : comparaison des architectures de scoring.*

| Architecture | Encodage corpus | Coût requête | Stockage | Précision | Rôle |
|---|---|---|---|---|---|
| Bi-encodeur | Hors ligne | 1 encodage + ANN | 1 vecteur/chunk | Bonne | Premier étage |
| Late interaction | Hors ligne | Encodage + MaxSim | 1 vecteur/token | Très bonne | Premier étage ou rerank |
| Cross-encodeur | Aucun | 1 passe par paire | Aucun | Excellente | Reranking |
| Lexical (BM25) | Index inversé | Postings | Faible | Bonne sur termes exacts | Premier étage |

```mermaid
flowchart LR
    Q["Requête"] --> BE["Bi-encodeur"]
    Q --> LEX["BM25 ou SPLADE"]
    BE --> ANN["Index ANN"]
    LEX --> INV["Index inversé"]
    ANN --> F["Fusion des listes"]
    INV --> F
    F --> CE["Cross-encodeur (rerank top-50)"]
    CE --> TOP["Top-k final"]
    TOP --> LLM["Générateur LLM"]
```
*Figure : chaîne de retrieval à deux étages, rappel large puis précision par reranking.*

## Contexte long ou RAG

L'élargissement des fenêtres de contexte pose une question récurrente : faut-il encore récupérer des passages, ou peut-on tout mettre dans le prompt ? Trois résultats publiés structurent la réponse.

- **Lost in the middle** : Liu et al. montrent que la performance des LLM sur des tâches de question-réponse multi-documents dépend de la position de l'information pertinente. Elle est meilleure quand l'information est au début ou à la fin du contexte, dégradée quand elle se trouve au milieu (courbe en U), y compris pour des modèles conçus pour le contexte long [@liu2023].
- **Retrieval et contexte long sont complémentaires** : Xu et al. rapportent qu'un LLM à fenêtre courte augmenté par retrieval peut atteindre des performances comparables à celles d'un modèle dont la fenêtre a été étendue, et que le retrieval améliore aussi les modèles à contexte long [@xu2023b].
- **Cache-Augmented Generation** : lorsque le corpus est petit et stable, on peut précharger l'ensemble dans le KV cache et supprimer l'étape de recherche [@chan2024]. C'est un cas limite du compromis, pas une généralisation.

Conséquences d'ingénierie :

1. **ordonner** les passages injectés pour placer les plus pertinents en tête et en fin de contexte ;
2. **compresser** le contexte (sélection de phrases, résumé) plutôt que l'allonger [@xu2023; @jiang2023] ;
3. tenir compte du **coût** : le prefill croît avec la longueur, et le KV cache aussi ;
4. sur un corpus de plusieurs gigaoctets, la question ne se pose pas : il faut un index.

*Tableau : contexte long, RAG et CAG.*

| Critère | Contexte long seul | RAG | CAG |
|---|---|---|---|
| Taille de corpus | Tient dans la fenêtre | Illimitée | Tient dans la fenêtre |
| Fraîcheur | Rechargement complet | Indexation incrémentale | Recalcul du cache |
| Latence par requête | Prefill long | Recherche + prefill court | Prefill évité si cache réutilisé |
| Citation | Possible | Native | Possible |
| ACL par document | Difficile | Filtrage natif | Difficile |
| Risque principal | Lost in the middle | Passage manquant | Cache volumineux |

## Le pipeline RAG générique

Tout système RAG, quelle que soit sa famille, se décompose en deux phases découplées.

### Phase d'indexation (hors ligne)

1. **Acquisition** : découverte des sources (systèmes de fichiers, dépôts git, wikis), détection des changements.
2. **Extraction** : conversion des formats (PDF, Office, HTML, code) en texte structuré, avec préservation des titres, tableaux et métadonnées. Docling est un exemple d'outil dédié [@auer2024].
3. **Découpage** (*chunking*) : segmentation en unités récupérables, à taille fixe, par structure ou par sémantique. Les variantes avancées (*late chunking* [@gunther2024], *contextual retrieval* [@anthropic2024contextual]) font l'objet d'un chapitre dédié.
4. **Enrichissement** : métadonnées (chemin, langage, auteur, ACL, date), éventuellement résumé ou contexte ajouté au chunk.
5. **Encodage** : calcul des embeddings denses et, si besoin, sparse.
6. **Écriture** dans l'index vectoriel et l'index lexical, avec un identifiant stable permettant les mises à jour et suppressions.

### Phase de requête (en ligne)

1. **Pré-traitement** de la requête (réécriture, décomposition, expansion — optionnels selon la famille).
2. **Retrieval** : un ou plusieurs retrievers (dense, lexical) avec filtres.
3. **Fusion** des listes, par exemple par *Reciprocal Rank Fusion* [@cormack2009].
4. **Reranking** des candidats par un cross-encodeur.
5. **Construction du prompt** : instructions, passages numérotés, question, consignes de citation.
6. **Génération** par le LLM, avec citations.
7. **Post-traitement** : vérification des citations, filtrage, journalisation pour l'évaluation.

```mermaid
flowchart TB
    subgraph IDX["Phase d'indexation (hors ligne)"]
        S["Sources"] --> EX["Extraction"]
        EX --> CH["Découpage en chunks"]
        CH --> EN["Enrichissement métadonnées"]
        EN --> EMB["Encodage embeddings"]
        EMB --> VI[("Index vectoriel")]
        EN --> LI[("Index lexical")]
    end
    subgraph QRY["Phase de requête (en ligne)"]
        U["Question utilisateur"] --> RW["Réécriture optionnelle"]
        RW --> R1["Retrieval dense"]
        RW --> R2["Retrieval lexical"]
        R1 --> FU["Fusion RRF"]
        R2 --> FU
        FU --> RR["Reranking"]
        RR --> PR["Construction du prompt"]
        PR --> G["Génération LLM"]
        G --> A["Réponse avec citations"]
    end
    VI -.-> R1
    LI -.-> R2
```
*Figure : pipeline RAG générique, indexation hors ligne et requête en ligne.*

```mermaid
sequenceDiagram
    autonumber
    actor U as Utilisateur
    participant O as Orchestrateur
    participant E as "Modèle d'embedding"
    participant V as "Index vectoriel"
    participant B as "Index BM25"
    participant R as Reranker
    participant L as LLM
    U->>O: Question
    O->>E: Encoder la requête
    E-->>O: Vecteur q
    par Recherche hybride
        O->>V: Top-50 par similarité avec filtre ACL
        V-->>O: Candidats denses
    and
        O->>B: Top-50 lexical avec filtre ACL
        B-->>O: Candidats lexicaux
    end
    O->>O: Fusion RRF et dédoublonnage
    O->>R: Scorer les paires question-passage
    R-->>O: Top-8 reclassés
    O->>L: Prompt avec passages numérotés
    L-->>O: Réponse et références
    O->>O: Vérifier les citations
    O-->>U: Réponse sourcée
```
*Figure : déroulement d'une requête dans un RAG hybride avec reranking.*

### Pseudocode de référence

```python
# Abstractions supposées (non fournies par une bibliothèque réelle) :
#   embed(texte) -> vecteur, vector_search(vecteur, k, filtre) -> liste[Chunk]
#   bm25_search(texte, k, filtre) -> liste[Chunk], rerank(question, chunks) -> liste[(Chunk, score)]
#   llm(prompt) -> str

def rrf(listes, k=60):
    """Reciprocal Rank Fusion : score(d) = somme des 1 / (k + rang)."""
    scores = {}
    for liste in listes:
        for rang, chunk in enumerate(liste, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rang)
    par_id = {c.id: c for liste in listes for c in liste}
    return [par_id[i] for i in sorted(scores, key=scores.get, reverse=True)]

def answer(question, user, top_k=8):
    filtre = {"acl": user.groups}                        # contrôle d'accès à chaque requête
    dense = vector_search(embed(question), k=50, filtre=filtre)
    lexical = bm25_search(question, k=50, filtre=filtre)
    candidats = rrf([dense, lexical])[:50]
    meilleurs = [c for c, _ in rerank(question, candidats)[:top_k]]
    contexte = "\n\n".join(f"[{i+1}] ({c.source}) {c.text}" for i, c in enumerate(meilleurs))
    prompt = (
        "Réponds uniquement à partir des passages numérotés ci-dessous. "
        "Cite chaque affirmation avec [n]. Si l'information est absente, dis-le.\n\n"
        f"{contexte}\n\nQuestion : {question}"
    )
    return llm(prompt), meilleurs
```

## Modèle objet de référence

Le diagramme suivant fixe le vocabulaire objet utilisé dans tout l'ouvrage et dans l'implémentation de la plateforme.

```mermaid
classDiagram
    class Document {
        +str id
        +str uri
        +str mime_type
        +str checksum
        +dict metadata
        +list acl
        +chunks() list
    }
    class Chunk {
        +str id
        +str document_id
        +str text
        +int start_offset
        +int end_offset
        +dict metadata
    }
    class Embedding {
        +str chunk_id
        +str model_id
        +int dimension
        +list vector
        +bool normalized
    }
    class Index {
        <<interface>>
        +upsert(chunks)
        +delete(ids)
        +search(query, k, filters) list
    }
    class VectorIndex
    class LexicalIndex
    class Retriever {
        <<interface>>
        +retrieve(query, k, filters) list
    }
    class Reranker {
        +str model_id
        +rerank(query, chunks) list
    }
    class Generator {
        +str model_id
        +generate(prompt) Answer
    }
    class Citation {
        +int number
        +str chunk_id
        +str uri
        +float score
    }
    class Answer {
        +str text
        +list citations
    }
    Document "1" *-- "many" Chunk : découpé en
    Chunk "1" -- "1..*" Embedding : encodé par
    Index <|.. VectorIndex
    Index <|.. LexicalIndex
    VectorIndex o-- Embedding
    LexicalIndex o-- Chunk
    Retriever --> Index : interroge
    Retriever ..> Reranker : candidats
    Reranker ..> Generator : top-k
    Generator --> Answer : produit
    Answer "1" *-- "many" Citation
    Citation --> Chunk : référence
```
*Figure : diagramme de classes des objets fondamentaux d'un système RAG.*

Points de conception :

- un `Chunk` peut avoir **plusieurs** `Embedding`, un par modèle, ce qui permet une migration de modèle sans interruption ;
- `Index` est une interface : un index vectoriel et un index lexical l'implémentent, et un `Retriever` hybride peut en composer plusieurs ;
- l'ACL est portée par le `Document` et recopiée dans les métadonnées des `Chunk` pour permettre le filtrage dans l'index ;
- la `Citation` référence un `Chunk` et non un `Document`, ce qui permet de pointer le passage exact (offsets).

```mermaid
stateDiagram-v2
    [*] --> Découvert
    Découvert --> Extrait : parsing réussi
    Découvert --> EnErreur : format non supporté
    Extrait --> Découpé
    Découpé --> Encodé
    Encodé --> Indexé
    Indexé --> Obsolète : fichier modifié
    Obsolète --> Extrait : réindexation
    Indexé --> Supprimé : fichier supprimé
    EnErreur --> Découvert : nouvelle tentative
    Supprimé --> [*]
```
*Figure : cycle de vie d'un document dans l'index.*

## Évaluation : notions de base

Les métriques sont détaillées dans le chapitre consacré à l'évaluation. Il faut cependant connaître dès maintenant les suivantes :

- **recall@k** : proportion des passages pertinents présents dans les `k` premiers résultats. C'est la métrique clé du premier étage, car un passage absent ne peut pas être cité ;
- **precision@k** : proportion de résultats pertinents parmi les `k` premiers ;
- **MRR** (*Mean Reciprocal Rank*) : moyenne de `1 / rang` du premier résultat pertinent ;
- **nDCG@k** : gain cumulé actualisé normalisé, qui tient compte de la pertinence graduée et de la position. C'est la métrique principale de BEIR [@thakur2021] ;
- **fidélité** (*faithfulness*) et **pertinence de la réponse** : métriques côté génération, évaluables par un LLM juge [@es2023].

```text
recall@k    = |pertinents ∩ top_k| / |pertinents|
precision@k = |pertinents ∩ top_k| / k
MRR         = moyenne_q ( 1 / rang_premier_pertinent(q) )
DCG@k       = Σ_{i=1..k} (2^{rel_i} − 1) / log2(i + 1)        nDCG@k = DCG@k / IDCG@k
```

## Vocabulaire

*Tableau : vocabulaire de base utilisé dans l'ouvrage.*

| Terme | Définition courte |
|---|---|
| Corpus | Ensemble des documents sources à indexer |
| Collection | Sous-ensemble logique de l'index (un projet, un tenant) |
| Document | Unité source (fichier, page, ticket) avec métadonnées |
| Chunk | Fragment de document, unité d'indexation et de retrieval |
| Passage | Chunk renvoyé par le retriever et injecté dans le prompt |
| Top-k | Nombre de résultats conservés à une étape donnée |
| Recall@k | Part des passages pertinents retrouvés dans le top-k |
| Grounding | Ancrage de la réponse dans les passages fournis |
| Citation | Référence explicite d'une affirmation vers un passage |
| Retriever | Composant qui sélectionne des passages pour une requête |
| Reranker | Composant qui reclasse finement une liste de candidats |
| Générateur | LLM qui produit la réponse à partir du prompt enrichi |

## Ce qu'il faut retenir

- Le LLM est un générateur autorégressif borné par sa fenêtre de contexte. Son KV cache et son prefill rendent chaque token de contexte coûteux.
- Le RAG ajoute une mémoire non paramétrique, explicite, modifiable et citable, à la mémoire paramétrique du modèle [@lewis2020].
- Le premier étage combine idéalement dense (sémantique) et lexical (termes exacts). Le reranking apporte la précision.
- Le choix de l'index ANN est un compromis rappel/latence/mémoire : HNSW en RAM, IVF-PQ pour compresser, DiskANN au-delà de la RAM.
- Un contexte plus long ne remplace pas un bon retrieval : la position et la sélection des passages comptent [@liu2023; @xu2023b].
