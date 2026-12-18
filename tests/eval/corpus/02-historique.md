# Histoire et chronologie du RAG

Le RAG (*Retrieval-Augmented Generation*, génération augmentée par la recherche) n'est pas apparu d'un coup en 2020. Il hérite de plusieurs décennies de recherche d'information (*Information Retrieval*, IR) et de la question-réponse en domaine ouvert (*open-domain QA*). Il s'est ensuite transformé à grande vitesse avec l'arrivée des grands modèles de langage. Ce chapitre retrace cette évolution, phase par phase, et montre la filiation entre les familles décrites dans les chapitres suivants.

Convention : les années indiquées sont celles de la **première version publique** (arXiv ou publication officielle) des travaux cités, telles qu'elles figurent dans la bibliographie. Aucun mois n'est donné. Les années de publication en conférence peuvent différer.

## Vue d'ensemble

```mermaid
timeline
    title Des fondations IR au RAG neuronal
    section Recherche d'information classique
        2009 : Cadre probabiliste et BM25 consolidés
             : Reciprocal Rank Fusion
        2011 : Product Quantization
    section Recherche vectorielle et QA ouverte
        2016 : HNSW
        2017 : DrQA retriever-reader
             : FAISS sur GPU
        2019 : ORQA retriever appris
             : kNN-LM
             : Sentence-BERT
             : DiskANN
    section Naissance du RAG
        2020 : REALM
             : DPR
             : RAG de Lewis et al.
             : Fusion-in-Decoder
             : ColBERT
        2021 : RETRO
             : SPLADE
             : BEIR
        2022 : Atlas
             : E5
```
*Figure : chronologie des fondations, de la recherche d'information classique à la naissance du RAG (2009-2022).*

```mermaid
timeline
    title L'ère des LLM, du prompt à l'auto-correction
    section RAG par prompting
        2022 : HyDE
             : ReAct
             : IRCoT
             : Self-Ask
        2023 : Toolformer
             : FLARE
             : Lost in the middle
             : RAGAS
             : Survey de Gao et al.
    section Auto-correction et adaptation
        2023 : Self-RAG
             : Chain-of-Note
             : RECOMP
        2024 : CRAG
             : Adaptive-RAG
             : RAFT
             : RAG-Fusion évalué
             : Speculative RAG
             : Modular RAG
```
*Figure : chronologie de l'ère LLM, du RAG piloté par prompt aux méthodes auto-correctives (2022-2024).*

```mermaid
timeline
    title Graphes, multimodal, agents et protocoles
    section Structure et graphes
        2024 : RAPTOR
             : GraphRAG
             : LazyGraphRAG
             : LightRAG
             : HippoRAG
    section Multimodal et contexte
        2024 : ColPali
             : Contextual Retrieval
             : Cache-Augmented Generation
        2025 : VideoRAG
             : Survey RAG multimodal
    section Agents et protocoles
        2024 : Model Context Protocol
        2025 : Survey Agentic RAG
        2026 : Révision de la spécification MCP
```
*Figure : chronologie récente, graphes, multimodalité, agents et protocoles (2024-2026).*

## Tableau chronologique

*Tableau : chronologie des travaux fondateurs, partie 1 (fondations et RAG neuronal).*

| Année | Travail | Auteurs / organisation | Apport | Clé |
|---|---|---|---|---|
| 2009 | BM25 et cadre probabiliste | Robertson, Zaragoza | Synthèse de référence du scoring lexical | [@robertson2009] |
| 2009 | Reciprocal Rank Fusion | Cormack et al. | Fusion de classements sans calibrage de scores | [@cormack2009] |
| 2011 | Product Quantization | Jégou et al. | Compression de vecteurs, IVFADC | [@jegou2011] |
| 2016 | HNSW | Malkov, Yashunin | Graphe ANN hiérarchique | [@malkov2016] |
| 2017 | DrQA | Chen et al. (Facebook AI Research) | Pipeline retriever TF-IDF + reader neuronal | [@chen2017] |
| 2017 | FAISS GPU | Johnson et al. | Recherche de similarité à l'échelle du milliard | [@johnson2017] |
| 2019 | ORQA | Lee et al. (Google) | Retriever appris conjointement, pré-entraînement ICT | [@lee2019] |
| 2019 | kNN-LM | Khandelwal et al. | Interpolation d'un LM avec un kNN sur ses états | [@khandelwal2019] |
| 2019 | Sentence-BERT | Reimers, Gurevych | Bi-encodeur de phrases | [@reimers2019] |
| 2019 | DiskANN | Subramanya et al. (Microsoft) | ANN sur SSD | [@subramanya2019] |
| 2020 | REALM | Guu et al. (Google) | Retrieval dans le pré-entraînement du LM | [@guu2020] |
| 2020 | DPR | Karpukhin et al. (Facebook AI) | Retriever dense supervisé en dual encoder | [@karpukhin2020] |
| 2020 | RAG | Lewis et al. (Facebook AI) | Mémoire paramétrique + non paramétrique, terme « RAG » | [@lewis2020] |
| 2020 | Fusion-in-Decoder | Izacard, Grave | Fusion de nombreux passages dans le décodeur | [@izacard2020] |
| 2020 | ColBERT | Khattab, Zaharia | Interaction tardive MaxSim | [@khattab2020] |
| 2021 | RETRO | Borgeaud et al. (DeepMind) | LM avec retrieval dans une base de billions de tokens | [@borgeaud2021] |
| 2021 | SPLADE | Formal et al. | Sparse appris avec expansion | [@formal2021] |
| 2021 | BEIR | Thakur et al. | Banc d'essai IR *zero-shot* hétérogène | [@thakur2021] |
| 2022 | Atlas | Izacard et al. (Meta AI) | RAG pré-entraîné efficace en *few-shot* | [@izacard2022] |
| 2022 | E5 | Wang et al. | Embeddings par contraste faiblement supervisé | [@wang2022] |

*Tableau : chronologie des travaux fondateurs, partie 2 (ère LLM, 2022-2023).*

| Année | Travail | Auteurs / organisation | Apport | Clé |
|---|---|---|---|---|
| 2022 | HyDE | Gao et al. | Retrieval via un document hypothétique généré | [@gao2022] |
| 2022 | ReAct | Yao et al. | Alternance raisonnement / action (outils, recherche) | [@yao2022] |
| 2022 | IRCoT | Trivedi et al. | Retrieval entrelacé avec la chaîne de pensée | [@trivedi2022] |
| 2022 | Self-Ask | Press et al. | Décomposition en sous-questions + recherche | [@press2022] |
| 2022 | MTEB | Muennighoff et al. | Banc d'essai des embeddings | [@muennighoff2022] |
| 2023 | Toolformer | Schick et al. (Meta) | Apprentissage auto-supervisé de l'usage d'outils | [@schick2023] |
| 2023 | FLARE | Jiang et al. | Retrieval actif déclenché par faible confiance | [@jiang2023b] |
| 2023 | Lost in the middle | Liu et al. | Sensibilité à la position dans le contexte | [@liu2023] |
| 2023 | Query2doc | Wang et al. | Expansion de requête par LLM | [@wang2023] |
| 2023 | Iter-RetGen | Shao et al. | Boucle retrieval-génération itérative | [@shao2023] |
| 2023 | Self-RAG | Asai et al. | Tokens de réflexion pour décider et critiquer | [@asai2023] |
| 2023 | Survey RAG | Gao et al. | Taxonomie Naive / Advanced / Modular | [@gao2023] |
| 2023 | RAGAS | Es et al. | Évaluation sans référence des pipelines RAG | [@es2023] |
| 2023 | RAG-Fusion | Raudaschl | Multi-requêtes + RRF, pattern d'ingénierie | [@raudaschl2023ragfusion] |
| 2023 | MemGPT | Packer et al. | Gestion hiérarchique de la mémoire d'un agent | [@packer2023] |

*Tableau : chronologie des travaux fondateurs, partie 3 (2024-2026).*

| Année | Travail | Auteurs / organisation | Apport | Clé |
|---|---|---|---|---|
| 2024 | CRAG | Yan et al. | Évaluateur de retrieval et actions correctives | [@yan2024] |
| 2024 | RAPTOR | Sarthi et al. | Arbre de résumés récursifs | [@sarthi2024] |
| 2024 | RAG-Fusion (évaluation) | Rackauckas | Étude du pattern en contexte industriel | [@rackauckas2024] |
| 2024 | Adaptive-RAG | Jeong et al. | Routage selon la complexité de la question | [@jeong2024] |
| 2024 | RAFT | Zhang et al. | Fine-tuning avec documents distracteurs | [@zhang2024] |
| 2024 | GraphRAG | Edge et al. (Microsoft) | Graphe d'entités + résumés de communautés | [@edge2024] |
| 2024 | LazyGraphRAG | Microsoft Research | GraphRAG à indexation différée | [@microsoft2024lazygraphrag] |
| 2024 | LightRAG | Guo et al. | Graphe léger, recherche à double niveau | [@guo2024] |
| 2024 | HippoRAG | Gutiérrez et al. | Mémoire inspirée de l'hippocampe, PageRank | [@gutierrez2024] |
| 2024 | ColPali | Faysse et al. | Retrieval sur images de pages, interaction tardive | [@faysse2024] |
| 2024 | Speculative RAG | Wang et al. | Brouillons par petit modèle, vérification par grand modèle | [@wang2024] |
| 2024 | Contextual Retrieval | Anthropic | Contexte ajouté aux chunks avant indexation | [@anthropic2024contextual] |
| 2024 | CAG | Chan et al. | Préchargement du corpus dans le KV cache | [@chan2024] |
| 2024 | Modular RAG | Gao et al. | RAG en modules reconfigurables | [@gao2024] |
| 2024 | MCP | Anthropic | Protocole ouvert outils/ressources pour LLM | [@anthropic2024mcp] |
| 2025 | Survey Agentic RAG | Singh et al. | Taxonomie des architectures agentiques | [@singh2025] |
| 2025 | Survey RAG multimodal | Abootorabi et al. | État de l'art multimodal | [@abootorabi2025] |
| 2025 | VideoRAG | Jeong et al. | Retrieval et génération sur corpus vidéo | [@jeong2025] |
| 2026 | Spécification MCP | Communauté MCP | Révision de référence du protocole | [@mcp2026spec] |

## Phase 1 : recherche d'information et question-réponse ouverte (avant 2020)

### Héritage de la recherche d'information

La recherche d'information classique a fourni trois briques qui restent au cœur des systèmes RAG actuels : l'**index inversé**, le **scoring probabiliste BM25**, dont la synthèse de référence est celle de Robertson et Zaragoza [@robertson2009], et les **méthodes de fusion** de classements comme RRF [@cormack2009]. En parallèle, la recherche de plus proches voisins dans des espaces vectoriels a progressé avec la quantification produit [@jegou2011], les graphes HNSW [@malkov2016], FAISS sur GPU [@johnson2017] et DiskANN sur SSD [@subramanya2019]. Ces travaux ont rendu praticable, plus tard, la recherche dense à grande échelle.

### Le paradigme retriever-reader

**DrQA** formalise en 2017 la question-réponse sur Wikipedia comme un pipeline en deux étages : un *retriever* non appris (TF-IDF sur bigrammes hachés) sélectionne des articles, puis un *reader* neuronal extrait un segment de réponse [@chen2017]. Ce schéma retriever-reader est l'ancêtre direct du RAG. Il est cependant **extractif** (la réponse est un extrait) et son retriever n'est pas entraîné.

### Le retriever devient appris

**ORQA** franchit une étape décisive : le retriever est un encodeur dense, pré-entraîné par une tâche auto-supervisée (*Inverse Cloze Task*, qui consiste à retrouver le contexte d'une phrase), puis appris conjointement avec le reader à partir des seules paires question-réponse, sans annotation des passages pertinents [@lee2019]. Le titre de l'article résume l'idée : un retrieval **latent**, faiblement supervisé.

### La mémoire externe pour un modèle de langage

**kNN-LM** montre qu'on peut améliorer un modèle de langage pré-entraîné, sans le réentraîner, en interpolant sa distribution de sortie avec celle d'une recherche de plus proches voisins dans une base de couples (contexte, token suivant) [@khandelwal2019]. C'est une première démonstration que la mémoire peut être **externalisée** dans un index plutôt que dans les poids.

## Phase 2 : RAG paramétrique et non paramétrique (2020-2022)

### REALM et DPR

**REALM** intègre le retriever dès le **pré-entraînement** du modèle de langage masqué. Le retrieval est traité comme une variable latente et le gradient se propage jusqu'au retriever, ce qui impose de rafraîchir périodiquement l'index des documents [@guu2020]. La même année, **DPR** montre qu'un simple dual encoder BERT entraîné de façon supervisée sur des paires question-passage, avec des négatifs bien choisis, suffit à dépasser BM25 en question-réponse ouverte, selon les résultats rapportés par les auteurs [@karpukhin2020]. DPR devient le retriever standard des travaux suivants.

### Le terme « RAG »

Lewis et al. introduisent le terme **Retrieval-Augmented Generation** [@lewis2020]. Leur apport conceptuel est double :

1. passer de l'extraction à la **génération** : un modèle seq2seq pré-entraîné produit librement la réponse à partir des passages récupérés par DPR ;
2. théoriser la combinaison d'une **mémoire paramétrique** (les poids) et d'une **mémoire non paramétrique** (l'index dense), que l'on peut mettre à jour sans réentraîner.

Le retriever et le générateur sont fine-tunés ensemble de bout en bout, l'index des documents restant fixe.

### Lire plus de passages : Fusion-in-Decoder

**FiD** encode chaque passage récupéré **indépendamment** avec la question dans l'encodeur, puis laisse le décodeur porter son attention sur la concaténation de toutes ces représentations [@izacard2020]. Le coût de l'encodeur croît linéairement avec le nombre de passages, au lieu de quadratiquement, ce qui permet d'exploiter beaucoup plus de passages. Les auteurs rapportent que la performance continue de croître avec ce nombre.

### Retrieval à très grande échelle : RETRO

**RETRO** (DeepMind) intègre le retrieval dans l'architecture même d'un modèle de langage autorégressif : le texte est découpé en blocs et, pour chaque bloc, des voisins récupérés dans une base de l'ordre du billion de tokens sont intégrés par une attention croisée par blocs (*chunked cross-attention*) [@borgeaud2021]. Les auteurs rapportent des performances comparables à celles de modèles beaucoup plus grands. RETRO illustre l'idée que **la mémoire externe peut se substituer à une partie des paramètres**.

### Atlas

**Atlas** (Meta AI) combine un retriever dense de type Contriever et un lecteur FiD, pré-entraînés conjointement, et rapporte de bonnes performances en apprentissage *few-shot* sur des tâches à forte intensité de connaissances avec un nombre de paramètres modéré [@izacard2022]. Atlas marque l'aboutissement de la lignée du « RAG entraîné de bout en bout », juste avant que les LLM généralistes ne déplacent l'attention vers le RAG **sans entraînement**.

### Progrès parallèles du retrieval

La même période voit naître l'interaction tardive ColBERT [@khattab2020] et sa version compressée ColBERTv2 [@santhanam2021], le sparse appris SPLADE [@formal2021], et des bancs d'essai qui révèlent la fragilité *zero-shot* des retrievers denses face à BM25 hors domaine : BEIR [@thakur2021], puis MTEB pour les embeddings [@muennighoff2022]. Les embeddings généralistes de type E5 [@wang2022] répondent à cette fragilité par un pré-entraînement contrastif massif.

## Phase 3 : l'ère LLM et le RAG piloté par le prompt (2022-2023)

Avec les LLM instruits, le paradigme change : **on n'entraîne plus le générateur**. On lui fournit les passages dans le prompt (*in-context retrieval augmentation*) et l'innovation se déplace vers l'**orchestration** autour du modèle. C'est l'époque où se fixe le pipeline appelé plus tard *Naive RAG* : indexer, récupérer le top-k, concaténer, générer [@gao2023].

### Transformer la requête

- **HyDE** fait générer par le LLM un document hypothétique répondant à la question, puis encode ce document plutôt que la question pour la recherche dense, sans données d'entraînement de pertinence [@gao2022].
- **Query2doc** suit la même intuition pour l'expansion de requêtes, y compris en lexical [@wang2023].
- **RAG-Fusion** génère plusieurs reformulations, lance une recherche par reformulation et fusionne les listes par RRF. Il naît comme **pattern d'ingénierie** dans un dépôt et un billet de blog [@raudaschl2023ragfusion], puis fait l'objet d'une évaluation publiée en contexte industriel [@rackauckas2024].

### Raisonner et chercher en alternance

- **Self-Ask** fait poser au modèle des sous-questions explicites, auxquelles un moteur de recherche peut répondre, pour réduire l'écart de compositionnalité [@press2022]. Il s'inscrit dans la lignée de la décomposition *least-to-most* [@zhou2022].
- **ReAct** entrelace des traces de raisonnement et des actions (dont des recherches) dans une même boucle [@yao2022]. C'est la matrice de la plupart des agents actuels.
- **IRCoT** déclenche une recherche à chaque étape de la chaîne de pensée, en utilisant la pensée courante comme requête, pour les questions multi-sauts [@trivedi2022].
- **Iter-RetGen** alterne retrieval et génération, la sortie d'un tour servant de requête au suivant [@shao2023].

### Le LLM décide quand chercher

- **Toolformer** apprend de manière auto-supervisée quand et comment appeler des outils, dont un moteur de recherche [@schick2023].
- **FLARE** (*Active RAG*) génère une phrase provisoire et, si certains tokens ont une probabilité faible, l'utilise pour lancer une recherche avant de régénérer la phrase [@jiang2023b]. DRAGIN raffine ensuite ce déclencheur en tenant compte des besoins d'information du modèle [@su2024].

### Diagnostiquer les limites

Deux constats encadrent cette phase. D'une part, Liu et al. montrent que les LLM exploitent mal l'information située au milieu d'un long contexte [@liu2023]. D'autre part, Xu et al. montrent que retrieval et contexte long sont complémentaires plutôt que concurrents [@xu2023b]. Les méthodes de **compression du contexte** (RECOMP [@xu2023], LongLLMLingua [@jiang2023]) et de lecture critique (Chain-of-Note [@yu2023]) en découlent. L'évaluation automatique se structure avec RAGAS [@es2023].

### La taxonomie de Gao et al.

Le survey de Gao et al. organise le domaine en trois paradigmes de maturité croissante [@gao2023] :

- **Naive RAG** : indexation, retrieval, génération, sans optimisation ;
- **Advanced RAG** : ajout d'étapes **pré-retrieval** (réécriture, expansion, routage) et **post-retrieval** (reranking, compression) ;
- **Modular RAG** : les composants deviennent des modules interchangeables et réorganisables, avec des flux non linéaires.

Les mêmes auteurs développent ensuite la vision modulaire comme un ensemble de briques « LEGO » reconfigurables, avec des opérateurs et des patterns de flux (linéaire, conditionnel, branché, en boucle) [@gao2024]. Cette taxonomie sert de colonne vertébrale aux chapitres de familles du présent ouvrage.

## Phase 4 : auto-réflexion, correction et adaptation (2023-2024)

Le pipeline linéaire montre ses limites : il récupère même quand ce n'est pas utile, et il injecte des passages non pertinents sans les remettre en cause. Une famille de travaux donne au système la capacité de **juger** son propre retrieval.

- **Self-RAG** entraîne un modèle à émettre des *reflection tokens* : faut-il chercher, le passage est-il pertinent, la sortie est-elle étayée, est-elle utile [@asai2023]. Le retrieval devient **à la demande** et la génération **auto-critiquée**.
- **CRAG** (*Corrective RAG*) ajoute un évaluateur léger de la qualité du retrieval. Selon la confiance, il conserve et raffine les documents, les écarte au profit d'une recherche web, ou combine les deux [@yan2024].
- **Adaptive-RAG** entraîne un petit classifieur qui estime la complexité de la question et choisit entre absence de recherche, recherche unique ou recherche itérative multi-étapes [@jeong2024].
- **Speculative RAG** fait rédiger plusieurs brouillons en parallèle par un petit modèle spécialisé, chacun sur un sous-ensemble de documents, puis fait vérifier et choisir le meilleur par un grand modèle généraliste [@wang2024].
- **RAFT** revient à l'entraînement : il fine-tune le modèle sur des exemples mêlant documents utiles et **distracteurs**, avec des réponses en chaîne de pensée citant les passages, pour l'adapter au RAG d'un domaine donné [@zhang2024].

```mermaid
stateDiagram-v2
    [*] --> Question
    Question --> Router : estimer la complexité
    Router --> SansRecherche : simple
    Router --> RechercheUnique : moyenne
    Router --> Iteratif : complexe
    RechercheUnique --> Evaluation
    Iteratif --> Evaluation
    Evaluation --> Generation : passages corrects
    Evaluation --> Correction : passages ambigus ou faux
    Correction --> Generation
    SansRecherche --> Generation
    Generation --> Critique
    Critique --> Generation : non étayé
    Critique --> [*] : étayé
```
*Figure : synthèse des mécanismes de l'ère auto-corrective, routage (Adaptive-RAG), évaluation et correction (CRAG), critique (Self-RAG).*

## Phase 5 : structure, graphes et multimodalité (2024-2025)

### Dépasser le chunk isolé

Le RAG par chunks répond mal aux questions **globales** (« quels sont les thèmes principaux de ce corpus ? ») et aux questions qui exigent de relier des faits dispersés. Plusieurs approches structurent l'index :

- **RAPTOR** regroupe récursivement les chunks par similarité et les résume, construisant un **arbre** de résumés interrogeable à plusieurs niveaux d'abstraction [@sarthi2024] ;
- **GraphRAG** (Microsoft) extrait un graphe d'entités et de relations par LLM, le partitionne en communautés hiérarchiques, pré-calcule un résumé par communauté, puis répond aux questions globales par une agrégation de type *map-reduce* sur ces résumés [@edge2024] ;
- **LazyGraphRAG** reporte l'essentiel du travail LLM au moment de la requête pour réduire fortement le coût d'indexation [@microsoft2024lazygraphrag] ;
- **LightRAG** propose un graphe plus léger, une recherche à deux niveaux (entités locales et thèmes globaux) et une mise à jour incrémentale [@guo2024] ;
- **HippoRAG** s'inspire de la théorie de l'indexation hippocampique : un graphe de connaissances parcouru par un *Personalized PageRank* relie les faits en une seule étape de retrieval [@gutierrez2024].

Un survey dédié systématise ce domaine du *Graph RAG* [@peng2024], dans lequel s'inscrivent aussi G-Retriever [@he2024] et Think-on-Graph [@sun2023b].

### Mieux préparer les chunks

Côté ingénierie, **Contextual Retrieval** (Anthropic) fait générer par un LLM un court contexte situant chaque chunk dans son document, puis le préfixe au chunk avant l'encodage dense et l'indexation BM25 [@anthropic2024contextual]. Le *late chunking* encode d'abord le document entier avec un modèle à contexte long, puis découpe les embeddings de tokens en chunks [@gunther2024]. Les deux approches visent le même défaut : le chunk perd son contexte.

### Multimodalité

**ColPali** encode directement des **images de pages** avec un modèle vision-langage et applique l'interaction tardive de ColBERT, ce qui évite la chaîne fragile OCR + parsing de mise en page [@faysse2024]. Ses déclinaisons sur d'autres modèles de base suivent [@colqwen2024], ainsi que VisRAG, qui génère aussi à partir d'images [@yu2024]. **VideoRAG** étend le retrieval et la génération à des corpus vidéo [@jeong2025]. Le survey d'Abootorabi et al. dresse l'état de l'art du RAG multimodal [@abootorabi2025].

### Le retour du « pas de retrieval »

**CAG** (*Cache-Augmented Generation*) défend, pour des corpus bornés et stables, de précharger toute la base dans le contexte et de réutiliser le KV cache, ce qui supprime la latence et les erreurs du retrieval [@chan2024]. Ce n'est pas une régression : c'est un **point du compromis** entre taille de corpus, fenêtre de contexte et coût, que les autres chapitres permettent de situer.

## Phase 6 : l'ère agentique et les protocoles (2024-2026)

### Du pipeline à l'agent

L'**Agentic RAG** est l'aboutissement de la lignée ReAct / Toolformer / Self-RAG : la recherche devient un **outil** parmi d'autres, que le LLM appelle lui-même, dans une boucle où il planifie, reformule, évalue et relance [@singh2025]. Le survey de Singh et al. classe ces architectures selon le nombre d'agents (agent unique, multi-agents, hiérarchique), le type de contrôle (correctif, adaptatif) et l'usage éventuel de graphes [@singh2025]. Les travaux sur la **mémoire** des agents, comme MemGPT [@packer2023] et MemoRAG [@qian2024], prolongent cette tendance.

Il faut distinguer ici le **concept académique** (agent qui raisonne et utilise des outils, ancré dans [@yao2022; @schick2023]) de l'**appellation marketing** « Agentic RAG », utilisée par de nombreux frameworks pour des réalisations très hétérogènes.

### Normaliser l'accès aux outils : MCP

Le **Model Context Protocol** (MCP), introduit par Anthropic en 2024, est un protocole ouvert, fondé sur JSON-RPC, qui standardise la façon dont une application hôte (un assistant, un IDE, un client CLI) découvre et appelle des **outils**, lit des **ressources** et utilise des **prompts** exposés par des serveurs [@anthropic2024mcp]. Pour le RAG, MCP transforme un index en **service réutilisable** par n'importe quel client compatible : le même serveur de recherche peut alimenter un webchat, un assistant de code en ligne de commande ou un IDE. La spécification fait l'objet de révisions datées. La présente documentation s'appuie sur la révision de référence de 2026 [@mcp2026spec]. Les chapitres consacrés à l'intégration avec les clients CLI détaillent la configuration.

```mermaid
sequenceDiagram
    autonumber
    actor U as Utilisateur
    participant H as "Client hôte (CLI ou IDE)"
    participant L as LLM
    participant M as "Serveur MCP RAG"
    participant I as "Index hybride"
    U->>H: Question
    H->>M: Lister les outils
    M-->>H: Outil search_documents
    H->>L: Question et description des outils
    L-->>H: Appel search_documents avec requête reformulée
    H->>M: Appel de l'outil
    M->>I: Recherche hybride et reranking
    I-->>M: Passages et métadonnées
    M-->>H: Résultats avec sources
    H->>L: Résultats de l'outil
    L-->>H: Nouvelle recherche ou réponse finale
    H-->>U: Réponse sourcée
```
*Figure : Agentic RAG via MCP, la recherche est un outil appelé par le LLM au travers du client hôte.*

## Arbre généalogique des familles

Le diagramme suivant relie les principaux travaux selon leur filiation **conceptuelle** : une flèche signifie « s'appuie sur » ou « prolonge l'idée de ». Ce n'est pas une généalogie de citations exhaustive : c'est une lecture analytique.

```mermaid
flowchart TB
    IR["IR classique BM25"] --> DRQA["DrQA retriever-reader"]
    DRQA --> ORQA["ORQA retriever appris"]
    ORQA --> REALM["REALM"]
    ORQA --> DPR["DPR dense"]
    KNN["kNN-LM"] --> RETRO["RETRO"]
    DPR --> RAG["RAG Lewis et al."]
    REALM --> RAG
    DPR --> FID["Fusion-in-Decoder"]
    FID --> ATLAS["Atlas"]
    RAG --> NAIVE["Naive RAG par prompt"]
    NAIVE --> ADV["Advanced RAG"]
    ADV --> HYB["Hybride, Fusion, HyDE"]
    ADV --> MOD["Modular RAG"]
    NAIVE --> REACT["ReAct, Self-Ask, IRCoT"]
    REACT --> ACTIVE["FLARE, Self-RAG, CRAG, Adaptive"]
    ACTIVE --> AGENT["Agentic RAG et MCP"]
    MOD --> AGENT
    ADV --> GRAPH["RAPTOR, GraphRAG, LightRAG, HippoRAG"]
    ADV --> MM["Multimodal ColPali, VideoRAG"]
    NAIVE --> CAG["CAG"]
```
*Figure : arbre généalogique analytique des familles de RAG, des fondations IR à l'ère agentique.*

*Tableau : synthèse des phases historiques.*

| Phase | Période | Générateur | Retriever | Idée dominante |
|---|---|---|---|---|
| IR et QA ouverte | Avant 2020 | Reader extractif | TF-IDF, puis appris | Retriever-reader |
| RAG neuronal | 2020-2022 | Seq2seq fine-tuné | Dense, entraîné conjointement | Deux mémoires |
| RAG par prompt | 2022-2023 | LLM figé | Dense, lexical, hybride | Orchestration |
| Auto-correction | 2023-2024 | LLM figé ou adapté | Déclenché à la demande | Juger son retrieval |
| Structure et multimodal | 2024-2025 | LLM, VLM | Graphes, arbres, images | Dépasser le chunk |
| Agents et protocoles | 2024-2026 | LLM avec outils | Outil appelé par l'agent | Recherche comme outil |

## Concepts académiques, patterns d'ingénierie et appellations marketing

Toutes les « familles » citées dans la littérature grise n'ont pas le même statut. Le tableau suivant les classe ; il sert de grille de lecture pour les chapitres suivants et pour les listes de « variantes de RAG » diffusées en ligne [@rajacsp-rag20].

*Tableau : statut des principales appellations.*

| Appellation | Statut | Publication fondatrice |
|---|---|---|
| RAG | Concept académique | [@lewis2020] |
| Naive / Advanced / Modular RAG | Taxonomie académique | [@gao2023; @gao2024] |
| Hybrid RAG | Pattern d'ingénierie | Aucune unique, s'appuie sur [@cormack2009] |
| RAG-Fusion | Pattern d'ingénierie, évalué ensuite | [@raudaschl2023ragfusion; @rackauckas2024] |
| Self-RAG, CRAG, Adaptive-RAG | Concepts académiques | [@asai2023; @yan2024; @jeong2024] |
| GraphRAG | Concept académique et produit | [@edge2024] |
| Contextual Retrieval | Pattern d'ingénierie publié par un éditeur | [@anthropic2024contextual] |
| Agentic RAG | Concept large, aussi appellation marketing | Survey [@singh2025] |
| Branched, Conversational, Federated RAG | Patterns d'ingénierie | Aucune publication fondatrice identifiée ; voir [@qu2020] pour le conversationnel |

## Ce qu'il faut retenir

- Le RAG prolonge le schéma retriever-reader de la question-réponse ouverte [@chen2017]. Le retriever devient appris [@lee2019; @karpukhin2020], puis le reader devient générateur [@lewis2020].
- Jusqu'en 2022, on **entraîne** retriever et générateur ensemble. Avec les LLM, l'innovation se déplace vers l'**orchestration** autour d'un modèle figé.
- La séquence Naive → Advanced → Modular [@gao2023; @gao2024] décrit une maturité d'ingénierie, pas une chronologie stricte.
- Les années 2023-2024 apportent l'auto-évaluation (Self-RAG, CRAG, Adaptive-RAG), la structure (RAPTOR, GraphRAG) et la multimodalité (ColPali).
- L'ère actuelle fait du retrieval un **outil** pour un agent, exposé par des protocoles normalisés comme MCP [@anthropic2024mcp; @mcp2026spec].
