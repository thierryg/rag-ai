# Comparatifs globaux et choix d'une architecture

Ce chapitre rassemble les familles décrites dans les chapitres précédents. Il les compare selon les mêmes critères, propose une matrice de sélection fondée sur le **problème à corriger**, puis décrit sept architectures de référence.

Les évaluations qualitatives ci-dessous (« faible », « moyenne », « élevée ») sont des **ordres de grandeur relatifs** fondés sur le nombre d'appels au LLM et au retrieval par requête et sur le coût d'indexation. Elles ne remplacent pas une mesure sur le corpus et le matériel cibles (chapitre « Évaluer un système RAG »).

## Grille de lecture

- **Complexité** : effort de mise en œuvre et d'exploitation (composants, réglages, entraînement éventuel).
- **Latence** : nombre d'allers-retours séquentiels LLM/retrieval par requête.
- **Précision** : gain attendu sur la pertinence du contexte ou la fidélité de la réponse, par rapport à un Naive RAG, quand le cas d'usage s'y prête.
- **GPU** : besoin de calcul au-delà du LLM générateur (indexation par LLM, reranker, modèle vision).
- **RAG strict** : la technique conditionne-t-elle la génération par un retrieval effectué au moment de l'inférence ?

## Tableau comparatif global

*Tableau : paradigmes et techniques de recherche.*

| Famille | Architecture | Complexité | Latence | Précision | GPU | Cas d'utilisation |
|---|---|---|---|---|---|---|
| Naive RAG | retrieve → prompt → generate | Faible | Faible (1 LLM) | Référence | Non | Prototype, FAQ, corpus homogène |
| Advanced RAG | pré- et post-retrieval autour du pipeline | Moyenne | Moyenne | Élevée | Reranker | Production documentaire |
| Modular RAG | modules interchangeables, routage, boucles | Élevée | Variable | Élevée | Variable | Plateformes multi-cas |
| Dense Retrieval | bi-encodeur + ANN | Faible | Faible | Bonne sur la paraphrase | Embeddings | Questions en langage naturel |
| Sparse / BM25 RAG | index inversé | Faible | Très faible | Bonne sur les termes exacts | Non | Identifiants, codes, logs |
| Hybrid RAG | BM25 + dense + fusion | Moyenne | Faible | Élevée | Embeddings | Défaut recommandé |
| RAG-Fusion / Multi-Query | N requêtes + RRF | Moyenne | Moyenne (+1 LLM, N retrievals) | Rappel accru | Non | Questions ambiguës |
| HyDE | réponse hypothétique → embedding | Faible | Moyenne (+1 LLM) | Variable | Non | Requêtes courtes, zero-shot |
| Query Decomposition | sous-questions | Moyenne | Élevée | Élevée en multi-sauts | Non | Questions composées |
| Re-Ranking RAG | retrieve top-k → cross-encoder | Moyenne | Faible à moyenne | **Élevée** | Oui (recommandé) | Presque toujours |
| Contextual Retrieval | contexte LLM ajouté à chaque chunk | Moyenne | Nulle à la requête | Élevée | À l'indexation | Documents longs, chunks ambigus |
| Parent-Doc / Sentence-Window / Auto-Merging | petits chunks indexés, gros contexte rendu | Faible | Faible | Bonne | Non | Documents structurés |
| Late Interaction (ColBERT) | multi-vecteurs + MaxSim | Élevée | Faible | Élevée | Oui | Corpus spécialisés |

*Tableau : familles structurées, multimodales, auto-correctives et agentiques.*

| Famille | Architecture | Complexité | Latence | Précision | GPU | Cas d'utilisation |
|---|---|---|---|---|---|---|
| GraphRAG | graphe d'entités + communautés + résumés | Élevée | Moyenne (local) à élevée (global) | Élevée en synthèse globale | **Indexation par LLM** | « Quels sont les thèmes du corpus ? » |
| LazyGraphRAG | graphe NLP, résumés différés | Moyenne | Moyenne | Bonne | Faible à l'indexation | GraphRAG à coût d'indexation réduit |
| RAPTOR / Hierarchical | arbre de résumés récursifs | Moyenne | Faible | Élevée sur questions de haut niveau | Indexation par LLM | Longs documents, rapports |
| Knowledge Graph RAG | triplets + requêtes de graphe | Élevée | Moyenne | Élevée en multi-sauts factuels | Variable | Données relationnelles, référentiels |
| Multimodal / Visual RAG (ColPali) | embeddings d'images de pages | Élevée | Faible | Élevée sur documents visuels | **Oui** | PDF scannés, schémas, tableaux |
| OCR / Layout RAG | OCR + layout → texte structuré | Moyenne | Faible | Bonne | Optionnel | Archives numérisées |
| Audio / Video RAG | transcription horodatée (+ images clés) | Moyenne | Faible | Bonne | ASR | Réunions, formations |
| CRAG | évaluateur → corriger, rejeter, compléter | Moyenne | Moyenne | Élevée en robustesse | Évaluateur léger | Corpus incomplet |
| Self-RAG | tokens de réflexion | Élevée (modèle entraîné) | Moyenne | Élevée | Modèle dédié | Factualité critique |
| Adaptive-RAG | classifieur de complexité → stratégie | Moyenne | Adaptée | Élevée à coût maîtrisé | Classifieur | Trafic hétérogène |
| FLARE / Active RAG | recherche pendant la génération | Élevée | Élevée | Élevée en génération longue | Non | Rapports longs |
| Speculative RAG | brouillons parallèles + vérificateur | Élevée | Moyenne | Élevée | 2 modèles | Latence et qualité |
| Agentic RAG | LLM + outils de recherche en boucle (ReAct, MCP) | Élevée | Élevée et variable | Élevée | Modèle capable de tool calling | **Code, investigation** |
| Multi-hop / Iterative | recherches successives | Moyenne | Élevée | Élevée | Non | Questions à plusieurs sauts |
| Conversational RAG | historique → requête autonome | Faible | Faible (+1 LLM) | Nécessaire en dialogue | Non | Chat |

*Tableau : techniques complémentaires.*

| Technique | RAG strict ? | Complexité | Latence | GPU | Cas d'utilisation |
|---|---|---|---|---|---|
| RAFT | Non (entraînement pour mieux exploiter le RAG) | Élevée | Neutre | Fine-tuning | Domaine fermé et stable |
| CAG | Non (préchargement dans le KV cache) | Faible | **Très faible** | Mémoire KV | Petite base stable tenant dans le contexte |
| Fine-tuning + RAG | Combinaison | Élevée | Neutre | Fine-tuning | Style et format de domaine + faits à jour |
| Memory-Augmented | Partiellement | Moyenne | Faible | Non | Assistants persistants |
| Cache sémantique | Non (optimisation) | Faible | Très faible en cas de succès | Non | Questions répétées |
| Federated RAG | Oui (multi-sources gouvernées) | Élevée | Moyenne | Non | Silos réglementés |
| Domain-specific RAG | Oui (spécialisation) | Variable | Variable | Variable | Médical, juridique, industriel |

## Matrice de sélection par problème

Le conseil récurrent des retours d'expérience est de partir du **défaut observé**, mesuré sur un jeu d'évaluation, puis d'ajouter la technique qui le corrige, et seulement celle-là.

*Tableau : quel problème, quelle technique.*

| Symptôme mesuré | Cause probable | Technique à ajouter en premier | Alternative |
|---|---|---|---|
| Les bons passages existent mais ne sont pas dans le top-k | Requête mal formulée, vocabulaire différent | Hybrid (BM25 + dense) | Query rewriting, HyDE, Multi-Query |
| Passages pertinents présents mais mal classés | Bi-encodeur imprécis | **Reranker cross-encoder** | Late interaction |
| Identifiants, codes d'erreur, noms de fonctions introuvables | Embeddings faibles sur les termes rares | BM25 / recherche exacte (trigrammes) | Index de symboles (SCIP) |
| Chunks hors contexte (« il », « ce module ») | Découpage qui coupe le contexte | Contextual Retrieval | Parent-Document, Sentence-Window |
| Réponse correcte mais incomplète sur un long document | Contexte fragmenté | Auto-Merging, Parent-Document | RAPTOR |
| Questions de synthèse globale (« principaux thèmes ») | Le top-k local ne couvre pas le corpus | GraphRAG (recherche globale) | RAPTOR, LazyGraphRAG |
| Questions multi-sauts (A → B → C) | Un seul retrieval ne suffit pas | Query Decomposition, Iterative RAG | KG-RAG, Agentic RAG |
| Hallucinations quand rien n'est trouvé | Pas de contrôle de pertinence | CRAG (rejet ou « je ne sais pas ») | Self-RAG, seuils de score |
| Coût ou latence trop élevés pour les questions simples | Pipeline uniforme | Adaptive-RAG (routage) | Cache sémantique, CAG |
| PDF scannés, schémas, tableaux | Texte mal extrait | Layout-aware (Docling) + OCR | ColPali / ColQwen |
| Code : « qui appelle cette fonction ? » | Les relations ne sont pas dans le texte | Graphe de code (SCIP) + Agentic RAG | Recherche exacte + lecture de fichiers |
| Dialogue : questions de suivi mal comprises | Requête non autonome | Conversational RAG (condensation) | — |
| Fuite entre utilisateurs | ACL appliquées après coup | Filtrage ACL **dans** le retrieval | Collections séparées |

```mermaid
flowchart TD
    Q["Nouveau besoin RAG"] --> D{"Type de corpus ?"}
    D -- "Code source" --> CODE["Code RAG :<br/>symboles + exact + BM25 + dense<br/>+ graphe + Agentic via MCP"]
    D -- "Documents texte" --> T{"Questions de synthèse globale ?"}
    D -- "Scans, schémas, PDF visuels" --> MM["Layout + OCR<br/>puis ColPali si insuffisant"]
    T -- "Oui" --> G["GraphRAG / RAPTOR<br/>en plus du pipeline hybride"]
    T -- "Non" --> H["Hybrid + reranker<br/>+ Contextual Retrieval"]
    H --> R{"Corpus incomplet ou bruité ?"}
    R -- "Oui" --> C["Ajouter CRAG ou seuils de pertinence"]
    R -- "Non" --> V{"Questions multi-sauts ?"}
    V -- "Oui" --> A["Décomposition / Iterative / Agentic"]
    V -- "Non" --> F["Pipeline Advanced RAG suffisant"]
    G --> H
    MM --> H
```
*Figure : arbre de décision simplifié pour choisir une architecture.*

## Architectures de référence

Chacune des sept architectures ci-dessous est un **point de départ** à valider par l'évaluation, et non une prescription.

### RAG documentaire simple

**Usage.** Base documentaire homogène (procédures, FAQ), faible volume, matériel CPU.

**Composants.**
- Docling pour l'ingestion ;
- découpage structurel (titres) avec recouvrement ;
- BM25 (SQLite FTS5 ou Tantivy) et embeddings légers ;
- fusion RRF ;
- LLM local quantifié (llama.cpp) ;
- citations obligatoires.

C'est le niveau de l'implémentation de référence fournie, enrichie des embeddings.

```mermaid
flowchart LR
    D["Documents"] --> P["Docling"] --> C["Chunks + métadonnées"]
    C --> B[("BM25")]
    C --> E[("Vecteurs")]
    Q["Question"] --> B & E --> F["RRF"] --> L["LLM local"] --> R["Réponse citée"]
```
*Figure : architecture de référence « RAG documentaire simple ».*

### RAG technique avancé

**Usage.** Documentation technique volumineuse (normes, manuels, rapports).

**Ajouts à l'architecture précédente.**
- *Contextual Retrieval* à l'indexation ;
- reranker cross-encoder ;
- Parent-Document pour reconstituer le contexte ;
- réécriture de requête conversationnelle ;
- seuils de pertinence avec refus de répondre (CRAG simplifié, sans recherche web).

### RAG spécialisé code source

**Usage.** Dépôts logiciels multi-langages, kernel Linux, recherche de vulnérabilités.

**Composants.**
- découpage par symbole (Tree-sitter) ;
- index de références croisées (SCIP) chargé dans un graphe ;
- recherche exacte par trigrammes (Zoekt ou SQLite trigram) ;
- BM25 sur des identifiants découpés ;
- embeddings de code ;
- expansion appelants/appelés ;
- exposition des outils par **MCP** à un agent de programmation (Agentic RAG) ;
- citations `fichier:ligne`.

```mermaid
flowchart LR
    G["Dépôts git"] --> TS["Tree-sitter :<br/>symboles, chunks"]
    G --> SC["Indexeurs SCIP :<br/>références"]
    G --> TR["Index trigrammes"]
    TS --> V[("Vecteurs + BM25")]
    SC --> GR[("Graphe de code")]
    TR --> EX[("Exact / regex")]
    AG["Agent CLI<br/>OpenCode, Claude Code…"] -- MCP --> S["Serveur MCP"]
    S --> V & GR & EX
```
*Figure : architecture de référence « RAG spécialisé code source ».*

### RAG multimodal

**Usage.** PDF scannés, plans, présentations, enregistrements audio et vidéo.

**Composants.**
- analyse de layout et OCR (Docling + Tesseract ou PaddleOCR) ;
- index visuel ColPali/ColQwen pour les pages riches en figures ;
- transcription horodatée (faster-whisper) ;
- fusion des résultats texte et visuels ;
- LLM vision local optionnel pour lire les pages retenues.

### GraphRAG

**Usage.** Corpus narratifs ou analytiques où les questions portent sur des thèmes, des acteurs et leurs relations.

**Composants.**
- extraction d'entités et de relations (LLM ou NLP pour LazyGraphRAG) ;
- détection de communautés ;
- résumés hiérarchiques ;
- recherche locale (voisinage d'entités) et globale (map-reduce sur les résumés), en complément du pipeline hybride.

**Prérequis.** Budgéter l'indexation par LLM.

### Agentic RAG

**Usage.** Investigations ouvertes, multi-sources, avec outils (recherche, lecture de fichier, requête SQL, graphe).

**Composants.**
- LLM fiable en tool calling ;
- outils en lecture seule exposés par MCP ;
- boucle ReAct avec budget d'itérations ;
- journalisation de chaque appel d'outil ;
- approbation humaine pour toute action à effet de bord.

### RAG hybride complet (cible de la plateforme)

Combinaison modulaire des briques précédentes, sélectionnées par **routage adaptatif** :
- les questions simples passent par le pipeline Advanced (hybride + reranker) ;
- les questions de code passent par les outils de code et le graphe ;
- les questions de synthèse passent par GraphRAG ou RAPTOR ;
- les questions sans réponse fiable reçoivent un refus explicite.

Chaque réponse porte ses citations et une trace OpenTelemetry.

```mermaid
flowchart TB
    Q["Requête + identité"] --> ACL["Contrôle d'accès"] --> RT{"Routeur adaptatif"}
    RT -- "simple" --> ADV["Hybrid + rerank"]
    RT -- "code" --> CODE["Symboles, exact, graphe de code"]
    RT -- "synthèse" --> GR["GraphRAG / RAPTOR"]
    RT -- "multi-sauts" --> AG["Boucle agentique"]
    ADV & CODE & GR & AG --> EV{"Évaluateur de pertinence"}
    EV -- "suffisant" --> GEN["Génération citée"]
    EV -- "insuffisant" --> NO["Refus explicite / reformulation"]
    GEN --> OBS["Traces, métriques, audit"]
```
*Figure : architecture cible « RAG hybride complet » de la plateforme.*
