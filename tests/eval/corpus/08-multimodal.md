# RAG multimodal

Un corpus d'entreprise n'est presque jamais du texte pur. On y trouve des PDF scannés, des présentations dont l'information tient dans les schémas, des tableurs, des plans, des captures d'écran, des enregistrements de réunions et des vidéos de formation. Un pipeline qui extrait seulement la couche texte perd une part importante de l'information, voire toute l'information d'un scan sans couche texte.

Ce chapitre présente les familles de **RAG multimodal**, qui permettent de rechercher et de générer à partir de contenus non textuels. Deux stratégies s'opposent :

1. **Tout convertir en texte** (OCR, analyse de layout, légendes d'images, transcription audio), puis appliquer un RAG textuel classique. C'est simple et compatible avec l'outillage existant, mais chaque conversion **perd** de l'information et **propage** ses erreurs.
2. **Rechercher dans la modalité native** : embeddings d'images de pages (ColPali, VisRAG), embeddings conjoints image-texte, représentations vidéo. L'information visuelle est préservée, mais il faut des modèles de vision, des GPU et davantage de stockage.

Les choix d'outillage du projet (Docling comme format pivot, Tesseract comme OCR par défaut, exclusion de Marker et de Surya pour des raisons de licence des poids, profil « Multimodal » pour ColPali) sont documentés dans l'état de l'art (`docs/research/01-ETAT_DE_L_ART.md`, sections « Parsing documentaire » et « Méthodes d'indexation spécialisées »). Ce chapitre explique les **mécanismes**, sans répéter ces décisions.

```mermaid
flowchart TB
    MM["RAG multimodal"] --> T["Conversion vers le texte"]
    MM --> N["Recherche en modalité native"]
    T --> T1["OCR-based RAG"]
    T --> T2["Document Layout RAG"]
    T --> T3["Tables : sérialisation"]
    T --> T4["Image RAG par légendes"]
    T --> T5["Audio RAG (transcription)"]
    N --> N1["Visual RAG : ColPali, ColQwen"]
    N --> N2["VisRAG"]
    N --> N3["Image RAG par embeddings conjoints"]
    N --> N4["Video RAG"]
```
*Figure : les deux grandes stratégies du RAG multimodal et les techniques de ce chapitre.*

## Multimodal RAG : vue d'ensemble

### Définition

Le **Multimodal RAG** désigne tout système de génération augmentée par recherche dont la **requête**, le **corpus** ou la **réponse** comportent au moins une modalité autre que le texte : image, page de document rendue, tableau, audio, vidéo.

### Origine et publication

Pas de publication fondatrice unique : la famille réunit des travaux issus de la recherche d'information multimodale, des modèles vision-langage (VLM) et du RAG. Le survey d'Abootorabi et al., « Ask in Any Modality », en propose une vue d'ensemble : jeux de données, métriques, stratégies de recherche, de fusion, d'augmentation et de génération, ainsi que des pistes d'entraînement [@abootorabi2025].

### Problème résolu

- Rendre interrogeables des contenus **sans couche texte exploitable** (scans, photos, audio).
- Préserver l'information **portée par la mise en page** (tableaux, graphiques, schémas, position d'une valeur dans un formulaire).
- Fournir des **citations vérifiables** dans la modalité d'origine : page et zone, horodatage audio, plan vidéo.

### Fonctionnement détaillé

Tout pipeline multimodal se décompose selon les axes du survey [@abootorabi2025] :

1. **Représentation** : chaque élément du corpus est soit converti en texte, soit encodé par un encodeur de sa modalité, soit les deux (représentation hybride).
2. **Espace de recherche** :
   - **espace unifié** : texte et images dans le même espace (encodeurs conjoints, VLM), ce qui permet une seule recherche ;
   - **espaces séparés** : un index par modalité, avec une fusion des classements (par exemple RRF [@cormack2009]).
3. **Fusion et reranking** : rerankers textuels ou multimodaux.
4. **Génération** : par un LLM textuel (si tout a été converti en texte) ou par un **VLM** qui reçoit directement les images ou les pages retrouvées.
5. **Citation** : chaque fragment conserve sa **provenance** (fichier, page, bbox, horodatage).

### Architecture

```mermaid
flowchart LR
    SRC["Sources : PDF, images, audio, vidéo"] --> ROUTE{"Routage par type MIME"}
    ROUTE --> PDF["Parsing layout + OCR"]
    ROUTE --> IMG["Légende ou encodeur image"]
    ROUTE --> AUD["ASR horodatée"]
    ROUTE --> VID["Échantillonnage d'images + ASR"]
    PDF --> TXT[("Index texte et hybride")]
    PDF --> VIS[("Index visuel multi-vecteurs")]
    IMG --> TXT
    IMG --> VIS
    AUD --> TXT
    VID --> TXT
    VID --> VIS
    Q["Requête"] --> TXT
    Q --> VIS
    TXT --> FUS["Fusion RRF + reranking"]
    VIS --> FUS
    FUS --> GEN["LLM ou VLM"]
    GEN --> ANS["Réponse + provenance"]
```
*Figure : architecture de référence d'un RAG multimodal à index texte et visuel séparés.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant T as Index texte
    participant V as Index visuel
    participant R as Reranker
    participant G as VLM
    U->>O: Question
    par Recherche texte
        O->>T: Requête hybride
        T-->>O: Chunks + provenance
    and Recherche visuelle
        O->>V: Requête encodée (late interaction)
        V-->>O: Pages candidates
    end
    O->>O: Fusion RRF
    O->>R: Candidats fusionnés
    R-->>O: Top-k
    O->>G: Question + chunks + images de pages
    G-->>O: Réponse citant page et zone
    O-->>U: Réponse + liens vers les sources
```
*Figure : requête dans un RAG multimodal à double index.*

### Algorithme

```python
# Abstractions : text_search(q, k) -> [hit] ; visual_search(q, k) -> [page_hit]
#   rrf(*rankings, k=60) -> [hit] ; rerank(q, hits) -> [hit]
#   vlm(question, texts, images) -> str ; load_page_image(hit) -> image

def multimodal_answer(question, k=20, top=5):
    text_hits = text_search(question, k)
    page_hits = visual_search(question, k)
    fused = rerank(question, rrf(text_hits, page_hits))[:top]
    texts = [h.text for h in fused if h.kind == "text"]
    images = [load_page_image(h) for h in fused if h.kind == "page"]
    answer = vlm(question, texts, images)
    return answer, [h.provenance for h in fused]  # fichier, page, bbox
```

### Coût et complexité

Le coût dépend des modalités : OCR et layout sur CPU ou GPU à l'ingestion ; encodeurs visuels sur GPU ; stockage multi-vecteurs volumineux ; génération par VLM plus coûteuse en tokens (une image de page représente de nombreux tokens visuels). Le tableau de la section « Comparaison des pipelines documentaires » quantifie qualitativement ces écarts.

### Avantages

- Couverture réelle du corpus d'entreprise.
- Citations précises dans le document d'origine.
- Possibilité de répondre à des questions sur des graphiques et des schémas.

### Limites et risques

- Complexité opérationnelle (plusieurs modèles, plusieurs index).
- Évaluation plus difficile : peu de jeux de test internes annotés.
- **Sécurité** : les fichiers binaires sont des vecteurs d'attaque (parseurs, bombes de décompression). Le parsing doit s'exécuter dans un bac à sable avec des limites de ressources. Les images peuvent contenir des **injections de prompt** invisibles à l'œil mais lues par OCR ou par un VLM.

### Implémentations open source

Docling, ColPali et byaldi, RAGFlow (DeepDoc), Kotaemon, LlamaIndex (lecteurs multimodaux), Haystack (convertisseurs). Le détail et les licences figurent dans l'état de l'art du projet.

### Quand l'utiliser / quand l'éviter

**L'utiliser** dès que le corpus contient des scans, des présentations, des schémas ou de l'audio porteurs d'information. **L'éviter** (ou le limiter à la conversion texte) si le corpus est nativement textuel (Markdown, code, HTML), où il ajoute du coût sans gain.

## OCR-based RAG

### Définition

L'**OCR-based RAG** convertit les images (scans, photos, PDF sans couche texte) en texte par **reconnaissance optique de caractères** (OCR), puis applique un RAG textuel standard au texte obtenu.

### Origine et publication

**Pas de publication fondatrice** : c'est le pipeline d'ingénierie historique, la combinaison directe d'un moteur OCR et d'un RAG textuel. L'article ColPali le prend comme référence de comparaison (*baseline*) [@faysse2024].

### Problème résolu

Rendre interrogeables les documents qui ne possèdent pas de texte extractible : archives numérisées, factures scannées, photos de tableaux blancs, PDF « image ».

### Fonctionnement détaillé

1. **Détection** : le PDF a-t-il une couche texte exploitable ? Heuristique : ratio de caractères extraits par page, proportion de caractères non imprimables. Si oui, on extrait directement le texte. Sinon, ou en cas de doute, on passe à l'OCR.
2. **Rasterisation** : chaque page est rendue en image à une résolution suffisante pour l'OCR.
3. **Prétraitement** : redressement (*deskew*), binarisation, débruitage, détection de l'orientation.
4. **OCR** : détection des lignes, puis reconnaissance. On obtient du texte avec des **boîtes englobantes** et des **scores de confiance** par mot ou par ligne (sorties hOCR ou TSV de Tesseract, par exemple).
5. **Reconstruction** : ordonnancement des lignes, puis des paragraphes. Sans analyse de layout, les colonnes multiples sont souvent mélangées.
6. **Post-traitement** : correction orthographique optionnelle, normalisation Unicode, suppression des en-têtes et pieds de page répétés.
7. **Chunking + embeddings** comme pour du texte natif, en conservant `page` et `bbox` en métadonnées.

**Propagation des erreurs.** Chaque étape ajoute un bruit qui se propage en aval :

- un caractère mal reconnu (`0`/`O`, `1`/`l`, accents perdus) casse la correspondance lexicale BM25 sur les identifiants et les références ;
- un mélange de colonnes produit des chunks incohérents qui dégradent les embeddings ;
- un tableau aplati ligne à ligne perd l'association entre valeurs et en-têtes ;
- le LLM reçoit du texte bruité et peut **inventer une correction plausible**.

Atténuations : conserver la **confiance OCR** en métadonnée et pénaliser les chunks peu fiables ; indexer aussi en n-grammes de caractères pour tolérer les erreurs ; afficher l'image de la page source en citation, pour que l'utilisateur vérifie.

### Architecture

```mermaid
flowchart LR
    F["PDF ou image"] --> D{"Couche texte exploitable ?"}
    D -->|"oui"| EX["Extraction directe"]
    D -->|"non"| RA["Rasterisation"]
    RA --> PRE["Prétraitement (deskew, binarisation)"]
    PRE --> OCR["OCR : texte + bbox + confiance"]
    OCR --> REC["Reconstruction des lignes et paragraphes"]
    EX --> CH["Chunking"]
    REC --> CH
    CH --> EMB["Embeddings + BM25"]
    EMB --> IDX[("Index avec page, bbox, confiance")]
```
*Figure : pipeline OCR-based RAG ; les erreurs de chaque étape se propagent vers l'index.*

### Déroulement d'une requête

Identique à celui d'un RAG textuel (voir les chapitres sur le RAG naïf et avancé). Seul l'affichage de la citation diffère : on montre l'image de la page et la zone `bbox`.

### Algorithme

```python
# Abstractions : has_text_layer(pdf, page) -> bool ; extract_text(pdf, page) -> str
#   rasterize(pdf, page, dpi) -> image ; preprocess(image) -> image
#   ocr(image, langs) -> [Word(text, bbox, conf)] ; group_lines(words) -> [Line]
#   chunk(lines, size) -> [Chunk]

def ingest_page(pdf, page, langs=("fra", "eng"), min_conf=60):
    if has_text_layer(pdf, page):
        return chunk_text(extract_text(pdf, page), page=page)
    words = ocr(preprocess(rasterize(pdf, page, dpi=300)), langs)
    lines = group_lines(words)
    chunks = chunk(lines, size=512)
    for c in chunks:
        c.meta.update(page=page, bbox=c.union_bbox(),
                      ocr_conf=c.mean_conf(),
                      low_quality=c.mean_conf() < min_conf)
    return chunks
```

### Coût et complexité

OCR sur CPU de l'ordre de la seconde par page pour un moteur classique, plus rapide sur GPU pour les moteurs neuronaux (ordre de grandeur indicatif, très dépendant du matériel et de la résolution). Stockage identique à celui d'un RAG textuel. Pas de surcoût à la requête.

### Avantages

- Simple, mature, sur CPU, sans dépendance GPU.
- Compatible avec toute la chaîne textuelle (BM25, embeddings, rerankers).

### Limites et risques

- Perte de la structure (colonnes, tableaux, formulaires) et de toute l'information graphique.
- Qualité très variable selon le scan, la langue et l'écriture manuscrite.
- Erreurs silencieuses : un texte OCR mauvais ressemble à un texte normal pour le pipeline.

### Implémentations open source

Tesseract, PaddleOCR, EasyOCR, RapidOCR, docTR, OCRmyPDF (ajout d'une couche texte aux PDF). Voir l'état de l'art pour les licences et les exclusions.

### Quand l'utiliser / quand l'éviter

**L'utiliser** comme socle pour les scans à dominante textuelle. **L'éviter seul** pour les documents à mise en page riche : préférer le Document Layout RAG, qui inclut l'OCR comme sous-étape.

## Document Layout RAG

### Définition

Le **Document Layout RAG** ajoute à l'extraction une **analyse de mise en page** : détection des régions (titre, paragraphe, liste, tableau, figure, légende, formule, en-tête, pied de page), **ordre de lecture**, reconnaissance de la **structure des tableaux**, puis production d'un document structuré dont chaque élément porte sa **provenance** (page, bbox).

### Origine et publication

Domaine ancien de l'analyse de documents (*Document AI*). Pour le RAG, la référence ouverte la plus utilisée est **Docling** (IBM Research), décrite dans le *Docling Technical Report* d'Auer et al. [@auer2024]. Le rapport décrit un pipeline qui combine un modèle d'analyse de layout, un modèle de reconnaissance de structure de tableaux (TableFormer) et un OCR optionnel, avec un format de sortie unifié [@auer2024].

### Problème résolu

Le texte extrait « à plat » d'un PDF mélange colonnes, en-têtes et notes. Il aplatit les tableaux et ignore les figures. Le chunking aveugle coupe au milieu d'une section ou d'un tableau. L'analyse de layout produit des chunks **sémantiquement cohérents** et des citations **localisées**.

### Fonctionnement détaillé

1. **Rendu des pages** (et extraction des cellules texte natives si elles existent).
2. **Analyse de layout** : un détecteur d'objets entraîné sur des pages annotées prédit des régions typées avec leurs bbox [@auer2024].
3. **Ordre de lecture** : les régions sont ordonnées (colonnes, flux principal, notes, légendes rattachées à leur figure ou à leur tableau).
4. **OCR ciblé** : seulement sur les régions sans texte natif (scans, images contenant du texte).
5. **Structure des tableaux** : un modèle dédié reconstruit lignes, colonnes, cellules fusionnées et en-têtes [@auer2024].
6. **Figures** : extraction de l'image, rattachement de la légende, et en option description par un VLM ou classification (graphique, schéma, photo).
7. **Document structuré** : hiérarchie titres → sections → éléments. Chaque élément conserve `page`, `bbox` et son type.
8. **Chunking structurel** : découpage le long de la hiérarchie (une section, ou un tableau entier, par chunk), avec le **chemin de titres** en préfixe, et fusion ou découpe selon une limite de tokens. C'est le rôle des chunkers hiérarchique et hybride de Docling.

### Architecture

```mermaid
flowchart TB
    P["Pages PDF ou images"] --> R["Rendu + cellules texte natives"]
    R --> L["Modèle de layout : régions typées + bbox"]
    L --> RO["Ordre de lecture"]
    L --> OCR["OCR ciblé (régions sans texte)"]
    L --> TS["Structure des tableaux"]
    L --> FG["Figures + légendes"]
    RO --> DOC["Document structuré avec provenance"]
    OCR --> DOC
    TS --> DOC
    FG --> DOC
    DOC --> HC["Chunking hiérarchique"]
    DOC --> TB["Tables sérialisées"]
    DOC --> FD["Descriptions de figures (VLM optionnel)"]
    HC --> IDX[("Index : texte + page + bbox + chemin de titres")]
    TB --> IDX
    FD --> IDX
```
*Figure : pipeline Document Layout RAG (architecture du type de Docling).*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant I as Index
    participant L as LLM
    participant V as Visionneuse
    U->>O: Question
    O->>I: Recherche hybride
    I-->>O: Chunks avec page, bbox, chemin de titres
    O->>L: Question + chunks préfixés par leur section
    L-->>O: Réponse avec identifiants de chunks
    O-->>U: Réponse + citations
    U->>V: Clic sur une citation
    V-->>U: Page rendue, zone bbox surlignée
```
*Figure : la provenance bbox permet de surligner la zone source dans la page.*

### Algorithme

```python
# Abstractions : convert(path) -> StructuredDoc (layout, ordre, tables, provenance)
#   iter_sections(doc) -> [(heading_path, [element])] ; count_tokens(text) -> int
#   serialize_table(table, mode) -> str ; describe_figure(image) -> str (VLM, optionnel)

def layout_chunks(path, max_tokens=512, figures_vlm=False):
    doc = convert(path)
    for heading_path, elements in iter_sections(doc):
        prefix = " > ".join(heading_path)
        buffer, prov = [], []
        for el in elements:
            if el.kind == "table":
                yield Chunk(prefix + "\n" + serialize_table(el, mode="markdown"),
                            prov=[el.prov], kind="table")
                continue
            if el.kind == "figure":
                text = el.caption + (("\n" + describe_figure(el.image)) if figures_vlm else "")
                yield Chunk(prefix + "\n" + text, prov=[el.prov], kind="figure")
                continue
            if count_tokens("\n".join(buffer + [el.text])) > max_tokens and buffer:
                yield Chunk(prefix + "\n" + "\n".join(buffer), prov=prov)
                buffer, prov = [], []
            buffer.append(el.text); prov.append(el.prov)   # prov = (page, bbox)
        if buffer:
            yield Chunk(prefix + "\n" + "\n".join(buffer), prov=prov)
```

### Coût et complexité

Les modèles de layout et de tables tournent sur CPU, plus vite sur GPU. L'ingestion est plus lente qu'une extraction brute, mais une seule fois par document. Le stockage est légèrement supérieur (métadonnées de provenance). Pas de surcoût à la requête. La description des figures par VLM est le poste le plus coûteux, à activer de manière sélective.

### Avantages

- Chunks cohérents, tableaux préservés, citations surlignables.
- Un seul format pivot pour PDF, DOCX, PPTX, HTML et images.
- Reste compatible avec un RAG textuel standard.

### Limites et risques

- Les erreurs de layout (régions mal typées, ordre de lecture faux sur des mises en page atypiques) ne se voient pas en aval.
- L'information purement graphique (courbes, schémas) n'est accessible qu'à travers une description textuelle, donc avec perte.
- Débit d'ingestion inférieur à celui d'une extraction brute.

### Implémentations open source

Docling [@auer2024], PP-Structure (PaddleOCR), DeepDoc (RAGFlow), Unstructured (partitionnement), LayoutParser. Voir l'état de l'art pour les licences (Marker et Surya exclus par défaut).

### Quand l'utiliser / quand l'éviter

**L'utiliser comme défaut** pour tout corpus de documents bureautiques et de PDF. **L'éviter** pour du texte brut ou du Markdown (inutile), et le compléter par un Visual RAG quand l'information est majoritairement graphique.

## Tables dans les documents

### Définition

Les **tableaux** posent un problème spécifique : leur sens dépend de l'association entre chaque cellule et ses **en-têtes de ligne et de colonne**. Une fois extrait (voir Document Layout RAG), un tableau doit être **sérialisé** en texte pour l'encodage et la génération, ou bien stocké de façon structurée pour être interrogé.

### Origine et publication

Ce sont des **patterns d'ingénierie** sans publication fondatrice unique dans le cadre du RAG. La reconnaissance de structure des tableaux est documentée par Docling [@auer2024].

### Problème résolu

Un tableau aplati ligne à ligne (« 2023 12,4 15,1 2024 13,0 ») perd ses en-têtes. L'embedding ne capte plus le sens, et le LLM ne peut plus associer une valeur à sa colonne. Les grands tableaux dépassent aussi la taille d'un chunk.

### Fonctionnement détaillé

Quatre stratégies de sérialisation, souvent combinées :

1. **Markdown** : `| Année | CA | Marge |`. Compact et bien compris des LLM, mais incapable de représenter les cellules fusionnées. Les en-têtes disparaissent si on découpe le tableau sans les répéter.
2. **HTML** : `<table><tr><th rowspan=2>…`. Préserve les fusions (`rowspan`, `colspan`) et les en-têtes multi-niveaux, au prix de beaucoup plus de tokens.
3. **Linéarisation par ligne en « clé : valeur »** : chaque ligne devient une phrase autonome, par exemple `Année: 2024 ; CA: 13,0 ; Marge: 8 %`, avec le titre du tableau en préfixe. Chaque ligne peut former son propre chunk, sans dépendre de l'en-tête. C'est la stratégie la plus robuste pour la recherche **au niveau de la ligne**.
4. **Résumé du tableau** : un LLM rédige un résumé (objet du tableau, colonnes, tendances, extrêmes). On **indexe le résumé** pour la recherche, et l'on **renvoie le tableau complet** (Markdown ou HTML) au générateur. C'est le pattern « petit pour chercher, grand pour lire », analogue au Parent Document Retriever [@langchain-parentdoc].

Pour les **grands tableaux** : découpe par blocs de lignes en **répétant l'en-tête** dans chaque bloc. Pour les tableaux numériques interrogés par agrégats (sommes, moyennes), on peut aussi charger le tableau dans une base SQL et laisser le LLM générer une requête (*text-to-SQL*), ce qui le transforme en recherche relationnelle (voir le chapitre sur le RAG structuré).

*Tableau : stratégies de sérialisation des tableaux.*

| Stratégie | Tokens | Cellules fusionnées | Recherche par ligne | Lisibilité LLM |
|---|---|---|---|---|
| Markdown | Faible | Non | Moyenne | Bonne |
| HTML | Élevé | Oui | Moyenne | Bonne |
| Ligne « clé : valeur » | Moyen | Aplaties | Excellente | Bonne |
| Résumé + tableau parent | Faible à l'index | Selon le parent | Faible | Excellente |
| Table SQL | Nul à l'index | Non | Exacte | Via SQL |

### Architecture

```mermaid
flowchart LR
    T["Tableau structuré"] --> MD["Markdown"]
    T --> HT["HTML"]
    T --> KV["Lignes clé : valeur"]
    T --> SM["Résumé LLM"]
    T --> SQ["Table SQL"]
    MD --> IDX[("Index de recherche")]
    KV --> IDX
    SM --> IDX
    IDX -->|"chunk trouvé"| PAR["Tableau parent complet"]
    PAR --> LLM["LLM générateur"]
    SQ -->|"text-to-SQL"| LLM
```
*Figure : sérialisations d'un tableau et chemin « petit pour chercher, grand pour lire ».*

### Déroulement d'une requête

Comme le Parent Document Retriever : on trouve une ligne ou un résumé, puis on remonte au tableau complet. Pas de séquence spécifique.

### Algorithme

```python
# Abstractions : table.title, table.headers -> [str], table.rows -> [[str]]
#   llm(prompt) -> str ; to_markdown(table) -> str

def serialize_rows(table):
    for i, row in enumerate(table.rows):
        pairs = " ; ".join(f"{h}: {v}" for h, v in zip(table.headers, row))
        yield Chunk(f"{table.title} — {pairs}", parent=table.id, row=i)

def markdown_blocks(table, rows_per_block=30):
    header = "| " + " | ".join(table.headers) + " |\n|" + "---|" * len(table.headers)
    for start in range(0, len(table.rows), rows_per_block):
        body = "\n".join("| " + " | ".join(r) + " |"
                         for r in table.rows[start:start + rows_per_block])
        yield Chunk(f"{table.title}\n{header}\n{body}", parent=table.id)  # en-tête répété

def summary_chunk(table):
    return Chunk(llm(TABLE_SUMMARY_PROMPT.format(md=to_markdown(table))),
                 parent=table.id, kind="table_summary")
```

### Coût et complexité

Sérialisations déterministes : coût négligeable. Résumé : un appel LLM par tableau. Le choix HTML peut multiplier la taille du contexte envoyé au LLM.

### Avantages

Gains importants sur les corpus financiers, techniques et réglementaires, où l'information clé est tabulaire.

### Limites et risques

Tableaux mal extraits (cellules décalées) : la sérialisation propage l'erreur. Tableaux présentés en image : il faut passer par le Visual RAG ou un VLM.

### Implémentations open source

Export Markdown, HTML et DataFrame de Docling [@auer2024], pandas pour les conversions, DuckDB ou SQLite pour le chemin text-to-SQL.

### Quand l'utiliser / quand l'éviter

**Toujours** traiter les tableaux à part dès que le corpus en contient. Choisir la ligne « clé : valeur » pour les recherches ponctuelles, et le résumé + parent pour les questions d'analyse.

## Visual RAG : ColPali, ColQwen et VisRAG

### Définition

Le **Visual RAG** (ou recherche *vision-native*) encode **directement les images des pages** par un modèle vision-langage, **sans OCR ni analyse de layout**, et recherche dans cet espace à partir d'une requête textuelle. La génération peut ensuite se faire par un VLM qui lit les pages retrouvées.

### Origine et publication

- **ColPali** : Faysse et al., « ColPali: Efficient Document Retrieval with Vision Language Models », 2024 [@faysse2024]. L'article introduit aussi le benchmark **ViDoRe** (*Visual Document Retrieval*). ColPali s'appuie sur le VLM PaliGemma et sur le mécanisme d'interaction tardive de ColBERT [@khattab2020].
- **ColQwen** : déclinaison de la même méthode sur le VLM Qwen2-VL, publiée par l'équipe vidore (ColQwen2) [@colqwen2024]. Qwen2-VL accepte des résolutions dynamiques : le nombre de patches dépend de la taille de l'image.
- **VisRAG** : Yu et al., « VisRAG: Vision-based Retrieval-augmented Generation on Multi-modality Documents », 2024 [@yu2024]. Il propose un pipeline complet, recherche (**VisRAG-Ret**) et génération (**VisRAG-Gen**), fondé sur des VLM.

### Problème résolu

Les pipelines OCR et layout sont **longs, fragiles et perdent l'information visuelle** (graphiques, schémas, mise en forme). Les auteurs de ColPali montrent qu'un encodage direct de l'image de page peut être à la fois **plus simple** et **plus performant** en recherche sur des documents visuellement riches. Ils rapportent de meilleurs résultats que des pipelines fondés sur l'extraction de texte sur ViDoRe, ainsi qu'une indexation plus rapide [@faysse2024]. Les auteurs de VisRAG rapportent également des gains de bout en bout par rapport à un RAG textuel fondé sur l'extraction [@yu2024].

### Fonctionnement détaillé

**ColPali, indexation** [@faysse2024] :

1. Chaque page est rendue en image.
2. L'encodeur visuel du VLM découpe l'image en **patches**. Chaque patch produit un embedding, contextualisé ensuite par le modèle de langage du VLM.
3. Une projection linéaire réduit chaque embedding de sortie à une **faible dimension** (128 dans l'article). On obtient **un vecteur par patch** : une page devient une **matrice** de plusieurs centaines à environ un millier de vecteurs, et non un vecteur unique.

**ColPali, recherche par interaction tardive (MaxSim)** [@khattab2020; @faysse2024] :

1. La requête textuelle est encodée en **un vecteur par token** (*q₁…qₙ*).
2. Pour chaque page *d* de patches *d₁…dₘ* : `score(q, d) = Σᵢ maxⱼ ⟨qᵢ, dⱼ⟩`. Chaque token de la requête cherche le patch qui lui correspond le mieux, puis on somme.
3. On trie les pages par score.

Ce calcul est exact mais coûteux sur un grand corpus. En pratique, on procède en deux étapes : présélection par un index multi-vecteurs approché (ou par un vecteur moyen par page), puis recalcul MaxSim exact sur les candidats. ColBERTv2 a proposé des techniques de compression pour les index multi-vecteurs textuels [@santhanam2021] ; leur transposition aux patches visuels relève d'une pratique d'ingénierie (source à ajouter).

**VisRAG** [@yu2024] :

- **VisRAG-Ret** : un VLM utilisé en **double encodeur** produit **un seul vecteur** par page et par requête, par une moyenne pondérée selon la position des états cachés. La recherche est un ANN classique, ce qui rend le stockage bien plus léger que le multi-vecteurs.
- **VisRAG-Gen** : les pages retrouvées sont transmises **en images** au VLM générateur. Les auteurs étudient plusieurs façons de traiter plusieurs pages : concaténation des images, sélection pondérée des réponses par page, ou VLM acceptant plusieurs images [@yu2024].

**Coût de stockage (calcul illustratif).** Hypothèse : environ 1 000 vecteurs de dimension 128 par page, stockés en 16 bits. On obtient 1 000 × 128 × 2 octets ≈ 256 Ko par page, soit environ 256 Go pour un million de pages, avant compression. Un embedding dense textuel de dimension 1 024 en 32 bits pèse 4 Ko par chunk. L'écart est d'environ **deux ordres de grandeur**, ce qui justifie la quantification (binarisation, réduction du nombre de vecteurs) ou des approches mono-vecteur comme VisRAG-Ret.

### Architecture

```mermaid
flowchart TB
    PG["Page PDF"] --> IMG["Image de page"]
    IMG --> VE["Encodeur visuel : patches"]
    VE --> LM["Modèle de langage du VLM"]
    LM --> PR["Projection 128 dim"]
    PR --> MV[("Index multi-vecteurs : N vecteurs par page")]
    Q["Requête texte"] --> QE["Encodeur : un vecteur par token"]
    QE --> PRE["Présélection approchée"]
    MV --> PRE
    PRE --> MS["MaxSim exact sur candidats"]
    MS --> TOP["Top-k pages"]
    TOP --> VLM["VLM générateur"]
    VLM --> A["Réponse citant les pages"]
```
*Figure : Visual RAG de type ColPali — embeddings multi-vecteurs de patches et interaction tardive MaxSim.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant E as Encodeur ColPali
    participant I as Index multi-vecteurs
    participant S as Stockage des images
    participant G as VLM
    U->>O: Question texte
    O->>E: Encoder la requête
    E-->>O: Vecteurs par token
    O->>I: Présélection approchée
    I-->>O: Pages candidates
    O->>I: MaxSim exact sur candidats
    I-->>O: Top-k pages triées
    O->>S: Charger les images des pages
    S-->>O: Images
    O->>G: Question + images des pages
    G-->>O: Réponse
    O-->>U: Réponse + numéros de pages
```
*Figure : requête Visual RAG de bout en bout, de la recherche multi-vecteurs à la génération par VLM.*

### Algorithme

```python
# Abstractions : render(pdf, page) -> image
#   encode_page(image) -> matrice [m, 128] ; encode_query(text) -> matrice [n, 128]
#   ann_candidates(query_vecs, k) -> [page_id] (index multi-vecteurs approché)
#   vlm(question, images) -> str ; dot(a, b) -> float

def maxsim(query_vecs, page_vecs):
    return sum(max(dot(q, d) for d in page_vecs) for q in query_vecs)

def index_pages(pdfs, store):
    for pdf in pdfs:
        for p in range(pdf.n_pages):
            image = render(pdf, p)
            store.put(page_id=(pdf.id, p), vectors=encode_page(image), image=image)

def visual_rag(question, store, k_candidates=100, k=4):
    qv = encode_query(question)
    cands = ann_candidates(qv, k_candidates)
    ranked = sorted(cands, key=lambda pid: maxsim(qv, store.vectors(pid)), reverse=True)
    pages = ranked[:k]
    return vlm(question, [store.image(pid) for pid in pages]), pages
```

### Coût et complexité

- **Indexation** : une passe de VLM par page, **GPU recommandé**. C'est souvent moins long qu'un pipeline OCR + layout complet, selon les auteurs de ColPali [@faysse2024].
- **Stockage** : multi-vecteurs volumineux (voir le calcul ci-dessus). Le mono-vecteur (VisRAG-Ret) reste léger.
- **Requête** : encodage de la requête (GPU ou CPU lent), MaxSim proportionnel à (nombre de candidats × *n* × *m*), puis génération par VLM coûteuse en tokens visuels.

### Avantages

- Aucune étape OCR ou layout : pipeline court et robuste aux mises en page complexes.
- Exploite l'information graphique (graphiques, schémas, logos, mise en forme).
- Des cartes de similarité patch-token offrent une forme d'**interprétabilité** : quelles zones ont été appariées [@faysse2024].

### Limites et risques

- **Licences** : les poids des modèles dépendent de la licence du VLM de base, à vérifier par variante (voir l'état de l'art).
- Stockage et GPU.
- Citation au niveau de la **page** plutôt que du passage, sauf à exploiter les cartes de patches.
- Pas de recherche lexicale exacte (références, numéros de série) : à combiner avec un index texte hybride.
- Les VLM générateurs peuvent mal lire les petits caractères d'une page entière.

### Implémentations open source

`colpali-engine` (vidore), byaldi (surcouche simplifiée), dépôt officiel VisRAG, bases vectorielles avec support multi-vecteurs (Qdrant, Vespa, Milvus selon les versions), RAGatouille pour le multi-vecteurs textuel.

### Quand l'utiliser / quand l'éviter

**L'utiliser** pour des documents visuellement riches (présentations, rapports annuels, fiches techniques avec schémas, formulaires) et en complément d'un index texte. **L'éviter** pour des corpus textuels massifs sans information visuelle, ou sans GPU.

## Image RAG

### Définition

L'**Image RAG** recherche des **images** (photos, schémas, captures) pertinentes pour une requête textuelle ou visuelle, et les utilise pour la génération.

### Origine et publication

Pas de publication fondatrice unique pour le pattern RAG. Il repose sur deux familles de techniques couvertes par le survey multimodal [@abootorabi2025] : la **génération de légendes** (*captioning*) par un VLM, et les **encodeurs conjoints image-texte** à double tour, entraînés de façon contrastive, dont CLIP est l'exemple le plus connu [@radford2021].

### Problème résolu

Les images d'un corpus (photos d'équipement, schémas d'architecture, captures d'erreurs) sont invisibles pour un RAG textuel.

### Fonctionnement détaillé

**Approche 1, légendes** :

1. Un VLM décrit chaque image (description, texte visible, objets, type d'image).
2. La légende est indexée comme du texte (BM25 + dense).
3. À la requête, on retrouve la légende, puis on renvoie l'image et sa légende.

**Approche 2, embeddings conjoints** :

1. Un **double encodeur** comprend un encodeur d'images et un encodeur de texte. Il est entraîné par apprentissage contrastif sur des paires image-légende, de sorte qu'une image et son texte descriptif aient des vecteurs proches dans un **espace commun**.
2. Chaque image est encodée une fois en un vecteur.
3. La requête textuelle est encodée par l'encodeur de texte. La recherche est un ANN classique (similarité cosinus).
4. Une image peut aussi servir de requête (recherche image → image ou image → texte).

*Tableau : légendes vs embeddings conjoints.*

| Critère | Légendes (VLM) | Embeddings conjoints |
|---|---|---|
| Coût d'indexation | Élevé (génération) | Faible (un encodage) |
| Détails fins, texte dans l'image | Bon si le VLM les décrit | Faible |
| Requête par image | Non | Oui |
| Compatibilité BM25 | Oui | Non |
| Explicabilité | Légende lisible | Score opaque |

### Architecture

```mermaid
flowchart LR
    IM["Images du corpus"] --> CAP["VLM : légende"]
    IM --> IE["Encodeur image"]
    CAP --> TI[("Index texte")]
    IE --> VI[("Index vectoriel commun")]
    Q["Requête texte"] --> TE["Encodeur texte"]
    TE --> VI
    Q --> TI
    VI --> F["Fusion RRF"]
    TI --> F
    F --> G["VLM : réponse avec images"]
```
*Figure : Image RAG combinant légendes indexées et embeddings conjoints image-texte.*

### Déroulement d'une requête

Recherche parallèle sur l'index texte des légendes et sur l'index vectoriel commun, puis fusion et génération : même séquence que la vue d'ensemble multimodale.

### Algorithme

```python
# Abstractions : vlm_caption(image) -> str ; image_encoder(image) -> vecteur
#   text_encoder(text) -> vecteur ; ann(index, vec, k) -> [hit] ; bm25(index, q, k) -> [hit]
#   rrf(*rankings) -> [hit]

def index_image(img, text_index, vec_index):
    text_index.add(img.id, vlm_caption(img))
    vec_index.add(img.id, image_encoder(img))

def image_search(query, text_index, vec_index, k=10):
    return rrf(bm25(text_index, query, k), ann(vec_index, text_encoder(query), k))[:k]
```

### Coût et complexité

Légendes : un appel VLM par image (GPU). Embeddings conjoints : un encodage léger par image. Requête : encodage texte et ANN, peu coûteux.

### Avantages

Rend les images trouvables. Les embeddings conjoints autorisent la recherche par image.

### Limites et risques

Les encodeurs conjoints captent mal le texte dans l'image et les détails techniques. Les légendes de VLM peuvent halluciner des éléments absents. Il faut respecter les droits et la confidentialité des images (visages, données personnelles).

### Implémentations open source

Implémentations ouvertes d'encodeurs conjoints (OpenCLIP, SigLIP), VLM locaux servis via vLLM ou llama.cpp, bases vectorielles standard.

### Quand l'utiliser / quand l'éviter

**L'utiliser** quand les images portent l'information (maintenance, support, design). **L'éviter** pour des images décoratives : il faut les filtrer à l'ingestion.

## Audio RAG

### Définition

L'**Audio RAG** rend interrogeables des enregistrements (réunions, appels, podcasts, formations) en les **transcrivant** par reconnaissance automatique de la parole (ASR) **horodatée**, puis en appliquant un RAG textuel. Les citations renvoient à des **segments temporels**.

### Origine et publication

**Pas de publication fondatrice identifiée** pour ce pattern : c'est une composition d'ingénierie entre ASR et RAG textuel. Les modèles ASR ouverts de type Whisper [@radford2022] l'ont rendu courant. Le survey multimodal couvre aussi les approches où l'audio est encodé directement [@abootorabi2025].

### Problème résolu

L'information orale est inaccessible à la recherche, et réécouter un enregistrement pour retrouver un passage est coûteux.

### Fonctionnement détaillé

1. **Normalisation** : conversion en mono, rééchantillonnage, détection d'activité vocale (VAD) pour ignorer les silences.
2. **ASR** : transcription avec **horodatages** par segment, voire par mot, et détection de la langue.
3. **Diarisation (optionnelle)** : attribution de chaque segment à un locuteur (« Locuteur 1 », « Locuteur 2 »), puis nommage manuel ou par métadonnées. Cela permet des questions du type « qu'a dit X sur Y ? ».
4. **Chunking temporel** : on regroupe les segments en fenêtres (par exemple de 30 à 90 secondes, ou par changement de locuteur ou de sujet), avec chevauchement. Chaque chunk conserve `start`, `end`, `speaker` et `source`.
5. **Indexation** hybride standard.
6. **Citation** : la réponse renvoie à `fichier@hh:mm:ss`, avec un lecteur qui se positionne au bon instant.

Erreurs typiques : noms propres et jargon mal transcrits, qui dégradent BM25. Atténuations : un vocabulaire ou un prompt initial ASR contenant le jargon, et des corrections a posteriori.

### Architecture

```mermaid
flowchart LR
    A["Fichier audio ou vidéo"] --> N["Normalisation + VAD"]
    N --> ASR["ASR horodatée"]
    N --> DIA["Diarisation (optionnelle)"]
    ASR --> AL["Alignement segments et locuteurs"]
    DIA --> AL
    AL --> CH["Chunks temporels : start, end, speaker"]
    CH --> IDX[("Index hybride")]
    IDX --> LLM["LLM"]
    LLM --> CIT["Réponse + liens horodatés"]
```
*Figure : Audio RAG par transcription horodatée, avec diarisation optionnelle.*

### Déroulement d'une requête

Identique à celui d'un RAG textuel. La citation est un horodatage, et le client ouvre le lecteur à l'instant `start`.

### Algorithme

```python
# Abstractions : vad(audio) -> [intervalle] ; asr(audio, intervals) -> [Seg(text, start, end)]
#   diarize(audio) -> [Turn(speaker, start, end)] ; overlap(a, b) -> float

def audio_chunks(audio, window_s=60, overlap_s=10, with_speakers=False):
    segs = asr(audio, vad(audio))
    if with_speakers:
        turns = diarize(audio)
        for s in segs:
            s.speaker = max(turns, key=lambda t: overlap(s, t)).speaker
    t, end = 0.0, segs[-1].end if segs else 0.0
    while t < end:
        part = [s for s in segs if s.start < t + window_s and s.end > t]
        if part:
            yield Chunk(text=" ".join(f"[{s.speaker}] {s.text}" if with_speakers else s.text
                                      for s in part),
                        start=part[0].start, end=part[-1].end, source=audio.id)
        t += window_s - overlap_s
```

### Coût et complexité

ASR : GPU recommandé pour les grands volumes. Les implémentations optimisées tournent aussi sur CPU, plus lentement. La diarisation ajoute une passe. Stockage et requête : ceux d'un RAG textuel.

### Avantages

Réutilise toute la chaîne textuelle. Citations temporelles précises.

### Limites et risques

Perte de la prosodie et du ton. Erreurs ASR sur les noms propres. Questions de **confidentialité** et de consentement : les enregistrements de réunions contiennent des données personnelles, ce qui impose des ACL et des durées de rétention.

### Implémentations open source

Whisper et ses réimplémentations (faster-whisper, whisper.cpp), pyannote pour la diarisation, Silero VAD, Docling (entrée audio via ASR, voir l'état de l'art).

### Quand l'utiliser / quand l'éviter

**L'utiliser** pour des archives de réunions, d'appels et de formations. **L'éviter** pour de la musique ou des signaux non vocaux, qui demandent des encodeurs audio dédiés.

## Video RAG

### Définition

Le **Video RAG** recherche dans un corpus vidéo les vidéos ou les segments pertinents pour une requête, puis génère une réponse en exploitant à la fois le **contenu visuel** (images échantillonnées) et le **contenu textuel** (transcription, sous-titres).

### Origine et publication

Jeong et al., « VideoRAG: Retrieval-Augmented Generation over Video Corpus », 2025 [@jeong2025]. Les auteurs proposent de **retrouver dynamiquement** des vidéos pertinentes dans un corpus et d'utiliser leurs informations visuelles et textuelles pour la génération, au moyen de grands modèles vision-langage. Ils traitent aussi le cas des vidéos sans sous-titres en générant une transcription automatique [@jeong2025]. D'autres travaux utilisent le même nom pour des approches différentes : il faut vérifier la référence exacte quand on compare.

### Problème résolu

Les approches qui convertissent la vidéo en texte seul (transcription) perdent ce qui est **montré** : gestes, manipulations, écrans, schémas au tableau. À l'inverse, fournir une vidéo entière à un VLM dépasse la fenêtre de contexte.

### Fonctionnement détaillé

1. **Segmentation** : découpage en plans (détection de changement de scène) ou en fenêtres fixes.
2. **Échantillonnage d'images** : quelques images clés par segment (uniforme, ou aux changements de scène). Le nombre d'images est le principal levier de coût.
3. **Transcription** : sous-titres existants, ou ASR horodatée (voir Audio RAG).
4. **Représentations** :
   - textuelle : transcription du segment, légendes VLM des images clés, texte à l'écran (OCR) ;
   - visuelle : embeddings des images clés, ou représentation vidéo par un VLM ;
   - selon VideoRAG, représentation conjointe visuelle et textuelle utilisée pour la recherche [@jeong2025].
5. **Recherche** : sur les segments (ou les vidéos), par fusion des scores texte et visuels.
6. **Génération** : un VLM reçoit les images échantillonnées et la transcription des segments retenus, et répond en citant `vidéo@hh:mm:ss`.

### Architecture

```mermaid
flowchart TB
    V["Vidéo"] --> SEG["Segmentation en plans"]
    SEG --> FR["Échantillonnage d'images clés"]
    SEG --> TR["Sous-titres ou ASR"]
    FR --> FE["Embeddings d'images"]
    FR --> FC["Légendes VLM + OCR écran"]
    TR --> TT["Texte horodaté"]
    FE --> VI[("Index visuel")]
    FC --> TI[("Index texte")]
    TT --> TI
    Q["Requête"] --> VI
    Q --> TI
    VI --> FU["Fusion par segment"]
    TI --> FU
    FU --> G["VLM : images + transcription"]
    G --> A["Réponse + horodatages"]
```
*Figure : Video RAG combinant images échantillonnées et transcription.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant U as Utilisateur
    participant O as Orchestrateur
    participant T as Index texte
    participant V as Index visuel
    participant G as VLM
    U->>O: Question
    par
        O->>T: Recherche sur transcriptions et légendes
        T-->>O: Segments texte
    and
        O->>V: Recherche sur images clés
        V-->>O: Segments visuels
    end
    O->>O: Fusion par segment, top-k
    O->>G: Images échantillonnées + transcription des segments
    G-->>O: Réponse
    O-->>U: Réponse + liens vidéo horodatés
```
*Figure : requête Video RAG avec recherche texte et visuelle en parallèle.*

### Algorithme

```python
# Abstractions : shots(video) -> [Segment(start, end)] ; sample_frames(video, seg, n) -> [image]
#   transcript(video, seg) -> str ; image_encoder(img) -> vecteur ; vlm_caption(img) -> str
#   text_search(q, k) -> [hit] ; visual_search(q, k) -> [hit] ; fuse_by_segment(*h) -> [seg]
#   vlm(question, images, texts) -> str

def index_video(video, text_idx, vis_idx, frames_per_shot=3):
    for seg in shots(video):
        frames = sample_frames(video, seg, frames_per_shot)
        text = transcript(video, seg) + "\n" + "\n".join(vlm_caption(f) for f in frames)
        text_idx.add((video.id, seg.start, seg.end), text)
        for f in frames:
            vis_idx.add((video.id, seg.start, seg.end), image_encoder(f))

def video_rag(question, k=3):
    segs = fuse_by_segment(text_search(question, 20), visual_search(question, 20))[:k]
    images = [img for s in segs for img in s.frames]
    return vlm(question, images, [s.transcript for s in segs]), segs
```

### Coût et complexité

L'ingestion est la plus coûteuse de ce chapitre : décodage vidéo, ASR, encodage et légendes de nombreuses images, tous sur GPU. Le stockage est proportionnel au nombre d'images clés. La génération par VLM sur plusieurs images reste coûteuse en tokens.

### Avantages

Accès à l'information **montrée** et pas seulement dite. Citations temporelles.

### Limites et risques

Coût d'ingestion. L'échantillonnage peut manquer l'image décisive. Les VLM raisonnent mal sur la temporalité fine. Volume et confidentialité des données (personnes filmées).

### Implémentations open source

FFmpeg et PySceneDetect pour la segmentation ; ASR de type Whisper ; encodeurs d'images et VLM locaux ; dépôt des auteurs de VideoRAG [@jeong2025].

### Quand l'utiliser / quand l'éviter

**L'utiliser** pour des tutoriels, des formations techniques et des enregistrements d'écran. **L'éviter** quand la transcription suffit (conférences sans support visuel) : un Audio RAG coûte beaucoup moins cher.

## Comparaison des pipelines documentaires

Le choix principal pour un corpus de documents (PDF, bureautique) se fait entre quatre pipelines. Le tableau ci-dessous est une **analyse qualitative** fondée sur les mécanismes décrits dans ce chapitre. Il ne reproduit pas de mesures publiées. Les comparaisons chiffrées se trouvent dans les articles cités, en particulier ColPali sur le benchmark ViDoRe [@faysse2024].

*Tableau : comparaison qualitative texte seul, OCR, layout-aware et vision-native.*

| Pipeline | Précision (docs riches) | Coût GPU | Stockage | Citations possibles | Info graphique |
|---|---|---|---|---|---|
| Texte seul (couche PDF) | Faible à moyenne | Aucun | Faible | Page, passage | Perdue |
| OCR-based | Moyenne, dépend du scan | Optionnel | Faible | Page, bbox ligne | Perdue |
| Layout-aware (type Docling) | Bonne sur texte et tables | Optionnel | Faible | Page, bbox élément, section | Via légendes |
| Vision-native (type ColPali) | Bonne sur docs visuels | Requis | Élevé (multi-vecteurs) | Page, zone par patches | Préservée |
| Hybride layout + vision | La plus robuste | Requis | Élevé | Page, bbox, section | Préservée |

```mermaid
flowchart TD
    S["Nouveau corpus"] --> Q1{"Couche texte fiable ?"}
    Q1 -->|"oui"| Q2{"Mise en page riche ou tableaux ?"}
    Q1 -->|"non, scans"| Q3{"Scans surtout textuels ?"}
    Q3 -->|"oui"| OCR["OCR + layout"]
    Q3 -->|"non"| VIS["Vision-native + OCR pour le lexical"]
    Q2 -->|"non"| TXT["Extraction texte simple"]
    Q2 -->|"oui"| Q4{"Info portée par graphiques ou schémas ?"}
    Q4 -->|"non"| LAY["Layout-aware"]
    Q4 -->|"oui"| Q5{"GPU disponible ?"}
    Q5 -->|"oui"| HYB["Hybride layout + vision-native"]
    Q5 -->|"non"| LAYV["Layout-aware + légendes VLM ciblées"]
```
*Figure : arbre de décision pour choisir un pipeline documentaire.*

*Tableau : synthèse des modalités hors documents.*

| Modalité | Conversion texte | Recherche native | Citation | Publication de référence |
|---|---|---|---|---|
| Image | Légende VLM | Encodeur conjoint | Image | Pas de référence unique |
| Audio | ASR horodatée | Encodeur audio | Horodatage | Pas de référence unique |
| Vidéo | Transcription + légendes | Images clés, VLM | Horodatage | VideoRAG [@jeong2025] |
| Page de document | OCR, layout | ColPali, VisRAG | Page, zone | [@faysse2024; @yu2024] |

## Chronologie

```mermaid
timeline
    title RAG multimodal : jalons cités dans ce chapitre
    2020 : ColBERT, interaction tardive
    2024 : Docling Technical Report : ColPali et ViDoRe : ColQwen2 : VisRAG
    2025 : Survey Ask in Any Modality : VideoRAG
```
*Figure : chronologie des publications citées dans ce chapitre.*
