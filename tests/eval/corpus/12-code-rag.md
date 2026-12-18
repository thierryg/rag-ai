# Code RAG : indexer et interroger des dépôts logiciels

Un dépôt logiciel n'est pas un corpus de prose. Il est **formel** (une grammaire stricte par langage), **référentiel** (un identifiant renvoie à une définition souvent située dans un autre fichier), **versionné** (chaque ligne a une histoire Git) et **multi-langage** (C, scripts shell, Makefile, Kconfig, Device Tree et YAML cohabitent dans le même arbre). Ce chapitre décrit comment adapter chaque étape du RAG (découpage, indexation, recherche, expansion, citation) à ces propriétés. C'est le profil « Code RAG » de la plateforme ; l'implémentation de référence (`src/local_rag/index.py`) en fournit le socle lexical : BM25 via SQLite FTS5, recherche exacte par trigrammes et citations `collection:chemin:début-fin`.

## Pourquoi le RAG vectoriel naïf échoue sur le code

Un pipeline naïf (fenêtres de N tokens, embeddings denses, top-k par similarité cosinus) commet sur le code des erreurs systématiques.

1. **Identifiants rares et exacts.** Une question comme « où est utilisé `skb_put_zero` ? » exige une correspondance **exacte**. Un embedding dense projette l'identifiant dans un voisinage sémantique (`skb_put`, `skb_push`, etc.) et peut classer en tête un fragment qui ne le contient pas. La recherche lexicale (BM25 [@robertson2009]) et la recherche de sous-chaînes ne commettent pas cette erreur.
2. **Découpage destructeur.** Une fenêtre fixe coupe une fonction en deux, sépare une signature de son corps, ou mélange la fin d'une classe avec le début d'une autre. Le chunk perd son identité : on ne sait plus « de quoi » il parle.
3. **Dépendances à longue distance.** Le sens d'un appel `ops->probe(dev)` dépend d'une table de pointeurs de fonctions initialisée dans un autre fichier, parfois dans un autre sous-système. Aucun chunk ne contient à lui seul la réponse.
4. **Références inter-fichiers.** Une question « quelles fonctions utilisent la structure `foo` ? » porte sur la **relation** de référence, que la similarité textuelle ne capture pas.
5. **Vocabulaire mixte.** Les questions sont en langage naturel (français), le code en identifiants anglais abrégés (`cfg`, `ctx`, `mtx`). Le pont repose sur les commentaires, les docstrings et les noms découpés.
6. **Version.** Une réponse juste pour une révision peut être fausse pour une autre ; une citation sans hash de commit est invérifiable.

Le benchmark CodeRAG-Bench conclut, selon ses auteurs, que des contextes récupérés de bonne qualité améliorent la génération de code, mais que les retrievers peinent à trouver les contextes utiles et que les générateurs ont du mal à les exploiter [@wang2024b]. La réponse d'ingénierie consiste à **combiner** plusieurs représentations et plusieurs modes de recherche.

## Représentations du code

### Des représentations complémentaires

- **AST** (*Abstract Syntax Tree*) et **CST** (*Concrete Syntax Tree*) : structure syntaxique d'un fichier. Un CST conserve tous les tokens (ponctuation, commentaires), un AST les abstrait.
- **Table des symboles** : liste des définitions (fonctions, types, variables globales, macros) avec leur portée.
- **Références croisées** (*xrefs*) : pour chaque occurrence d'un identifiant, le symbole qu'elle désigne, résolu entre fichiers.
- **Call graph** : graphe orienté appelant → appelé.
- **CFG** (*Control Flow Graph*) : blocs de base d'une fonction et branchements possibles.
- **DFG** (*Data Flow Graph*) : propagation des valeurs (définitions et usages des variables).
- **PDG** (*Program Dependence Graph*) : dépendances de données et de contrôle réunies.
- **CPG** (*Code Property Graph*) : fusion de l'AST, du CFG et du PDG en un **graphe de propriétés** unique, interrogeable par parcours de graphe, proposée pour modéliser et découvrir des vulnérabilités [@yamaguchi2014].

```mermaid
flowchart LR
    SRC["Code source"] --> CST["CST : Tree-sitter"]
    CST --> AST["AST"]
    AST --> SYM["Table des symboles"]
    SYM --> XR["Références croisées : SCIP"]
    XR --> CG["Call graph"]
    AST --> CFG["CFG par fonction"]
    CFG --> DFG["DFG"]
    DFG --> PDG["PDG"]
    AST --> CPG["Code Property Graph"]
    CFG --> CPG
    PDG --> CPG
```
*Figure : dérivation des représentations du code, du texte au graphe de propriétés.*

*Tableau : comparaison des représentations du code pour le RAG.*

| Représentation | Contenu | Portée | Outil type | Coût | Usage RAG |
|---|---|---|---|---|---|
| CST / AST | Syntaxe | Fichier | Tree-sitter | Faible | Chunking, métadonnées |
| Symboles | Définitions | Fichier | Tree-sitter, Ctags | Faible | Recherche par nom |
| Xrefs | Définition ↔ usages | Dépôt | SCIP, LSP | Moyen (build) | « Qui utilise X ? » |
| Call graph | Appelant → appelé | Dépôt | SCIP + heuristiques | Moyen | Expansion de contexte |
| CFG | Chemins d'exécution | Fonction | Joern | Élevé | Explication de logique |
| DFG / PDG | Flux de données | Fonction ou dépôt | Joern | Élevé | Taint, sécurité |
| CPG | AST + CFG + PDG | Dépôt | Joern | Très élevé | Recherche de vulnérabilités |

### Limites de l'analyse statique

Toute représentation au-delà de l'AST est une **approximation** du comportement réel. Le RAG doit le dire dans ses réponses.

*Tableau : sources d'imprécision de l'analyse statique et parades.*

| Phénomène | Effet sur l'index | Parade |
|---|---|---|
| Macros C | Code invisible ou déformé avant préprocesseur | Indexer avec clangd/scip-clang et `compile_commands.json` |
| Compilation conditionnelle | Une seule branche vraie par configuration | Indexer pour une configuration nommée, la citer |
| Pointeurs de fonction | Arêtes d'appel manquantes | Relier via les tables d'opérations initialisées |
| Dispatch dynamique | Cibles multiples (virtuels, interfaces) | Sur-approximer avec les implémentations connues |
| Réflexion, `eval`, monkeypatching | Appels invisibles | Signaler l'incertitude, recherche textuelle |
| Code généré | Absent du dépôt ou volumineux | Indexer les sources du générateur, marquer le généré |
| Templates, génériques | Instanciations multiples | Indexer la définition générique |
| Includes dépendant du build | Résolution différente selon les flags | Index par cible de build |

## Tree-sitter : arbres syntaxiques concrets et requêtes

### Principe

Tree-sitter est un générateur d'analyseurs et une bibliothèque d'analyse **incrémentale** et **tolérante aux erreurs** : il produit un arbre syntaxique concret même pour un fichier incomplet, en insérant des nœuds `ERROR` localisés. Chaque nœud porte son type, ses bornes en octets et en lignes/colonnes, et des **champs nommés** (`name`, `body`, `parameters`…). Plus d'une centaine de grammaires communautaires existent, de qualité variable selon les langages.

Ce que Tree-sitter **ne fait pas** :

- aucune résolution de noms entre fichiers ni de types ;
- aucun préprocesseur : en C, les directives `#ifdef` apparaissent comme des nœuds `preproc_*`, les deux branches sont analysées et les macros ne sont pas développées.

### Requêtes

Le langage de requêtes de Tree-sitter décrit des motifs d'arbre en S-expressions et **capture** des nœuds par des noms préfixés par `@`. La convention des fichiers `tags.scm` utilise `@name`, `@definition.function`, `@definition.class`, `@reference.call`, etc.

```text
; C : définition de fonction
(function_definition
  declarator: (function_declarator
    declarator: (identifier) @name)) @definition.function

; C : définition de struct avec corps
(struct_specifier
  name: (type_identifier) @name
  body: (field_declaration_list)) @definition.struct

; Python : classes et fonctions (méthodes incluses)
(class_definition name: (identifier) @name) @definition.class
(function_definition name: (identifier) @name) @definition.function

; Appels de fonction (références approximatives, non résolues)
(call_expression function: (identifier) @name) @reference.call
```

Les noms de nœuds (`function_definition`, `struct_specifier`…) dépendent de chaque grammaire : il faut les vérifier dans le fichier `node-types.json` de la grammaire utilisée.

### Extraction de symboles

```python
# Abstractions (API abstraite, non liée à une bibliothèque précise) :
#   parse(source: bytes, language) -> Tree
#   run_query(tree, query_text) -> iterable de (pattern_capture_dict)
#   node.start_line, node.end_line (1-based), node.text, node.parent
#   QUERIES[language] -> texte de requête au format tags.scm
#   leading_comment(node) -> str | None   # docstring ou commentaire précédant le nœud
from dataclasses import dataclass, field

@dataclass
class Symbol:
    name: str
    kind: str              # function, method, class, struct, macro...
    path: str
    start_line: int
    end_line: int
    signature: str
    doc: str | None
    parent: str | None     # chemin qualifié du conteneur : Module.Class
    commit: str
    children: list["Symbol"] = field(default_factory=list)

def extract_symbols(path, source, language, commit):
    tree = parse(source, language)
    symbols = []
    for captures in run_query(tree, QUERIES[language]):
        node = next(n for tag, n in captures.items() if tag.startswith("definition."))
        kind = next(tag for tag in captures if tag.startswith("definition.")).split(".", 1)[1]
        name = captures["name"].text
        body = node.child_by_field("body")
        # Signature : texte du nœud jusqu'au début du corps (sans le corps)
        signature = source[node.start_byte: body.start_byte if body else node.end_byte]
        symbols.append(Symbol(
            name=name, kind=kind, path=path,
            start_line=node.start_line, end_line=node.end_line,
            signature=normalize_ws(signature), doc=leading_comment(node),
            parent=qualified_parent(node), commit=commit))
    if tree.has_errors:
        log_warning(path, "arbre partiel : nœuds ERROR présents")
    return symbols

def qualified_parent(node):
    names = []
    p = node.parent
    while p is not None:
        if p.type in CONTAINER_TYPES:          # class, namespace, impl, module...
            names.append(p.child_by_field("name").text)
        p = p.parent
    return ".".join(reversed(names)) or None
```

## Index de symboles : SCIP, LSIF et LSP

### Trois manières d'obtenir les références croisées

- **LSP** (*Language Server Protocol*) : un serveur de langage vivant (clangd, rust-analyzer, gopls, Pyright…) répond à des requêtes `textDocument/definition`, `textDocument/references` ou de hiérarchie d'appels. Résultats précis, mais il faut un processus par langage et par espace de travail, un temps de chargement et un environnement de build configuré.
- **LSIF** (*Language Server Index Format*) : export hors ligne des réponses LSP sous forme de graphe JSON-lines. Il est **remplacé par SCIP** et ne doit pas être adopté.
- **SCIP** (*SCIP Code Intelligence Protocol*) : index hors ligne au format Protobuf, produit par des indexeurs par langage (scip-clang, scip-java, scip-python, scip-typescript, scip-go, `rust-analyzer scip`, etc.), conçu pour être lisible et fusionnable.

### Modèle de données SCIP

```mermaid
classDiagram
    class Index {
        +Metadata metadata
        +Document[] documents
        +SymbolInformation[] external_symbols
    }
    class Document {
        +string relative_path
        +string language
        +Occurrence[] occurrences
        +SymbolInformation[] symbols
    }
    class Occurrence {
        +int[] range
        +string symbol
        +int symbol_roles
        +int[] enclosing_range
    }
    class SymbolInformation {
        +string symbol
        +string[] documentation
        +Relationship[] relationships
        +string kind
        +string display_name
        +string enclosing_symbol
    }
    class Relationship {
        +string symbol
        +bool is_reference
        +bool is_implementation
        +bool is_type_definition
        +bool is_definition
    }
    Index "1" *-- "many" Document : documents
    Document "1" *-- "many" Occurrence : occurrences
    Document "1" *-- "many" SymbolInformation : symbols
    SymbolInformation "1" *-- "many" Relationship : relationships
```
*Figure : entités principales d'un index SCIP (documents, occurrences, symboles, relations).*

Points d'implémentation :

1. Un **symbole** SCIP est une chaîne globalement unique (schéma, gestionnaire de paquets, nom et version du paquet, descripteurs) : c'est la clé de jointure entre dépôts.
2. Une **occurrence** relie une plage du fichier à un symbole ; son champ `symbol_roles` est un masque de bits (définition, import, écriture, lecture…). Les plages SCIP sont **indexées à partir de 0** : il faut ajouter 1 pour produire des citations `fichier:ligne`.
3. Les **relations** expriment l'implémentation d'une interface ou d'une méthode virtuelle, ce qui permet de sur-approximer le dispatch dynamique.
4. Le call graph se déduit des occurrences de référence d'un symbole de fonction situées dans la plage (`enclosing_range`) d'une autre définition.

*Tableau : LSP, LSIF et SCIP comparés pour un usage RAG.*

| Critère | LSP vivant | LSIF | SCIP |
|---|---|---|---|
| Mode | Serveur interactif | Export hors ligne | Export hors ligne |
| Format | JSON-RPC | JSON-lines (graphe) | Protobuf |
| Précision | Maximale | Celle de l'indexeur | Celle de l'indexeur |
| Fraîcheur | Temps réel | Par export | Par export |
| Coût en exploitation | Processus par langage | Fichiers volumineux | Fichiers compacts |
| Statut | Standard actif | Remplacé | Recommandé |
| Usage dans la plateforme | Requêtes ponctuelles | Non | Graphe de références |

## Chunking par symbole

### Principe

L'unité d'indexation devient le **symbole** (fonction, méthode, classe, struct, enum, macro significative) au lieu d'une fenêtre de lignes. Chaque chunk transporte :

- le **code** du symbole (re-découpé en sous-fenêtres s'il est trop long, en répétant la signature en tête de chaque sous-fenêtre) ;
- la **signature** et la **docstring** ou le commentaire d'en-tête ;
- le **contexte parent** : fichier, module, namespace, classe englobante ; c'est l'équivalent pour le code de la *contextual retrieval* [@anthropic2024contextual] ;
- la **plage de lignes** et le **hash de commit** ;
- les **identifiants découpés** (voir la section sur la recherche hybride).

Les petits symboles voisins (getters, constantes) sont regroupés pour ne pas multiplier les chunks minuscules ; les grands sont découpés. Le texte entre symboles (includes, déclarations globales) forme un chunk « en-tête de fichier ». Une hiérarchie de résumés (fichier, puis module, puis projet) sert les questions d'architecture, à la manière de RAPTOR [@sarthi2024].

### Hiérarchie des unités

```mermaid
classDiagram
    class Project {
        +string name
        +string repo_url
        +string commit
        +string summary
    }
    class Module {
        +string path
        +string build_target
        +string summary
    }
    class Namespace {
        +string qualified_name
    }
    class Class {
        +string name
        +string signature
        +string doc
        +int start_line
        +int end_line
    }
    class Method {
        +string name
        +string signature
        +string doc
        +int start_line
        +int end_line
        +string[] callees
    }
    Project "1" *-- "many" Module : contient
    Module "1" *-- "many" Namespace : contient
    Namespace "1" *-- "many" Class : contient
    Class "1" *-- "many" Method : contient
    Method ..> Method : appelle
```
*Figure : hiérarchie PROJECT, MODULE, NAMESPACE, CLASS, METHOD utilisée pour le chunking et le contexte parent.*

Selon le langage, certains niveaux sont vides : en C, il n'y a ni namespace ni classe, et la struct et ses fonctions d'opérations jouent ce rôle ; en Go, le package tient lieu de namespace.

### Exemple de chunk

```json
{
  "collection": "linux",
  "path": "drivers/net/ethernet/example/example_main.c",
  "commit": "<hash du commit indexé>",
  "symbol": "example_probe",
  "kind": "function",
  "parent": "drivers/net/ethernet/example",
  "signature": "static int example_probe(struct pci_dev *pdev, const struct pci_device_id *id)",
  "doc": "Initialise le périphérique et enregistre l'interface réseau.",
  "start_line": 812,
  "end_line": 905,
  "identifiers": ["example", "probe", "pci", "dev", "device", "id"],
  "config": "x86_64 defconfig"
}
```

Les numéros de ligne et les noms sont fictifs ; le format est celui que la plateforme utilise pour citer `linux:drivers/.../example_main.c:812-905@<commit>`.

### Stratégies par langage

*Tableau : unités de chunking et pièges par langage ou format.*

| Langage / format | Unité de chunk | Contexte parent | Outil principal | Pièges |
|---|---|---|---|---|
| C | Fonction, struct, macro | Fichier, header associé | Tree-sitter, scip-clang | Macros, `#ifdef`, pointeurs de fonction |
| C++ | Méthode, classe, template | Namespace, classe | Tree-sitter, scip-clang | Surcharges, templates, en-têtes |
| Rust | `fn`, `impl`, trait, `mod` | Crate, module, bloc `impl` | Tree-sitter, rust-analyzer | Macros procédurales, traits |
| Go | Fonction, méthode, type | Package | Tree-sitter, scip-go | Interfaces implicites |
| Python | Fonction, classe, méthode | Module, classe | Tree-sitter, scip-python | Typage dynamique, décorateurs |
| Java / Kotlin | Méthode, classe | Package, classe | Tree-sitter, scip-java | Annotations, réflexion |
| JS / TS | Fonction, classe, export | Module ES | Tree-sitter, scip-typescript | Fonctions anonymes, bundles |
| Shell | Fonction, bloc principal | Script | Tree-sitter | `source`, `eval`, variables dynamiques |
| SQL | Instruction, procédure | Schéma, fichier de migration | Tree-sitter (communautaire) | Dialectes |
| Pascal / Delphi | Procédure, unité, classe | Unité (`unit`) | Ctags, grammaire communautaire | Couverture variable |
| Ada / Fortran | Sous-programme, paquetage, module | Paquetage, module | Ctags, grammaire communautaire | Couverture variable |
| VHDL / Verilog | Entité, architecture, module | Bibliothèque, module | Ctags, grammaire communautaire | Hiérarchie d'instances |
| Kconfig | Bloc `config` ou `menu` | Fichier Kconfig parent | Analyseur dédié | `depends on`, `select` |
| Device Tree | Nœud | Chemin du nœud, `.dtsi` inclus | Grammaire dédiée | Inclusions, surcharges `&label` |
| systemd | Section d'unité | Fichier d'unité | Analyseur INI | Drop-ins `*.d/` |
| Makefile / CMake | Règle, cible | Répertoire | Tree-sitter | Variables, inclusions |

Pour les fichiers de configuration, le « symbole » est l'entrée nommée (`config FOO`, nœud `ethernet@...`, `[Service]`, cible CMake). Ils sont précieux pour relier le code à son activation : une option Kconfig mène aux fichiers compilés via `obj-$(CONFIG_FOO)` dans le Makefile, et une chaîne `compatible` du Device Tree mène au pilote via sa table de correspondance.

## Recherche hybride sur le code

### Quatre signaux complémentaires

1. **Exact et regex.** Un index de **trigrammes** associe chaque séquence de trois caractères aux documents qui la contiennent : une requête est décomposée en trigrammes, l'intersection des listes donne des candidats, puis une vérification exacte élimine les faux positifs. Zoekt applique ce principe, avec positions et support des expressions régulières. L'implémentation de référence utilise le tokenizer `trigram` de SQLite FTS5 (table `chunks_tri`) pour la recherche de sous-chaînes exactes, avec un minimum de trois caractères.
2. **BM25 sur les identifiants.** Le tokenizer standard ne découpe pas `getHttpResponseCode`. On ajoute donc un champ d'**identifiants découpés** : `camelCase` et `PascalCase` aux transitions de casse (avec gestion des sigles : `HTTPServer` → `http server`), `snake_case` et `kebab-case` aux séparateurs, et l'on conserve aussi la forme entière. BM25 [@robertson2009] pondère alors les noms rares. Le schéma de l'implémentation de référence (`chunks_fts`, poids renforcé du titre) s'étend naturellement avec une colonne `identifiers`.
3. **Embeddings pour l'intention.** Les questions en langage naturel (« où gère-t-on la reconnexion ? ») sont servies par un modèle d'embeddings appliqué au texte « signature, docstring, contexte parent, code ». Un encodeur multilingue limite l'écart entre question en français et code en anglais [@chen2024].
4. **Expansion par le graphe.** À partir des meilleurs symboles, on ajoute leurs appelants et appelés (call graph SCIP), la définition des types utilisés et l'implémentation des interfaces, avec un budget de tokens.

Les classements sont fusionnés par **RRF** [@cormack2009] (rang et non score, car BM25, trigrammes et cosinus ne sont pas comparables), puis un **reranker** cross-encoder [@nogueira2019] ou un LLM reranker [@sun2023] ordonne les candidats finaux.

### Normalisation des identifiants

```python
import re

_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

def split_identifier(token: str) -> list[str]:
    """getHTTPResponse_code -> ['get', 'http', 'response', 'code']"""
    parts = []
    for piece in re.split(r"[_\-\.:/]+", token):
        parts.extend(m.group(0).lower() for m in _CAMEL.finditer(piece))
    return parts

def identifier_field(code: str) -> str:
    idents = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", code))
    out = set()
    for ident in idents:
        out.add(ident.lower())              # forme entière : correspondance exacte
        out.update(split_identifier(ident)) # sous-mots : correspondance partielle
    return " ".join(sorted(out))
```

### Expansion par le call graph

```python
# Abstractions : graph.callers(sym) / graph.callees(sym) -> list[Symbol],
# graph.type_defs(sym) -> list[Symbol], graph.implementations(sym) -> list[Symbol],
# tokens(symbol) -> int, score de base porté par chaque hit
def expand(hits, graph, budget_tokens=6000, max_hops=1, decay=0.5):
    selected, used = {}, 0
    frontier = [(h.symbol, h.score, 0) for h in hits]
    while frontier:
        frontier.sort(key=lambda t: -t[1])
        sym, score, hop = frontier.pop(0)
        if sym.id in selected:
            continue
        cost = tokens(sym)
        if used + cost > budget_tokens:
            continue                                 # on essaie un symbole plus petit
        selected[sym.id], used = (sym, score, hop), used + cost
        if hop >= max_hops:
            continue
        neighbours = (graph.callees(sym) + graph.callers(sym)
                      + graph.type_defs(sym) + graph.implementations(sym))
        for n in neighbours:
            frontier.append((n, score * decay, hop + 1))   # pénalité par saut
    return [s for s, _, _ in sorted(selected.values(), key=lambda t: -t[1])]
```

Le facteur `decay` et le nombre de sauts sont illustratifs. Dans le noyau Linux, une fonction utilitaire très appelée (`kfree`, par exemple) ferait exploser l'expansion des appelants : on plafonne le degré et on exclut les symboles « hubs » au-delà d'un seuil.

## Code RAG hybride

### Définition

Pipeline RAG spécialisé pour les dépôts logiciels : chunking par symbole, index multiples (trigrammes, BM25 sur identifiants, vecteurs, graphe de références), fusion de classements, expansion par le graphe, reranking, génération avec citations `fichier:ligne@commit`.

### Origine et publication

**Aucune publication fondatrice unique** : c'est un assemblage d'ingénierie. Il s'appuie sur des travaux publiés (Code Property Graph [@yamaguchi2014], recherche itérative au niveau du dépôt [@zhang2023], benchmark CodeRAG-Bench [@wang2024b], fusion RRF [@cormack2009]) et sur des outils sans publication académique (Tree-sitter, SCIP, Zoekt).

### Problème résolu

Répondre à des questions en langage naturel sur un dépôt (architecture, usages, comportement, évolution, sécurité) avec des réponses **vérifiables** et sans halluciner d'API.

### Fonctionnement détaillé

1. **Ingestion** : parcours du dépôt à un commit donné, détection du langage, exclusion des répertoires de build et des secrets.
2. **Analyse** : Tree-sitter pour les symboles ; SCIP si un indexeur et la configuration de build sont disponibles ; Ctags en repli.
3. **Chunking** par symbole avec métadonnées.
4. **Indexation** : trigrammes, BM25 avec identifiants, vecteurs, graphe (symboles, références, appels, inclusions).
5. **Analyse de la requête** : détection d'identifiants littéraux (casse mixte, `_`, `::`, `->`), de chemins et de noms de commits ; choix des signaux à interroger.
6. **Recherche** parallèle, fusion RRF, expansion par le graphe, reranking.
7. **Génération** avec citations obligatoires, puis vérification que chaque citation existe au commit indexé.

### Architecture

```mermaid
flowchart TB
    G["Dépôt Git à un commit"] --> W["Parcours et filtres"]
    W --> S["Scan de secrets"]
    S --> L["Détection du langage"]
    L --> TS["Tree-sitter : symboles"]
    L --> SC["SCIP : références"]
    L --> CT["Ctags : repli"]
    TS --> CH["Chunking par symbole"]
    CT --> CH
    CH --> TRI[("Index trigrammes")]
    CH --> BM[("BM25 et identifiants")]
    CH --> EMB["Embeddings"]
    EMB --> VEC[("Index vectoriel")]
    SC --> GR[("Graphe de références")]
    TS --> GR
    CH --> META[("Métadonnées : lignes, commit, licence")]
```
*Figure : pipeline d'ingestion d'un dépôt de code vers les index lexicaux, vectoriel et graphe.*

### Déroulement d'une requête

```mermaid
sequenceDiagram
    participant C as Client CLI via MCP
    participant O as Orchestrateur
    participant T as Index trigrammes
    participant B as Index BM25
    participant V as Index vectoriel
    participant G as Graphe de références
    participant R as Reranker
    participant L as LLM
    C->>O: Quelles fonctions modifient struct foo ?
    O->>O: détection de l'identifiant foo
    par Recherche parallèle
        O->>T: sous-chaîne struct foo
        T-->>O: candidats exacts
    and
        O->>B: foo et identifiants découpés
        B-->>O: candidats BM25
    and
        O->>V: embedding de la question
        V-->>O: candidats sémantiques
    end
    O->>O: fusion RRF
    O->>G: références et écritures du symbole foo
    G-->>O: fonctions appelantes et sites d'écriture
    O->>R: question et candidats étendus
    R-->>O: top 10 ordonné
    O->>L: prompt avec extraits cités fichier et lignes
    L-->>O: réponse avec citations
    O->>O: vérification des citations au commit
    O-->>C: réponse et liste de sources
```
*Figure : question sur le code traitée par recherche hybride, expansion par le graphe et reranking.*

### Algorithme

```python
# Abstractions : detect_identifiers(q), trigram.search(s, k), bm25.search(q, k),
# vector.search(embed(q), k), rrf(rankings, k), expand(hits, graph, budget),
# rerank(q, hits), llm(prompt), verify(citations, commit)
def code_rag(question, commit, k=50):
    idents = detect_identifiers(question)           # foo, net_device, path/to/file.c
    rankings = []
    for ident in idents:
        if len(ident) >= 3:
            rankings.append(trigram.search(ident, k))
    rankings.append(bm25.search(question + " " + " ".join(idents), k))
    rankings.append(vector.search(embed(question), k))
    fused = rrf(rankings, k=60)[:k]
    expanded = expand(fused[:15], graph, budget_tokens=6000)
    top = rerank(question, expanded)[:10]
    answer = llm(code_prompt(question, top, commit))  # règle : citer chemin:début-fin
    return verify(answer, top, commit)                # citations hors contexte rejetées
```

### Coût et complexité

- **Indexation** : Tree-sitter est rapide (linéaire en taille de fichier) ; SCIP demande la configuration de build et un temps proche d'une compilation ; les embeddings dominent le coût GPU, proportionnel au nombre de symboles.
- **Requête** : trois recherches en parallèle, des requêtes de graphe, un reranking (cross-encoder sur quelques dizaines de candidats) et un appel LLM.
- **Stockage** : l'index trigramme est plus volumineux que l'index BM25 ; les vecteurs croissent linéairement avec le nombre de chunks.

### Avantages

- Exactitude sur les identifiants, rappel sur l'intention, contexte relationnel par le graphe.
- Citations vérifiables, liées à un commit.

### Limites et risques

- Exactitude bornée par l'analyse statique (voir le tableau des limites).
- SCIP est indisponible si le projet ne se construit pas dans l'environnement d'indexation.
- L'expansion peut noyer le contexte : il faut un budget strict, en tenant compte de l'effet « lost in the middle » [@liu2023].

### Implémentations open source

Tree-sitter, Universal Ctags, indexeurs SCIP, Zoekt, Joern, Semgrep CE ; des outils de recherche de code auto-hébergeables ; l'implémentation de référence de cette plateforme pour le socle lexical.

### Quand l'utiliser / quand l'éviter

À utiliser dès que le corpus contient du code source maintenu. Pour quelques scripts isolés, le socle lexical (trigrammes et BM25) suffit.

## RepoCoder : recherche itérative au niveau du dépôt

### Définition

Méthode de complétion de code au niveau du dépôt qui **alterne recherche et génération** : le code généré à une itération sert de requête pour la recherche suivante [@zhang2023].

### Origine et publication

Zhang et al., « RepoCoder: Repository-Level Code Completion Through Iterative Retrieval and Generation », 2023 [@zhang2023]. Les auteurs proposent aussi le benchmark RepoEval (complétion de ligne, d'appel d'API et de corps de fonction).

### Problème résolu

Le code non terminé est une mauvaise requête : il ne contient pas encore les identifiants dont il aura besoin. Un premier brouillon les fait apparaître et permet une recherche plus précise. C'est le principe d'ITER-RETGEN [@shao2023] appliqué au code.

### Fonctionnement détaillé

1. Le dépôt est découpé en **fenêtres glissantes** de lignes.
2. Itération 1 : la requête est formée des dernières lignes avant le curseur ; recherche des fenêtres les plus similaires ; génération d'une complétion.
3. Itération `i > 1` : la requête combine les lignes précédant le curseur et la **complétion générée** ; nouvelle recherche, nouvelle génération.
4. Arrêt après un nombre fixé d'itérations.

### Architecture

```mermaid
flowchart LR
    U["Code non terminé"] --> Q["Requête : fenêtre avant le curseur"]
    Q --> R["Recherche de fenêtres similaires"]
    I[("Fenêtres du dépôt")] --> R
    R --> G["LLM de code"]
    G --> D["Complétion candidate"]
    D --> N{"Itérations restantes ?"}
    N -- "oui" --> Q2["Requête : contexte + complétion"]
    Q2 --> R
    N -- "non" --> F["Complétion finale"]
```
*Figure : boucle recherche-génération de RepoCoder.*

### Déroulement d'une requête

La séquence est la boucle ci-dessus, exécutée de façon synchrone dans l'éditeur ou l'agent ; un diagramme de séquence n'apporte pas d'information supplémentaire.

### Algorithme

```python
# Abstractions : windows(repo, size, stride), similar(query, windows, k), code_llm(prompt)
def repocoder(prefix_lines, repo, iterations=2, k=5, size=20):
    pool = windows(repo, size=size, stride=size // 2)
    query = "\n".join(prefix_lines[-size:])
    completion = ""
    for _ in range(iterations):
        ctx = similar(query, pool, k)
        completion = code_llm(build_prompt(ctx, prefix_lines))
        query = "\n".join(prefix_lines[-size // 2:]) + "\n" + completion
    return completion
```

### Coût et complexité

`iterations` appels au retriever et au LLM par complétion ; latence multipliée d'autant.

### Avantages

Aucune analyse statique requise ; indépendant du langage.

### Limites et risques

Coût multiplié ; un brouillon faux peut entraîner la recherche vers de mauvais exemples.

### Implémentations open source

Code des auteurs ; le pattern est reproductible avec n'importe quel retriever.

### Quand l'utiliser / quand l'éviter

Complétion et génération de code dans un dépôt existant. Peu utile pour les questions d'explication, mieux servies par le Code RAG hybride.

## Recettes pour les questions typiques

Chaque recette indique les signaux de recherche à combiner. Elles sont exposées comme outils MCP spécialisés [@anthropic2024mcp] plutôt que comme un unique `search`, afin que l'agent client choisisse la bonne recette.

### Architecture d'un projet C++

1. Lire les fichiers de build (`CMakeLists.txt`, cibles, dépendances entre cibles) : c'est le graphe de modules le plus fiable.
2. Récupérer README, documents d'architecture et commentaires d'en-tête de fichiers.
3. Lister les namespaces et classes principales par module (symboles), avec leurs résumés hiérarchiques.
4. Construire le graphe d'inclusions entre répertoires et l'agréger par module.
5. Générer une synthèse citant les fichiers de build et les en-têtes publics.

### Fonctions utilisant une structure

1. SCIP : occurrences de référence du symbole de la struct et de ses champs ; distinguer lecture et écriture grâce aux rôles.
2. Repli lexical : trigrammes sur `struct foo`, `foo->` et `.champ` ; Tree-sitter pour relier chaque occurrence à la fonction englobante.
3. Attention aux macros d'accès (`container_of` dans le noyau) et aux `typedef` : rechercher aussi l'alias.

### Dépendances entre modules

- C/C++ : graphe des `#include`, cibles de build ; pour le noyau, `obj-$(CONFIG_...)`, `EXPORT_SYMBOL*` et `depends on` dans Kconfig.
- Python, JS/TS, Go, Rust, Java : instructions d'import, manifestes (`pyproject.toml`, `package.json`, `go.mod`, `Cargo.toml`, `pom.xml`).
- Restituer le graphe agrégé, puis citer les lignes d'import qui justifient chaque arête.

### Fonctionnement d'un pilote Linux

1. Trouver le point d'entrée : `module_init` / `module_exit`, ou les macros d'enregistrement (`module_platform_driver`, `module_pci_driver`…).
2. Lire la structure de pilote (`struct platform_driver`, `struct pci_driver`…) : ses champs `probe`, `remove` et la table de correspondance (`of_match_table`, `id_table`) relient le pilote au matériel.
3. Rattacher les chaînes `compatible` aux nœuds Device Tree et aux bindings de `Documentation/devicetree/bindings`.
4. Suivre les tables d'opérations (`file_operations`, `net_device_ops`…) : ce sont des **pointeurs de fonction**, que seul ce rattachement explicite permet de suivre.
5. Étendre aux appelés depuis `probe` (allocation, IRQ, DMA) avec un budget d'un ou deux sauts.
6. Indiquer l'option Kconfig qui compile le pilote et la configuration supposée.

### Appels système utilisés

- Code utilisateur : appels aux enveloppes de la libc et à `syscall(SYS_...)` ; la liste statique est une sur-approximation, à compléter par une trace dynamique (`strace`) hors RAG.
- Noyau : définitions `SYSCALL_DEFINEn(nom, ...)` et tables d'appels système par architecture.
- Répondre avec la liste des sites d'appel cités, en précisant que les appels indirects (bibliothèques tierces, `dlopen`) ne sont pas couverts.

### Différences entre deux versions

1. `git diff --name-status -M <a>..<b>` pour les fichiers ajoutés, modifiés, supprimés et renommés ; `git log --oneline <a>..<b> -- <chemin>` pour les messages.
2. Projeter chaque hunk sur les **symboles** dont la plage le recouvre : on obtient la liste des fonctions modifiées plutôt que des lignes.
3. Récupérer les deux versions des symboles et laisser le LLM expliquer la différence en citant `chemin:lignes@<a>` et `chemin:lignes@<b>`.

### Recherche de vulnérabilités

1. **Semgrep** pour les motifs syntaxiques et sémantiques (règles maison ou sous licence compatible ; les règles du registre ne sont pas sous licence OSI).
2. **Joern** pour les requêtes de flux sur le CPG, d'une source non fiable (entrée utilisateur, `copy_from_user`) vers un puits dangereux (copie mémoire, format), selon l'approche de Yamaguchi et al. [@yamaguchi2014].
3. Le RAG explique et contextualise chaque résultat (appelants, conditions, configuration). Il **ne conclut jamais à l'absence** de vulnérabilité.
4. CodeQL est exclu pour du code propriétaire sans licence adaptée, comme le note l'état de l'art du projet.

## Spécificités du noyau Linux

- **`compile_commands.json`** : produit après un build par `scripts/clang-tools/gen_compile_commands.py` ; indispensable à clangd et à scip-clang pour résoudre macros et includes.
- **Configuration** : le code effectivement compilé dépend du `.config`. L'index sémantique (SCIP) est donc valable **pour une configuration donnée** ; on enregistre son identifiant (architecture, nom de defconfig, hash du `.config`) dans les métadonnées et on le rappelle dans les réponses. L'index lexical, lui, couvre toutes les branches.
- **Tradition cscope / ctags** : les cibles `make cscope` et `make tags` restent des compléments utiles et rapides, sans résolution sémantique.
- **Architectures** : `arch/<arch>/` duplique des symboles ; filtrer par architecture cible.
- **Fichiers générés** (`include/generated/`, en-têtes produits au build) : les indexer à part et les marquer comme générés.
- **Documentation** : `Documentation/` (reStructuredText) et le fichier `MAINTAINERS` (responsables par chemin) sont des sources précieuses à indexer dans la même collection.
- **Volume** : exclure `.git`, les objets de build et, si besoin, les architectures non ciblées pour maîtriser la taille des index.

## Indexation incrémentale avec Git

### Principe

L'implémentation de référence détecte les changements par taille, `mtime` et SHA-256 de fichier. Avec Git, on dispose d'informations plus riches : l'**identifiant de blob** de chaque fichier (`git ls-files -s`), le **diff entre commits** et la **détection des renommages**.

```mermaid
flowchart TB
    A["Commit indexé précédent"] --> D["git diff --name-status -M"]
    B["Nouveau commit"] --> D
    D --> M{"Type de changement"}
    M -- "A ajouté" --> P["Analyse et chunking"]
    M -- "M modifié" --> P
    M -- "D supprimé" --> X["Suppression des chunks"]
    M -- "R renommé" --> RN{"Contenu identique ?"}
    RN -- "oui" --> U["Mise à jour du chemin seulement"]
    RN -- "non" --> P
    P --> SD["Diff au niveau des symboles"]
    SD --> E["Réembedding des seuls symboles changés"]
    E --> I[("Index et graphe")]
    U --> I
    X --> I
    I --> H["Enregistrement du commit indexé"]
```
*Figure : réindexation incrémentale pilotée par le diff Git.*

### Algorithme

```python
# Abstractions : git(*args) -> str, index.get_commit(coll), index.set_commit(coll, sha),
# extract_symbols(path, source, lang, commit), index.symbols_of(path) -> dict[key, Symbol],
# content_hash(symbol), embed_and_store(symbols), index.delete_path(path), index.rename(old, new)
def incremental_reindex(coll, repo):
    old, new = index.get_commit(coll), git("rev-parse", "HEAD").strip()
    if old == new:
        return
    changes = git("diff", "--name-status", "-M", f"{old}..{new}").splitlines()
    for line in changes:
        status, *paths = line.split("\t")
        if status == "D":
            index.delete_path(paths[0])
        elif status.startswith("R"):
            index.rename(paths[0], paths[1])            # garde les chunks, met à jour les citations
            if status != "R100":                        # renommage avec modification
                reindex_file(coll, paths[1], new)
        else:                                           # A, M, T...
            reindex_file(coll, paths[-1], new)
    index.set_commit(coll, new)                         # transaction finale

def reindex_file(coll, path, commit):
    source = git("show", f"{commit}:{path}").encode()
    new_syms = {s.key: s for s in extract_symbols(path, source, detect_language(path), commit)}
    old_syms = index.symbols_of(path)
    changed = [s for k, s in new_syms.items()
               if k not in old_syms or content_hash(old_syms[k]) != content_hash(s)]
    removed = [k for k in old_syms if k not in new_syms]
    index.delete_symbols(path, removed)
    index.update_lines(path, new_syms)                  # lignes décalées sans changement de contenu
    embed_and_store(changed)                            # seuls les symboles modifiés passent au GPU
```

Points d'attention :

- **Clé de symbole stable** : `(chemin, type, nom qualifié, rang de surcharge)` et non la plage de lignes, qui change dès qu'une ligne est insérée au-dessus.
- **Graphe** : une modification de signature invalide les arêtes entrantes ; on réanalyse au minimum les fichiers appelants (ou l'on régénère l'index SCIP du module).
- **Copie de travail** : les modifications non commitées peuvent être indexées dans une collection éphémère, citée avec la mention « non commité ».
- **Branches** : un index par branche suivie, ou un index par commit avec partage des blobs identiques.

## Citations et traçabilité

Le format de citation de la plateforme est `collection:chemin:début-fin`, avec des lignes à partir de 1, conformément à l'implémentation de référence. Pour le code, on lui ajoute `@<commit>` :

- la plage est **stable** pour un commit, et uniquement pour lui ;
- un client peut reconstruire un permalien vers la forge (chemin, commit, ancres de lignes) ;
- la vérification post-génération relit les lignes au commit indiqué (`git show <commit>:<chemin>`) et rejette toute citation qui ne correspond à aucun extrait fourni au LLM.

## Sécurité et conformité

### Secrets

Les dépôts contiennent des clés, des jetons et des mots de passe, parfois dans l'historique. Avant l'indexation :

1. exclure les fichiers sensibles par motif (`.env`, `*.pem`, `id_rsa*`, fichiers de credentials) ;
2. passer un détecteur de secrets (gitleaks, trufflehog, detect-secrets) sur les fichiers retenus ;
3. **masquer** les secrets détectés dans le texte indexé et l'embedding, et journaliser l'événement sans la valeur ;
4. ne jamais indexer l'historique complet sans le même traitement.

### Licences

- Détecter l'identifiant `SPDX-License-Identifier` ou le fichier `LICENSE` et l'enregistrer comme métadonnée de chunk.
- Signaler dans la réponse lorsqu'un extrait reproduit provient d'un code sous licence à réciprocité (GPL, par exemple) ; c'est une information utile pour qui copie du code.
- Respecter les conditions d'usage des outils d'analyse (voir CodeQL et les règles Semgrep ci-dessus).

### Injection de prompt et droits d'accès

Commentaires, chaînes et documentation d'un dépôt tiers peuvent contenir des instructions malveillantes : le prompt doit présenter les extraits comme des **données**, et les outils MCP exposés doivent rester en lecture seule. Les droits d'accès suivent ceux des dépôts : une collection par dépôt ou par périmètre, filtrée selon l'identité de l'appelant.

## Synthèse

*Tableau : choix des signaux selon la question posée sur le code.*

| Question | Exact / trigrammes | BM25 identifiants | Embeddings | Graphe | Outil spécialisé |
|---|---|---|---|---|---|
| Où est défini X ? | Oui | Oui | Non | Définition SCIP | Ctags en repli |
| Qui utilise X ? | Oui | Oui | Non | Références | — |
| Comment fonctionne Y ? | Non | Oui | Oui | Appelés | — |
| Architecture du projet | Non | Oui | Oui | Modules, inclusions | Fichiers de build |
| Dépendances entre modules | Oui | Non | Non | Imports, inclusions | Manifestes |
| Différences entre versions | Non | Non | Non | Symboles touchés | `git diff` |
| Vulnérabilités potentielles | Oui | Non | Non | CPG | Semgrep, Joern |
