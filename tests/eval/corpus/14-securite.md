# Sécurité d'un RAG local

Un RAG local est souvent présenté comme « sûr par construction » parce que les données ne quittent pas la machine. C'est inexact. Un RAG **concentre** au même endroit des documents de sensibilités hétérogènes, les rend interrogeables en langage naturel, exécute des parseurs complexes sur des fichiers d'origine non maîtrisée, et injecte du texte arbitraire dans le prompt d'un modèle qui obéit à des instructions. Dès qu'il est relié à un client de code par MCP (*Model Context Protocol*), il devient en outre une **source de données pour un agent** capable d'agir.

Ce chapitre construit un modèle de menaces complet, de l'ingestion au client, et décrit pour chaque menace les contrôles applicables sous Linux. Il s'appuie sur les mesures concrètes de l'implémentation de référence (`src/local_rag/`) et sur la spécification MCP [@mcp2026spec]. Un principe guide l'ensemble : **aucune mesure n'est complète isolément**, en particulier contre l'injection de prompt ; la sécurité vient de l'empilement de couches et de la limitation de ce qu'un composant compromis peut faire.

## Périmètre et frontières de confiance

```mermaid
flowchart LR
    subgraph EXT["Zone non fiable"]
        SRC["Fichiers sources<br/>dépôts, partages, uploads"]
        USR["Utilisateurs et clients<br/>web, CLI, agents"]
    end
    subgraph ING["Zone ingestion (sandbox)"]
        PAR["Parseurs<br/>PDF, Office, archives, code"]
        CHK["Chunking et<br/>métadonnées ACL"]
    end
    subgraph CORE["Zone cœur (hôte durci)"]
        IDX[("Index lexical<br/>et vectoriel")]
        API["API RAG et<br/>serveur MCP lecture seule"]
        LLM["Moteur d'inférence local<br/>OpenAI-compatible"]
        AUD[("Journal d'audit")]
    end
    subgraph CLOUD["Zone hors périmètre"]
        PROV["Fournisseur de modèle distant<br/>si client cloud"]
    end
    SRC -->|"fichiers bruts"| PAR
    PAR --> CHK --> IDX
    USR -->|"requête authentifiée"| API
    API --> IDX
    API --> LLM
    API --> AUD
    API -->|"extraits renvoyés au client"| USR
    USR -.->|"le client peut relayer les extraits"| PROV
```
*Figure : zones et frontières de confiance d'un RAG local, de l'ingestion au fournisseur distant éventuel.*

Chaque flèche qui franchit une frontière est un point de contrôle : validation des entrées à l'entrée de l'ingestion, authentification et autorisation à l'entrée de l'API, marquage du contenu non fiable vers le LLM, et décision consciente de ce qui peut sortir vers un fournisseur distant.

## Modèle de menaces

La méthode STRIDE classe les menaces en six catégories : usurpation d'identité (*Spoofing*), altération (*Tampering*), répudiation (*Repudiation*), divulgation d'information (*Information disclosure*), déni de service (*Denial of service*) et élévation de privilèges (*Elevation of privilege*). Le tableau suivant l'applique aux composants d'un RAG local.

*Tableau : modèle de menaces STRIDE appliqué aux composants d'un RAG local.*

| Composant | Catégorie | Menace | Contrôle principal |
|---|---|---|---|
| Ingestion | T, E | exploit de parseur via fichier piégé | parseurs en sandbox, sans réseau |
| Ingestion | D | bombe de décompression, fichier géant | limites de taille, ratio, profondeur |
| Ingestion | I | traversée de chemin, lien symbolique hors racine | résolution et confinement des chemins |
| Index | T | empoisonnement par document injecté | contrôle des sources, revue, provenance |
| Index | I | fuite entre utilisateurs | filtres ACL au moment du retrieval |
| Prompt | T, E | injection indirecte via document | marquage, hiérarchie d'instructions, outils en lecture seule |
| Serveur MCP | S | client non autorisé, DNS rebinding | loopback, jeton, validation Host et Origin |
| Serveur MCP | E | outil à effet de bord détourné | outils en lecture seule, approbation humaine |
| Moteur LLM | T | modèle piégé (pickle, code distant) | safetensors, checksums, signatures |
| Journaux, caches | I | contenu sensible dans les traces | minimisation, rétention, chiffrement |
| API | R | action non attribuable | journal d'audit structuré, horodaté |
| API | D | requêtes coûteuses en boucle | quotas, limites de k et de tokens |
| Client cloud | I | extraits envoyés au fournisseur | collections dédiées, client local |

Les sections suivantes détaillent chaque ligne.

## Ingestion : fichiers malveillants

L'ingestion est la surface d'attaque la plus large : elle exécute des parseurs de formats complexes (PDF, formats Office, images avec OCR, archives) sur des fichiers dont l'origine n'est pas maîtrisée. Ces parseurs, souvent écrits en C ou C++ sous des bibliothèques Python, ont historiquement présenté des vulnérabilités de corruption mémoire. Il faut partir de l'hypothèse qu'**un parseur finira par être compromis** et limiter ce que l'attaquant obtient alors.

### Traversée de chemin et liens symboliques

Un nom de fichier dans une archive (`../../.ssh/authorized_keys`), un chemin passé à un outil (`get_source_lines(path="../../etc/shadow")`) ou un lien symbolique placé dans un dépôt (`docs/x -> /home/user/.aws/credentials`) peuvent faire lire ou écrire hors du périmètre. La règle est de **résoudre** le chemin (normalisation et suivi des liens), puis de vérifier qu'il reste sous la racine autorisée. L'implémentation de référence applique les deux contrôles :

- à l'indexation, un lien symbolique dont la cible résolue sort de la racine est ignoré (`symlink_outside_root`), un lien cassé aussi ;
- à la lecture, `resolve_path` résout le chemin demandé et refuse tout ce qui n'est pas relatif à la racine de la collection, puis vérifie que le fichier est bien présent dans l'index.

```python
# Confinement d'un chemin relatif sous une racine (principe de resolve_path).
from pathlib import Path

class PathOutsideRoot(Exception):
    pass

def confine(root: Path, rel_path: str) -> Path:
    root = root.resolve(strict=True)
    candidate = (root / rel_path).resolve()          # suit les liens, normalise ".."
    if not candidate.is_relative_to(root):
        raise PathOutsideRoot(rel_path)
    return candidate
```

Ce contrôle a une limite : une course entre la vérification et l'ouverture (*TOCTOU*, *time of check to time of use*) reste possible si un attaquant peut modifier l'arborescence entre les deux. Pour un corpus modifiable par des tiers, on ouvre le fichier avec des drapeaux qui refusent les liens (`O_NOFOLLOW` sur le dernier composant, ou `openat2` avec `RESOLVE_BENEATH` quand le noyau le permet) et on exécute l'ingestion dans un espace de noms de montage où seule la racine est visible.

### Bombes de décompression

Une archive de quelques kilo-octets peut se décompresser en plusieurs giga-octets, ou contenir des archives imbriquées. Les contrôles portent sur la taille totale décompressée, le ratio de compression par entrée, le nombre d'entrées et la profondeur d'imbrication, **vérifiés pendant la décompression** et non sur les métadonnées déclarées, qui peuvent mentir.

```python
# Extraction défensive d'une archive ZIP : limites vérifiées en flux.
import zipfile

MAX_TOTAL = 512 * 1024 * 1024      # octets décompressés au total
MAX_ENTRIES = 10_000
MAX_RATIO = 100                    # taille décompressée / taille compressée
CHUNK = 1024 * 1024

class ArchiveRejected(Exception):
    pass

def safe_iter_zip(path, max_depth_left=2):
    total = 0
    with zipfile.ZipFile(path) as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ENTRIES:
            raise ArchiveRejected("trop d'entrées")
        for info in infos:
            name = info.filename
            if name.startswith("/") or ".." in name.split("/"):
                raise ArchiveRejected(f"chemin suspect : {name}")
            if info.is_dir():
                continue
            if name.lower().endswith((".zip", ".jar")) and max_depth_left == 0:
                raise ArchiveRejected("imbrication trop profonde")
            data, read = bytearray(), 0
            with zf.open(info) as fh:
                while block := fh.read(CHUNK):
                    read += len(block)
                    total += len(block)
                    if total > MAX_TOTAL:
                        raise ArchiveRejected("taille totale dépassée")
                    if info.compress_size and read / info.compress_size > MAX_RATIO:
                        raise ArchiveRejected(f"ratio suspect : {name}")
                    data += block
            yield name, bytes(data)        # traité en mémoire, jamais écrit sur disque
```

Les valeurs des constantes sont à adapter au corpus. L'implémentation de référence applique déjà une limite de taille par fichier (`DEFAULT_MAX_FILE_BYTES`) et un nombre maximal de lignes par lecture (`MAX_LINES_PER_READ`).

### Isoler les parseurs

Le parseur s'exécute dans un processus séparé, avec le minimum de droits :

```mermaid
flowchart LR
    Q["File d'ingestion"] --> W["Orchestrateur<br/>non privilégié"]
    W -->|"fd en lecture seule"| S["Processus parseur<br/>namespaces, seccomp"]
    S -->|"texte et métadonnées<br/>JSON sur stdout"| V["Validation du résultat<br/>taille, encodage, schéma"]
    V --> C["Chunking et indexation"]
    S -.->|"timeout, OOM, crash"| X["Quarantaine du fichier<br/>et événement d'audit"]
```
*Figure : isolation d'un parseur dans un processus jetable, avec quarantaine en cas d'échec.*

Les briques disponibles sous Linux, cumulables :

- **Espaces de noms** (*namespaces*) : montage (seul le fichier à traiter est visible), réseau (aucune interface hors loopback), PID, utilisateur. Des outils comme bubblewrap, nsjail ou firejail les combinent ; `systemd-run` permet de lancer un processus transitoire avec les mêmes directives de durcissement qu'un service.
- **seccomp** : filtre des appels système ; un parseur n'a besoin ni de `socket` vers l'extérieur, ni de `ptrace`, ni de `mount`.
- **Limites de ressources** : mémoire (`RLIMIT_AS` ou `MemoryMax` cgroup), temps CPU (`RLIMIT_CPU`), nombre de fichiers ouverts, taille des fichiers créés (`RLIMIT_FSIZE`), plus un *timeout* mural géré par l'orchestrateur.
- **Utilisateur dédié** sans shell ni répertoire personnel exploitable.

```bash
# Exécution d'un parseur dans une unité transitoire durcie (systemd-run).
systemd-run --user --pipe --wait --collect \
  -p MemoryMax=1G -p CPUQuota=100% -p RuntimeMaxSec=120 \
  -p PrivateNetwork=yes -p NoNewPrivileges=yes \
  -p ProtectSystem=strict -p ProtectHome=read-only -p PrivateTmp=yes \
  -p SystemCallFilter=@system-service -p SystemCallFilter=~@privileged \
  -p RestrictAddressFamilies=AF_UNIX \
  python3 -I -m local_rag.parse_one --input /srv/corpus/doc.pdf
```

Selon la configuration du gestionnaire utilisateur de systemd, certaines directives ne sont pas appliquées en mode `--user` ; on le vérifie avec `systemd-analyze security` sur une unité équivalente, ou on exécute l'ingestion comme service système.

### Valider la sortie du parseur

Le résultat d'un parseur est lui aussi non fiable : texte démesuré, encodage invalide, caractères de contrôle, séquences d'échappement de terminal. On valide la taille, on normalise l'encodage, on retire les caractères de contrôle hors tabulation et saut de ligne, et on rejette les métadonnées qui ne respectent pas le schéma attendu.

## Injection de prompt indirecte

### Le mécanisme

Dans une injection **directe**, l'utilisateur lui-même tente de détourner le modèle. Dans une injection **indirecte**, l'instruction malveillante est placée dans une donnée que le système va lire : un document indexé, un commentaire de code, un champ de métadonnées PDF, le résultat d'un outil MCP. Greshake et al. ont décrit et démontré cette classe d'attaques sur des applications réelles intégrant des LLM [@greshake2023]. Le modèle ne distingue pas structurellement les données des instructions : tout est une suite de tokens.

```mermaid
sequenceDiagram
    participant A as Attaquant
    participant R as Dépôt ou partage indexé
    participant I as Ingestion et index
    participant U as Utilisateur
    participant C as Agent de code
    participant M as Serveur MCP local
    A->>R: commit d'un fichier avec instruction cachée
    R->>I: réindexation planifiée
    U->>C: question légitime sur le projet
    C->>M: search_documents
    M-->>C: extraits dont le passage piégé
    Note over C: le modèle lit l'instruction cachée comme du texte du contexte
    C->>C: tentative d'appel d'un autre outil, par exemple shell ou web
    Note over C,U: barrière attendue : approbation humaine des actions à effet de bord
```
*Figure : chaîne d'une injection de prompt indirecte, du dépôt indexé à l'agent de code.*

Les conséquences dépendent de ce que l'agent peut faire : exfiltration (le modèle encode des secrets dans une URL qu'il demande à visiter ou dans une image Markdown), modification de fichiers, exécution de commandes, ou simple désinformation (réponse fausse affirmée avec une citation).

### Atténuations

Aucune de ces mesures n'empêche à coup sûr une injection. Elles réduisent la probabilité de succès et, surtout, **limitent l'impact** :

1. **Délimiter et étiqueter le contenu non fiable.** L'implémentation de référence encadre chaque passage dans une balise `<source id ref lang>` et préfixe les résultats MCP d'un avertissement (`UNTRUSTED_NOTICE`) qui déclare le contenu comme donnée et non comme instruction. Le prompt système rappelle la règle. C'est utile mais contournable : un attaquant peut imiter la fermeture de balise ; on échappe donc les délimiteurs présents dans le contenu.
2. **Hiérarchie d'instructions.** Les modèles récents sont entraînés à privilégier les instructions système et utilisateur sur celles qui apparaissent dans les résultats d'outils [@wallace2024]. On place les règles dans le rôle `system` et le contenu récupéré dans le rôle utilisateur ou outil, jamais l'inverse.
3. **Moindre privilège des outils.** Le serveur MCP de référence n'expose que des outils de lecture, annotés `readOnlyHint=True`, `destructiveHint=False`, `openWorldHint=False`, et bornés (nombre de résultats, 400 lignes au plus par lecture, chemins confinés). Un passage piégé ne peut donc rien déclencher **via ce serveur**. La spécification MCP précise que ces annotations sont des indications et qu'un client ne doit pas s'y fier pour un serveur non fiable [@mcp2026spec] : la garantie vient du code du serveur, pas de l'annotation.
4. **Approbation humaine des effets de bord.** Les clients de code (Claude Code, OpenCode, Gemini CLI, Codex CLI) disposent de modes de permission : toute commande shell, écriture de fichier ou requête réseau doit rester soumise à confirmation lorsque le contexte contient du contenu récupéré. Le mode « tout approuver » annule cette barrière.
5. **Séparer les capacités.** Ne pas combiner dans la même session un accès à des données sensibles, l'exposition à du contenu non fiable et un canal de sortie vers l'extérieur. Si l'un des trois manque, l'exfiltration devient beaucoup plus difficile.
6. **Filtrer la sortie.** Bloquer le rendu automatique d'images et de liens externes dans l'interface web, détecter les URL contenant des chaînes encodées, vérifier que les citations renvoient à des passages réellement fournis.
7. **Tester.** Maintenir un corpus de documents piégés dans le jeu d'évaluation (voir le chapitre sur l'évaluation) et vérifier à chaque changement de modèle ou de prompt que les instructions ne sont pas suivies.

### Empoisonnement du corpus

Variante de la menace précédente : un attaquant qui peut écrire dans le corpus y place des documents conçus pour être retrouvés sur certaines requêtes et orienter les réponses (fausse procédure, faux contact, mauvaise configuration recommandée). Les contrôles relèvent de la gouvernance des sources : n'indexer que des emplacements dont l'écriture est contrôlée, conserver la **provenance** de chaque passage (chemin, empreinte SHA-256, date, auteur de commit quand il est disponible) et l'afficher dans la citation, et permettre de retirer rapidement une source de l'index.

## Fuites de données entre utilisateurs

### Appliquer les ACL au moment du retrieval

Dès que l'index contient des documents à accès restreint, chaque requête doit être exécutée **avec l'identité de l'appelant**, et le filtrage doit se faire **dans la requête d'index**, pas après :

- un filtrage *a posteriori* (récupérer les top-k puis retirer les passages interdits) renvoie moins de `k` résultats, laisse fuir de l'information par le nombre de résultats ou les scores, et dépend d'un code applicatif qu'on oublie facilement dans un nouveau chemin d'appel (export, cache, résumé) ;
- un filtrage dans l'index (filtre de *payload* d'une base vectorielle, clause `WHERE` d'un index lexical SQLite FTS5 ou PostgreSQL) garantit que les passages interdits ne participent même pas au classement.

```mermaid
flowchart LR
    U["Requête + identité<br/>vérifiée"] --> P["Résolution des droits<br/>groupes, tenant"]
    P --> F["Filtre d'index<br/>tenant et groupes autorisés"]
    F --> L["Recherche lexicale<br/>filtrée"]
    F --> D["Recherche vectorielle<br/>filtrée"]
    L --> FU["Fusion et reranking"]
    D --> FU
    FU --> G["Génération"]
    G --> K["Cache de réponses<br/>clé incluant l'identité"]
```
*Figure : application des droits d'accès comme filtre d'index, avant fusion et génération.*

```python
# Recherche filtrée par ACL dans la requête elle-même (pseudocode).
# lexical_search, vector_search, fuse : abstractions d'index ; principal : identité vérifiée.
def secure_search(query, principal, k):
    allowed = principal.groups | {f"user:{principal.id}"}
    acl_filter = {"tenant": principal.tenant, "acl_any_of": sorted(allowed)}
    lex = lexical_search(query, k=k * 3, where=acl_filter)
    vec = vector_search(query, k=k * 3, filter=acl_filter)
    return fuse(lex, vec)[:k]
```

Les ACL sont capturées **à l'ingestion** (propriétaire, groupes, permissions du système de fichiers ou du gestionnaire documentaire) et stockées avec chaque *chunk*. Elles doivent être **resynchronisées** quand les droits changent à la source, ce qui est le point faible habituel : un document retiré d'un partage reste interrogeable tant que l'index n'a pas été mis à jour.

### Isolation par tenant

Pour des populations clairement séparées (clients, entités juridiques, niveaux de classification), on préfère des **collections ou bases physiquement séparées** à un filtre : une erreur de filtre ne peut alors pas croiser les frontières. Le coût est une duplication éventuelle des modèles d'index et une administration plus lourde.

### Caches

Tout cache (résultats de recherche, réponses générées, *embeddings* de requêtes, cache de préfixe du moteur d'inférence partagé entre requêtes) doit avoir une clé qui inclut **l'identité ou l'ensemble de droits** de l'appelant, en plus de la requête normalisée et de la version de l'index. Sinon, la réponse calculée pour un utilisateur privilégié est servie à un autre. Le cache de préfixe des moteurs d'inférence (vLLM, SGLang) ne renvoie pas directement de texte, mais les différences de temps de réponse qu'il induit peuvent constituer un canal auxiliaire entre utilisateurs d'une même instance ; on l'évalue avant de mutualiser une instance entre populations sensibles (source à ajouter).

## Fuites par les journaux, traces, prompts et embeddings

Un RAG produit beaucoup de données dérivées, toutes aussi sensibles que le corpus :

- **journaux applicatifs et traces** (OpenTelemetry, outils d'évaluation et d'observabilité) contenant les questions, les passages et les réponses complètes ;
- **prompts persistés** pour le débogage ;
- **caches** sur disque ;
- **index** eux-mêmes : un index plein texte contient le texte ; un index vectoriel contient des *embeddings*.

Concernant les *embeddings* : des travaux de recherche ont montré qu'il est possible de reconstruire partiellement le texte d'origine à partir de ses vecteurs dans certaines conditions (attaques par inversion) (source à ajouter). Il faut donc traiter un index vectoriel **comme le corpus lui-même** et non comme une représentation anonymisée.

Contrôles :

1. **Minimiser** : journaliser par défaut les identifiants de passages, scores et timings, pas leur contenu ; activer la capture du contenu ponctuellement et pour une durée limitée.
2. **Durée de rétention** définie pour chaque type de donnée, avec purge automatique.
3. **Chiffrement au repos** des volumes contenant index, caches et traces (LUKS ou chiffrement du système de fichiers), et droits Unix restrictifs (`0700` sur les répertoires de données, `UMask=0077` pour le service).
4. **Droit à l'effacement** : retirer un document implique de supprimer ses *chunks*, ses *embeddings*, les entrées de cache qui l'ont utilisé et, selon la politique, les traces qui le contiennent.
5. **Pas de télémétrie sortante** des bibliothèques et outils (frameworks RAG, outils d'évaluation) : la désactiver explicitement et le vérifier par un filtrage réseau sortant.

## Chaîne d'approvisionnement des modèles

Un modèle téléchargé est un artefact exécutable au sens large : certains formats contiennent du code, et les poids déterminent le comportement.

- **Formats** : le format pickle de PyTorch peut exécuter du code arbitraire au chargement. On privilégie **safetensors**, qui ne contient que des tenseurs et des métadonnées, ou GGUF pour llama.cpp. Les chargeurs de ces formats restent du code de parsing exposé à des fichiers externes et doivent être maintenus à jour.
- **Code distant** : certaines architectures exigent l'exécution de code Python fourni avec le modèle (`trust_remote_code`). On le laisse désactivé par défaut et on relit le code quand il est indispensable.
- **Intégrité** : on épingle une révision précise (empreinte de commit du dépôt de modèle plutôt qu'une branche), on enregistre les sommes SHA-256 de chaque fichier et on les vérifie à chaque déploiement.
- **Signatures** : quand l'éditeur publie des artefacts signés (Sigstore, GPG, minisign), on vérifie la signature ; sinon, on signe soi-même les artefacts validés dans un miroir interne.
- **SBOM** : on produit une nomenclature logicielle (CycloneDX ou SPDX) qui inclut les dépendances Python, les binaires d'inférence et les modèles (nom, révision, empreinte, licence).
- **Dépendances Python** : installation avec empreintes vérifiées (`pip install --require-hashes`), miroir interne, analyse de vulnérabilités.

```bash
# Vérification d'intégrité des modèles avant chargement.
cd /var/lib/local-rag/models
sha256sum --check --strict MODELS.sha256 || { echo "empreinte invalide" >&2; exit 1; }
# Refuser tout fichier pickle dans le répertoire des modèles.
if find . -type f \( -name '*.bin' -o -name '*.pt' -o -name '*.pkl' \) | grep -q .; then
  echo "format pickle détecté : conversion en safetensors requise" >&2; exit 1
fi
```

Le cas de la quantification illustre un point subtil : un fichier GGUF quantifié produit par un tiers n'est pas le modèle de l'éditeur ; son intégrité ne se vérifie que par rapport à la source qui l'a produit. Pour un déploiement sensible, on quantifie soi-même à partir des poids officiels.

## Exposition réseau

### Principes

1. **Lier au loopback** par défaut. Le serveur MCP de référence écoute sur `127.0.0.1` et **refuse de démarrer** sur une autre adresse sans jeton (`LOCAL_RAG_MCP_TOKEN`). Les moteurs d'inférence doivent être configurés de même.
2. **Authentifier** tout accès non local. L'implémentation de référence compare l'en-tête `Authorization: Bearer` en temps constant (`hmac.compare_digest`). La spécification MCP définit pour le transport HTTP un cadre d'autorisation fondé sur OAuth ; pour le transport stdio, les secrets proviennent de l'environnement du processus [@mcp2026spec]. Un jeton statique convient à un usage mono-utilisateur ; au-delà, on passe à OAuth ou à mTLS derrière un reverse proxy.
3. **Chiffrer** dès que le trafic quitte la machine : TLS terminé par un reverse proxy (nginx, Caddy, HAProxy), idéalement mTLS (certificat client) pour les accès machine à machine.
4. **Filtrer** les ports et les flux sortants avec nftables.

### DNS rebinding et validation d'Origin

Un serveur HTTP lié à `127.0.0.1` n'est pas inaccessible depuis l'extérieur : une page web malveillante ouverte dans le navigateur de l'utilisateur peut, par **DNS rebinding**, faire résoudre son propre nom de domaine vers `127.0.0.1` et envoyer des requêtes au serveur local depuis le navigateur. La spécification MCP impose pour le transport Streamable HTTP de valider l'en-tête `Origin`, recommande la liaison au loopback pour un serveur local et l'authentification des connexions [@mcp2026spec].

L'implémentation de référence active la protection du SDK officiel (`enable_dns_rebinding_protection=True`) avec une liste blanche d'en-têtes `Host` (`127.0.0.1:port`, `localhost:port`, `[::1]:port`) : une requête rebindée porte le nom de domaine de l'attaquant dans `Host` et est rejetée. La liste des origines autorisées (`allowed_origins` dans le SDK) doit être vérifiée et restreinte lorsqu'un client navigateur légitime doit accéder au serveur.

```mermaid
sequenceDiagram
    participant B as Navigateur de la victime
    participant D as DNS de l'attaquant
    participant S as Serveur MCP sur 127.0.0.1
    B->>D: résolution de evil.example
    D-->>B: IP publique de l'attaquant, TTL court
    Note over B: la page malveillante est chargée
    B->>D: nouvelle résolution de evil.example
    D-->>B: 127.0.0.1
    B->>S: POST /mcp avec Host evil.example
    S-->>B: requête rejetée, Host hors liste blanche
```
*Figure : attaque par DNS rebinding contre un serveur MCP local, bloquée par la validation des en-têtes Host et Origin.*

### Pare-feu nftables

```text
#!/usr/sbin/nft -f
# Pare-feu minimal pour un hôte RAG : MCP et moteur LLM accessibles en local seulement,
# sortie réseau interdite au compte de service (pas de télémétrie, pas d'exfiltration).
table inet localrag {
  chain input {
    type filter hook input priority 0; policy drop;
    iif "lo" accept
    ct state established,related accept
    tcp dport 22 ip saddr 10.0.0.0/24 accept          # administration depuis le réseau d'admin
    tcp dport 443 ip saddr 10.0.0.0/24 accept         # reverse proxy TLS pour la webchat
  }
  chain output {
    type filter hook output priority 0; policy accept;
    oif "lo" accept
    meta skuid "localrag" ct state new counter drop   # le service ne sort pas de la machine
  }
}
```

Les adresses sont des exemples. Les téléchargements de modèles se font depuis un compte d'administration distinct ou un miroir interne, jamais depuis le compte de service.

## Durcissement Linux du service

### Directives systemd

systemd permet de confiner un service sans modifier son code. Le tableau suivant liste les directives les plus utiles et leur effet.

*Tableau : directives de sandboxing systemd et leur signification.*

| Directive | Effet | Remarque pour un RAG |
|---|---|---|
| `ProtectSystem=strict` | tout le système de fichiers en lecture seule | ouvrir l'écriture avec `ReadWritePaths=` |
| `ProtectHome=yes` | `/home`, `/root`, `/run/user` inaccessibles | `read-only` si le corpus est dans un home |
| `PrivateTmp=yes` | `/tmp` et `/var/tmp` privés | évite les échanges via `/tmp` partagé |
| `NoNewPrivileges=yes` | interdit le gain de privilèges (setuid, capacités) | à activer partout |
| `CapabilityBoundingSet=` | vide l'ensemble des capacités possibles | aucun besoin de capacité root |
| `SystemCallFilter=` | liste blanche ou noire d'appels système (seccomp) | partir de `@system-service` |
| `MemoryMax=` | plafond mémoire du cgroup, OOM au-delà | indexation et parseurs |
| `CPUQuota=` | plafond de temps CPU | protège les autres services |
| `IPAddressDeny=` | filtre IP par cgroup (eBPF) | `any` puis `IPAddressAllow=localhost` |
| `RestrictAddressFamilies=` | familles de sockets autorisées | `AF_UNIX AF_INET AF_INET6` au plus |
| `PrivateDevices=yes` | `/dev` minimal | incompatible avec l'accès GPU |
| `ProtectKernelTunables=yes` | `/proc/sys`, `/sys` en lecture seule | sans impact fonctionnel |
| `ProtectKernelModules=yes` | interdit le chargement de modules | sans impact fonctionnel |
| `ProtectControlGroups=yes` | hiérarchie cgroup en lecture seule | sans impact fonctionnel |
| `RestrictNamespaces=yes` | interdit la création de namespaces | à lever si le service lance bubblewrap |
| `LockPersonality=yes` | fige le domaine d'exécution | sans impact fonctionnel |
| `MemoryDenyWriteExecute=yes` | interdit les pages mémoire W+X | casse les JIT, à tester |
| `UMask=0077` | fichiers créés lisibles par le seul propriétaire | index, caches, journaux |
| `DynamicUser=yes` | utilisateur éphémère alloué au démarrage | ou utilisateur système dédié |

### Unité de référence

```text
# /etc/systemd/system/local-rag-mcp.service — serveur MCP HTTP en lecture seule
[Unit]
Description=Local RAG Platform - serveur MCP (lecture seule)
After=network.target

[Service]
Type=exec
User=localrag
Group=localrag
EnvironmentFile=/etc/local-rag/mcp.env
ExecStart=/opt/local-rag/venv/bin/python -m local_rag.mcp_server \
  --transport streamable-http --host 127.0.0.1 --port 8765 \
  --db /var/lib/local-rag/index.db

# Système de fichiers
ProtectSystem=strict
ProtectHome=read-only
ReadOnlyPaths=/var/lib/local-rag /srv/corpus
PrivateTmp=yes
UMask=0077

# Privilèges
NoNewPrivileges=yes
CapabilityBoundingSet=
AmbientCapabilities=
LockPersonality=yes
RestrictSUIDSGID=yes
RestrictRealtime=yes
RestrictNamespaces=yes

# Noyau
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectClock=yes
ProtectHostname=yes
PrivateDevices=yes

# Appels système et réseau
SystemCallArchitectures=native
SystemCallFilter=@system-service
SystemCallFilter=~@privileged @resources @mount @debug
RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6
IPAddressDeny=any
IPAddressAllow=localhost

# Ressources
MemoryMax=2G
CPUQuota=200%
TasksMax=256
LimitNOFILE=4096

[Install]
WantedBy=multi-user.target
```

Le serveur MCP n'a besoin que de **lire** l'index et le corpus : il est monté en lecture seule. Le moteur d'inférence GPU demande une unité différente, sans `PrivateDevices=yes` mais avec `DevicePolicy=closed` et des `DeviceAllow=` limités aux périphériques du GPU. Le score d'exposition se contrôle avec :

```bash
systemd-analyze security local-rag-mcp.service
systemd-analyze security --no-pager | grep -i local-rag
```

### AppArmor et SELinux

Les directives systemd restreignent l'environnement ; un module de sécurité Linux (LSM) ajoute un contrôle d'accès obligatoire **par programme** :

- **AppArmor** (Debian, Ubuntu, SUSE) : profil par chemin d'exécutable listant les fichiers lisibles, inscriptibles et les accès réseau. On commence en mode *complain* pour recueillir les accès, puis on passe en *enforce*.
- **SELinux** (RHEL, Fedora et dérivées) : types et règles ; un module de politique dédié affecte un type au service et à ses données. On laisse le système en mode *enforcing* et on construit la politique à partir des refus journalisés plutôt que de désactiver SELinux.

```text
# Extrait de profil AppArmor (illustratif) pour le serveur MCP
/opt/local-rag/venv/bin/python3* {
  #include <abstractions/base>
  #include <abstractions/python>
  /opt/local-rag/** r,
  /var/lib/local-rag/index.db r,
  /srv/corpus/** r,
  network inet stream,
  deny /home/** rw,
  deny /etc/shadow r,
}
```

## Audit et traçabilité

### Journal d'audit applicatif

Chaque requête au RAG produit un événement structuré, distinct des journaux techniques, conservé selon une durée définie et protégé contre la modification (envoi vers un collecteur central, ou fichier en ajout seul).

```json
{
  "ts": "2026-12-18T10:42:07.512Z",
  "event": "rag.search",
  "principal": "user:jdoe",
  "client": "mcp/streamable-http",
  "tool": "search_documents",
  "collections": ["rag-ai"],
  "query_sha256": "9f2c…",
  "results": [{"ref": "rag-ai:src/local_rag/mcp_server.py:156-174", "score": 12.4}],
  "decision": "allow",
  "latency_ms": 38
}
```

Le choix de journaliser la requête en clair ou seulement son empreinte dépend de la politique de confidentialité ; les références des passages renvoyés, elles, sont indispensables pour reconstituer **qui a eu accès à quoi**.

### auditd

Au niveau système, auditd trace les accès aux fichiers critiques et les exécutions :

```bash
# /etc/audit/rules.d/local-rag.rules
-w /var/lib/local-rag/ -p wa -k localrag_data        # écriture dans index et caches
-w /var/lib/local-rag/models/ -p wa -k localrag_models
-w /etc/local-rag/ -p wa -k localrag_config
-w /etc/systemd/system/local-rag-mcp.service -p wa -k localrag_unit
-a always,exit -F arch=b64 -S execve -F uid=localrag -k localrag_exec
```

```bash
augenrules --load
ausearch -k localrag_models --start today
aureport -k --summary
```

La règle `execve` pour le compte de service doit rester quasi silencieuse : un service de recherche n'a aucune raison de lancer des processus, hormis les parseurs en sandbox côté ingestion. Toute exécution inattendue est un signal d'alerte.

## Le risque de souveraineté des clients de code cloud

C'est le point le plus souvent mal compris. Connecter un serveur MCP **local** à un client de code comme Claude Code, ChatGPT ou Codex CLI, Gemini CLI ou Antigravity ne rend pas l'ensemble local. Le serveur MCP s'exécute sur la machine, mais **le modèle qui lit ses résultats est chez le fournisseur** : chaque extrait renvoyé par `search_documents` ou `get_source_lines` devient une partie du contexte envoyé à l'API distante.

```mermaid
sequenceDiagram
    participant U as Développeur
    participant C as Client CLI sur le poste
    participant M as Serveur MCP local
    participant I as Index local
    participant P as API du fournisseur de modèle
    U->>C: question sur le code interne
    C->>P: prompt utilisateur et liste des outils
    P-->>C: appel d'outil search_code demandé
    C->>M: tools/call search_code via stdio
    M->>I: requête locale
    I-->>M: passages
    M-->>C: extraits de code avec chemins et lignes
    C->>P: résultat de l'outil, extraits inclus
    Note over P: les extraits sont désormais chez le fournisseur, selon ses conditions de traitement et de rétention
    P-->>C: réponse rédigée
    C-->>U: réponse
```
*Figure : un serveur MCP local relié à un client cloud envoie les extraits récupérés au fournisseur du modèle.*

Points à retenir :

- **Ce qui sort** : la question, les extraits renvoyés par les outils, et souvent bien davantage, car le client de code lit aussi directement les fichiers du répertoire de travail avec ses propres outils, indépendamment du serveur MCP.
- **Ce que le serveur MCP ne peut pas empêcher** : une fois le résultat renvoyé au client, son usage échappe au serveur. Le marquage `UNTRUSTED_NOTICE` protège contre l'injection, pas contre la divulgation.
- **Ce qui relève du contrat** : rétention, usage pour l'entraînement, localisation des traitements, sous-traitants. Ces points dépendent de l'offre souscrite et se vérifient dans les conditions du fournisseur ; ce document ne les détaille pas.

### Mesures

1. **Client local pour les données sensibles.** Un client comme OpenCode, configuré vers le moteur local (llama.cpp, vLLM, Ollama) par l'API compatible OpenAI, garde l'ensemble de la boucle sur l'infrastructure maîtrisée.
2. **Collections exposées par profil.** Lancer pour les clients cloud une instance distincte du serveur MCP pointant vers un index qui ne contient que des collections classées publiques ou internes non sensibles.
3. **Classification des collections** à l'ingestion (étiquette de sensibilité stockée avec chaque *chunk*) et refus côté serveur de renvoyer des passages au-delà du niveau autorisé pour le client appelant.
4. **Caviardage** des secrets avant indexation (clés d'API, jetons, mots de passe, clés privées) par des détecteurs de secrets, pour que même un usage local ne les fasse pas circuler.
5. **Documentation explicite** pour les utilisateurs : quel client peut être utilisé avec quelle collection.

*Tableau : flux de données selon le type de client relié au serveur MCP local.*

| Client | Où tourne le modèle | Les extraits quittent-ils la machine ? | Usage recommandé |
|---|---|---|---|
| Webchat de la plateforme | moteur local | non | toutes collections autorisées |
| CLI local de la plateforme | moteur local | non | toutes collections autorisées |
| OpenCode vers moteur local | moteur local | non | toutes collections autorisées |
| Claude Code | API distante | oui | collections non sensibles |
| Codex CLI ou client ChatGPT | API distante | oui | collections non sensibles |
| Gemini CLI, Antigravity | API distante | oui | collections non sensibles |

## Checklist de sécurité

*Tableau : checklist des contrôles de sécurité d'un RAG local et leur vérification.*

| Contrôle | Menace | Mise en œuvre | Vérification |
|---|---|---|---|
| Confinement des chemins | traversée, lien symbolique | résolution puis `is_relative_to` | test unitaire avec `../` et lien sortant |
| Limites d'archive | bombe de décompression | taille, ratio, entrées, profondeur en flux | archive de test imbriquée rejetée |
| Parseurs isolés | exploit de parseur | processus séparé, namespaces, seccomp, limites | `systemd-analyze security`, absence de réseau |
| Contenu étiqueté non fiable | injection indirecte | balises, avertissement, rôle système | corpus piégé du jeu d'évaluation |
| Outils en lecture seule | effet de bord détourné | aucun outil d'écriture côté MCP | revue de la liste `tools/list` |
| Approbation humaine | action d'agent | mode de permission du client | revue de la configuration client |
| ACL dans l'index | fuite entre utilisateurs | filtre tenant et groupes dans la requête | test croisé A contre B en CI |
| Cache avec identité | fuite via cache | clé incluant les droits et la version d'index | test de cache croisé |
| Minimisation des traces | fuite via journaux | identifiants plutôt que contenu, rétention | revue d'un échantillon de journaux |
| Chiffrement au repos | vol de disque | LUKS sur données, index, caches | `lsblk -f`, procédure de démarrage |
| Formats sûrs | modèle piégé | safetensors ou GGUF, pas de pickle | script de vérification au déploiement |
| Intégrité des modèles | altération | révision épinglée, SHA-256, signature | `sha256sum --check` en CI |
| SBOM | dépendance vulnérable | CycloneDX ou SPDX, analyse régulière | rapport d'analyse archivé |
| Loopback par défaut | exposition réseau | liaison `127.0.0.1` | `ss -ltnp` |
| Authentification | accès non autorisé | jeton Bearer, OAuth ou mTLS | requête sans jeton refusée en 401 |
| Validation Host et Origin | DNS rebinding | protection du SDK, listes blanches | requête avec Host étranger refusée |
| Filtrage nftables | exfiltration, télémétrie | sortie interdite au compte de service | `nft list ruleset`, test de connexion |
| Sandboxing systemd | élévation, mouvement latéral | directives du tableau dédié | `systemd-analyze security` |
| LSM | accès hors périmètre | profil AppArmor ou module SELinux | refus journalisés, mode enforce |
| Audit | répudiation | journal applicatif et règles auditd | `ausearch -k localrag_*` |
| Souveraineté | divulgation au fournisseur | client local ou collections dédiées | matrice client et collection documentée |

## Limites

Trois limites doivent être assumées explicitement :

1. **L'injection de prompt n'a pas de solution complète.** Les mesures décrites réduisent le risque et l'impact ; elles ne remplacent ni l'approbation humaine des actions, ni la séparation des capacités.
2. **Le RAG agrège.** Même avec des ACL correctes, un utilisateur autorisé sur de nombreux documents obtient, par synthèse, une vue qu'aucun document isolé ne lui donnait. C'est une question de gouvernance des données plus que de technique.
3. **La sécurité se dégrade avec le temps** : droits qui changent à la source sans resynchronisation, modèles mis à jour sans revérification, directives assouplies pour un dépannage et jamais restaurées. Les contrôles de la checklist doivent être **automatisés** et rejoués périodiquement, au même titre que les gates d'évaluation.
