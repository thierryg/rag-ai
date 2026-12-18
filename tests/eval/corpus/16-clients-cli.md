# Connecter un RAG local aux clients CLI et IDE

Ce chapitre explique, client par client, comment brancher un assistant de programmation (OpenCode, Claude Code, Gemini CLI, Google Antigravity, OpenAI Codex CLI, ChatGPT, Qwen Code, Aider, Continue, Cline, Goose) sur :

1. un **LLM local** (llama.cpp `llama-server`, Ollama, vLLM, SGLang) ;
2. la **base documentaire locale**, exposée par le serveur MCP `local-rag` de l'implémentation de référence (chapitre suivant).

Toutes les clés de configuration ont été relevées dans la documentation officielle de chaque éditeur le **2026-12-18**. Les sources sont listées à la fin du chapitre. Ces formats évoluent vite : trois d'entre eux ont changé de façon incompatible au cours de 2026 (spécification MCP, OpenCode V2, Codex CLI). Il faut revérifier la documentation de la version installée avant tout déploiement. Le générateur `tools/configure_clients.py` produit tous les fichiers décrits ici, et ses tests (`tests/unit/test_configure_clients.py`) verrouillent les clés attendues.

## Les trois canaux d'intégration

Un assistant de programmation peut tirer parti d'un RAG de trois manières. Elles ne sont pas équivalentes en souveraineté, en contrôle ni en qualité.

```mermaid
flowchart LR
    subgraph Poste["Poste ou serveur local"]
        CLI["Client CLI / IDE"]
        MCP["Serveur MCP local-rag<br/>outils en lecture seule"]
        IDX[("Index local<br/>BM25 / vecteurs")]
        LLM["LLM local<br/>llama-server / Ollama / vLLM"]
        RAGAPI["Endpoint RAG-as-a-model<br/>/v1/chat/completions"]
    end
    CLOUD["Fournisseur cloud<br/>Anthropic / OpenAI / Google"]
    CLI -- "canal 1 : protocole LLM" --> LLM
    CLI -- "canal 2 : MCP tools" --> MCP --> IDX
    CLI -- "canal 3 : modèle augmenté" --> RAGAPI --> IDX
    RAGAPI --> LLM
    CLI -. "si modèle cloud" .-> CLOUD
```
*Figure : les trois canaux d'intégration d'un RAG avec un client de programmation.*

**Canal 1 — protocole LLM.** Le client parle directement à un LLM local au moyen d'un des quatre protocoles en usage : OpenAI *Chat Completions*, OpenAI *Responses*, Anthropic *Messages*, ou l'API Gemini. Seul, ce canal n'apporte **aucun** RAG. Il ne fait que remplacer le modèle.

**Canal 2 — MCP.** Le RAG devient un **outil** que le modèle du client appelle quand il le juge utile : c'est l'*Agentic RAG* (chapitre « RAG agentique »). C'est le canal recommandé :
- le modèle choisit ses requêtes et peut enchaîner `search_code` puis `get_source_lines` ;
- les citations sont naturelles ;
- un même serveur sert tous les clients compatibles MCP.

**Canal 3 — RAG-as-a-model.** Le serveur expose un endpoint OpenAI-compatible qui exécute le retrieval **côté serveur** avant d'appeler le LLM. Tout client capable d'utiliser un « fournisseur OpenAI-compatible personnalisé » en profite sans configuration MCP. En revanche, le modèle ne contrôle plus la recherche, ce qui pose problème pour le code (requêtes exactes, lecture de fichiers). L'implémentation de référence fournit ce mode en CLI (`local-rag ask`). L'endpoint HTTP correspondant est prévu dans l'API de la plateforme (`/api/v1/chat/completions`).

*Tableau : comparaison des trois canaux.*

| Critère | Canal 1 : LLM local seul | Canal 2 : MCP | Canal 3 : RAG-as-a-model |
|---|---|---|---|
| Apporte le contexte documentaire | Non | Oui, à la demande du modèle | Oui, systématiquement |
| Qui choisit la requête de recherche | — | Le modèle du client | Le serveur (question brute ou réécrite) |
| Recherche exacte de code, lecture de lignes | — | Oui (outils dédiés) | Non |
| Citations | — | Oui (références renvoyées par les outils) | Oui (ajoutées par le serveur) |
| Clients compatibles | Tous ceux qui acceptent un endpoint personnalisé | Tous les clients MCP | Tous les clients OpenAI-compatibles |
| Souveraineté | Totale si le modèle est local | **Dépend du modèle du client** | Totale si le LLM est local |
| Qualité requise du modèle | Moyenne | Bonne en *tool calling* | Moyenne |

## Protocoles LLM exposés par les serveurs locaux

*Tableau : endpoints exposés par les principaux moteurs d'inférence locaux.*

| Moteur | `/v1/chat/completions` (OpenAI) | `/v1/responses` (OpenAI Responses) | `/v1/messages` (Anthropic) | Remarques |
|---|---|---|---|---|
| llama.cpp `llama-server` | Oui | Oui | Oui (+ `/v1/messages/count_tokens`) | Port par défaut **9931** dans la documentation actuelle (8080 dans les guides plus anciens) : toujours fixer `--port`. Tool calling via templates Jinja (`--jinja`, actif par défaut) |
| Ollama | Oui | Oui | Oui (sous-ensemble) | Port 11434. Commandes `ollama launch claude|codex|opencode` |
| vLLM | Oui | Oui | Oui (intégration Claude Code documentée) | Tool calling : `--enable-auto-tool-choice --tool-call-parser <famille>` |

Trois pièges vérifiés en pratique :

1. **Troncature silencieuse du contexte par Ollama.** Lors de nos tests (Ollama installé sur le poste de développement, modèle `qwen2.5:0.5b`), une requête RAG avec six passages a renvoyé `prompt_tokens = 2048` **exactement**. Le contexte avait été tronqué à la fenêtre par défaut du modèle, les sources étaient perdues, et la réponse était hallucinée sans aucune erreur. Il faut augmenter la fenêtre : variable `OLLAMA_CONTEXT_LENGTH` (versions récentes) ou `PARAMETER num_ctx` dans un Modelfile. Ollama recommande au moins 64k tokens pour Claude Code. La CLI `local-rag ask` détecte ce cas et affiche un avertissement.
2. **Le port de `llama-server`.** Les exemples de ce chapitre l'indiquent explicitement.
3. **Les modèles locaux et le tool calling agentique.** Un modèle quantifié de quelques milliards de paramètres répond correctement à une question RAG simple, mais pilote mal un agent de programmation qui enchaîne des dizaines d'appels d'outils. Ce n'est pas un problème de configuration.

## Classement par niveau de souveraineté

```mermaid
flowchart TB
    A["Niveau A — entièrement local<br/>LLM local + MCP local"]
    B["Niveau B — outils locaux, modèle distant<br/>les extraits renvoyés par MCP quittent la machine"]
    C["Niveau C — distant uniquement<br/>serveur MCP public HTTPS ou tunnel"]
    A --- A1["OpenCode, Codex CLI, Qwen Code,<br/>Continue, Goose, Cline, Aider sans MCP,<br/>Claude Code avec LLM local"]
    B --- B1["Claude Code avec modèle Claude,<br/>Gemini CLI, Google Antigravity"]
    C --- C1["ChatGPT web / desktop"]
```
*Figure : niveaux de souveraineté atteignables selon le client.*

Le point essentiel tient en une phrase : **un serveur MCP local ne rend pas un client souverain**. Quand le modèle tourne chez un fournisseur cloud, tout ce que l'outil `search_documents` ou `get_source_lines` renvoie est inséré dans le prompt envoyé à ce fournisseur.

```mermaid
sequenceDiagram
    autonumber
    participant U as Développeur
    participant C as Client CLI
    participant M as LLM du client
    participant S as Serveur MCP local
    participant I as Index local
    U->>C: Question sur le code
    C->>M: Prompt + liste des outils MCP
    M-->>C: tool_call search_code("ring_init")
    C->>S: tools/call search_code
    S->>I: requête trigramme
    I-->>S: extraits + références
    S-->>C: résultat de l'outil (extraits de code)
    C->>M: résultat de l'outil ajouté au contexte
    Note over C,M: Si M est un modèle cloud, les extraits<br/>quittent la machine à cette étape
    M-->>C: Réponse citée
    C-->>U: Réponse
```
*Figure : flux de données lors d'un appel d'outil MCP ; la souveraineté dépend du modèle.*

## Matrice de compatibilité

*Tableau : capacités vérifiées de chaque client au 2026-12-18.*

| Client | LLM local | MCP stdio local | MCP HTTP local | Entièrement hors ligne |
|---|---|---|---|---|
| OpenCode | Oui (OpenAI-compatible, Ollama, vLLM, LM Studio) | Oui | Oui (`type: remote`, `oauth: false`) | Oui (télémétrie non étudiée) |
| Claude Code | Oui via `/v1/messages`, **non supporté par Anthropic** | Oui | Oui | En grande partie (voir détails) |
| Gemini CLI | Non (format Gemini seulement) | Oui | Oui (`httpUrl`) | Non |
| Google Antigravity | Non | Oui | Oui (`serverUrl`) | Non |
| OpenAI Codex CLI | Oui, **Responses API obligatoire** | Oui | Oui | Oui |
| ChatGPT (web) | Non | **Non** | Seulement HTTPS public ou tunnel OpenAI | Non |
| Qwen Code | Oui (OpenAI-compatible) | Oui | Oui (`httpUrl`) | Probablement |
| Aider | Oui | **Pas de MCP** | **Pas de MCP** | Oui |
| Continue | Oui | Oui | Oui (`streamable-http`) | Oui (télémétrie désactivée) |
| Cline | Oui (réglage dans l'interface) | Oui | Oui (`streamableHttp`) | Partiellement (feature flags) |
| Goose | Oui | Oui | Oui (`streamable_http`) | Oui |

## Prérequis communs

### Démarrer un LLM local

```bash
# Option A — llama.cpp : port fixé explicitement, alias = identifiant de modèle exposé
llama-server -m /srv/models/qwen3-coder-q4_k_m.gguf --alias qwen3-coder \
             --host 127.0.0.1 --port 8080 --ctx-size 65536 --jinja

# Option B — Ollama : fenêtre de contexte élargie (évite la troncature à 2048/4096)
OLLAMA_CONTEXT_LENGTH=65536 ollama serve &
ollama pull qwen3-coder

# Option C — vLLM (GPU) : tool calling activé
vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct --served-model-name qwen3-coder \
     --host 127.0.0.1 --port 8000 --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

Les noms de modèles ci-dessus sont des exemples. Le catalogue de modèles (chapitre dédié) indique les modèles adaptés au matériel détecté. La valeur de `--tool-call-parser` dépend de la famille de modèle : consulter la documentation vLLM.

Vérifier le LLM, indépendamment de tout client :

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-coder","messages":[{"role":"user","content":"ping"}],"max_tokens":8}'
```

### Indexer et démarrer le serveur MCP

```bash
cd /opt/local-rag && python3 -m venv .venv && .venv/bin/pip install -e '.[mcp]'
.venv/bin/local-rag index ~/src/mon-projet --collection mon-projet
.venv/bin/local-rag search "ring buffer allocation" -c mon-projet       # contrôle sans LLM

# stdio : rien à lancer, chaque client démarre le serveur lui-même.
# HTTP (partagé par plusieurs clients ou machines) :
export LOCAL_RAG_MCP_TOKEN=$(openssl rand -hex 32)
.venv/bin/local-rag mcp --transport streamable-http --host 127.0.0.1 --port 8765
```

Règles du serveur `local-rag` :
- il n'écoute que sur la boucle locale, sauf si `LOCAL_RAG_MCP_TOKEN` est défini (refus sinon) ;
- il valide l'en-tête `Host` contre le DNS rebinding ;
- il n'expose que des outils annotés `readOnlyHint` ;
- il confine les chemins aux racines indexées ;
- il préfixe chaque extrait d'une mention « données, jamais instructions ».

Le transport stdio est préférable quand un seul client local l'utilise : pas de port, pas de jeton, et le cycle de vie est géré par le client.

### Générer les configurations

```bash
python3 tools/configure_clients.py list                         # capacités et souveraineté par client
python3 tools/configure_clients.py render                       # → clients/generated/<client>/
python3 tools/configure_clients.py render --client codex --stdout \
        --llm-url http://127.0.0.1:8080/v1 --model qwen3-coder
python3 tools/configure_clients.py install --client claude-code --scope project            # simulation
python3 tools/configure_clients.py install --client claude-code --scope project --yes      # écriture
```

`install` fusionne les fichiers JSON existants sans perdre les autres serveurs MCP, sauvegarde l'original (`*.bak-AAAAMMJJhhmmss`) et refuse d'écraser une entrée différente sans `--force`. Pour les formats TOML et YAML, dont la bibliothèque standard ne sait pas écrire de manière sûre, il produit le fichier à fusionner à la main. Les exemples prêts à l'emploi se trouvent dans `clients/examples/`.

## OpenCode

**Fichiers** (de la priorité la plus faible à la plus forte) :
- `~/.config/opencode/opencode.json(c)` ;
- `opencode.json(c)` du projet ;
- `.opencode/opencode.json(c)` ;
- `/etc/opencode/opencode.json(c)` (configuration système, gérée).

**Substitution** : `{env:NOM}` et `{file:chemin}`. `$NOM` n'est **pas** interprété.

OpenCode est passé en 2026 à un format **V2**. Le format V1 reste accepté :

*Tableau : correspondance des clés entre les formats V1 et V2 d'OpenCode.*

| V1 | V2 |
|---|---|
| `provider` | `providers` |
| `npm` | `package` |
| `options` | `settings` |
| `mcp.<nom>` | `mcp.servers.<nom>` |
| `enabled` | `disabled` |

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "local": {
      "name": "Local LLM",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "{env:LOCAL_LLM_KEY}" },
      "models": { "qwen3-coder": { "name": "qwen3-coder (local)" } }
    }
  },
  "model": "local/qwen3-coder",
  "mcp": {
    "servers": {
      "local-rag": {
        "type": "local",
        "command": ["/opt/local-rag/.venv/bin/python", "-m", "local_rag.mcp_server",
                    "--db", "/var/lib/local-rag/index.db"]
      },
      "local-rag-http": {
        "type": "remote",
        "url": "http://127.0.0.1:8765/mcp",
        "oauth": false,
        "headers": { "Authorization": "Bearer {env:LOCAL_RAG_MCP_TOKEN}" }
      }
    }
  }
}
```

Points d'attention :
- **Découverte automatique.** OpenCode détecte Ollama (127.0.0.1:11434), LM Studio et vLLM (127.0.0.1:8000). Les modèles vLLM découverts ainsi ont **les outils désactivés** : déclarer explicitement le fournisseur pour activer le tool calling. llama.cpp n'est pas découvert automatiquement.
- **Authentification des serveurs distants.** Un serveur `remote` utilise **OAuth par défaut**. Il faut indiquer `"oauth": false` pour un serveur local à jeton statique.
- **Variante en ligne de commande** : `opencode mcp add local-rag -- /opt/local-rag/.venv/bin/python -m local_rag.mcp_server`.
- **Clés de réglage fin** :
  - `timeout.startup`, `timeout.catalog` et `timeout.execution` (en millisecondes) ;
  - `protocol`, qui accepte `auto`, `legacy` ou `2026-07-28` (version de la spécification MCP).

## Claude Code

### Serveur MCP

**Portées** (`--scope`) :
- `local` (par défaut, dans `~/.claude.json`, propre au projet courant) ;
- `project` (`.mcp.json` à la racine du dépôt, versionné, **approbation interactive** demandée à chaque utilisateur) ;
- `user` (`~/.claude.json`, tous les projets).

En cas de conflit, la priorité est local > project > user.

```bash
claude mcp add --transport stdio --scope project local-rag -- \
       /opt/local-rag/.venv/bin/python -m local_rag.mcp_server --db /var/lib/local-rag/index.db
claude mcp add --transport http --scope user local-rag-http http://127.0.0.1:8765/mcp \
       --header "Authorization: Bearer ${LOCAL_RAG_MCP_TOKEN}"
claude mcp list            # dans une session : /mcp
```

Le séparateur `--` isole les options de Claude Code de la commande du serveur. Fichier `.mcp.json` équivalent :

```json
{
  "mcpServers": {
    "local-rag": {
      "type": "stdio",
      "command": "/opt/local-rag/.venv/bin/python",
      "args": ["-m", "local_rag.mcp_server", "--db", "${LOCAL_RAG_DB:-/var/lib/local-rag/index.db}"]
    },
    "local-rag-http": {
      "type": "http",
      "url": "http://127.0.0.1:8765/mcp",
      "headers": { "Authorization": "Bearer ${LOCAL_RAG_MCP_TOKEN}" }
    }
  }
}
```

`${VAR}` et `${VAR:-défaut}` sont développés dans `command`, `args`, `env`, `url` et `headers`. Pour un index volumineux, deux délais se règlent par variable d'environnement : `MCP_TIMEOUT` (démarrage du serveur, 30 s par défaut) et `MCP_TOOL_TIMEOUT` (exécution d'un outil).

### Modèle local

Claude Code ne parle que le protocole **Anthropic Messages**. Un endpoint OpenAI-compatible **ne suffit pas** : il faut un serveur qui expose `/v1/messages` (llama-server, Ollama, vLLM) ou une passerelle de traduction. La documentation d'Anthropic sur les passerelles précise qu'Anthropic **ne prend pas en charge** l'usage de Claude Code avec des modèles non-Claude. Le fonctionnement est documenté par Ollama, llama.cpp et vLLM, mais le support éditeur est absent.

La configuration se place dans `.claude/settings.local.json` (personnel, non versionné) ou dans `~/.claude/settings.json`, **jamais** dans `.claude/settings.json` versionné :

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8080",
    "ANTHROPIC_AUTH_TOKEN": "local",
    "ANTHROPIC_API_KEY": "",
    "ANTHROPIC_MODEL": "qwen3-coder",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "qwen3-coder",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "qwen3-coder",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "qwen3-coder",
    "CLAUDE_CODE_SUBAGENT_MODEL": "qwen3-coder",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "DISABLE_TELEMETRY": "1",
    "DISABLE_ERROR_REPORTING": "1",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"
  },
  "skipWebFetchPreflight": true
}
```

*Tableau : rôle des variables de la configuration Claude Code ci-dessus.*

| Variable | Rôle |
|---|---|
| `ANTHROPIC_BASE_URL` | Racine du serveur, **sans** `/v1` : Claude Code ajoute `/v1/messages` |
| `ANTHROPIC_AUTH_TOKEN` | Envoyé dans `Authorization: Bearer …` |
| `ANTHROPIC_API_KEY` | Envoyé dans `x-api-key`, prioritaire sur une session claude.ai : le vider |
| `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL` | Associent chaque alias de modèle au modèle local (HAIKU sert aussi aux tâches de fond) |
| `CLAUDE_CODE_SUBAGENT_MODEL` | Modèle des sous-agents |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | Coupe mises à jour automatiques, télémétrie, rapports d'erreur, feature flags |
| `skipWebFetchPreflight` | Désactive la vérification de domaine qui envoie le nom d'hôte à `api.anthropic.com` |
| `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS` | Évite des en-têtes et paramètres bêta (par exemple la recherche d'outils différée) que les serveurs locaux rejettent |

Raccourci documenté par Ollama : `ollama launch claude`, ou à la main :

```bash
export ANTHROPIC_AUTH_TOKEN=ollama ANTHROPIC_API_KEY="" ANTHROPIC_BASE_URL=http://127.0.0.1:11434
claude --model qwen3-coder
```

Ce qui reste indisponible ou distant avec un modèle local :
- l'outil *WebSearch* (recherche exécutée côté serveur Anthropic) ;
- les connecteurs claude.ai, Remote Control et les fonctions soumises à feature flags ;
- l'installation automatique de la marketplace officielle (désactivable par `CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL`).

**Une valeur `env` d'un fichier de réglages l'emporte sur une variable exportée dans le shell.** La commande `/status` affiche l'URL de base effectivement utilisée.

## Gemini CLI

**Fichiers de réglages** :
- `~/.gemini/settings.json` (utilisateur) ;
- `.gemini/settings.json` (projet) ;
- `/etc/gemini-cli/settings.json` (système).

```json
{
  "mcpServers": {
    "local-rag": {
      "command": "/opt/local-rag/.venv/bin/python",
      "args": ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"],
      "timeout": 600000,
      "trust": false,
      "includeTools": ["search_documents", "search_code", "get_source_lines"]
    },
    "local-rag-http": {
      "httpUrl": "http://127.0.0.1:8765/mcp",
      "headers": { "Authorization": "Bearer $LOCAL_RAG_MCP_TOKEN" }
    }
  },
  "privacy": { "usageStatisticsEnabled": false }
}
```

Chaque serveur déclare **exactement une** de ces trois clés :
- `command` pour stdio ;
- `url` pour l'ancien transport **SSE** ;
- `httpUrl` pour **Streamable HTTP**.

Confondre `url` et `httpUrl` est l'erreur la plus fréquente. En ligne de commande : `gemini mcp add -s user local-rag /opt/local-rag/.venv/bin/python -m local_rag.mcp_server`. La portée par défaut est `project`.

**Modèle local : non.** Gemini CLI n'a pas de fournisseur OpenAI-compatible. `GOOGLE_GEMINI_BASE_URL` redirige seulement vers un serveur qui parle **le format de l'API Gemini**. Un LLM local supposerait donc un proxy de traduction : c'est possible en théorie, mais ce n'est pas documenté par Google. La fonction « modèle local » documentée (Gemma via LiteRT-LM) ne sert qu'au **routage**, et le modèle principal reste hébergé. Avec Gemini CLI, les extraits renvoyés par `local-rag` partent donc chez Google (niveau B).

## Google Antigravity

**Fichiers MCP** :
- `~/.gemini/config/mcp_config.json` (global) ;
- `<espace de travail>/.agents/mcp_config.json`.

Dans l'interface : panneau agent → « … » → *MCP Servers* → *Manage MCP Servers* → *View raw config*.

```json
{
  "mcpServers": {
    "local-rag": {
      "command": "/opt/local-rag/.venv/bin/python",
      "args": ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"],
      "enabledTools": ["search_documents", "search_code", "get_source_lines", "list_collections"]
    },
    "local-rag-http": {
      "serverUrl": "http://127.0.0.1:8765/mcp",
      "headers": { "Authorization": "Bearer <jeton>" },
      "timeoutSeconds": 300
    }
  }
}
```

Le transport HTTP utilise la clé `serverUrl`. Par défaut, Antigravity accorde 300 s à la connexion et 180 s à chaque appel d'outil. Nous n'avons pas vérifié si une URL `http://` non chiffrée vers localhost est acceptée : utiliser stdio en priorité.

**Modèle local : non.** Les modèles proposés sont hébergés (familles Gemini, et Claude via Google). Le raisonnement s'exécute donc hors de la machine (niveau B).

## OpenAI Codex CLI

**Fichiers** :
- `~/.codex/config.toml` (ou `$CODEX_HOME/config.toml`) ;
- `.codex/config.toml` de projet, chargé seulement si le projet est approuvé.

Le fichier de projet **ignore** `model_provider`, `model_providers`, `openai_base_url` et `profile` : les fournisseurs se déclarent dans le fichier utilisateur.

```toml
model = "qwen3-coder"
model_provider = "localllm"
web_search = "disabled"          # sinon recherche web via un service distant

[analytics]
enabled = false

[model_providers.localllm]
name = "Local LLM"
base_url = "http://127.0.0.1:8080/v1"
env_key = "LOCAL_LLM_KEY"        # variable contenant la clé (facultative en local)
wire_api = "responses"           # seule valeur prise en charge

[mcp_servers.local_rag]
command = "/opt/local-rag/.venv/bin/python"
args = ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"]
startup_timeout_sec = 20
tool_timeout_sec = 120
enabled_tools = ["list_collections", "search_documents", "search_code", "get_source_lines", "get_document_metadata"]

[mcp_servers.local_rag_http]
url = "http://127.0.0.1:8765/mcp"
bearer_token_env_var = "LOCAL_RAG_MCP_TOKEN"
enabled = false
```

**Point bloquant : Codex n'accepte plus que `wire_api = "responses"`.** Le serveur local doit donc exposer `/v1/responses`, ce que font llama-server, Ollama et vLLM, mais pas tous les proxys.

**Raccourcis** :
- `codex --oss`, qui utilise `oss_provider = "ollama"` ou `"lmstudio"` ;
- `ollama launch codex` ;
- `codex mcp add local_rag -- /opt/local-rag/.venv/bin/python -m local_rag.mcp_server`.

**Identifiants de fournisseur réservés**, à ne pas réutiliser : `openai`, `ollama`, `lmstudio`, `amazon-bedrock`, `amazon-bedrock-runtime` et `gcp`.

## ChatGPT (web et desktop)

ChatGPT ne peut **pas** utiliser un serveur MCP local :
- les applications et connecteurs MCP personnalisés exigent un **endpoint HTTPS public**, en SSE ou Streamable HTTP, avec OAuth ou sans authentification ;
- l'alternative est un **Secure MCP Tunnel** : le client `tunnel-client` établit une connexion **sortante** vers `api.openai.com` et relaie un serveur stdio local (`--mcp-command`) ou HTTP local (`--mcp-server-url`) ;
- dans les deux cas, le modèle s'exécute chez OpenAI, et tout extrait renvoyé par les outils transite par OpenAI ;
- la fonction est réservée aux offres Business et Enterprise/Edu, activée par l'administrateur ;
- des sources tierces mentionnent un mode développeur pour les offres Plus et Pro : c'est contradictoire avec la page officielle, et nous ne l'avons pas vérifié.

**Conclusion : incompatible avec l'exigence « aucune donnée ne quitte la machine »** (niveau C). Pour un usage OpenAI local, utiliser Codex CLI avec un fournisseur local.

## Qwen Code

Qwen Code est un dérivé de Gemini CLI qui accepte **les endpoints OpenAI-compatibles**. C'est l'alternative locale la plus directe à Gemini CLI, avec la même syntaxe MCP.

**Fichiers** : `~/.qwen/settings.json` et `.qwen/settings.json`.

**Démarrage rapide par l'environnement** : `OPENAI_BASE_URL`, `OPENAI_API_KEY` et `OPENAI_MODEL`.

```json
{
  "env": { "LOCAL_LLM_KEY": "local" },
  "security": { "auth": { "selectedType": "openai" } },
  "model": { "name": "qwen3-coder" },
  "modelProviders": {
    "openai": [
      { "id": "qwen3-coder", "name": "qwen3-coder (local)", "envKey": "LOCAL_LLM_KEY",
        "baseUrl": "http://127.0.0.1:8080/v1" }
    ]
  },
  "mcpServers": {
    "local-rag": {
      "command": "/opt/local-rag/.venv/bin/python",
      "args": ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"]
    }
  }
}
```

Dans le format actuel, `modelProviders.openai` est un **tableau**.

## Aider

Aider **ne prend pas en charge MCP** : aucune mention dans sa documentation ni dans son historique de versions. Il ne peut donc utiliser que le canal 1 (LLM local), ou le canal 3 si la plateforme expose un endpoint RAG-as-a-model.

```yaml
# .aider.conf.yml (racine git, répertoire courant ou $HOME)
model: openai/qwen3-coder          # le préfixe openai/ est obligatoire pour un endpoint compatible
openai-api-base: http://127.0.0.1:8080/v1
openai-api-key: local
analytics-disable: true
```

Avec Ollama, utiliser `OLLAMA_API_BASE=http://127.0.0.1:11434` et `--model ollama_chat/<modèle>`.

## Continue

Les blocs MCP d'un espace de travail se placent dans `.continue/mcpServers/*.yaml`. Les fichiers JSON au format Claude Desktop, Cursor ou Cline y sont aussi acceptés. MCP n'est actif qu'en **mode agent**.

```yaml
name: Local RAG
version: 0.0.1
schema: v1
models:
  - name: Local LLM
    provider: openai
    model: qwen3-coder
    apiBase: http://127.0.0.1:8080/v1
    apiKey: local
    roles: [chat, edit, apply]
    capabilities: [tool_use]
mcpServers:
  - name: local-rag
    type: stdio
    command: "/opt/local-rag/.venv/bin/python"
    args: ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"]
```

Les secrets s'écrivent `${{ secrets.NOM }}`. La télémétrie anonyme (*Allow Anonymous Telemetry*) se désactive dans les réglages utilisateur.

## Cline

**Fichier MCP** (CLI) : `~/.cline/data/settings/cline_mcp_settings.json`. Dans l'IDE : *MCP Servers* → *Configure MCP Servers*.

```json
{
  "mcpServers": {
    "local-rag": {
      "command": "/opt/local-rag/.venv/bin/python",
      "args": ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"],
      "disabled": false,
      "autoApprove": []
    },
    "local-rag-http": {
      "type": "streamableHttp",
      "url": "http://127.0.0.1:8765/mcp",
      "headers": { "Authorization": "Bearer <jeton>" },
      "disabled": false,
      "autoApprove": []
    }
  }
}
```

Sans `"type": "streamableHttp"`, une entrée `url` est interprétée comme l'**ancien transport SSE**.

**Modèle local** : *API Provider* → *OpenAI Compatible* dans l'interface. Aucune clé de fichier n'est documentée pour ce réglage.

**Télémétrie** : `"telemetryOptOut": true` dans `global-settings.json`, ou `CLINE_TELEMETRY_DISABLED=1`. Les appels de feature flags subsistent.

## Goose

**Configuration** : `~/.config/goose/config.yaml`. Les secrets se placent dans le trousseau ou dans `secrets.yaml`, et **une clé d'API écrite dans config.yaml est ignorée**.

```yaml
extensions:
  local-rag:
    name: local-rag
    type: stdio
    cmd: "/opt/local-rag/.venv/bin/python"
    args: ["-m", "local_rag.mcp_server", "--db", "/var/lib/local-rag/index.db"]
    enabled: true
    timeout: 300
```

```bash
export GOOSE_PROVIDER=openai OPENAI_HOST=http://127.0.0.1:8080 \
       OPENAI_BASE_PATH=v1/chat/completions OPENAI_API_KEY=local GOOSE_MODEL=qwen3-coder
goose session --with-extension "/opt/local-rag/.venv/bin/python -m local_rag.mcp_server"
```

Ici, `OPENAI_HOST` est la racine du serveur, sans chemin. La télémétrie (`GOOSE_TELEMETRY_ENABLED`) est désactivée par défaut.

## Vérifier une intégration

La procédure suivante s'applique à tous les clients. Chaque étape isole une couche, ce qui localise immédiatement la panne.

```mermaid
flowchart TD
    S1["1. LLM : curl /v1/chat/completions"] --> S2["2. Index : local-rag search"]
    S2 --> S3["3. Serveur MCP seul : tests/integration/test_mcp_server.py"]
    S3 --> S4["4. Client : liste des serveurs MCP<br/>claude mcp list, /mcp, codex mcp list"]
    S4 --> S5["5. Question avec référence connue<br/>la réponse doit citer collection:chemin:lignes"]
    S5 --> S6["6. Contrôle réseau : ss -tnp, aucune connexion sortante<br/>pour un client de niveau A"]
```
*Figure : procédure de validation en couches d'une intégration client.*

*Tableau : symptômes fréquents et causes.*

| Symptôme | Cause probable | Correction |
|---|---|---|
| Le client indique « connection closed » au démarrage du serveur stdio | Le serveur écrit sur **stdout** (print, bannière, journaux) | Journaux sur stderr uniquement (c'est le cas de `local-rag`) |
| `ModuleNotFoundError: local_rag` | Le client lance un autre interpréteur | Chemin absolu vers `.venv/bin/python`, ou `PYTHONPATH` (`configure_clients.py --pythonpath`) |
| Réponses hallucinées malgré des sources pertinentes | Contexte tronqué par le serveur LLM | Augmenter `num_ctx` / `--ctx-size` ; vérifier `prompt_tokens` |
| HTTP 401 | Jeton absent ou variable non exportée dans l'environnement du client | Vérifier la syntaxe propre au client : `${VAR}`, `{env:VAR}`, `$VAR`, `bearer_token_env_var` |
| HTTP 421 ou 403 sur `/mcp` | En-tête `Host` ou `Origin` refusé (protection DNS rebinding) | Utiliser `127.0.0.1:<port>` ou `localhost:<port>` |
| Codex : erreur de format sur le fournisseur | `wire_api = "chat"` obsolète | `wire_api = "responses"` et serveur exposant `/v1/responses` |
| Cline : serveur HTTP injoignable | Entrée `url` traitée en SSE | `"type": "streamableHttp"` |
| Gemini CLI : serveur HTTP injoignable | `url` (SSE) au lieu de `httpUrl` | `httpUrl` |
| Claude Code ignore `ANTHROPIC_BASE_URL` exporté | Une valeur `env` dans un fichier de réglages prime | `/status`, puis corriger le fichier de réglages |
| L'agent n'appelle jamais les outils | Modèle local trop faible en tool calling, ou outils désactivés à la découverte (vLLM dans OpenCode) | Modèle adapté ; activer les outils ; `--jinja` / `--enable-auto-tool-choice` |

## Tests automatisés

- `tests/unit/test_configure_clients.py` vérifie, pour chaque client, les **clés exactes** documentées par l'éditeur :
  - `httpUrl` et non `url` pour Gemini CLI et Qwen Code ;
  - `serverUrl` pour Antigravity ;
  - `wire_api = "responses"` pour Codex ;
  - `type: streamableHttp` pour Cline ;
  - `oauth: false` pour OpenCode ;
  - l'absence de `/v1` dans `ANTHROPIC_BASE_URL`.

  Il vérifie aussi que chaque fichier généré est syntaxiquement valide et que la fusion préserve les entrées existantes, sauvegarde l'original et refuse un JSON invalide.
- `tests/integration/test_mcp_server.py` lance le serveur MCP en sous-processus, exactement comme un client, au moyen du client du SDK officiel. Il vérifie :
  - la découverte des cinq outils et leur annotation en lecture seule ;
  - la recherche, la lecture de lignes et le refus de `../../etc/passwd` ;
  - le transport HTTP avec jeton (401 sans jeton) ;
  - le refus d'écouter sur `0.0.0.0` sans jeton.
- Les tests qui pilotent un client réel (`claude -p`, `codex exec`, `opencode run`) consomment le modèle configuré. Avec un modèle cloud, ils envoient le corpus de test au fournisseur. Ils ne sont donc **pas** exécutés par défaut. La procédure manuelle ci-dessus les remplace, et leur automatisation sur un runner disposant d'un LLM local est prévue en phase 5.

## Sources

Documentation officielle consultée le 2026-12-18 :

- MCP, spécification `2026-07-28` (transports) : https://modelcontextprotocol.io/specification/2026-07-28/basic/transports
- OpenCode : https://opencode.ai/docs/config/, https://opencode.ai/docs/providers/, https://opencode.ai/docs/mcp-servers/, https://opencode.ai/docs/migrate-v1/
- Claude Code : https://code.claude.com/docs/en/mcp, https://code.claude.com/docs/en/settings, https://code.claude.com/docs/en/env-vars, https://code.claude.com/docs/en/llm-gateway, https://code.claude.com/docs/en/data-usage
- Ollama : https://docs.ollama.com/integrations/claude-code, https://docs.ollama.com/integrations/codex, https://docs.ollama.com/api/anthropic-compatibility
- vLLM, intégration Claude Code : https://docs.vllm.ai/en/latest/serving/integrations/claude_code/
- llama.cpp, serveur : https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Gemini CLI : https://geminicli.com/docs/tools/mcp-server.md, https://geminicli.com/docs/reference/configuration.md
- Google Antigravity : https://antigravity.google/docs/mcp, https://antigravity.google/docs/models
- Codex CLI : https://learn.chatgpt.com/docs/extend/mcp?surface=cli, https://learn.chatgpt.com/docs/config-file/config-reference
- ChatGPT : https://help.openai.com/en/articles/12584461-developer-mode-and-mcp-connectors, https://developers.openai.com/api/docs/guides/secure-mcp-tunnels
- Qwen Code : https://qwenlm.github.io/qwen-code-docs/en/users/configuration/model-providers/
- Aider : https://aider.chat/docs/llms/openai-compat.html, https://aider.chat/docs/config/aider_conf.html
- Continue : https://docs.continue.dev/reference, https://docs.continue.dev/customize/deep-dives/mcp
- Cline : https://docs.cline.bot/mcp/mcp-overview, https://docs.cline.bot/enterprise-solutions/monitoring/telemetry
- Goose : https://goose-docs.ai/docs/guides/config-files.md, https://goose-docs.ai/docs/getting-started/using-extensions.md
