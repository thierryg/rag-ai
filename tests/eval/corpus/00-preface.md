# Préface et guide de lecture

## Objet du document

Ce document est la référence technique de la **Local RAG Platform**, une plateforme de *Retrieval-Augmented Generation* (RAG) entièrement locale et souveraine, destinée à GNU/Linux. Il poursuit trois objectifs :

1. **Expliquer** en profondeur les familles d'architectures RAG : origine scientifique, fonctionnement, algorithmes, coûts, limites et cas d'usage. Le texte distingue les concepts académiques des patterns d'ingénierie et des appellations marketing.
2. **Décider** : il fournit les comparatifs, matrices de sélection et architectures de référence nécessaires pour choisir une approche selon le problème à résoudre, et non selon la mode.
3. **Mettre en œuvre** : il décrit l'implémentation de référence fournie dans le dépôt et la manière de la brancher sur les assistants de programmation en ligne de commande (OpenCode, Claude Code, Gemini CLI, Google Antigravity, Codex CLI, Qwen Code, Continue, Cline, Goose, Aider), avec des configurations vérifiées.

## Public visé et prérequis

Le document s'adresse à des ingénieurs IA, systèmes GNU/Linux, DevOps/MLOps et à des architectes logiciels. Il suppose une familiarité avec Python, l'administration Linux, HTTP/JSON et les notions de base de l'apprentissage automatique. Le premier chapitre rappelle néanmoins les fondamentaux (embeddings, recherche approximative, BM25, fenêtre de contexte) pour que le vocabulaire soit partagé.

## Organisation

*Tableau : parcours de lecture recommandés selon le profil.*

| Profil | Chapitres prioritaires |
|---|---|
| Découverte du domaine | Fondamentaux, Histoire, Paradigmes, Comparatifs |
| Ingénieur IA / NLP | Optimisation de requête, Recherche, Découpage, Graphe, Auto-correction, Agentique, Évaluation |
| Ingénieur Code RAG | Recherche, Découpage, Code RAG, Agentique (MCP), Clients CLI |
| Administrateur / DevOps | Sécurité, Clients CLI, Implémentation de référence, état de l'art (annexe du dépôt) |
| Architecte | Paradigmes, Comparatifs et matrice de sélection, Sécurité, Architectures complémentaires |

Chaque technique RAG suit le même gabarit : définition, origine et publication, problème résolu, fonctionnement détaillé, architecture, déroulement d'une requête, algorithme, coût, avantages, limites, implémentations, et quand l'utiliser.

## Conventions

- **Références.** Les numéros entre crochets, comme [1], renvoient à la bibliographie ou à la webographie en fin de document. Les références arXiv ont été vérifiées par l'API arXiv : titre, auteurs et année de première version.
- **Résultats chiffrés.** Un chiffre publié est toujours présenté comme un résultat *rapporté par les auteurs* d'une publication citée. Aucun benchmark propre n'est encore publié dans ce document, car les mesures sur le matériel cible sont prévues en phase de validation.
- **Versions logicielles.** Le texte n'en cite aucune : elles sont vérifiées et horodatées par l'outil `tools/research/survey.py`, qui produit `docs/research/SURVEY_MATRIX.md`.
- **Pseudocode.** Il est écrit en Python lisible. Les fonctions qu'il appelle (`retrieve`, `rerank`, `llm`…) sont des abstractions, déclarées comme telles.
- **Termes anglais.** Les termes techniques anglais sont conservés. Le **lexique** les définit, et l'**index** renvoie aux sections qui les emploient.

## Production du document

La source de vérité est un ensemble de fichiers Markdown (`docs/chapters/`), de lexiques (`docs/glossary/`) et une bibliographie unique (`docs/bibliography/references.toml`). La commande

```bash
python3 tools/build_documentation.py
```

vérifie les sources (structure, citations, liens internes, diagrammes), assemble le document maître `docs/LOCAL_RAG_PLATFORM.md`, convertit les diagrammes Mermaid en SVG avec un navigateur local, puis produit `dist/LOCAL_RAG_PLATFORM.pdf` avec Pandoc et WeasyPrint. Elle écrit ensuite un rapport de génération dans `dist/build-report.md`. Aucun service en ligne n'intervient dans la chaîne.

*Tableau : comparaison des chaînes de génération PDF étudiées.*

| Chaîne | Avantages | Inconvénients | Décision |
|---|---|---|---|
| Pandoc + XeLaTeX / LuaLaTeX | Typographie de référence, index LaTeX natif | Distribution TeX de plusieurs Go, mise en page des tableaux larges difficile, diagrammes à convertir en PDF | Non retenue |
| ReportLab | Contrôle total, pur Python | Il faut écrire soi-même tout le rendu Markdown, la pagination et la table des matières | Non retenue |
| Markdown-it / Pandoc + **WeasyPrint** | CSS Paged Media : en-têtes, pieds, `target-counter` pour la table des matières et l'index, signets PDF, texte vectoriel, SVG natif | Typographie un peu moins fine que TeX | **Retenue** |
| Pygments | Coloration syntaxique | Ne produit pas de document | Coloration assurée par Pandoc |
