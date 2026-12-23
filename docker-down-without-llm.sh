#!/usr/bin/env bash
# Stop the RAG started WITHOUT LLM by ./docker-up-without-llm.sh.
#
#   ./docker-down-without-llm.sh            # stop; the index is kept, local-ai keeps running
#   ./docker-down-without-llm.sh --purge    # also delete the index of this variant (never the models)
#                                         # and the runtime directory (~/.local/state/local-rag-compose)
# Refuses to act when the other variant is the one started.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in -h|--help) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;; esac
"$here/deploy/docker/rag-local.sh" expect without-llm
exec "$here/docker-down.sh" "$@"
