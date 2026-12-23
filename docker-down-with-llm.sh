#!/usr/bin/env bash
# Stop the RAG started WITH its own LLM by ./docker-up-with-llm.sh.
#
#   ./docker-down-with-llm.sh            # stop; index and models are kept
#   ./docker-down-with-llm.sh --purge    # also delete the volumes (index, downloaded models)
#                                         # and the runtime directory (~/.local/state/local-rag-compose)
# Refuses to act when the other variant is the one started.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in -h|--help) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;; esac
"$here/deploy/docker/rag-local.sh" expect with-llm
exec "$here/docker-down.sh" "$@"
