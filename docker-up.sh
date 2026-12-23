#!/usr/bin/env bash
# Start the local Docker Compose stack: natural-language search on your documents and code.
#
#   ./docker-up.sh                                   # index this repository (self-test corpus)
#   ./docker-up.sh --docs ~/notes --code ~/src/app   # index your own directories
#   ./docker-up.sh --source ~/wiki --source ~/notes  # more directories for the admin "Browse" button
#   ./docker-up.sh --host-llm                        # reuse the host's Ollama (no model download)
#   ./docker-up.sh --llamacpp                        # RAG-tuned llama.cpp LLM + embeddings + reranker
#   ./docker-up.sh --test                            # then run the end-to-end check
#
# Other options (--subnet CIDR, --no-build) and commands (search, ask, status, logs):
# deploy/docker/rag-local.sh. Stop with ./docker-down.sh.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
args=() test=0
for a in "$@"; do
  case "$a" in
    -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    --test) test=1 ;;
    *) args+=("$a") ;;
  esac
done
"$here/deploy/docker/rag-local.sh" up "${args[@]}"
if [[ "$test" == 1 ]]; then "$here/deploy/docker/rag-local.sh" test; fi
