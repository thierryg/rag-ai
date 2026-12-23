#!/usr/bin/env bash
# Start the RAG WITH its own LLM containers. Same as ./docker-up.sh, same options:
#
#   ./docker-up-with-llm.sh                                   # bundled Ollama
#   ./docker-up-with-llm.sh --llamacpp                        # bundled llama.cpp servers tuned for RAG
#   ./docker-up-with-llm.sh --docs ~/notes --code ~/src/app   # index your own directories
#
# All options: ./docker-up.sh --help. Stop with ./docker-down-with-llm.sh.
# To use the LLM of the local-ai project instead: ./docker-up-without-llm.sh.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;; esac
exec "$here/docker-up.sh" "$@"
