#!/usr/bin/env bash
# Start the RAG WITHOUT any LLM container: answers and embeddings come from the local-ai project.
#
#   ./docker-up-without-llm.sh                                   # local-ai running in containers
#   ./docker-up-without-llm.sh --docs ~/notes --code ~/src/app   # index your own directories
#   ./docker-up-without-llm.sh --local-ai-url http://127.0.0.1:9931/v1 --local-ai-key-file FILE
#                                                                # local-ai installed on this host
# Models: LLM_MODEL (default qwen3:4b-instruct) and EMBED_MODEL (default bge-m3) must exist in local-ai.
# local-ai is never started, stopped or changed; when something is missing, the command to run is shown.
# Other options (--source, --no-build, --test): ./docker-up.sh --help.
# Stop with ./docker-down-without-llm.sh.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;; esac
exec "$here/docker-up.sh" --local-ai "$@"
