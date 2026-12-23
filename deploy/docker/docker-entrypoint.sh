#!/bin/sh
# Load secrets from Docker secret files into the environment variables that local-rag reads.
# For every VAR_FILE variable pointing to a readable file, export VAR with the file content.
# Secrets never appear in the image, in compose.yaml or in `docker inspect`.
set -eu
for var in LOCAL_RAG_API_TOKEN LOCAL_RAG_ADMIN_TOKEN LOCAL_RAG_MCP_TOKEN LOCAL_RAG_LLM_KEY LOCAL_RAG_EMBED_KEY; do
  file_var="${var}_FILE"
  eval "file=\${$file_var:-}"
  if [ -n "$file" ]; then
    if [ ! -r "$file" ]; then
      echo "docker-entrypoint: $file_var=$file is not readable" >&2
      exit 1
    fi
    value=$(cat "$file")
    export "$var=$value"
    unset "$file_var"
  fi
done
exec "$@"
