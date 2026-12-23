#!/usr/bin/env bash
# Stop the local Docker Compose stack started by ./docker-up.sh.
#
#   ./docker-down.sh            # stop and remove the containers; index and models are kept
#   ./docker-down.sh --purge    # also delete the volumes (index, downloaded models) and the
#                               # runtime directory (~/.local/state/local-rag-compose)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
  "") exec "$here/deploy/docker/rag-local.sh" down ;;
  --purge) exec "$here/deploy/docker/rag-local.sh" purge ;;
  -h|--help) sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) echo "docker-down.sh: unknown option: $1 (use --purge or --help)" >&2; exit 2 ;;
esac
