#!/usr/bin/env bash
# Generate the Docker secret files used by compose.yaml (deploy/docker/secrets/*.token).
# Existing files are never overwritten; values are never printed.
#   deploy/docker/init-secrets.sh            # create missing tokens
#   cat deploy/docker/secrets/admin.token    # reveal the admin token, when you need it
set -euo pipefail
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/secrets"
umask 077
mkdir -p "$dir"
for name in api admin mcp; do
  f="$dir/$name.token"
  if [[ -s "$f" ]]; then
    echo "kept:    $f"
  else
    python3 -c 'import secrets; print(secrets.token_urlsafe(32), end="")' > "$f"
    echo "created: $f"
  fi
done
# Compose bind-mounts each secret file with its host mode, and the containers run as
# non-root users (local-rag uid 10001, Grafana uid 472): the files must be world-readable.
# The 0700 directory keeps them private to you on the host.
chmod 0700 "$dir"
chmod 0644 "$dir"/*.token
echo "Admin UI: http://127.0.0.1:8780/admin  (token: cat $dir/admin.token)"
