#!/usr/bin/env bash
# Real run of site.yml in disposable containers: first run, idempotence (changed=0),
# --check run, checks on the hosts, then removal of the containers.
# Needs: docker, ansible-core, the community.docker and community.general collections.
#   deploy/ansible/tests/run-docker-tests.sh [WORKDIR]
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ANSIBLE_DIR="$(dirname "$HERE")"
REPO="$(cd -- "$ANSIBLE_DIR/../.." && pwd)"
WORK="${1:-$(mktemp -d)}"
declare -A IMAGES=([lr-ans-debian12]=debian:12 [lr-ans-rocky9]=rockylinux:9
                   [lr-ans-leap156]=opensuse/leap:15.6 [lr-ans-arch]=archlinux:latest)
# shellcheck disable=SC2329  # invoked by the EXIT trap
cleanup() { for c in "${!IMAGES[@]}"; do docker rm -f "$c" >/dev/null 2>&1 || true; done; }
trap cleanup EXIT

ansible-galaxy collection list community.docker | grep -q community.docker || { echo "community.docker missing" >&2; exit 2; }

echo "### build the local-rag-platform wheel from the repository (not from PyPI)"
mkdir -p "$WORK/dist"
python3 -m pip wheel --quiet --no-deps -w "$WORK/dist" "$REPO"
LOCAL_RAG_TEST_WHEEL="$(find "$WORK/dist" -name "local_rag_platform-*.whl" | head -n 1)"
export LOCAL_RAG_TEST_WHEEL

echo "### start containers"
for c in "${!IMAGES[@]}"; do
    docker rm -f "$c" >/dev/null 2>&1 || true
    docker run -d --name "$c" "${IMAGES[$c]}" sleep infinity >/dev/null
done

# Vault-style secrets for one host, generated now (never stored in the repository).
python3 - "$WORK/secrets.yml" <<'PY'
import secrets, sys
names = ["LOCAL_RAG_API_TOKEN", "LOCAL_RAG_ADMIN_TOKEN", "LOCAL_RAG_MCP_TOKEN"]
with open(sys.argv[1], "w") as f:
    f.write("local_rag_secrets:\n" + "".join(f"  {n}: {secrets.token_urlsafe(32)}\n" for n in names))
PY
mkdir -p "$WORK/host_vars"; cp "$WORK/secrets.yml" "$WORK/host_vars/lr-ans-rocky9.yml"
cp "$HERE/inventory.docker.yml" "$WORK/inventory.yml"

cd "$ANSIBLE_DIR"
export ANSIBLE_FORCE_COLOR=0 ANSIBLE_NOCOLOR=1
ansible-playbook -i "$WORK/inventory.yml" "$HERE/bootstrap.yml"

echo "### run 1"
ansible-playbook -i "$WORK/inventory.yml" site.yml | tee "$WORK/run1.log"
echo "### run 2 (idempotence)"
ansible-playbook -i "$WORK/inventory.yml" site.yml | tee "$WORK/run2.log"
echo "### run 3 (--check --diff)"
ansible-playbook -i "$WORK/inventory.yml" site.yml --check --diff | tee "$WORK/check.log"

status=0
for log in run2 check; do
    if grep -E '^lr-ans-[a-z0-9]+ +:' "$WORK/$log.log" | grep -vE 'changed=0 .*failed=0'; then
        echo "FAIL: $log is not idempotent" >&2; status=1
    fi
done
while IFS= read -r v; do
    if grep -qF -- "$v" "$WORK/run1.log" "$WORK/run2.log" "$WORK/check.log"; then echo "FAIL: secret in output" >&2; status=1; fi
done < <(sed -n 's/^  [A-Z_]*: //p' "$WORK/secrets.yml")

echo "### checks on the hosts"
for c in "${!IMAGES[@]}"; do
    docker exec "$c" sh -c '
      set -e
      /opt/local-rag/.venv/bin/local-rag --version
      stat -c "%a %U:%G %n" /etc/local-rag/secrets.env /etc/local-rag/config.toml /var/lib/local-rag
      test "$(stat -c %a /etc/local-rag/secrets.env)" = 600
      test "$(grep -c "^LOCAL_RAG_[A-Z_]*TOKEN=.\{32,\}" /etc/local-rag/secrets.env)" = 3
      ls /etc/systemd/system/local-rag-*' || { echo "FAIL: checks on $c" >&2; status=1; }
done
docker exec lr-ans-rocky9 grep -A1 'security.users."local-rag"' /etc/local-rag/config.toml || status=1
docker exec lr-ans-arch sh -c 'ls -R /var/lib/local-rag/grammars | head -5' || status=1
docker exec lr-ans-debian12 /usr/bin/promtool check rules /etc/prometheus/rules/local-rag.rules.yml || status=1
grep -E '^lr-ans-[a-z0-9]+ +:' "$WORK/run1.log" "$WORK/run2.log" "$WORK/check.log"
[[ $status == 0 ]] && echo "ANSIBLE DOCKER TESTS OK"
exit $status
