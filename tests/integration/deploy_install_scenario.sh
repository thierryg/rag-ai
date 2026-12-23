#!/usr/bin/env bash
# Scenario run INSIDE a disposable container by test_deploy_install.py.
# The repository is extracted in /src. Checks install.sh end to end, as root (--system)
# and as an unprivileged user (--user). No systemd in the container: units are copied, not enabled.
set -euo pipefail
fail() { echo "SCENARIO FAIL: $*" >&2; exit 1; }
cd /src
export NO_COLOR=1

echo "### dry run (system) must not change anything"
./install.sh --system --extras server,mcp >/tmp/plan.txt
grep -q '\[plan\]' /tmp/plan.txt || fail "no plan printed"
[[ ! -e /opt/local-rag && ! -e /etc/local-rag ]] || fail "dry run changed the system"

echo "### system install"
./install.sh --system --yes --extras server,mcp >/tmp/run1.txt 2>&1 || { cat /tmp/run1.txt; fail "install failed"; }
tail -n 3 /tmp/run1.txt
/opt/local-rag/.venv/bin/local-rag --version
/opt/local-rag/.venv/bin/python -c 'import local_rag, starlette, uvicorn, mcp; print("imports ok")'
[[ "$(stat -c '%a %U:%G' /etc/local-rag/secrets.env)" == "600 root:root" ]] || fail "secrets.env perms"
[[ "$(stat -c '%a %U:%G' /etc/local-rag/config.toml)" == "640 root:local-rag" ]] || fail "config perms"
[[ "$(stat -c '%a %U:%G' /var/lib/local-rag)" == "750 local-rag:local-rag" ]] || fail "data dir perms"
[[ "$(stat -c '%a %U:%G' /var/lib/local-rag/grammars)" == "750 local-rag:local-rag" ]] || fail "grammar dir perms"
grep -q "grammars download" /tmp/run1.txt && fail "grammars downloaded without --with-grammars"
getent passwd local-rag | grep -q nologin || fail "service account shell"
[[ "$(grep -c '^LOCAL_RAG_[A-Z_]*TOKEN=.\{20,\}' /etc/local-rag/secrets.env)" == 3 ]] || fail "secrets not generated"
while IFS= read -r v; do
    if grep -qF -- "$v" /tmp/run1.txt; then fail "a secret value was printed"; fi
done < <(cut -d= -f2- /etc/local-rag/secrets.env)
ls /etc/systemd/system/local-rag-*.service /etc/systemd/system/local-rag-*.timer >/dev/null
[[ -f /etc/systemd/system/local-rag-watch.service ]] || fail "watch unit not installed"
sha256sum /etc/local-rag/secrets.env /etc/local-rag/config.toml >/tmp/sums

echo "### second run: idempotent"
./install.sh --system --yes --extras server,mcp >/tmp/run2.txt 2>&1 || { cat /tmp/run2.txt; fail "second run failed"; }
sha256sum -c --quiet /tmp/sums || fail "secrets or config changed on rerun"
changes=$(grep -c '^  + ' /tmp/run2.txt || true)
echo "commands executed on the second run: $changes (expected: 1, the pip --upgrade no-op)"
grep '^  + ' /tmp/run2.txt
[[ "$changes" == 1 ]] || fail "second run was not idempotent"

echo "### real backup with the installed script"
runuser -u local-rag -- /opt/local-rag/.venv/bin/local-rag --db /var/lib/local-rag/index.db index /src/docs-sample -c sample >/dev/null
runuser -u local-rag -- /opt/local-rag/.venv/bin/python /opt/local-rag/bin/local-rag-backup backup \
    --db /var/lib/local-rag/index.db --dest /var/lib/local-rag/backups --keep 7
runuser -u local-rag -- /opt/local-rag/.venv/bin/python /opt/local-rag/bin/local-rag-backup verify \
    "$(find /var/lib/local-rag/backups -name 'index-*.db' | sort | tail -n 1)"

echo "### uninstall keeps configuration and data"
./install.sh --system --yes --uninstall >/dev/null
[[ ! -e /opt/local-rag/.venv ]] || fail "venv still present"
[[ -f /etc/local-rag/secrets.env && -f /var/lib/local-rag/index.db ]] || fail "uninstall removed data"
[[ ! -e /etc/systemd/system/local-rag-api.service ]] || fail "unit still present"
[[ ! -e /etc/systemd/system/local-rag-watch.service ]] || fail "watch unit still present"

echo "### purge without a terminal needs --yes-really-purge"
rc=0; ./install.sh --system --yes --purge </dev/null >/dev/null 2>&1 || rc=$?
[[ "$rc" == 5 ]] || fail "purge without confirmation returned $rc"
[[ -f /etc/local-rag/secrets.env ]] || fail "unconfirmed purge deleted files"
./install.sh --system --yes --purge --yes-really-purge >/dev/null
[[ ! -e /etc/local-rag && ! -e /var/lib/local-rag ]] || fail "purge left files"
! getent passwd local-rag >/dev/null || fail "purge left the account"

echo "### user mode as an unprivileged account"
useradd -m rag-user 2>/dev/null || useradd -m -U rag-user
cp -r /src /home/rag-user/src && chown -R rag-user: /home/rag-user/src
runuser -u rag-user -- env HOME=/home/rag-user NO_COLOR=1 /home/rag-user/src/install.sh --user --yes --extras server >/tmp/user1.txt 2>&1 \
    || { cat /tmp/user1.txt; fail "user install failed"; }
U=/home/rag-user
[[ "$(stat -c '%a' $U/.config/local-rag/secrets.env)" == 600 ]] || fail "user secrets perms"
grep -q "^db = \"$U/.local/share/local-rag/index.db\"" $U/.config/local-rag/config.toml || fail "user db path"
grep -q "^code_grammar_dir = \"$U/.local/share/local-rag/grammars\"" $U/.config/local-rag/config.toml || fail "user grammar dir"
[[ -f $U/.config/systemd/user/local-rag-api.service ]] || fail "user units"
[[ -f $U/.config/systemd/user/local-rag-watch.service ]] || fail "user watch unit"
runuser -u rag-user -- env HOME=$U NO_COLOR=1 $U/src/install.sh --user --yes --extras server >/tmp/user2.txt 2>&1
changes=$(grep -c '^  + ' /tmp/user2.txt || true)
[[ "$changes" == 1 ]] || { grep '^  + ' /tmp/user2.txt; fail "user rerun not idempotent ($changes)"; }
rc=0; ./install.sh --user --yes >/dev/null 2>&1 || rc=$?
[[ "$rc" == 4 ]] || fail "--user as root returned $rc"
echo "SCENARIO OK"
