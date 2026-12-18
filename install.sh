#!/usr/bin/env bash
# install.sh: installer for the local-rag platform on GNU/Linux.
#
# Dry run by default: prints the plan and changes nothing. Add --yes to apply.
# Locations and accounts: docs/architecture/CONTRACTS.md §1. Guide: docs/chapters/21-installation-operations.md.
#
# Exit codes:
#   0  success (or plan printed)
#   1  runtime error (a command failed)
#   2  usage error (unknown or conflicting option)
#   3  unsupported distribution, or no Python >= 3.11 (the package to install is printed)
#   4  root privileges required (--system --yes) or forbidden (--user as root)
#   5  purge not confirmed
#   6  Python package installation failed (pip)
#   7  systemd step failed (daemon-reload, enable, start)
#
# This script never downloads and runs a remote script (no "curl | sh"). LLM servers
# (Ollama, llama.cpp, vLLM) are not installed: --llm-help prints the official instructions.

set -euo pipefail
umask 022   # the venv must be readable by the service account; sensitive files get explicit modes

readonly SCRIPT_NAME="install.sh"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly SCRIPT_DIR
readonly PKG_NAME="local-rag-platform"
readonly SERVICE_USER="local-rag"
readonly SECRET_VARS=(LOCAL_RAG_API_TOKEN LOCAL_RAG_ADMIN_TOKEN LOCAL_RAG_MCP_TOKEN)

# ---------------------------------------------------------------------------- options
MODE=""                 # system | user
APPLY=0
EXTRAS="server,mcp"
WHEELHOUSE=""
SOURCE_DIR="$SCRIPT_DIR"
SERVICES=1
ACTION="install"        # install | uninstall | purge | llm-help
REALLY_PURGE=0
PYTHON_BIN=""
GRAMMARS=""             # opt-in: tree-sitter grammars to download (network, GitHub)

usage() {
    cat <<'EOF'
Usage: install.sh [--system | --user] [options]

Modes (one is required, except for --llm-help):
  --system               system-wide install (root): /opt/local-rag, /etc/local-rag,
                         /var/lib/local-rag, "local-rag" service account, systemd units
  --user                 per-user install: ~/.local/share/local-rag, ~/.config/local-rag,
                         systemctl --user units

Options:
  --yes                  apply the plan (default: dry run, nothing is changed)
  --extras LIST          optional extras, comma-separated: mcp,server,code,all
                         (default: server,mcp; empty string = core only)
  --wheelhouse DIR       offline install: pip --no-index --find-links DIR
                         (DIR must contain the local_rag_platform wheel and its dependencies)
  --source DIR           source tree to install from (default: directory of this script)
  --python PATH          Python interpreter to use (>= 3.11)
  --with-grammars LIST   opt-in: download these tree-sitter grammars once, at install time
                         (comma-separated, e.g. python,c,rust; needs the "code" extra and
                         network access to GitHub). Never done by default or at run time.
  --no-services          do not install or enable systemd units
  --uninstall            remove code, venv and units; keep configuration, secrets and data
  --purge                --uninstall, then delete configuration, secrets, data and the
                         service account; asks for a typed confirmation
  --yes-really-purge     confirm --purge without a terminal (automation)
  --llm-help             print the official install instructions for Ollama, llama.cpp, vLLM
  -h, --help             this help

Exit codes: 0 ok, 1 runtime error, 2 usage, 3 distribution/Python, 4 privileges,
            5 purge not confirmed, 6 pip, 7 systemd.
EOF
}

die() { local code=$1; shift; log_error "$*"; exit "$code"; }

# ---------------------------------------------------------------------------- logging
if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
    C_INFO=$'\033[1;34m' C_OK=$'\033[32m' C_WARN=$'\033[33m' C_ERR=$'\033[1;31m' C_DIM=$'\033[2m' C_OFF=$'\033[0m'
else
    C_INFO="" C_OK="" C_WARN="" C_ERR="" C_DIM="" C_OFF=""
fi
log_info()  { printf '%s==>%s %s\n' "$C_INFO" "$C_OFF" "$*"; }
log_ok()    { printf '%s ok%s %s\n' "$C_OK" "$C_OFF" "$*"; }
log_skip()  { printf '%s -- %s(already done) %s\n' "$C_DIM" "$C_OFF" "$*"; }
log_warn()  { printf '%s !! %s%s\n' "$C_WARN" "$*" "$C_OFF" >&2; }
log_error() { printf '%sERROR:%s %s\n' "$C_ERR" "$C_OFF" "$*" >&2; }

# run CMD...: execute when --yes, otherwise print as a plan step.
run() {
    if (( APPLY )); then
        printf '%s  + %s%s\n' "$C_DIM" "$*" "$C_OFF"
        local rc=0
        "$@" || rc=$?
        if (( rc != 0 )); then log_error "command failed (exit $rc): $*"; return 1; fi
    else
        printf '  [plan] %s\n' "$*"
    fi
}
# note TEXT: plan step that is not a single command.
note() {
    if (( APPLY )); then printf '%s  + %s%s\n' "$C_DIM" "$*" "$C_OFF"; else printf '  [plan] %s\n' "$*"; fi
}

# ---------------------------------------------------------------------------- arguments
parse_args() {
    while (( $# )); do
        case "$1" in
            --system) [[ -z "$MODE" || "$MODE" == system ]] || die 2 "--system and --user are exclusive"; MODE=system ;;
            --user)   [[ -z "$MODE" || "$MODE" == user ]]   || die 2 "--system and --user are exclusive"; MODE=user ;;
            --yes) APPLY=1 ;;
            --extras) (( $# >= 2 )) || die 2 "--extras needs a value"; EXTRAS="$2"; shift ;;
            --extras=*) EXTRAS="${1#*=}" ;;
            --wheelhouse) (( $# >= 2 )) || die 2 "--wheelhouse needs a directory"; WHEELHOUSE="$2"; shift ;;
            --wheelhouse=*) WHEELHOUSE="${1#*=}" ;;
            --source) (( $# >= 2 )) || die 2 "--source needs a directory"; SOURCE_DIR="$2"; shift ;;
            --source=*) SOURCE_DIR="${1#*=}" ;;
            --python) (( $# >= 2 )) || die 2 "--python needs a path"; PYTHON_BIN="$2"; shift ;;
            --python=*) PYTHON_BIN="${1#*=}" ;;
            --with-grammars) (( $# >= 2 )) || die 2 "--with-grammars needs a list"; GRAMMARS="$2"; shift ;;
            --with-grammars=*) GRAMMARS="${1#*=}" ;;
            --no-services) SERVICES=0 ;;
            --uninstall) [[ "$ACTION" == install || "$ACTION" == uninstall ]] || die 2 "conflicting actions"; ACTION=uninstall ;;
            --purge) [[ "$ACTION" != llm-help ]] || die 2 "conflicting actions"; ACTION=purge ;;
            --yes-really-purge) REALLY_PURGE=1 ;;
            --llm-help) ACTION=llm-help ;;
            -h|--help) usage; exit 0 ;;
            *) usage >&2; die 2 "unknown option: $1" ;;
        esac
        shift
    done
    [[ "$ACTION" == llm-help || -n "$MODE" ]] || { usage >&2; die 2 "choose --system or --user"; }
    if [[ -n "$EXTRAS" ]]; then
        local e
        IFS=',' read -r -a _extras <<<"$EXTRAS"
        for e in "${_extras[@]}"; do
            case "$e" in mcp|server|code|all) ;; *) die 2 "unknown extra: $e (allowed: mcp, server, code, all)" ;; esac
        done
    fi
    if [[ -n "$WHEELHOUSE" ]]; then
        [[ -d "$WHEELHOUSE" ]] || die 2 "wheelhouse not found: $WHEELHOUSE"
        WHEELHOUSE="$(cd -- "$WHEELHOUSE" && pwd)"
    fi
    if (( REALLY_PURGE )) && [[ "$ACTION" != purge ]]; then die 2 "--yes-really-purge only makes sense with --purge"; fi
    if [[ -n "$GRAMMARS" ]]; then
        has_extra code || die 2 "--with-grammars needs the code extra (--extras ...,code)"
        [[ "$GRAMMARS" =~ ^[a-z0-9_]+(,[a-z0-9_]+)*$ ]] || die 2 "invalid grammar list: $GRAMMARS"
    fi
}

has_extra() { [[ ",$EXTRAS," == *",$1,"* || ",$EXTRAS," == *",all,"* ]]; }

# ---------------------------------------------------------------------------- layout
set_layout() {
    if [[ "$MODE" == system ]]; then
        PREFIX=/opt/local-rag
        CONF_DIR=/etc/local-rag
        DATA_DIR=/var/lib/local-rag
        UNIT_DIR=/etc/systemd/system
        UNIT_SRC="$SOURCE_DIR/deploy/systemd/system"
        SYSTEMCTL=(systemctl)
    else
        local data_home="${XDG_DATA_HOME:-$HOME/.local/share}" config_home="${XDG_CONFIG_HOME:-$HOME/.config}"
        PREFIX="$data_home/local-rag"
        CONF_DIR="$config_home/local-rag"
        DATA_DIR="$data_home/local-rag"
        UNIT_DIR="$config_home/systemd/user"
        UNIT_SRC="$SOURCE_DIR/deploy/systemd/user"
        SYSTEMCTL=(systemctl --user)
        if [[ "$data_home" != "$HOME/.local/share" ]]; then
            log_warn "XDG_DATA_HOME=$data_home: the user units use %h/.local/share; adjust them with a drop-in"
        fi
    fi
    VENV="$PREFIX/.venv"
    CONFIG_FILE="$CONF_DIR/config.toml"
    SECRETS_FILE="$CONF_DIR/secrets.env"
}

# ---------------------------------------------------------------------------- distribution
# os_field NAME: value of NAME in /etc/os-release (read, never sourced).
os_field() {
    [[ -r /etc/os-release ]] || return 0
    sed -n "s/^$1=//p" /etc/os-release | head -n 1 | sed -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'\$//"
}

detect_distro() {
    DISTRO_ID=unknown DISTRO_LIKE="" DISTRO_NAME=unknown FAMILY=unknown
    if [[ -r /etc/os-release ]]; then
        DISTRO_ID="$(os_field ID)"; DISTRO_ID="${DISTRO_ID:-unknown}"
        DISTRO_LIKE="$(os_field ID_LIKE)"
        DISTRO_NAME="$(os_field PRETTY_NAME)"; DISTRO_NAME="${DISTRO_NAME:-$DISTRO_ID}"
    fi
    local ids=" $DISTRO_ID $DISTRO_LIKE "
    case "$ids" in
        *" debian "*|*" ubuntu "*) FAMILY=debian ;;
        *" fedora "*|*" rhel "*|*" centos "*|*" rocky "*|*" almalinux "*) FAMILY=redhat ;;
        *" suse "*|*" opensuse "*|*opensuse-*|*" sles "*) FAMILY=suse ;;
        *" arch "*|*" archlinux "*) FAMILY=arch ;;
    esac
}

# Package that provides Python >= 3.11 with venv, per distribution, and the command to install it.
python_package_hint() {
    local version_id=""
    version_id="$(os_field VERSION_ID)"
    case "$FAMILY" in
        debian)
            if [[ "$DISTRO_ID" == ubuntu && "$version_id" == 22.04 ]]; then
                PY_PKGS=(python3.11 python3.11-venv); PY_INSTALL=(apt-get install -y python3.11 python3.11-venv)
            else
                PY_PKGS=(python3 python3-venv); PY_INSTALL=(apt-get install -y python3 python3-venv)
            fi ;;
        redhat)
            if [[ "$DISTRO_ID" == fedora ]]; then
                PY_PKGS=(python3); PY_INSTALL=(dnf install -y python3)
            else
                PY_PKGS=(python3.11 python3.11-pip); PY_INSTALL=(dnf install -y python3.11 python3.11-pip)
            fi ;;
        suse)
            if [[ "$DISTRO_ID" == opensuse-leap && "$version_id" == 15.* ]]; then
                PY_PKGS=(python311); PY_INSTALL=(zypper --non-interactive install python311)
            else
                PY_PKGS=(python3); PY_INSTALL=(zypper --non-interactive install python3)
            fi ;;
        # Arch does not support partial upgrades: sync and upgrade, then install.
        arch)   PY_PKGS=(python); PY_INSTALL=(pacman -Syu --needed --noconfirm python) ;;
        *)      PY_PKGS=(); PY_INSTALL=() ;;
    esac
}

python_ok() {  # $1 interpreter: >= 3.11 with venv and ensurepip
    "$1" -c 'import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1
}

find_python() {
    local c
    if [[ -n "$PYTHON_BIN" ]]; then
        python_ok "$PYTHON_BIN" && return 0
        die 3 "$PYTHON_BIN is not Python >= 3.11 with the venv and ensurepip modules"
    fi
    for c in python3 python3.14 python3.13 python3.12 python3.11; do
        if command -v "$c" >/dev/null 2>&1 && python_ok "$(command -v "$c")"; then
            PYTHON_BIN="$(command -v "$c")"
            return 0
        fi
    done
    return 1
}

# ---------------------------------------------------------------------------- steps
step_python() {
    log_info "Python >= 3.11"
    python_package_hint
    if find_python; then
        log_ok "$PYTHON_BIN ($("$PYTHON_BIN" -c 'import platform; print(platform.python_version())'))"
        return 0
    fi
    if (( ${#PY_INSTALL[@]} == 0 )); then
        die 3 "no Python >= 3.11 with venv found, and the distribution ($DISTRO_NAME) is not supported"
    fi
    if [[ "$MODE" == system ]]; then
        log_warn "no Python >= 3.11 with venv found: package(s) ${PY_PKGS[*]} will be installed"
        [[ "$FAMILY" == debian ]] && run apt-get update
        run "${PY_INSTALL[@]}"
        if (( APPLY )); then
            find_python || die 3 "Python >= 3.11 still missing after installing ${PY_PKGS[*]}"
        else
            PYTHON_BIN="python3.11"
        fi
    else
        die 3 "no Python >= 3.11 with venv found. Install it as root: ${PY_INSTALL[*]}"
    fi
}

step_account() {
    [[ "$MODE" == system ]] || return 0
    log_info "Service account $SERVICE_USER"
    if getent passwd "$SERVICE_USER" >/dev/null 2>&1; then
        log_skip "user $SERVICE_USER exists"
        return 0
    fi
    local nologin
    nologin="$(command -v nologin || true)"
    [[ -n "$nologin" ]] || nologin=/usr/sbin/nologin
    getent group "$SERVICE_USER" >/dev/null 2>&1 || run groupadd --system "$SERVICE_USER"
    run useradd --system --gid "$SERVICE_USER" --home-dir /var/lib/local-rag --no-create-home \
        --shell "$nologin" --comment "local-rag service" "$SERVICE_USER"
}

# same_file A B: identical content (coreutils only; cmp is missing on minimal images).
same_file() {
    [[ -f "$1" && -f "$2" ]] || return 1
    local a b
    a="$(sha256sum <"$1")"; b="$(sha256sum <"$2")"
    [[ "$a" == "$b" ]]
}

ensure_dir() {  # path mode owner(optional, system mode)
    local path=$1 mode=$2 owner=${3:-}
    if [[ -d "$path" ]]; then
        log_skip "directory $path"
    else
        run install -d -m "$mode" "$path"
    fi
    if [[ -n "$owner" && "$MODE" == system ]]; then
        if [[ ! -d "$path" ]] || [[ "$(stat -c '%U:%G' "$path")" != "$owner" ]]; then run chown "$owner" "$path"; fi
    fi
    if [[ -d "$path" && "$(stat -c '%a' "$path")" != "${mode#0}" ]]; then run chmod "$mode" "$path"; fi
}

step_dirs() {
    log_info "Directories"
    if [[ "$MODE" == system ]]; then
        ensure_dir "$PREFIX" 0755 root:root
        ensure_dir "$PREFIX/bin" 0755 root:root
        ensure_dir "$CONF_DIR" 0750 "root:$SERVICE_USER"
        ensure_dir "$DATA_DIR" 0750 "$SERVICE_USER:$SERVICE_USER"
        ensure_dir "$DATA_DIR/backups" 0750 "$SERVICE_USER:$SERVICE_USER"
        ensure_dir "$DATA_DIR/grammars" 0750 "$SERVICE_USER:$SERVICE_USER"
    else
        ensure_dir "$PREFIX" 0700
        ensure_dir "$PREFIX/bin" 0700
        ensure_dir "$CONF_DIR" 0700
        ensure_dir "$DATA_DIR/backups" 0700
        ensure_dir "$DATA_DIR/grammars" 0700
    fi
}

step_venv() {
    log_info "Virtual environment $VENV"
    if [[ -x "$VENV/bin/python" ]] && python_ok "$VENV/bin/python"; then
        log_skip "venv $VENV"
    else
        run "$PYTHON_BIN" -m venv "$VENV"
    fi
}

step_package() {
    local spec pip=("$VENV/bin/python" -m pip install --disable-pip-version-check --no-input)
    local extras_suffix=""
    [[ -n "$EXTRAS" ]] && extras_suffix="[$EXTRAS]"
    if [[ -n "$WHEELHOUSE" ]]; then
        log_info "Package $PKG_NAME$extras_suffix (offline, wheelhouse $WHEELHOUSE)"
        spec="$PKG_NAME$extras_suffix"
        pip+=(--no-index --find-links "$WHEELHOUSE")
    else
        log_info "Package $PKG_NAME$extras_suffix from $SOURCE_DIR"
        [[ -f "$SOURCE_DIR/pyproject.toml" ]] || die 2 "no pyproject.toml in $SOURCE_DIR (use --source or --wheelhouse)"
        spec="$SOURCE_DIR$extras_suffix"
    fi
    # --upgrade reinstalls only when the version changes: rerunning is idempotent.
    if (( APPLY )); then
        printf '%s  + %s%s\n' "$C_DIM" "${pip[*]} --upgrade $spec" "$C_OFF"
        "${pip[@]}" --upgrade "$spec" || die 6 "pip install failed"
    else
        printf '  [plan] %s\n' "${pip[*]} --upgrade $spec"
    fi
    if ! same_file "$SOURCE_DIR/deploy/backup/local-rag-backup" "$PREFIX/bin/local-rag-backup"; then
        run install -m 0755 "$SOURCE_DIR/deploy/backup/local-rag-backup" "$PREFIX/bin/local-rag-backup"
    else
        log_skip "$PREFIX/bin/local-rag-backup"
    fi
}

step_config() {
    log_info "Configuration $CONFIG_FILE"
    if [[ -e "$CONFIG_FILE" ]]; then
        log_skip "$CONFIG_FILE exists, left untouched"
        return 0
    fi
    local example="$SOURCE_DIR/deploy/config/config.example.toml"
    [[ -f "$example" ]] || die 1 "missing $example"
    if [[ "$MODE" == system ]]; then
        run install -m 0640 -o root -g "$SERVICE_USER" "$example" "$CONFIG_FILE"
    else
        note "copy $example -> $CONFIG_FILE (0600), data paths rewritten to $DATA_DIR"
        if (( APPLY )); then
            sed -e "s#^db = .*#db = \"$DATA_DIR/index.db\"#" -e "s#^data_dir = .*#data_dir = \"$DATA_DIR\"#" \
                -e "s#^code_grammar_dir = .*#code_grammar_dir = \"$DATA_DIR/grammars\"#" \
                "$example" >"$CONFIG_FILE.tmp"
            chmod 0600 "$CONFIG_FILE.tmp"
            mv -f "$CONFIG_FILE.tmp" "$CONFIG_FILE"
        fi
    fi
}

# Secrets: generated with Python's secrets module, written 0600, never printed,
# never overwritten. Missing variables are appended to an existing file.
step_secrets() {
    log_info "Secrets $SECRETS_FILE"
    local missing=() v
    for v in "${SECRET_VARS[@]}"; do
        if [[ ! -f "$SECRETS_FILE" ]] || ! grep -q "^${v}=." "$SECRETS_FILE" 2>/dev/null; then missing+=("$v"); fi
    done
    if (( ${#missing[@]} == 0 )); then
        log_skip "all secrets present (values not shown)"
        return 0
    fi
    note "generate ${missing[*]} with python3 secrets.token_urlsafe(32) into $SECRETS_FILE (0600, values not shown)"
    (( APPLY )) || return 0
    local py="${PYTHON_BIN:-python3}"
    (
        umask 077
        [[ -f "$SECRETS_FILE" ]] || : >"$SECRETS_FILE"
        for v in "${missing[@]}"; do
            # Drop an empty "NAME=" line before appending the generated value.
            sed -i "/^${v}=\$/d" "$SECRETS_FILE"
            printf '%s=%s\n' "$v" "$("$py" -c 'import secrets; print(secrets.token_urlsafe(32))')" >>"$SECRETS_FILE"
        done
    )
    chmod 0600 "$SECRETS_FILE"
    [[ "$MODE" == system ]] && chown root:root "$SECRETS_FILE"
    log_ok "secrets written (values not shown): ${missing[*]}"
}

# Opt-in only (--with-grammars): grammars are downloaded once, as the account that
# runs the services, into [retrieval] code_grammar_dir. Never at run time.
step_grammars() {
    [[ -n "$GRAMMARS" ]] || return 0
    log_info "tree-sitter grammars (opt-in, network): $GRAMMARS"
    local langs=()
    IFS=',' read -r -a langs <<<"$GRAMMARS"
    local cmd=(env "LOCAL_RAG_CONFIG=$CONFIG_FILE" "$VENV/bin/local-rag" grammars download "${langs[@]}")
    if [[ "$MODE" == system ]]; then
        run runuser -u "$SERVICE_USER" -- "${cmd[@]}"
    else
        run "${cmd[@]}"
    fi
}

unit_list() {
    UNITS=(local-rag-index.service local-rag-index.timer local-rag-backup.service local-rag-backup.timer)
    ENABLE=(local-rag-index.timer local-rag-backup.timer)
    if has_extra server; then UNITS+=(local-rag-api.service); ENABLE+=(local-rag-api.service); fi
    if has_extra mcp; then UNITS+=(local-rag-mcp.service); ENABLE+=(local-rag-mcp.service); fi
}

systemd_usable() {
    if [[ "$MODE" == system ]]; then
        [[ -d /run/systemd/system ]]
    else
        "${SYSTEMCTL[@]}" show-environment >/dev/null 2>&1
    fi
}

step_units() {
    (( SERVICES )) || { log_info "systemd units: skipped (--no-services)"; return 0; }
    log_info "systemd units in $UNIT_DIR"
    unit_list
    ensure_dir "$UNIT_DIR" 0755
    local u changed=0
    for u in "${UNITS[@]}"; do
        if same_file "$UNIT_SRC/$u" "$UNIT_DIR/$u"; then
            log_skip "$u"
        else
            run install -m 0644 "$UNIT_SRC/$u" "$UNIT_DIR/$u"
            changed=1
        fi
    done
    if ! systemd_usable; then
        log_warn "systemd is not running here: units copied but not enabled"
        return 0
    fi
    if (( changed )) || (( ! APPLY )); then
        run "${SYSTEMCTL[@]}" daemon-reload || die 7 "daemon-reload failed"
    fi
    for u in "${ENABLE[@]}"; do
        if "${SYSTEMCTL[@]}" is-enabled --quiet "$u" 2>/dev/null; then
            log_skip "$u enabled"
        else
            run "${SYSTEMCTL[@]}" enable --now "$u" || die 7 "enabling $u failed"
        fi
    done
    if (( changed && APPLY )); then
        for u in local-rag-api.service local-rag-mcp.service; do
            if "${SYSTEMCTL[@]}" is-active --quiet "$u" 2>/dev/null; then
                run "${SYSTEMCTL[@]}" try-restart "$u" || die 7 "restarting $u failed"
            fi
        done
    fi
    if [[ "$MODE" == user ]] && command -v loginctl >/dev/null 2>&1; then
        if [[ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null || true)" != yes ]]; then
            log_warn "user services stop at logout; to keep them running: loginctl enable-linger $USER (needs root)"
        fi
    fi
}

step_uninstall() {
    log_info "Uninstall (configuration, secrets and data are kept)"
    local u all=(local-rag-api.service local-rag-mcp.service local-rag-index.timer local-rag-index.service
                 local-rag-backup.timer local-rag-backup.service)
    if systemd_usable; then
        for u in "${all[@]}"; do
            if [[ -f "$UNIT_DIR/$u" ]]; then run "${SYSTEMCTL[@]}" disable --now "$u" || true; fi
        done
    fi
    for u in "${all[@]}"; do
        if [[ -f "$UNIT_DIR/$u" ]]; then run rm -f "$UNIT_DIR/$u"; else log_skip "$u absent"; fi
    done
    if systemd_usable; then run "${SYSTEMCTL[@]}" daemon-reload || true; fi
    if [[ -d "$VENV" ]]; then run rm -rf "$VENV"; else log_skip "venv absent"; fi
    if [[ -e "$PREFIX/bin/local-rag-backup" ]]; then run rm -f "$PREFIX/bin/local-rag-backup"; fi
    if [[ "$MODE" == system && -d "$PREFIX" ]]; then
        if (( APPLY )); then rmdir "$PREFIX/bin" "$PREFIX" 2>/dev/null || log_warn "$PREFIX not empty, left in place"; else note "rmdir $PREFIX/bin $PREFIX (if empty)"; fi
    fi
    log_info "Kept: $CONF_DIR (configuration, secrets) and $DATA_DIR (index, backups)"
}

confirm_purge() {
    (( APPLY )) || return 0
    (( REALLY_PURGE )) && return 0
    if [[ ! -t 0 ]]; then
        die 5 "--purge without a terminal requires --yes-really-purge"
    fi
    printf '%sPURGE deletes %s, %s (index and backups)%s%s.%s\n' "$C_WARN" "$CONF_DIR" "$DATA_DIR" \
        "$([[ "$MODE" == system ]] && printf ' and the %s account' "$SERVICE_USER")" "" "$C_OFF"
    printf 'Type "purge local-rag" to confirm: '
    local answer=""
    IFS= read -r answer || true
    [[ "$answer" == "purge local-rag" ]] || die 5 "purge not confirmed, nothing deleted"
}

step_purge() {
    confirm_purge
    step_uninstall
    log_info "Purge: configuration, secrets, data"
    local d
    for d in "$CONF_DIR" "$DATA_DIR"; do
        if [[ -e "$d" ]]; then run rm -rf "$d"; else log_skip "$d absent"; fi
    done
    if [[ "$MODE" == user && -d "$PREFIX" && "$PREFIX" != "$DATA_DIR" ]]; then run rm -rf "$PREFIX"; fi
    if [[ "$MODE" == system ]]; then
        if getent passwd "$SERVICE_USER" >/dev/null 2>&1; then run userdel "$SERVICE_USER"; else log_skip "user $SERVICE_USER absent"; fi
        if getent group "$SERVICE_USER" >/dev/null 2>&1; then run groupdel "$SERVICE_USER"; fi
    fi
}

llm_help() {
    cat <<'EOF'
LLM servers are NOT installed by this script, and it never runs "curl | sh".
Official instructions (checked 2026-12-18); read any install script before running it.

Ollama  (listens on 127.0.0.1:11434)  https://docs.ollama.com/linux
  - Install script published by Ollama: https://ollama.com/install.sh
    (download it, read it, then run it; this installer does not run it).
  - Manual install: download https://ollama.com/download/ollama-linux-amd64.tar.zst,
    extract it into /usr ("tar x -C /usr" as root), create an "ollama" system user
    and a systemd unit running "ollama serve", as described on the page above.

llama.cpp  (llama-server; local-rag convention: 127.0.0.1:9931, reranker 127.0.0.1:9932)
  - https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md
    Homebrew: brew install llama.cpp
    Nix:      nix profile install nixpkgs#llama-cpp
    conda-forge: conda install -c conda-forge llama.cpp
  - Build from source (CUDA, Vulkan, CPU): https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
  - Prebuilt binaries: https://github.com/ggml-org/llama.cpp/releases

vLLM  (OpenAI-compatible server, 127.0.0.1:8000; Python 3.11 to 3.14, NVIDIA GPU)
  - https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html
    in a dedicated virtual environment (not the local-rag one):
      uv pip install vllm --torch-backend=auto
      vllm download-kernels

Then set [llm] base_url and model in config.toml and check with: local-rag doctor
EOF
}

summary() {
    printf '\n'
    if (( APPLY )); then
        log_ok "done ($ACTION, $MODE mode)"
    else
        log_info "Dry run: nothing was changed. Run again with --yes to apply this plan."
    fi
    if [[ "$ACTION" == install ]]; then
        cat <<EOF

Next steps:
  - edit $CONFIG_FILE (collections, LLM server), then:
      $VENV/bin/local-rag doctor
  - secrets are in $SECRETS_FILE (0600); read a token with:
      $([[ "$MODE" == system ]] && printf 'sudo ')grep LOCAL_RAG_API_TOKEN $SECRETS_FILE
  - first indexing: ${SYSTEMCTL[*]} start local-rag-index.service
  - logs: journalctl $([[ "$MODE" == user ]] && printf -- '--user ')-t local-rag-api -t local-rag-mcp -t local-rag-index
  - LLM server instructions: $SCRIPT_NAME --llm-help
EOF
    fi
}

main() {
    parse_args "$@"
    if [[ "$ACTION" == llm-help ]]; then llm_help; exit 0; fi
    detect_distro
    set_layout
    log_info "local-rag installer: action=$ACTION mode=$MODE distribution=\"$DISTRO_NAME\" (family $FAMILY)"
    (( APPLY )) || log_info "DRY RUN: the plan is printed, nothing is changed (add --yes to apply)"
    if [[ "$MODE" == system && $EUID -ne 0 ]]; then
        if (( APPLY )); then die 4 "--system requires root (run with sudo)"; fi
        log_warn "not root: applying this plan will require root"
    fi
    if [[ "$MODE" == user && $EUID -eq 0 ]]; then die 4 "--user must not run as root; use --system"; fi
    if [[ "$FAMILY" == unknown ]]; then
        log_warn "unrecognized distribution ($DISTRO_ID): supported families are Debian/Ubuntu, Fedora/RHEL/Rocky/Alma, openSUSE, Arch"
    fi
    case "$ACTION" in
        install)
            step_python
            step_account
            step_dirs
            step_venv
            step_package
            step_config
            step_secrets
            step_grammars
            step_units ;;
        uninstall) step_uninstall ;;
        purge) step_purge ;;
    esac
    summary
}

main "$@"
