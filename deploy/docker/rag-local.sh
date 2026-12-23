#!/usr/bin/env bash
# Local test stack of the Local RAG Platform with Docker Compose: natural-language search on
# your own documents and source code, everything on this machine.
#
#   deploy/docker/rag-local.sh up   [--docs DIR] [--code DIR] [--source [NAME=]DIR]... [--no-source]
#                                   [--llamacpp | --host-llm | --local-ai] [--subnet CIDR] [--no-build]
#   deploy/docker/rag-local.sh test [--ask]        # end-to-end check: indexing, search, (answer)
#   deploy/docker/rag-local.sh search "question" [docs|code]
#   deploy/docker/rag-local.sh ask    "question" [docs|code]
#   deploy/docker/rag-local.sh status | logs | down | purge
#
# Defaults: --docs = docs/chapters and --code = src of this repository (a self-test corpus).
# --source (repeatable) makes a directory visible, read-only, at /sources/NAME (default: its base
# name) so that it can be added in the admin UI (Sources > Add source > Browse). The list replaces
# the previous one and is remembered by the next "up"; --no-source empties it.
# --host-llm reuses the Ollama server already running on the host (no model download);
# otherwise an Ollama container is started and pulls LLM_MODEL and EMBED_MODEL once.
# --llamacpp replaces Ollama with three llama-server containers tuned for RAG
# (compose.llamacpp.yaml): granite-4.0-micro for answers, bge-m3 embeddings and the
# bge-reranker-v2-m3 cross-encoder (reranking enabled), with their own index volume.
# --local-ai starts no LLM: the local-ai project serves the models, from its containers
# (compose.local-ai.yaml; network LOCAL_AI_NETWORK, default local-ai-dev_default) or, with
# --local-ai-url URL [--local-ai-key-file FILE], from its install on this host
# (compose.local-ai-host.yaml). local-ai itself is never started, stopped or changed.
#
# Runtime directory: RAG_RUNTIME (default ~/.local/state/local-rag-compose) holds the container
# configuration, a copy of the tokens and, for sources on a FUSE mount (sshfs...), a copy of the
# sources refreshed at every "up": the Docker daemon (root) cannot read such mounts. Edits made
# afterwards on a FUSE source are seen after the next "up"; local sources are watched live.
# Network: when the Docker daemon has no free address pool (default-address-pools exhausted),
# a free 10.89.N.0/24 subnet is chosen automatically (compose.subnet.yaml), or use --subnet.
# Tokens are never printed except by "token".
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
runtime="${RAG_RUNTIME:-${XDG_STATE_HOME:-$HOME/.local/state}/local-rag-compose}"
port="${RAG_PORT:-8780}"
state="$runtime/stack.env"
sources_list="$runtime/sources.list"             # NAME<TAB>DIR, one --source per line
staged_names="$runtime/sources.staged"           # names given a mount point or a copy, written before it exists
sources_yaml="$runtime/compose.sources.yaml"     # generated from it

die()  { echo "rag-local: $*" >&2; exit 1; }
info() { echo "==> $*"; }

is_fuse() {   # true when DIR sits on a FUSE file system (unreadable by the Docker daemon)
  local fs
  fs="$(findmnt -n -o FSTYPE -T "$1" 2>/dev/null || true)"
  [[ "$fs" == fuse* ]]
}

compose() {
  [[ -r "$state" ]] || die "stack not prepared: run '$0 up' first"
  set -a
  # shellcheck source=/dev/null
  source "$state"
  set +a
  local files=(-f "$root/compose.yaml" -f "$here/compose.local.yaml")
  [[ "${RAG_HOST_LLM:-0}" == 1 ]] && files+=(-f "$here/compose.host-llm.yaml")
  [[ "${RAG_ENGINE:-ollama}" == llamacpp ]] && files+=(-f "$here/compose.llamacpp.yaml")
  [[ "${RAG_ENGINE:-ollama}" == local-ai ]] && files+=(-f "$here/compose.local-ai.yaml")
  [[ "${RAG_ENGINE:-ollama}" == local-ai-host ]] && files+=(-f "$here/compose.local-ai-host.yaml")
  [[ -n "${RAG_SUBNET:-}" ]] && files+=(-f "$here/compose.subnet.yaml")
  [[ -s "$sources_yaml" ]] && files+=(-f "$sources_yaml")
  docker compose --project-directory "$root" "${files[@]}" "$@"
}

stage_source() {   # stage_source NAME DIR -> echo the directory to bind at /sources/NAME
  local name="$1" dir="$2" dest="$runtime/sources/$1" rc=0
  [[ -d "$dir" ]] || die "$name directory not found: $dir"
  mkdir -p "$dest"
  if is_fuse "$dir"; then
    info "Copying $name sources from $dir (FUSE mount, not readable by Docker) into $dest" >&2
    # Keys, histories and assistant credentials are never copied.
    rsync -a --delete --delete-excluded --exclude .ssh --exclude .gnupg --exclude '.*_history' \
      --exclude '.claude.json*' --exclude .claude --exclude .git-credentials --exclude .netrc --exclude .git --exclude node_modules --exclude __pycache__ --exclude '*.pyc' \
      --exclude .venv --exclude 'build*/' --exclude dist "$dir"/ "$dest"/ || rc=$?
    case "$rc" in   # 23, 24: some files unreadable or gone meanwhile, the rest is copied
      0) ;;
      23|24) info "Warning: some files of $dir could not be copied" >&2 ;;
      *) die "copy of $dir failed or was interrupted (rsync exit $rc)" ;;
    esac
    chmod -R a+rX "$dest"
    echo "$dest"
  else
    (cd "$dir" && pwd)
  fi
}

parse_source() {   # parse_source [NAME=]DIR -> echo NAME<TAB>DIR, checked
  local arg="$1" name="" dir home
  if [[ "$arg" =~ ^([a-z0-9][a-z0-9_-]*)=(.*)$ ]]; then name="${BASH_REMATCH[1]}"; arg="${BASH_REMATCH[2]}"; fi
  # shellcheck disable=SC2088  # the shell does not expand ~ after NAME=
  [[ "$arg" == "~/"* ]] && arg="$HOME/${arg#"~/"}"
  dir="$(cd "$arg" 2>/dev/null && pwd -P)" || die "--source: directory not found: $arg"
  home="$(cd "$HOME" && pwd -P)"
  [[ "$dir" == *[[:cntrl:]]* ]] && die "--source: control character in the path"
  [[ "$dir" == / || "$home/" == "$dir/"* ]] \
    && die "--source $dir would expose the whole home directory (keys, passwords): choose directories inside it"
  [[ -e "$dir/.ssh" || -e "$dir/.gnupg" ]] \
    && die "--source $dir holds private keys (.ssh or .gnupg), it looks like a home directory: choose directories inside it"
  case "$dir/" in
    "$home"/.ssh/* | "$home"/.gnupg/* | "$home"/.config/* | "$home"/.local/* | /etc/* | /root/* | /proc/* | /sys/* | /dev/* | /run/* | /boot/*)
      die "--source: refused, private or system directory: $dir" ;;
  esac
  if [[ -z "$name" ]]; then
    name="$(basename "$dir" | tr '[:upper:]' '[:lower:]' | LC_ALL=C sed 's/[^a-z0-9_-]\{1,\}/-/g; s/^[-_]*//; s/-*$//')"
    [[ -n "$name" ]] || die "--source: no usable name for $dir, use NAME=DIR"
  fi
  printf '%s\t%s\n' "$name" "$dir"
}

check_source_names() {   # names on stdin must be unique and differ from docs and code
  local dup
  dup="$({ printf 'docs\ncode\n'; cut -f1; } | sort | uniq -d | head -1)"
  [[ -z "$dup" ]] || die "--source: the name '$dup' is already used, choose another one with NAME=DIR"
}

api() {   # api METHOD PATH [JSON] -- authenticated call to the API, JSON on stdout
  local tok
  tok="$(cat "$runtime/secrets/api.token")"
  curl -fsS --max-time "${RAG_TIMEOUT:-600}" -X "$1" "http://127.0.0.1:$port$2" \
    -H "Authorization: Bearer $tok" -H 'Content-Type: application/json' ${3:+--data "$3"}
}

pick_subnet() {   # echo a subnet for the compose network, or nothing when the daemon pools work
  local probe="local-rag-probe-$$" out n used
  if out="$(docker network create "$probe" 2>&1)"; then
    docker network rm "$probe" >/dev/null
    return 0
  fi
  [[ "$out" == *"address pool"* ]] || die "docker network create failed: $out"
  # shellcheck disable=SC2046  # one argument per network id
  used="$(ip route 2>/dev/null; docker network inspect $(docker network ls -q) \
          --format '{{range .IPAM.Config}}{{.Subnet}} {{end}}' 2>/dev/null)"
  for n in $(seq 89 250); do
    [[ "$used" == *"10.89.$n."* || "$used" == *"10.$n.0."* ]] && continue
    echo "10.89.$n.0/24"; return 0
  done
  die "no free 10.89.N.0/24 subnet: pass --subnet CIDR"
}

check_local_ai() {   # the containers of local-ai run and hold both models (nothing is changed there)
  local net="${LOCAL_AI_NETWORK:-local-ai-dev_default}" llm="${LLM_MODEL:-qwen3:4b-instruct}"
  local embed="${EMBED_MODEL:-bge-m3}" dir cid models m missing=()
  [[ -n "${LLM_URL:-}" && -n "${EMBED_URL:-}" ]] && return 0   # custom servers: not checked
  dir="$(cd "${LOCAL_AI_DIR:-$root/../local-ai}" 2>/dev/null && pwd)" || dir="<local-ai directory>"
  cid="$(docker ps -q --filter "network=$net" --filter label=com.docker.compose.service=ollama | head -1)"
  [[ -n "$cid" ]] || die "--local-ai: no running Ollama service of local-ai on the network $net. Start it with:
  (cd $dir && LOCAL_AI_DEV_UPSTREAM=http://ollama:11434 docker compose --profile ollama up --build -d)"
  models="$(docker exec "$cid" ollama list | awk 'NR > 1 {print $1}')" || die "--local-ai: Ollama does not answer"
  for m in "$llm" "$embed"; do
    grep -qxF -e "$m" -e "$m:latest" <<<"$models" || missing+=("docker exec $cid ollama pull $m")
  done
  [[ ${#missing[@]} -eq 0 ]] || die "--local-ai: missing models (or choose others with LLM_MODEL / EMBED_MODEL). Run:
$(printf '  %s\n' "${missing[@]}")"
  docker exec "$cid" sh -c '[ -n "$OLLAMA_CONTEXT_LENGTH" ]' \
    || info "Warning: OLLAMA_CONTEXT_LENGTH is not set in local-ai's Ollama: long RAG prompts may be truncated (8192 expected)"
}

json_str() { python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$1"; }

cmd_up() {
  local docs="$root/docs/chapters" code="$root/src" host_llm=0 engine=ollama build=(--build) subnet=""
  local sources=() no_source=0 line local_ai=0 local_ai_url="" local_ai_key=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --docs) docs="${2:?--docs DIR}"; shift 2 ;;
      --code) code="${2:?--code DIR}"; shift 2 ;;
      --source) line="$(parse_source "${2:?--source DIR}")"; sources+=("$line"); shift 2 ;;
      --no-source) no_source=1; shift ;;
      --host-llm) host_llm=1; shift ;;
      --llamacpp) engine=llamacpp; shift ;;
      --local-ai) local_ai=1; shift ;;
      --local-ai-url) local_ai=1; local_ai_url="${2:?--local-ai-url URL}"; shift 2 ;;
      --local-ai-key-file) local_ai_key="${2:?--local-ai-key-file FILE}"; shift 2 ;;
      --no-build) build=(); shift ;;
      --subnet) subnet="${2:?--subnet CIDR}"; shift 2 ;;
      *) die "unknown option: $1" ;;
    esac
  done
  [[ "$host_llm" == 1 && "$engine" == llamacpp ]] && die "--host-llm and --llamacpp are exclusive"
  if [[ "$local_ai" == 1 ]]; then
    [[ "$host_llm" == 1 || "$engine" == llamacpp ]] && die "--local-ai, --host-llm and --llamacpp are exclusive"
    engine=local-ai
    if [[ -n "$local_ai_url" ]]; then
      engine=local-ai-host
      LLM_URL="${local_ai_url%/}" EMBED_URL="${EMBED_URL:-${local_ai_url%/}}"
    fi
  fi
  [[ "$local_ai" == 1 && -n "$subnet" ]] && die "--subnet does not apply to --local-ai (no network is created)"
  [[ -n "$local_ai_key" && "$engine" != local-ai-host ]] && die "--local-ai-key-file needs --local-ai-url"
  [[ -z "$local_ai_key" || -r "$local_ai_key" ]] || die "--local-ai-key-file: not readable: $local_ai_key"
  [[ "$no_source" == 1 && ${#sources[@]} -gt 0 ]] && die "--source and --no-source are exclusive"
  if [[ ${#sources[@]} -gt 0 ]]; then
    printf '%s\n' "${sources[@]}" | check_source_names
  elif [[ "$no_source" == 0 && -s "$sources_list" ]]; then
    mapfile -t sources <"$sources_list"
    info "Reusing the --source directories of the previous start (--no-source to forget them)"
  fi
  for line in "${sources[@]}"; do   # also checked for remembered directories, before any change
    [[ -d "${line#*$'\t'}" ]] || die "--source directory not found: ${line#*$'\t'} (mount it, or change the list)"
  done
  command -v docker >/dev/null || die "docker is not installed"
  docker compose version >/dev/null 2>&1 || die "the Docker Compose v2 plugin is missing"
  command -v rsync >/dev/null || die "rsync is not installed"
  [[ "$engine" == local-ai ]] && check_local_ai   # before any change: the current stack keeps running
  if [[ "$engine" == local-ai-host ]]; then       # any HTTP answer will do, 401 included
    curl -sS --max-time 5 -o /dev/null "$LLM_URL/models" || die "--local-ai-url: no server at $LLM_URL"
  fi

  info "Runtime directory $runtime"
  mkdir -p "$runtime/sources" "$runtime/secrets"
  chmod 0755 "$runtime" "$runtime/sources"
  "$here/init-secrets.sh" >/dev/null
  install -m 0644 "$here"/secrets/*.token "$runtime/secrets/"   # container user 10001 reads them
  if [[ "$engine" == local-ai-host ]]; then   # empty file: no key
    tr -d '\r\n' <"${local_ai_key:-/dev/null}" >"$runtime/secrets/local-ai.key"
    chmod 0644 "$runtime/secrets/local-ai.key"
  fi
  chmod 0700 "$runtime/secrets"
  # Rewrite in place: a bind-mounted single file stays bound to its inode, so replacing the file
  # (install, mv) would leave a running container on the old configuration.
  local config_changed=0
  cmp -s "$here/config.local.toml" "$runtime/config.toml" 2>/dev/null || config_changed=1
  cat "$here/config.local.toml" >"$runtime/config.toml"
  chmod 0644 "$runtime/config.toml"

  local docs_dir code_dir
  docs_dir="$(stage_source docs "$docs")"
  code_dir="$(stage_source code "$code")"

  local name dir staged dropped=() yaml=""
  for line in "${sources[@]}"; do
    name="${line%%$'\t'*}" dir="${line#*$'\t'}"
    echo "$name" >>"$staged_names"   # before the copy: an interrupted one is removed by the next "up"
    staged="$(stage_source "$name" "$dir")"
    [[ -n "$(find "$staged" -maxdepth 0 -perm -005)" ]] \
      || info "Warning: $staged is not readable by other users, the container may not see its content"
    info "Source /sources/$name -> $dir (read-only)"
    yaml+="      - {type: bind, read_only: true, target: /sources/$name, source: $(json_str "${staged//\$/\$\$}")}"$'\n'
  done
  while read -r name; do   # names no longer used: their mount point or copy goes away below
    [[ $'\n'"$(printf '%s\n' "${sources[@]}")" == *$'\n'"$name"$'\t'* ]] || dropped+=("$name")
  done < <(cat "$staged_names" <(cut -f1 "$sources_list" 2>/dev/null) 2>/dev/null | sort -u)
  if [[ -n "$yaml" ]]; then
    printf '%s\n' "${sources[@]}" >"$sources_list"
    printf '# Generated by rag-local.sh from --source. Do not edit.\nservices:\n  local-rag:\n    volumes:\n%s' "$yaml" >"$sources_yaml"
  else
    rm -f "$sources_list" "$sources_yaml"
  fi

  if [[ "$host_llm" == 1 ]]; then
    curl -fsS --max-time 3 http://127.0.0.1:11434/api/tags >/dev/null \
      || die "--host-llm: no Ollama server on 127.0.0.1:11434"
  fi
  if [[ "$host_llm" == 0 && "$engine" != local-ai* && -z "$subnet" ]]; then
    subnet="$(pick_subnet)"
    if [[ -n "$subnet" ]]; then info "Docker address pools exhausted: using subnet $subnet"; fi
  fi
  rm -f "$state.prev"; [[ -r "$state" ]] && cp "$state" "$state.prev"
  {
    echo "RAG_RUNTIME=$runtime"
    [[ -n "$subnet" ]] && echo "RAG_SUBNET=$subnet"
    echo "RAG_DOCS_DIR=$docs_dir"
    echo "RAG_CODE_DIR=$code_dir"
    echo "RAG_HOST_LLM=$host_llm"
    echo "RAG_ENGINE=$engine"
    echo "RAG_PORT=$port"
    [[ "$docs" == "$root/docs/chapters" && "$code" == "$root/src" ]] && echo "RAG_SELF_TEST=1"
    [[ -n "${LLM_MODEL:-}" ]] && echo "LLM_MODEL=$LLM_MODEL"
    [[ -n "${EMBED_MODEL:-}" ]] && echo "EMBED_MODEL=$EMBED_MODEL"
    if [[ "$engine" == local-ai* ]]; then
      [[ -n "${LOCAL_AI_NETWORK:-}" ]] && echo "LOCAL_AI_NETWORK=$LOCAL_AI_NETWORK"
      [[ -n "${LLM_URL:-}" ]] && printf "LLM_URL=%q\n" "$LLM_URL"
      [[ -n "${EMBED_URL:-}" ]] && printf "EMBED_URL=%q\n" "$EMBED_URL"
    fi
    true
  } >"$state"

  # Switching engine: stop the previous stack (its containers would keep the old services).
  if [[ -r "$state.prev" ]] && ! cmp -s <(grep -E '^RAG_(ENGINE|HOST_LLM)=' "$state.prev") \
                                     <(grep -E '^RAG_(ENGINE|HOST_LLM)=' "$state"); then
    info "Inference engine changed: stopping the previous stack"
    cp "$state" "$state.new"; cp "$state.prev" "$state"
    compose down --remove-orphans || true
    mv "$state.new" "$state"
  fi
  rm -f "$state.prev"
  info "Starting the stack (engine: $engine, docs: $docs, code: $code)"
  [[ "$engine" == llamacpp ]] && info "First start: llama-server downloads ~3.2 GB of GGUF models (docker compose logs -f llm embed rerank)"
  compose up "${build[@]}" -d --remove-orphans
  for name in "${dropped[@]}"; do
    info "Source /sources/$name is no longer visible (remove it in the admin UI if it was indexed)"
    [[ -n "$name" ]] && rm -rf "${runtime:?}/sources/$name"   # copy made by this script, never the original
  done
  printf '%s\n' "${sources[@]%%$'\t'*}" | sed '/^$/d' >"$staged_names"
  if [[ "$config_changed" == 1 ]]; then   # local-rag reads its configuration at start only
    info "Configuration changed: recreating the local-rag container"
    compose up -d --no-deps --force-recreate local-rag
  fi
  info "Waiting for the API on http://127.0.0.1:$port"
  local i
  for i in $(seq 1 180); do
    curl -fsS --max-time 2 "http://127.0.0.1:$port/healthz" >/dev/null 2>&1 && break
    [[ $i -eq 180 ]] && { compose logs --tail 40 local-rag; die "API not up after 6 min"; }
    sleep 2
  done
  echo
  echo "Ready:  web chat http://127.0.0.1:$port/     admin http://127.0.0.1:$port/admin"
  echo "        admin token: $0 token admin"
  echo "Try:    $0 search \"where are the search results fused\" code"
  echo "        $0 ask \"how do I install the platform in a directory?\" docs"
  echo "        $0 test        # end-to-end check"
}

wait_embeddings() {   # embeddings are computed after indexing; vector search needs them
  local deadline=$((SECONDS + ${RAG_EMBED_TIMEOUT:-3600})) out missing
  while :; do
    out="$(compose exec -T local-rag local-rag status 2>/dev/null | grep -E 'vectors=' || true)"
    missing="$(grep -o 'missing=[0-9]*' <<<"$out" | awk -F= '{n += $2} END {print NR ? n : "?"}')"
    # Collections are indexed one after the other: wait until both are listed.
    if grep -q '^ *docs ' <<<"$out" && grep -q '^ *code ' <<<"$out" && [[ "$missing" == 0 ]]; then
      info "Embeddings complete"; return 0
    fi
    ((SECONDS < deadline)) || die "embeddings still missing after ${RAG_EMBED_TIMEOUT:-3600} s"
    echo "    embeddings pending: $(tr -s ' ' <<<"$out" | sed 's/^ //' | paste -sd';')"
    sleep 20
  done
}

cmd_test() {   # questions on this repository only when it is the indexed corpus
  compose ps --status running local-rag >/dev/null
  wait_embeddings
  local extra=()
  [[ "${RAG_SELF_TEST:-0}" == 1 ]] || extra=(--no-self-test)
  python3 -B "$here/smoke_test.py" --url "http://127.0.0.1:$port" \
    --token-file "$runtime/secrets/api.token" "${extra[@]}" "$@"
}

cmd_search() {
  local q="${1:?search \"question\" [collection]}" col="${2:-}"
  local body
  body="{\"query\": $(json_str "$q"), \"k\": 5${col:+, \"collections\": [\"$col\"]}}"
  api POST /api/v1/search "$body" | python3 -c '
import json, sys
for h in json.load(sys.stdin)["hits"]:
    score, col, cit = h["score"], h["collection"], h["citation"]
    print(f"{score:7.4f}  {col:5}  {cit}")
    print("         " + " ".join(h["snippet"].split())[:160])'
}

cmd_ask() {
  local q="${1:?ask \"question\" [collection]}" col="${2:-}"
  local body
  body="{\"question\": $(json_str "$q")${col:+, \"collections\": [\"$col\"]}}"
  api POST /api/v1/ask "$body" | python3 -c '
import json, sys
r = json.load(sys.stdin)
print(r.get("answer", "").strip()); print()
for s in r.get("sources", r.get("citations", [])):
    print("  -", s.get("citation", s) if isinstance(s, dict) else s)'
}

cmd_expect() {   # expect with-llm|without-llm: fail when the other variant is the one started
  [[ -r "$state" ]] || die "nothing to stop: no stack was started from $runtime"
  local engine actual=with-llm
  engine="$(sed -n 's/^RAG_ENGINE=//p' "$state")"
  [[ "$engine" == local-ai* ]] && actual=without-llm
  [[ "$actual" == "$1" ]] || die "the current stack was started $actual: use ./docker-down-$actual.sh"
}

cmd_purge() {
  local engine
  [[ -r "$state" ]] || die "stack not prepared: run '$0 up' first"
  engine="$(sed -n 's/^RAG_ENGINE=//p' "$state")"
  if [[ "$engine" == local-ai* ]]; then   # keep the volumes of the variants with an LLM
    compose down
    docker volume rm -f "${COMPOSE_PROJECT_NAME:-local-rag}_rag-data-local-ai" >/dev/null
    rm -rf "$runtime"
    echo "stack, index of the local-ai variant and $runtime removed (local-ai and other volumes untouched)"
  else
    compose down -v; rm -rf "$runtime"; echo "stack, volumes (index, models) and $runtime removed"
  fi
}

case "${1:-}" in
  up)     shift; cmd_up "$@" ;;
  test)   shift; cmd_test "$@" ;;
  search) shift; cmd_search "$@" ;;
  ask)    shift; cmd_ask "$@" ;;
  status) compose ps; api GET /api/v1/collections | python3 -m json.tool ;;
  logs)   shift; compose logs -f "${@:-local-rag}" ;;
  token)  cat "$runtime/secrets/${2:-admin}.token"; echo ;;
  down)   compose down ;;
  purge)  cmd_purge ;;
  expect) cmd_expect "${2:?with-llm|without-llm}" ;;
  *)      sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
