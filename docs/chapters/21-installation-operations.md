# Installation and Operations

This chapter explains how to install, run, update, back up and remove the platform on a GNU/Linux host. It covers the `install.sh` installer, the hardened systemd units, the Ansible roles, backups, the reverse proxy and the day-to-day procedures. Monitoring (metrics, alerts, dashboard and incident runbooks) is covered in the next chapter.

Every artifact described here lives in the repository: `install.sh` at the root, and the rest under `deploy/`. Locations, ports and secret names follow the interface contract (`docs/architecture/CONTRACTS.md`, sections 1, 2 and 4). The validation results quoted in this chapter come from runs made on 2026-12-18, listed in the section "Validation performed".

## Requirements

### Hardware

The platform itself (index, API, MCP server) is light. The language model dominates every hardware decision, and the chapter "Models and hardware sizing" gives the sizing method and `local-rag doctor`, which reports what the machine can serve.

*Table: Hardware guidance by role.*

| Component | CPU and RAM | Disk | GPU |
|---|---|---|---|
| Index, API, MCP | A few cores, under 1 GB of RAM for a medium corpus | SQLite index plus as many backups as `--keep` | None |
| Embeddings and reranker | Depends on the model | Model weights | Optional, faster with one |
| LLM server | See the chapter "Models and hardware sizing" | Model weights (several GB per model) | Recommended for interactive latency |

Plan the disk so that the index, its backups and the model weights do not fill the same volume unnoticed. The `HostDiskAlmostFull` and `HostDiskWillFillIn24h` alerts watch for this.

### Software

- A GNU/Linux distribution from the Debian/Ubuntu, Fedora/RHEL/Rocky/AlmaLinux, openSUSE or Arch families.
- Python 3.11 or later with the `venv` and `ensurepip` modules. The core uses the standard library only; the `server`, `mcp` and `code` extras add Starlette, uvicorn, the MCP SDK and tree-sitter (see `pyproject.toml`).
- For the `code` extra: on 2026-12-18, `tree-sitter-language-pack` 2.2.0 published Linux wheels for `manylinux_2_38` only, which need glibc 2.38 or later. On older systems (Debian 12, Rocky Linux 9, Ubuntu 22.04), pip falls back to a source build that needs a Rust and C toolchain; it failed in a Debian 12 container without a compiler. Leave out the `code` extra there: the chunker then falls back to Python `ast` and line windows.
- systemd for the services. Without systemd, the units are copied but not enabled.
- An OpenAI-compatible LLM server (Ollama, llama.cpp `llama-server` or vLLM). The installer does not install one: `./install.sh --llm-help` prints the official instructions.

*Table: Python packages per distribution, as used by install.sh and the Ansible role.*

| Distribution | Package(s) | Interpreter |
|---|---|---|
| Debian 12, Ubuntu 24.04 | `python3`, `python3-venv` | `/usr/bin/python3` |
| Ubuntu 22.04 | `python3.11`, `python3.11-venv` | `/usr/bin/python3.11` |
| RHEL, Rocky, AlmaLinux 9 | `python3.11`, `python3.11-pip` | `/usr/bin/python3.11` |
| Fedora | `python3` | `/usr/bin/python3` |
| openSUSE Leap 15 | `python311` | `/usr/bin/python3.11` |
| openSUSE Tumbleweed | `python3` | `/usr/bin/python3` |
| Arch Linux | `python` (installed with `pacman -Syu`) | `/usr/bin/python3` |

On Arch Linux, the installer runs `pacman -Syu --needed python` because Arch does not support partial upgrades. On RHEL-family 9 releases, `python3` is 3.9, so the versioned `python3.11` package is required.

## Layout

The layout is fixed by the interface contract. The same paths appear in the units, the installer, the Ansible role and the backup script.

*Table: File locations for system and user installs.*

| Item | System install | User install |
|---|---|---|
| Code and venv | `/opt/local-rag/.venv` | `~/.local/share/local-rag/.venv` |
| Backup script | `/opt/local-rag/bin/local-rag-backup` | `~/.local/share/local-rag/bin/local-rag-backup` |
| Configuration | `/etc/local-rag/config.toml` (0640 root:local-rag) | `~/.config/local-rag/config.toml` (0600) |
| Secrets | `/etc/local-rag/secrets.env` (0600 root:root) | `~/.config/local-rag/secrets.env` (0600) |
| Data | `/var/lib/local-rag/` (`index.db`, `backups/`, `grammars/`) | `~/.local/share/local-rag/` |
| Units | `/etc/systemd/system/` | `~/.config/systemd/user/` |
| Logs | journald (`local-rag-api`, `local-rag-mcp`, `local-rag-index`) | user journal |

```mermaid
flowchart LR
    subgraph Host["Host"]
        PROXY["Reverse proxy<br/>Caddy or nginx :443"]
        API["local-rag-api.service<br/>127.0.0.1:8780"]
        MCP["local-rag-mcp.service<br/>127.0.0.1:8765/mcp"]
        IDX["local-rag-index.timer<br/>daily reindexing"]
        BCK["local-rag-backup.timer<br/>daily backup"]
        DB[("/var/lib/local-rag/index.db")]
        CFG["/etc/local-rag<br/>config.toml and secrets.env"]
        LLM["LLM server<br/>Ollama, llama-server or vLLM"]
        PROM["Prometheus 127.0.0.1:9090"]
    end
    USER["Browser or client"] -->|"HTTPS"| PROXY
    PROXY --> API
    PROXY --> MCP
    API --> DB
    MCP --> DB
    IDX --> DB
    BCK -->|"SQLite online backup"| DB
    API --> LLM
    CFG -.->|"EnvironmentFile and LOCAL_RAG_CONFIG"| API
    PROM -->|"scrape /metrics on loopback"| API
```
*Figure: Deployment of a system install on one host.*

## The installer: install.sh

`install.sh` is a Bash script (`set -euo pipefail`) that checks clean with ShellCheck. Its rules:

- **Dry run by default.** Without `--yes`, it prints every step as `[plan] …` and changes nothing.
- **Idempotent.** A second run with the same options executes a single command, `pip install --upgrade`, which is a no-op when the version has not changed. It never overwrites an existing configuration or secret.
- **No `curl | sh`.** It downloads nothing except Python packages through pip (none at all in offline mode). LLM servers are not installed.
- **Secrets are never shown.** They are generated with `secrets.token_urlsafe(32)` from the Python standard library and written to `secrets.env` with mode 0600. Missing variables are appended, existing ones are kept.

```mermaid
flowchart TD
    A["Parse options"] --> B["Detect distribution<br/>/etc/os-release"]
    B --> C{"Python 3.11+ with venv?"}
    C -->|"no, --system"| D["Plan: install the distribution package"]
    C -->|"no, --user"| E["Exit 3 with the package to install"]
    C -->|"yes"| F["Service account, directories"]
    D --> F
    F --> G["venv and pip install<br/>local tree or wheelhouse"]
    G --> H["config.toml if absent"]
    H --> I["secrets.env: generate missing values"]
    I --> J{"--with-grammars?"}
    J -->|"yes"| K["local-rag grammars download"]
    J -->|"no"| L["systemd units"]
    K --> L
    L --> M{"--yes?"}
    M -->|"no"| N["Print plan, change nothing"]
    M -->|"yes"| O["Apply each step and log it"]
```
*Figure: Steps of install.sh. Every step checks the current state first, which makes the script idempotent.*

### Options

*Table: install.sh options.*

| Option | Effect |
|---|---|
| `--system` | System install (root): contract paths, `local-rag` account without a login shell, system units |
| `--user` | User install: XDG paths, `systemctl --user` units; refused as root |
| `--yes` | Apply the plan (default: dry run) |
| `--extras LIST` | `mcp`, `server`, `code`, `all` (default `server,mcp`) |
| `--wheelhouse DIR` | Offline: `pip install --no-index --find-links DIR` |
| `--with-grammars LIST` | Opt-in download of tree-sitter grammars (needs `code` and GitHub access) |
| `--no-services` | Do not install or enable units |
| `--uninstall` | Remove code, venv and units; keep configuration, secrets and data |
| `--purge` | Also delete configuration, secrets, data and the account (typed confirmation) |
| `--yes-really-purge` | Confirm `--purge` without a terminal |
| `--llm-help` | Print the official Ollama, llama.cpp and vLLM instructions |

*Table: install.sh exit codes.*

| Code | Meaning |
|---|---|
| 0 | Success, or plan printed |
| 1 | A command failed |
| 2 | Usage error |
| 3 | Unsupported distribution or no Python 3.11+ |
| 4 | Root required (`--system --yes`) or forbidden (`--user`) |
| 5 | Purge not confirmed |
| 6 | `pip install` failed |
| 7 | systemd step failed |

### System install

```bash
./install.sh --system                         # read the plan
sudo ./install.sh --system --yes --extras server,mcp
sudoedit /etc/local-rag/config.toml           # collections, LLM endpoint
sudo -u local-rag env LOCAL_RAG_CONFIG=/etc/local-rag/config.toml /opt/local-rag/.venv/bin/local-rag doctor
sudo systemctl start local-rag-index.service  # first indexing
```

The installer enables `local-rag-api.service` (with the `server` extra), `local-rag-mcp.service` (with `mcp`), and the `local-rag-index.timer` and `local-rag-backup.timer` timers. When the units change on a later run, it reloads systemd and restarts the active services.

### User install

```bash
./install.sh --user --yes --extras server
loginctl enable-linger "$USER"                # as root, to keep services after logout
systemctl --user status local-rag-api
```

The user units use `%h` (home directory) and `%E` (`$XDG_CONFIG_HOME`). systemd has no specifier for `$XDG_DATA_HOME`, so a non-default value needs a drop-in; the installer warns about it.

### Offline install

On a connected machine of the **same distribution and Python version**, build a wheelhouse that contains the package and every dependency, then copy it:

```bash
python3 -m pip wheel --wheel-dir wheelhouse/ ".[server,mcp]"
# on the offline host:
sudo ./install.sh --system --yes --extras server,mcp --wheelhouse /path/to/wheelhouse
```

Wheels with compiled code (tree-sitter, for example) depend on the Python version and the architecture, which is why the wheelhouse must be built on a matching system.

### Tree-sitter grammars

Grammars are never downloaded at run time (`[retrieval] code_grammar_download = false`). The `--with-grammars python,c` option (or the Ansible variable `local_rag_grammars`) runs `local-rag grammars download` once, as the service account, into `/var/lib/local-rag/grammars`. It is the only step that contacts GitHub, and it never runs by default.

### LLM server

The installer only prints the official instructions (`--llm-help`). As checked on 2026-12-18:

- **Ollama**: the [Linux documentation](https://docs.ollama.com/linux) offers an install script and a manual install from a `.tar.zst` archive, plus a systemd unit to create. Read any script before running it.
- **llama.cpp**: the [install guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md) lists Homebrew, Nix and conda-forge packages; [build.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) covers source builds; prebuilt binaries are on the releases page.
- **vLLM**: the [GPU installation page](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) recommends `uv pip install vllm --torch-backend=auto` followed by `vllm download-kernels`, for Python 3.11 to 3.14. Use a dedicated virtual environment, not the local-rag one.

## Configuration and secrets

`deploy/config/config.example.toml` documents every key of the schema in `src/local_rag/config.py` (`DEFAULTS`). The test `tests/unit/test_deploy_config.py` loads it with `load_config` and checks that each default key appears with the same type, that no unknown key is present, and that no secret value is written in it.

Rules:

- **No secret in the TOML file.** A `*_env` key holds the name of the variable that carries the secret. The values are in `secrets.env`, which systemd reads with `EnvironmentFile=`.
- `deploy/config/secrets.env.example` lists the names only: `LOCAL_RAG_API_TOKEN`, `LOCAL_RAG_ADMIN_TOKEN`, `LOCAL_RAG_MCP_TOKEN`, plus the optional model server keys.
- **Service account and ACL.** When `security.users` is not empty, declare `[security.users.local-rag]` with `admin = true`. The timer runs `local-rag index --all` as that account, which otherwise exits with code 5 (access denied). The Ansible template adds this entry automatically.
- **Behind a reverse proxy**, add the public origin (for example `https://rag.example.org`) to `[api] allowed_origins`: the API rejects other `Host` headers (HTTP 421) and `Origin` values (HTTP 403), as described in the chapter "HTTP API, webchat and admin UI".

To read a token, for example to configure a client: `sudo grep LOCAL_RAG_API_TOKEN /etc/local-rag/secrets.env`. To rotate one, delete its line and rerun the installer (it appends a new value), then restart the services.

## systemd units and hardening

`deploy/systemd/system/` holds the system units, and `deploy/systemd/user/` holds the user variants with the same names.

*Table: systemd units.*

| Unit | Type | Command |
|---|---|---|
| `local-rag-api.service` | `exec` | `local-rag serve` |
| `local-rag-mcp.service` | `exec` | `local-rag mcp --transport streamable-http --host 127.0.0.1 --port 8765` |
| `local-rag-index.service` | `oneshot` | `local-rag index --all` (`Nice=10`, idle I/O) |
| `local-rag-index.timer` | timer | daily at 02:30, `RandomizedDelaySec=30m`, `Persistent=true` |
| `local-rag-backup.service` | `oneshot` | `local-rag-backup backup --keep 7` |
| `local-rag-backup.timer` | timer | daily at 04:00, `RandomizedDelaySec=15m` |

The services run as `local-rag:local-rag` with `LOCAL_RAG_CONFIG=/etc/local-rag/config.toml`, `EnvironmentFile=/etc/local-rag/secrets.env` and a fixed `SyslogIdentifier`. Hardening, per `systemd.exec(5)`:

- **File system**: `ProtectSystem=strict` with `ReadWritePaths=/var/lib/local-rag` (the only writable tree), `ProtectHome=yes`, `PrivateTmp=yes`, `PrivateDevices=yes`, `UMask=0027`.
- **Privileges**: `NoNewPrivileges=yes`, empty `CapabilityBoundingSet=` and `AmbientCapabilities=`, `PrivateUsers=yes`, `RestrictSUIDSGID=yes`, `RemoveIPC=yes`.
- **Kernel**: `ProtectKernelTunables`, `ProtectKernelModules`, `ProtectKernelLogs`, `ProtectControlGroups`, `ProtectClock`, `ProtectHostname`, `ProtectProc=invisible`, `ProcSubset=pid`.
- **System calls and network**: `SystemCallFilter=@system-service` minus `@privileged @resources`, `SystemCallArchitectures=native`, `RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6`, `RestrictNamespaces=yes`, `RestrictRealtime=yes`, `LockPersonality=yes`, `MemoryDenyWriteExecute=yes`.

`MemoryDenyWriteExecute=yes` forbids writable and executable memory. The API and MCP processes do not need it. If an extension that generates code at run time is ever loaded in-process, remove the option with a drop-in rather than editing the unit.

### Reading sources outside /srv

With `ProtectSystem=strict`, `/srv` and `/opt` stay readable, while `/home` is hidden. The drop-in `deploy/systemd/dropins/10-read-sources.conf` replaces `/home` with an empty tmpfs (`ProtectHome=tmpfs`) and mounts only the required subtree read-only (`BindReadOnlyPaths=`). The account also needs Unix read permission, granted for example with `setfacl -R -m g:local-rag:rX` on the tree and `setfacl -m g:local-rag:x` on each parent directory. Install the drop-in for the index service, and for the API and MCP services, which read the quoted lines.

### Exposure score

`systemd-analyze security --offline=true` scores the unit files without installing them. The host used for this work runs systemd 249, which predates `--offline`, so the measurement ran in containers.

*Table: systemd-analyze security exposure level (lower is better), measured on 2026-12-18.*

| Unit | Debian 12, systemd 252 | Fedora 43, systemd 258 |
|---|---|---|
| `local-rag-api.service` | 1.2 OK | 1.1 OK |
| `local-rag-mcp.service` | 1.2 OK | 1.1 OK |
| `local-rag-index.service` | 1.3 OK | 1.1 OK |
| `local-rag-backup.service` | 1.2 OK | 1.1 OK |

The offline score only reads the unit file; a running unit can be measured with `systemd-analyze security local-rag-api.service`.

## Deployment with Ansible

`deploy/ansible/` contains `site.yml`, an example inventory (`inventory/hosts.example.yml`), a `local_rag` role and an optional `local_rag_monitoring` role. Each role documents its variables in `defaults/main.yml` and validates them with `meta/argument_specs.yml`.

```bash
cd deploy/ansible
python3 -m pip wheel --no-deps -w ../../dist ../..        # wheel built from the repository
cp inventory/hosts.example.yml inventory/hosts.yml        # adapt hosts and variables
ansible-playbook -i inventory/hosts.yml site.yml --check --diff
ansible-playbook -i inventory/hosts.yml site.yml
```

The `local_rag` role:

- installs Python and `acl` with the per-family package list in `vars/` (Debian, Ubuntu 22.04, RedHat, Fedora, openSUSE Leap 15, openSUSE, Arch);
- creates the account and directories, then the venv;
- installs the wheel given by `local_rag_package_wheel` (pinned to the version in its file name), or every package from `local_rag_wheelhouse` with `--no-index`;
- renders `config.toml` from `templates/config.toml.j2` and validates it with `load_config` before replacing the file (`validate:`); the previous version is kept (`backup: true`);
- writes `secrets.env` from `local_rag_secrets` (ansible-vault) with `no_log: true`, or generates it on the host once when the variable is empty;
- downloads the grammars listed in `local_rag_grammars` (opt-in) and only the missing ones;
- installs the units and, unless `local_rag_manage_services: false`, reloads systemd and enables them. Handlers restart the API and MCP services when the package, configuration, secrets or units change.

### Secrets with ansible-vault

`group_vars/local_rag/vault.yml.example` shows the structure. Each value must be at least 32 characters long; the role refuses shorter ones (the example placeholders are refused on purpose).

```bash
cp group_vars/local_rag/vault.yml.example group_vars/local_rag/vault.yml
python3 -c 'import secrets; print(secrets.token_urlsafe(32))'   # once per variable
ansible-vault encrypt group_vars/local_rag/vault.yml
ansible-playbook -i inventory/hosts.yml site.yml --ask-vault-pass
```

### Monitoring role

`local_rag_monitoring` installs Prometheus and node_exporter from the distribution packages where their names were verified (Debian and Ubuntu: `prometheus`, `prometheus-node-exporter`; Arch: the same names; Fedora: `golang-github-prometheus`, `node-exporter`). It deploys `deploy/monitoring/prometheus.yml` and the rules, validated with `promtool` when it is installed, and restricts Prometheus to `127.0.0.1:9090` on Debian and Arch. No verified package exists for RHEL-family and openSUSE hosts: install the upstream binaries, then set `local_rag_monitoring_manage_packages: false`. Grafana provisioning and the Alloy configuration are opt-in (`local_rag_monitoring_grafana`, `local_rag_monitoring_alloy`).

### Test in containers

`deploy/ansible/tests/run-docker-tests.sh` builds the wheel from the repository, starts Debian 12, Rocky Linux 9, openSUSE Leap 15.6 and Arch Linux containers, and drives them through the `community.docker.docker` connection with `local_rag_manage_services: false` (no systemd inside). It runs the playbook twice, checks that the second run reports `changed=0`, runs `--check --diff`, verifies the files on each host and checks that no vault secret appears in the output.

## Updates

1. Read the release notes and back up (`systemctl start local-rag-backup.service`).
2. Update the source tree (or build a new wheel or wheelhouse).
3. Run the installer again with the same options, or the playbook. `pip install --upgrade` installs the new version; the configuration and secrets are kept; changed units are reloaded and the services restarted.
4. Compare your `config.toml` with the new `config.example.toml`: new keys get their default value until you set them.
5. Check `journalctl -u local-rag-api -b` and the dashboard.

## Backup and restore

`deploy/backup/local-rag-backup` (Python standard library only) uses `sqlite3.Connection.backup`, the SQLite online backup API, which produces a consistent copy while the services keep writing (WAL mode included). Each backup:

1. is written to a temporary file, then switched to the `DELETE` journal mode so that it is self-contained;
2. is checked with `PRAGMA integrity_check`, and is kept only when the result is `ok`;
3. gets a `.sha256` file, then is renamed atomically to `index-YYYYMMDDTHHMMSSZ.db`;
4. triggers rotation: only the `--keep` most recent backups are kept (7 by default).

```bash
sudo -u local-rag /opt/local-rag/.venv/bin/python /opt/local-rag/bin/local-rag-backup list --db /var/lib/local-rag/index.db
sudo -u local-rag /opt/local-rag/.venv/bin/python /opt/local-rag/bin/local-rag-backup verify /var/lib/local-rag/backups/index-<date>.db
```

Copy the backups to another disk or host: a backup on the same volume does not survive a disk failure.

**Restore** requires the services to be stopped and an explicit confirmation:

```bash
sudo systemctl stop local-rag-api local-rag-mcp local-rag-index.timer local-rag-index.service
sudo -u local-rag /opt/local-rag/.venv/bin/python /opt/local-rag/bin/local-rag-backup restore \
    /var/lib/local-rag/backups/index-<date>.db --db /var/lib/local-rag/index.db   # type RESTORE
sudo systemctl start local-rag-api local-rag-mcp local-rag-index.timer
```

The script refuses to run while a `local-rag-api`, `local-rag-mcp` or `local-rag-index` unit is active (exit code 4), checks the backup (SHA-256 and `integrity_check`), keeps the current database as `index.db.pre-restore-<date>`, removes the stale `-wal` and `-shm` files and replaces the database atomically. Without a terminal, `--yes` is required (exit code 5 otherwise).

*Table: local-rag-backup exit codes.*

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Error (missing file, I/O, SQLite) |
| 2 | Usage error |
| 3 | Integrity check failed |
| 4 | Restore refused: a service is active |
| 5 | Restore not confirmed |

## Reverse proxy

The API and the MCP server listen on loopback; TLS is terminated by a reverse proxy. Two examples are provided: `deploy/proxy/caddy/Caddyfile` and `deploy/proxy/nginx/local-rag.conf`. Both:

- serve HTTPS (HTTP is redirected) with HSTS, `X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` and a `Content-Security-Policy` limited to `'self'`, which the webchat allows since it loads no external resource;
- stream without buffering on `/api/v1/ask`, `/v1/chat/completions` and `/mcp` (nginx: `proxy_buffering off`, 900 s read timeout; Caddy: `flush_interval -1`), and apply no compression to these server-sent events (SSE);
- **never expose `/metrics`** (HTTP 404). Proxied requests reach the API from 127.0.0.1; the API already treats requests that carry `X-Forwarded-For` as non-loopback, and the proxy rule is a second, independent safeguard;
- restrict `/admin` and `/api/v1/admin/` to an administration network (adapt the ranges).

The nginx example uses the `http2 on;` directive, available since nginx 1.25.1. Caddy obtains and renews certificates automatically; on an isolated network, use `tls internal` or files provided by the internal PKI.

## Uninstall

```bash
sudo ./install.sh --system --uninstall           # plan
sudo ./install.sh --system --uninstall --yes     # keeps /etc/local-rag and /var/lib/local-rag
sudo ./install.sh --system --purge --yes         # asks you to type "purge local-rag"
```

`--uninstall` stops and disables the units, removes them, the venv and the backup script. `--purge` then deletes the configuration, the secrets, the data (index and backups) and the account. Without a terminal, `--purge` requires `--yes-really-purge` and otherwise exits with code 5 without deleting anything.

## Troubleshooting

*Table: Common problems.*

| Symptom | Likely cause | Action |
|---|---|---|
| `install.sh` exits with 3 | No Python 3.11+ with `venv` | Install the package printed by the installer |
| `local-rag-api` restarts in a loop | Configuration error, port taken, missing token off loopback | `journalctl -u local-rag-api -b`, then `local-rag doctor` |
| Index service exits with 5 | `security.users` set without `local-rag` as admin | Add `[security.users.local-rag] admin = true` |
| Collection under `/home` is empty | `ProtectHome=yes` hides it | Install the read-sources drop-in and the ACL |
| HTTP 421 or 403 behind the proxy | Public origin not allowed | Add it to `[api] allowed_origins` |
| Streaming answers arrive all at once | Proxy buffering or compression | Use the provided proxy settings |
| `/metrics` reachable from outside | Custom proxy rule | Block the path at the proxy |
| User services stop at logout | No lingering | `loginctl enable-linger <user>` |
| `pip` fails offline | Wheelhouse built for another Python version | Rebuild on a matching system |

Useful commands: `systemctl list-timers 'local-rag-*'`, `systemctl status local-rag-index.service`, `journalctl -t local-rag-index --since yesterday`, `systemd-analyze security local-rag-api.service`.

## Validation performed

Runs made on 2026-12-18 for the artifacts of this chapter:

- `install.sh`: ShellCheck 0.11.0 reports no finding. The end-to-end scenario `tests/integration/deploy_install_scenario.sh` (driven by `tests/integration/test_deploy_install.py`) passed in Debian 12, Ubuntu 24.04, Rocky Linux 9, Fedora 43, openSUSE Leap 15.6 and Arch Linux containers: dry run without side effects, system install including the Python package, file modes, secrets absent from the output, a second run limited to the no-op `pip --upgrade`, a real backup and verification, uninstall that keeps the data, purge refused without confirmation then performed, and an unprivileged user install.
- systemd units: `systemd-analyze verify` passed for the system and user units in Debian 12 (systemd 252) and Fedora 43 (systemd 258) containers; the exposure scores are in the table above.
- Backup: `tests/unit/test_deploy_backup.py` checks a hot backup during concurrent writes, rotation, corruption detection, the confirmation requirement and a restore.
- Proxy: `nginx -t` (nginx 1.30.9) and `caddy validate` (Caddy 2.11.9) accept the examples.
- Offline mode: a wheelhouse of 29 wheels built in Debian 12, then `install.sh --wheelhouse` in a Debian 12 container started with `--network none`; the package and its `server` and `mcp` dependencies were installed.
- Ansible (ansible-core 2.17.14, ansible-lint 26.6.0): the `production` profile reports 0 failures and 0 warnings, and `ansible-playbook --syntax-check` passes. `run-docker-tests.sh` ran on Debian 12, Rocky Linux 9 (with vault-style secrets and a `security.users` table), openSUSE Leap 15.6 and Arch Linux (with the `code` extra and the opt-in `python` grammar, plus the monitoring role on Debian and Arch): the first run applied the changes, the second run and the `--check --diff` run reported `changed=0` on every host, and no secret appeared in the output.
