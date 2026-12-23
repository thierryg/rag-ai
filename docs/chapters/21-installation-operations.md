# Installation and Operations

This chapter explains how to install, run, update, back up and remove the platform on a GNU/Linux host. It covers the `install.sh` installer, the hardened systemd units, the Ansible roles, backups, the reverse proxy and the day-to-day procedures. Monitoring (metrics, alerts, dashboard and incident runbooks) is covered in the next chapter.

Every artifact described here lives in the repository: `install.sh` at the root, and the rest under `deploy/`. Locations, ports and secret names follow the interface contract (`docs/architecture/CONTRACTS.md`, sections 1, 2 and 4). The validation results quoted in this chapter come from runs made on 2026-12-18, listed in the section "Validation performed".

## Quick start: portable install in a directory

The portable mode installs the whole platform in one directory, without root and without systemd, and writes nothing outside that directory. It suits a workstation, a trial, or a removable disk; for a server, prefer the system install described below.

```bash
./install.sh --portable ~/rag --sources ~/projects/doc,~/notes          # plan only (dry run)
./install.sh --portable ~/rag --sources ~/projects/doc,~/notes --yes    # install
~/rag/bin/local-rag up                  # API, web chat, admin UI and file watcher, in the foreground
~/rag/bin/local-rag token admin         # prints the admin token (on purpose, with a warning)
```

Then open `http://127.0.0.1:8780/admin` and paste the token. `up --background` detaches the supervisor (PID file in `data/run/`, logs in `data/logs/`), `down` stops it, and `ps` lists its processes.

*Table: Content of a portable install directory.*

| Path | Content |
|---|---|
| `.venv/` | Virtual environment with the `server` and `mcp` extras, built from the source tree or a `--wheelhouse` |
| `config.toml` | Configuration with absolute paths under the directory (0600) |
| `secrets.env` | Generated API, admin and MCP tokens (0600), never printed by the installer, never overwritten |
| `data/` | Index, `sources.toml`, `watch-status.json`, backups, grammars |
| `bin/local-rag` | POSIX wrapper: loads `secrets.env`, sets `LOCAL_RAG_CONFIG`, runs the venv's `local-rag` |
| `README.txt`, `.local-rag-portable` | Three-line start guide, and the marker that identifies the directory |

Behavior:

- **Containment.** The package is built from a copy of the source tree under the directory, with `TMPDIR` pointing there and the pip cache disabled, so neither the home directory, `/tmp`, nor the source tree receive files. `tests/integration/test_deploy_portable.py` checks it with empty `HOME`, `XDG_*` and `TMPDIR` directories.
- **LLM and embeddings.** The configuration points to Ollama at `http://127.0.0.1:11434/v1`. Vector search (`embeddings.enabled`) is turned on with `bge-m3` only when the local Ollama already lists that model (`GET /api/tags`); otherwise it stays off with a comment explaining how to enable it. Nothing is downloaded.
- **Sources.** `--sources` registers each directory through the same validation as the admin UI; the collection name is derived from the directory name. More sources can be added later from the admin UI. The install directory itself is a denied source path, so `secrets.env` can never be indexed.
- **Idempotence.** A second run keeps the configuration, secrets and sources, and reinstalls the package from the current source tree.
- **Removal.** `--portable DIR --uninstall --yes` deletes the directory, index and secrets included, only if it carries the `.local-rag-portable` marker. The installer also refuses to install into a non-empty directory without that marker, and refuses `/`, top-level system directories and `$HOME` itself.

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
| Data | `/var/lib/local-rag/` (`index.db`, `sources.toml`, `watch-status.json`, `backups/`, `grammars/`) | `~/.local/share/local-rag/` |
| Units | `/etc/systemd/system/` | `~/.config/systemd/user/` |
| Logs | journald (`local-rag-api`, `local-rag-mcp`, `local-rag-index`, `local-rag-watch`) | user journal |

```mermaid
flowchart LR
    subgraph Host["Host"]
        PROXY["Reverse proxy<br/>Caddy or nginx :443"]
        API["local-rag-api.service<br/>127.0.0.1:8780"]
        MCP["local-rag-mcp.service<br/>127.0.0.1:8765/mcp"]
        IDX["local-rag-index.timer<br/>daily reindexing"]
        WATCH["local-rag-watch.service<br/>inotify watcher"]
        SRC["Source trees<br/>/srv, /home via drop-in"]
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
    SRC -.->|"inotify events or polling"| WATCH
    WATCH -->|"reindex changed paths"| DB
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
| `--portable DIR` | Self-contained install in `DIR`, no root, no systemd (see "Quick start: portable install in a directory"); refused as root |
| `--sources LIST` | Portable mode: comma-separated source directories registered at install time |
| `--yes` | Apply the plan (default: dry run) |
| `--extras LIST` | `mcp`, `server`, `code`, `all` (default `server,mcp`) |
| `--wheelhouse DIR` | Offline: `pip install --no-index --find-links DIR` |
| `--with-grammars LIST` | Opt-in download of tree-sitter grammars (needs `code` and GitHub access) |
| `--no-services` | Do not install or enable units |
| `--uninstall` | Remove code, venv and units; keep configuration, secrets and data. With `--portable`: delete `DIR` |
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
| 4 | Root required (`--system --yes`) or forbidden (`--user`, `--portable`) |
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
| `local-rag-watch.service` | `notify` | `local-rag watch` (`Nice=5`, idle I/O, `WatchdogSec=60`) |
| `local-rag-backup.service` | `oneshot` | `local-rag-backup backup --keep 7` |
| `local-rag-backup.timer` | timer | daily at 04:00, `RandomizedDelaySec=15m` |

The services run as `local-rag:local-rag` with `LOCAL_RAG_CONFIG=/etc/local-rag/config.toml`, `EnvironmentFile=/etc/local-rag/secrets.env` and a fixed `SyslogIdentifier`. Hardening, per `systemd.exec(5)`:

- **File system**: `ProtectSystem=strict` with `ReadWritePaths=/var/lib/local-rag` (the only writable tree), `ProtectHome=yes`, `PrivateTmp=yes`, `PrivateDevices=yes`, `UMask=0027`.
- **Privileges**: `NoNewPrivileges=yes`, empty `CapabilityBoundingSet=` and `AmbientCapabilities=`, `PrivateUsers=yes`, `RestrictSUIDSGID=yes`, `RemoveIPC=yes`.
- **Kernel**: `ProtectKernelTunables`, `ProtectKernelModules`, `ProtectKernelLogs`, `ProtectControlGroups`, `ProtectClock`, `ProtectHostname`, `ProtectProc=invisible`, `ProcSubset=pid` (except for the watcher, see "File watcher").
- **System calls and network**: `SystemCallFilter=@system-service` minus `@privileged @resources`, `SystemCallArchitectures=native`, `RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6`, `RestrictNamespaces=yes`, `RestrictRealtime=yes`, `LockPersonality=yes`, `MemoryDenyWriteExecute=yes`.

`MemoryDenyWriteExecute=yes` forbids writable and executable memory. The API and MCP processes do not need it. If an extension that generates code at run time is ever loaded in-process, remove the option with a drop-in rather than editing the unit.

### Reading sources outside /srv

With `ProtectSystem=strict`, `/srv` and `/opt` stay readable, while `/home` is hidden. The drop-in `deploy/systemd/dropins/10-read-sources.conf` replaces `/home` with an empty tmpfs (`ProtectHome=tmpfs`) and mounts only the required subtree read-only (`BindReadOnlyPaths=`). The account also needs Unix read permission, granted for example with `setfacl -R -m g:local-rag:rX` on the tree and `setfacl -m g:local-rag:x` on each parent directory. Install the drop-in for the index service and the watcher (`local-rag-watch.service.d/`), which read and watch the files, and for the API and MCP services, which read the quoted lines. Without it, the watcher cannot see the tree either: the collection is not watched until the drop-in and the ACL are in place.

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

## File watcher

`local-rag-watch.service` runs `local-rag watch`, which keeps the index in step with the source trees between two timer runs. It watches every collection that has `watch = true` (the default), including collections added from the admin UI at run time, and reindexes only the paths that changed. The daily `local-rag-index.timer` stays in place as a safety net.

```mermaid
flowchart LR
    FS["Source trees"] -->|"inotify events"| W["local-rag watch"]
    FS -.->|"walk every poll_fallback_s<br/>network or FUSE filesystem"| W
    REG["sources.toml and config.toml"] -->|"reload on change"| W
    W -->|"debounce, batch"| IDX["Incremental reindexing<br/>index.db"]
    W -->|"every heartbeat_s"| ST["watch-status.json"]
    ST --> API["local-rag-api<br/>/api/v1/admin/watch and /metrics"]
    W -->|"READY=1, WATCHDOG=1"| SD["systemd"]
```
*Figure: Data flow of the file watcher. The API reads the status file; the watcher has no network listener.*

How it works, as described in the contract (`CONTRACTS.md`, section 2.1):

- Linux inotify through `ctypes`, recursively: one watch per directory, added as directories appear. Inotify is not recursive by itself, so every subdirectory needs its own watch, as the [inotify(7)](https://man7.org/linux/man-pages/man7/inotify.7.html) man page explains.
- Events are debounced (`watch.debounce_s`, 2 s) and grouped into batches of at most `watch.max_batch` paths. An event-queue overflow (`IN_Q_OVERFLOW`) loses events, so the watcher answers it with an incremental rescan of the collection.
- At startup, an incremental rescan of each collection (`watch.rescan_on_start`) catches the changes made while the watcher was stopped.
- Registry changes (a source added, edited or removed in the admin UI) are applied without a restart. Removing a collection stops watching it; deleting its indexed content is a separate administrative action.

### Operating the unit

`install.sh` (system and user modes, unless `--no-services`) and the Ansible role (`local_rag_watch_enabled: true`) enable and start it. It is `Type=notify`: `systemctl start` returns once the watches are set up (`READY=1`), and systemd restarts the process if it stops sending `WATCHDOG=1` for `WatchdogSec=60`. `RestartPreventExitStatus=2 5` avoids a restart loop on a configuration error (exit code 2) or an access refusal (5: `security.users` is set without `[security.users.local-rag] admin = true`).

```bash
systemctl status local-rag-watch                 # state, and the STATUS= line set by the watcher
journalctl -u local-rag-watch -f                 # logfmt lines, identifier local-rag-watch
systemctl disable --now local-rag-watch          # timer-only reindexing
systemctl enable --now local-rag-watch
systemctl --user status local-rag-watch          # user install
```

To exclude one collection without stopping the service, set `watch = false` on it. `watch.enabled = false` disables the watcher entirely.

### Status file

The watcher rewrites `/var/lib/local-rag/watch-status.json` (`watch.status_file`) atomically every `watch.heartbeat_s` (15 s). The API serves it at `GET /api/v1/admin/watch`, the admin UI shows it, and the `local_rag_watch_*` metrics are derived from it (next chapter).

*Table: Main fields of watch-status.json.*

| Field | Meaning |
|---|---|
| `pid`, `started_at`, `heartbeat_at` | Process and liveness; the watcher counts as down after three missed heartbeats |
| `inotify.max_user_watches`, `inotify.watches_used` | Kernel limit, as read from `/proc/sys`, and watches held by the watcher |
| `collections.<name>.mode` | `inotify`, `poll`, `disabled` or `error` |
| `collections.<name>.watched_dirs`, `pending` | Watched directories, paths waiting to be indexed |
| `collections.<name>.last_event_at`, `last_index_at`, `last_index_ok`, `last_error` | Last event and last batch result |
| `collections.<name>.files_indexed`, `files_deleted` | Counters since the start |

```bash
sudo python3 -m json.tool /var/lib/local-rag/watch-status.json
```

### inotify limits and fs.inotify.max_user_watches

The kernel limits inotify per real user ID. The limits are in `/proc/sys/fs/inotify/`, described in [proc_sys_fs_inotify(5)](https://man7.org/linux/man-pages/man5/proc_sys_fs_inotify.5.html). They are shared by every process of the account, which matters in a user install, where editors, IDEs and desktop indexers draw on the same budget.

*Table: inotify limits and their kernel defaults (source: fs/notify/inotify/inotify_user.c).*

| File | Limits | Default |
|---|---|---|
| `max_user_watches` | Watches per user, so watched directories | 1% of low memory divided by the cost of a watch, within [8192, 1048576], since Linux 5.11; 8192 before |
| `max_user_instances` | inotify instances per user | 128 |
| `max_queued_events` | Queued events per instance before `IN_Q_OVERFLOW` | 16384 |

The default for `max_user_watches` comes from `inotify_user_setup()` in [`fs/notify/inotify/inotify_user.c`](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/fs/notify/inotify/inotify_user.c?h=v5.11): "Allow up to 1% of addressable memory to be allocated for inotify watches (per user) limited to the range [8192, 1048576]". The change is commit [92890123749b](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=92890123749bafc317bbfacbe0a62ce08d78efb7), "inotify: Increase default inotify.max_user_watches limit to 1048576", first released in Linux 5.11 (the v5.10 source still has the fixed 8192). Its message notes that a 64-bit host with 128 GB of memory or more will likely get the maximum. Distributions often override the default with a sysctl file: on the Ubuntu 22.04.5 host used for this work, `/etc/sysctl.conf` sets 524288 and `/usr/lib/sysctl.d/30-tracker.conf` sets 65536. Always read the effective value rather than assume the default.

**Memory cost.** The kernel sizes the default with `INOTIFY_WATCH_COST`, defined as `sizeof(struct inotify_inode_mark) + 2 * sizeof(struct inode)`; its comment explains that a watch allocates a mark and pins the watched inode in memory. On the Ubuntu 6.8.0 x86_64 kernel of this host, the BTF type information (`bpftool btf dump file /sys/kernel/btf/vmlinux`) gives 80 bytes for `inotify_inode_mark` and 632 bytes for `inode`, so 1344 bytes per watch: about 1.3 GiB of kernel memory, which cannot be swapped, for 1,048,576 watches, and 128 MiB for 100,000. The structure sizes vary with the kernel version and configuration; this is an upper estimate used by the kernel, not a measurement of a running system.

Check the limit and the usage:

```bash
cat /proc/sys/fs/inotify/max_user_watches
find /proc/[0-9]*/fdinfo -type f 2>/dev/null | xargs grep -c '^inotify' 2>/dev/null \
    | awk -F: '$2 > 0 {n += $2} END {print n + 0}'       # watches of the processes you can read (root: all)
find /srv/local-rag/docs -type d | wc -l                 # watches needed by one collection
```

Raise it with a sysctl file, which applies now and at every boot:

```bash
echo 'fs.inotify.max_user_watches = 524288' | sudo tee /etc/sysctl.d/90-local-rag-inotify.conf
sudo sysctl --load /etc/sysctl.d/90-local-rag-inotify.conf
sudo systemctl restart local-rag-watch
```

With Ansible, set `local_rag_inotify_max_user_watches` (default 0: the kernel setting is left untouched). A positive value writes the same file and loads it; setting the variable back to 0 removes the file, and the running value stays in effect until the next boot. The role uses only `ansible.builtin` modules and the `sysctl` command, so it needs no extra collection. `install.sh` never changes kernel settings.

When the limit is reached, `inotify_add_watch()` fails with `ENOSPC` and the watcher switches the collection to polling instead of watching part of the tree; the `LocalRagWatcherPollingFallback` alert reports it.

### Network and FUSE filesystems

inotify "does not catch remote events that occur on network filesystems" ([inotify(7)](https://man7.org/linux/man-pages/man7/inotify.7.html), Caveats): a file written on another NFS client produces no event. The watcher reads `/proc/self/mountinfo` and polls collections on NFS, CIFS/SMB, sshfs and any `fuse.*` filesystem: it walks the tree every `watch.poll_fallback_s` (300 s) and reindexes what changed. Polling reads every directory entry at each pass, so keep the interval long for large remote trees, and keep `watch.poll_fallback_s` above the time a walk takes.

### Sandbox for sources under /home

The watcher has the same sandbox as the index service. Sources under `/home` need the read-sources drop-in for `local-rag-watch.service` (see "Reading sources outside /srv"), plus the ACL. Otherwise the tree is invisible to the watcher: check the collection's `mode` and `last_error` in the status file; the `LocalRagWatcherCollectionError` alert fires when the mode stays `error`.

### Sandbox exception: ProcSubset

The watcher unit carries the same hardening as `local-rag-index.service`, with one difference: it does not set `ProcSubset=pid`. With `pid`, "all files and directories not directly associated with process management and introspection are made invisible" in `/proc` ([systemd.exec(5)](https://www.freedesktop.org/software/systemd/man/latest/systemd.exec.html)), which includes `/proc/sys`, and the watcher reads `/proc/sys/fs/inotify/max_user_watches` to report the limit and to anticipate exhaustion. Without that file, it can only detect exhaustion when `inotify_add_watch()` returns `ENOSPC`. The impact is small: `ProtectKernelTunables=yes` keeps `/proc/sys` read-only, and `ProtectProc=invisible` still hides other processes. `/proc/self/mountinfo` belongs to the process and is visible in both cases. The user unit is not concerned: `ProcSubset=` is only available to system services. The watcher needs no extra system call group: `inotify_init1`, `inotify_add_watch` and `inotify_rm_watch` belong to `@file-system`, which `@system-service` includes (`systemd-analyze syscall-filter @file-system`), and it uses no `ctypes` callback, so `MemoryDenyWriteExecute=yes` stays.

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
- installs the units and, unless `local_rag_manage_services: false`, reloads systemd and enables them, including `local-rag-watch.service` when `local_rag_watch_enabled` is true (default). Handlers restart the API, MCP and watcher services when the package, configuration, secrets or units change;
- optionally writes `/etc/sysctl.d/90-local-rag-inotify.conf` when `local_rag_inotify_max_user_watches` is greater than 0, and loads it.

Other variables related to the watcher: `local_rag_watch_debounce_s`, `local_rag_watch_poll_fallback_s`, `local_rag_source_roots` (`security.source_roots`), and the `watch` and `description` keys of each entry in `local_rag_collections`.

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

## Containers with Docker Compose

`compose.yaml`, at the repository root, runs the platform in containers for evaluation and tests: no Python, systemd unit or LLM server is needed on the host, only Docker Engine with the Compose v2 plugin. The production path remains the systemd install described above; the compose stack trades the per-unit systemd hardening for container isolation.

*Table: Compose services.*

| Service | Image | Role | Published port (127.0.0.1 only) |
|---|---|---|---|
| `local-rag` | `local-rag:dev`, built from `deploy/docker/Dockerfile` | `local-rag up --with-mcp`: API, web chat, admin UI, inotify watcher, MCP server | 8780 (HTTP), 8765 (MCP) |
| `ollama` | `ollama/ollama` | Chat and embedding models | none (compose network only) |
| `ollama-pull` | `ollama/ollama` | One-shot job: pulls `LLM_MODEL` and `EMBED_MODEL`, then exits | none |
| `prometheus` | `prom/prometheus` | Profile `monitoring`: scrapes `/metrics` with the API token, loads the alert rules | 9090 |
| `grafana` | `grafana/grafana` | Profile `monitoring`: provisioned data source and dashboards | 3000 |

### Quick start

```bash
deploy/docker/init-secrets.sh                   # once: tokens in deploy/docker/secrets/ (never printed)
docker compose up --build -d                    # build, pull the models, start
docker compose logs -f local-rag                # wait for "event=rescan ... indexed=N"
cat deploy/docker/secrets/admin.token           # admin token for http://127.0.0.1:8780/admin
docker compose down                             # stop; add -v to also delete the index and the models
```

The default collection `docs` indexes the directory mounted at `/sources`, read-only: `SOURCES_DIR` (default `./docs/chapters`). The watcher follows it, so a file saved there on the host becomes searchable a few seconds later. Sources added from the admin UI must lie under `/sources` (`security.source_roots`); mount further directories below it with an extra `volumes:` entry.

*Table: Compose variables.*

| Variable | Default | Effect |
|---|---|---|
| `SOURCES_DIR` | `./docs/chapters` | Host directory indexed and watched |
| `LLM_MODEL` | `qwen3:4b-instruct` | Chat model pulled into Ollama and used by the RAG |
| `EMBED_MODEL` | `bge-m3` | Embedding model (see chapter 19 for the evaluation that chose it) |
| `RAG_PORT`, `MCP_PORT` | `8780`, `8765` | Host ports, bound to 127.0.0.1 |
| `OLLAMA_CONTEXT_LENGTH` | `8192` | Ollama context window; a small default window truncates RAG prompts silently (2048 tokens measured with Ollama 0.6.2, see chapter 16) |
| `OLLAMA_TAG`, `PROMETHEUS_TAG`, `GRAFANA_TAG` | `latest` | Image tags; pin them for reproducible runs |
| `RAG_EXTRAS` | `server,mcp,code` | Python extras installed in the image |

### Variants

*Table: Compose override files.*

| Command | Use |
|---|---|
| `docker compose -f compose.yaml -f deploy/docker/compose.gpu.yaml up -d` | Ollama on NVIDIA GPUs (needs nvidia-container-toolkit) |
| `docker compose -f compose.yaml -f deploy/docker/compose.host-llm.yaml up --build -d` | Reuse the LLM server already running on the host: no Ollama image and no model download. The RAG container shares the host network and listens on 127.0.0.1:8780; the MCP HTTP server is not started |
| `docker compose --profile monitoring up -d` | Adds Prometheus and Grafana; the Grafana `admin` password is the admin token |
| `RAG_SUBNET=10.89.0.0/24 docker compose -f compose.yaml -f deploy/docker/compose.subnet.yaml up -d` | Fixed subnet when the daemon has no free address pool |

### Local test stack: documents and code

`docker-up.sh` and `docker-down.sh`, at the repository root, start and stop a local stack for trying natural-language search on your own files and source code. They call `deploy/docker/rag-local.sh`, which adds `deploy/docker/compose.local.yaml` and `deploy/docker/config.local.toml` to the base stack.

```bash
./docker-up.sh --docs ~/notes --code ~/src/project      # build, pull the models, index both directories
deploy/docker/rag-local.sh search "where is the session token refreshed?" code
deploy/docker/rag-local.sh ask "how do I configure the proxy?" docs
deploy/docker/rag-local.sh test --ask                    # end-to-end check, with an LLM answer
./docker-down.sh                                         # stop; --purge also deletes the index and the models
```

*Table: Differences between the local test stack and the base stack.*

| Aspect | Local test stack |
|---|---|
| Collections | `docs` (documents: Markdown, text, reStructuredText, AsciiDoc, HTML, configuration files) mounted at `/sources/docs`, and `code` (about 25 languages, `Makefile`, `CMakeLists.txt`, `Dockerfile`) at `/sources/code`, both read-only |
| Default corpus | This repository: `docs/chapters` and `src`. `test` then asks questions whose expected file is known |
| Runtime directory | `~/.local/state/local-rag-compose` (`RAG_RUNTIME`): configuration, a copy of the tokens and the copied sources. The Docker daemon runs as root and cannot read a FUSE mount such as sshfs without `allow_other`, so sources on such a mount are copied with `rsync` at every start; edits made afterwards are seen at the next start. Sources on a local file system are bind-mounted and watched live |
| Index volume | `rag-data-local`, separate from the base stack's `rag-data`: an index registers each collection with its root path and refuses a collection that moves. The Ollama models volume is shared |
| Network | When the daemon's address pools are exhausted, a free `10.89.N.0/24` subnet is chosen automatically (`compose.subnet.yaml`); `--subnet CIDR` forces one |
| More directories | `--source [NAME=]DIR` (repeatable) mounts a directory read-only at `/sources/NAME`, ready for **Browse** in the admin UI. The list is remembered by the next start; `--no-source` empties it. The home directory itself and private directories such as `~/.ssh`, and any directory that directly holds a `.ssh` or `.gnupg`, are refused |
| LLM | The bundled Ollama container by default; `--host-llm` reuses the host's Ollama; `--llamacpp` starts three llama.cpp servers tuned for RAG (next section) |

`rag-local.sh test` waits until every chunk has an embedding (`local-rag status` reports `missing=0`), then runs `deploy/docker/smoke_test.py`. The test checks that both collections are indexed, that vector search answers, and that each question finds its expected file among the first five hybrid results. With `--ask` it also checks that a generated answer cites the expected file. Embedding is the slow step on a CPU: plan for several minutes per thousand chunks with `bge-m3`. `config.local.toml` therefore sends batches of 8 texts with a 600 s timeout: with the defaults (32 texts, 120 s), a batch of large code chunks timed out on the test host, the watcher logged `rescan_failed` and the collection kept half of its vectors until the next scheduled rescan.

Validated on 2026-12-22 on Ubuntu 22.04.5 (CPU only, no nvidia-container-toolkit), Docker 25.0.3, Compose v2.24.6, with the default corpus on an sshfs mount and an exhausted address pool:

- the sources were copied into the runtime directory and the subnet `10.89.89.0/24` was chosen automatically;
- indexing: `docs` 23 files and 1,423 chunks, `code` 31 files and 486 chunks; embedding of the 1,909 chunks with `bge-m3` took about 25 minutes;
- the six self-test questions found their expected file in the first five hybrid results (rank 1 for four of them), in 91 to 143 ms each once the embeddings were complete;
- `test --ask`: `qwen3:4b-instruct` answered the installation question in 102 s with six cited sources, the first one being chapter 21.

#### RAG-tuned inference with llama.cpp

`./docker-up.sh --llamacpp` (or `rag-local.sh up --llamacpp`) adds `deploy/docker/compose.llamacpp.yaml`. The Ollama services are not started. Three `llama-server` containers (image `ghcr.io/ggml-org/llama.cpp:server`, CPU) each serve one stage of the pipeline, following the engine choice of the [models chapter](19-models-hardware.md#inference-engines-by-profile) for a CPU host:

*Table: llama.cpp services of the RAG-tuned variant.*

| Service | Model (GGUF) | Role | Main options |
|---|---|---|---|
| `llm` | `ibm-granite/granite-4.0-micro-GGUF:Q4_K_M` (3B, Apache-2.0) | Answer generation. Granite 4.0 is trained for retrieval-augmented generation: answers grounded in the supplied passages, with citations, in English, French and other languages | `--jinja` (the model's chat template), `--ctx-size 8192` (= `[llm] context_window`), `--parallel 1`, 8 threads |
| `embed` | `ggml-org/bge-m3-Q8_0-GGUF` | Dense embeddings, the same model as the Ollama variant | `--embedding --pooling cls`, micro-batch of 8,192 tokens so that a chunk fits in one pass, 4 threads |
| `rerank` | `gpustack/bge-reranker-v2-m3-GGUF:Q8_0` | Cross-encoder reranking of the best hybrid candidates (`/v1/rerank`) | `--reranking`, 12 threads (reranking and generation do not run at the same time) |

- **Configuration of `local-rag`.** The URLs are passed through `LOCAL_RAG_LLM_URL`, `LOCAL_RAG_EMBED_URL` and the reranking variables `LOCAL_RAG_RERANK` (`true`/`false`, also `1`/`0`, `yes`/`no`, `on`/`off`), `LOCAL_RAG_RERANK_URL` and `LOCAL_RAG_RERANK_MODEL`. An invalid value stops the start with a configuration error.
- **Reranking cost on a CPU.** A cross-encoder reads the question and each passage together, so its cost grows with the number of candidates and their length. Measured on the test host (Intel i7-1360P laptop, 16 threads, throttled): 40 candidates of 1,500 characters took 134 s, 20 took 41 s, 8 candidates of 1,200 characters took 11 s with 12 threads. With the platform defaults (40 candidates, 30 s), every query timed out and fell back to the RRF order. `config.local.toml` therefore rescores the 8 best hybrid candidates, truncated to 1,200 characters, within 60 s; on a GPU or a server CPU, raise `[rerank] candidates`.
- **Models.** `-hf repo:quant` downloads each model once into the `llama-models` volume (`LLAMA_CACHE=/models`); no Hugging Face token is needed. Other models: `LLAMA_LLM_HF`, `LLAMA_EMBED_HF`, `LLAMA_RERANK_HF`; threads: `LLAMA_LLM_THREADS`, `LLAMA_EMBED_THREADS`, `LLAMA_RERANK_THREADS`.
- **Index.** The variant has its own index volume, `rag-data-llamacpp`. Vectors computed by another engine or quantization must not be mixed with those of the Ollama variant. Changing the embedding model needs an empty index (`rag-local.sh purge`).
- **Switching.** `rag-local.sh up` records the engine in `stack.env`. When it changes, the previous stack is stopped (`down --remove-orphans`) before the new one starts. The volumes of both variants are kept.
- **Configuration changes.** `rag-local.sh up` rewrites the runtime `config.toml` in place and recreates the `local-rag` container when it changed. A single bind-mounted file stays bound to its inode: before this fix, a replaced file left a running container on the old configuration.
- **Exposure.** The `llama-server` containers publish no port and have no API key: they are reachable from the compose network only. llama-server warns that CORS allows every origin, which does not matter without a published port. They run with a read-only root filesystem, all capabilities dropped and `no-new-privileges`.

Validated on 2026-12-22 on the same host (i7-1360P, CPU only), default corpus, `./docker-up.sh --llamacpp` then `rag-local.sh test --ask`: 12 checks passed out of 12.

- First start: the three GGUF models (about 3.2 GB) were downloaded and the servers healthy in about 1 minute.
- Embedding of the 1,911 chunks with `bge-m3` Q8_0 took about 28 minutes, as with Ollama (about 25): the CPU is the limit, not the engine.
- With reranking (8 candidates, no timeout): the six questions found their expected file in the top five (rank 1 for four of them, `13-evaluation` moved from rank 2 to rank 1, `hybrid.py` from rank 1 to rank 2), in 5.4 to 8.7 s each.
- `granite-4.0-micro` answered the installation question in 70 s with six cited sources, the first one being chapter 21.

#### RAG without LLM, with the local-ai project

`./docker-up-without-llm.sh` starts `local-rag` alone; the answers and the embeddings come from the separate `local-ai` project. `./docker-up-with-llm.sh` is the same as `./docker-up.sh`. Both variants share the ports and the Compose project, so one runs at a time; starting one stops the other, and each `docker-down-*` script refuses to stop the other variant.

*Table: Ways to reach local-ai.*

| local-ai runs | Command | Override file | Network |
|---|---|---|---|
| In containers (`compose.yaml` of local-ai, profile `ollama`) | `./docker-up-without-llm.sh` | `compose.local-ai.yaml` | `local-rag` joins the network of local-ai (`LOCAL_AI_NETWORK`, default `local-ai-dev_default`) and calls `http://ollama:11434/v1` |
| Installed on this host (systemd) | `./docker-up-without-llm.sh --local-ai-url http://127.0.0.1:9931/v1 --local-ai-key-file FILE` | `compose.local-ai-host.yaml` | Host network, because the runtimes listen on 127.0.0.1 only. The MCP HTTP server is not started |

- **Models.** `LLM_MODEL` (default `qwen3:4b-instruct`) and `EMBED_MODEL` (default `bge-m3`) must exist in local-ai. In container mode, the script checks this first and prints the missing `ollama pull` commands. In host mode, `EMBED_URL` selects another server for the embeddings.
- **Context window.** The Ollama service of local-ai does not set `OLLAMA_CONTEXT_LENGTH`; the script warns, since long RAG prompts may be truncated. Set it to 8192 there.
- **Key.** `FILE` must be readable by you; it is copied into the runtime directory and passed as a Docker secret. The option is not needed for Ollama.
- **Index.** The variant has its own volume, `rag-data-local-ai`. `./docker-down-without-llm.sh --purge` deletes only that index and the runtime directory, never the models.
- **Stop order.** Stop the RAG before `docker compose down` in local-ai, otherwise Docker cannot remove the network still in use.

### Security choices

- **Secrets.** Tokens are Docker secrets read from `deploy/docker/secrets/*.token` (ignored by git). The entrypoint exports `LOCAL_RAG_*_TOKEN` from the `*_FILE` variables, so no token appears in `compose.yaml`, in the image or in `docker inspect`. Bind-mounted secret files keep their host mode, and the containers run as non-root users, so the files are mode 0644 in a 0700 directory.
- **Exposure.** Every published port is bound to 127.0.0.1. Inside the container the API listens on `0.0.0.0`, which is not loopback: the API, MCP and `/metrics` endpoints therefore require their Bearer tokens, even from the host, and the `Host` header must be one of `api.allowed_origins` (`localhost:8780`, `127.0.0.1:8780`, `local-rag:8780`).
- **Container hardening.** The `local-rag` container runs as uid 10001 with a read-only root filesystem, a 64 MiB `/tmp` tmpfs, all capabilities dropped and `no-new-privileges`. Sources are mounted read-only.
- **Network.** The `ollama-pull` job needs Internet access once, to download the models; afterwards the stack runs offline. The image build downloads Python wheels from PyPI.

### Validation of the compose stack

Checked on 2026-12-19 on Ubuntu 22.04.5 with Docker Compose v2.24.6:

- `docker compose config` accepts the base file, each override and the `monitoring` profile.
- The image (`python:3.13-slim-trixie`, glibc 2.41, extras `server,mcp,code`) is 184 MB.
- **Host LLM variant**, with the host's Ollama 0.6.2 and `LLM_MODEL=qwen2.5:0.5b`: the container became healthy. The first rescan indexed and embedded the 23 chapters in 73 s. A file then created in `SOURCES_DIR` on the host was indexed by the watcher in 0.08 s (inotify event received through the bind mount) and returned as the first search hit with its citation.
- **Bundled variant with `--profile monitoring`**, same models: `ollama-pull` exited successfully, `/api/v1/ask` answered with the probe file cited first, and the MCP `initialize` call returned `serverInfo` with the token (401 without it). Prometheus reported the `local-rag-api` target `up` and loaded 4 rule groups. Grafana provisioned both dashboards and queried `local_rag_http_requests_total` through the provisioned data source.
- Not tested: the GPU override (no nvidia-container-toolkit on the test host), rootless Docker, Podman.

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
| `docker compose up`: "could not find an available, non-overlapping IPv4 address pool" | The daemon's `default-address-pools` are exhausted or overlap `docker0` | Use `deploy/docker/compose.subnet.yaml` with a free `RAG_SUBNET`, or fix `/etc/docker/daemon.json` |
| `docker compose up`: "invalid mount config for type bind ... permission denied" | The repository is on a FUSE mount (sshfs, for example) without `allow_root`; the Docker daemon runs as root and cannot read it | Clone the repository on a local filesystem, or mount with `-o allow_root` |
| `install.sh` exits with 3 | No Python 3.11+ with `venv` | Install the package printed by the installer |
| `local-rag-api` restarts in a loop | Configuration error, port taken, missing token off loopback | `journalctl -u local-rag-api -b`, then `local-rag doctor` |
| Index service exits with 5 | `security.users` set without `local-rag` as admin | Add `[security.users.local-rag] admin = true` |
| Collection under `/home` is empty | `ProtectHome=yes` hides it | Install the read-sources drop-in and the ACL |
| New files are indexed only at night | Watcher stopped or collection with `watch = false` | `systemctl status local-rag-watch`, then the status file |
| Collection in `poll` mode on a local disk | `fs.inotify.max_user_watches` reached | Raise the limit, exclude generated trees |
| Watcher exits with 2 or 5 and does not restart | Configuration error, or `local-rag` not an admin | Fix the cause, then `systemctl restart local-rag-watch` |
| HTTP 421 or 403 behind the proxy | Public origin not allowed | Add it to `[api] allowed_origins` |
| Streaming answers arrive all at once | Proxy buffering or compression | Use the provided proxy settings |
| `/metrics` reachable from outside | Custom proxy rule | Block the path at the proxy |
| User services stop at logout | No lingering | `loginctl enable-linger <user>` |
| User service fails with status 218/CAPABILITIES | A user manager (seen with systemd 249) cannot apply `ProtectClock`, `ProtectKernelModules` or `ProtectKernelLogs` without a user namespace | The shipped user units set `PrivateUsers=yes`, which provides one; check that a local drop-in does not override it |
| `pip` fails offline | Wheelhouse built for another Python version | Rebuild on a matching system |

Useful commands: `systemctl list-timers 'local-rag-*'`, `systemctl status local-rag-index.service`, `journalctl -t local-rag-index --since yesterday`, `systemd-analyze security local-rag-api.service`.

## Validation performed

Runs made on 2026-12-18 for the artifacts of this chapter:

- `install.sh`: ShellCheck 0.11.0 reports no finding. The end-to-end scenario `tests/integration/deploy_install_scenario.sh` (driven by `tests/integration/test_deploy_install.py`) passed in Debian 12, Ubuntu 24.04, Rocky Linux 9, Fedora 43, openSUSE Leap 15.6 and Arch Linux containers: dry run without side effects, system install including the Python package, file modes, secrets absent from the output, a second run limited to the no-op `pip --upgrade`, a real backup and verification, uninstall that keeps the data, purge refused without confirmation then performed, and an unprivileged user install.
- systemd units: `systemd-analyze verify` passed for the system and user units in Debian 12 (systemd 252) and Fedora 43 (systemd 258) containers; the exposure scores are in the table above.
- Backup: `tests/unit/test_deploy_backup.py` checks a hot backup during concurrent writes, rotation, corruption detection, the confirmation requirement and a restore.
- Proxy: `nginx -t` (nginx 1.30.9) and `caddy validate` (Caddy 2.11.9) accept the examples.
- Offline mode: a wheelhouse of 29 wheels built in Debian 12, then `install.sh --wheelhouse` in a Debian 12 container started with `--network none`; the package and its `server` and `mcp` dependencies were installed.
- Portable mode (2026-12-19): ShellCheck reports no finding on `install.sh`. `tests/integration/test_deploy_portable.py` ran a real `--portable` install from the source tree (PyPI for the `server` and `mcp` dependencies) with empty `HOME`, `XDG_*` and `TMPDIR` directories: the files listed above were created, the secrets were absent from the output, a second run kept the configuration, secrets and source, `HOME`, `TMPDIR` and the build artifacts of the source tree were unchanged, and `--uninstall --yes` removed the directory and nothing else. The guards (dry run, foreign non-empty directory, missing marker, conflicting options) are covered by tests that need no network. The `up`, `token`, `ps` and `down` part of the test depends on the corresponding CLI commands.
- File watcher (2026-12-19): `systemd-analyze verify` (systemd 249, Ubuntu 22.04.5) reports no finding for `local-rag-watch.service` in its system and user variants once `ExecStart=` points to `/bin/true` (the only finding on the original files is the missing `local-rag` binary). The hardening of the user unit, minus `ProtectClock`, `ProtectKernelModules` and `ProtectKernelLogs` (see below), was exercised with a transient `systemd-run --user` service running `local-rag watch` from a portable install: `Type=notify` reached `active (running)` with the watcher's `STATUS=` text, `WatchdogUSec=1min`, `/proc/sys/fs/inotify/max_user_watches` was read (524288), a new file was indexed within seconds, and `systemctl stop` ended with `Result=success`. On this host's systemd 249 user manager, `ProtectClock=yes`, `ProtectKernelModules=yes` and `ProtectKernelLogs=yes` each make a transient user service fail with status 218/CAPABILITIES. Adding `PrivateUsers=yes` gives the user manager a user namespace in which it can apply them: with it, the complete hardening set of the user API unit runs successfully (exit 0) on the same host, and a file in the user's home directory stays readable. All user units now ship with `PrivateUsers=yes`. The kernel defaults and the per-watch cost quoted in "inotify limits and fs.inotify.max_user_watches" were checked against the v5.10 and v5.11 sources of `inotify_user.c`, the commit message, and the BTF data of the host kernel. `tests/unit/test_deploy_monitoring.py` checks the watcher unit options.
- Ansible (ansible-core 2.17.14, ansible-lint 26.6.0): the `production` profile reports 0 failures and 0 warnings, and `ansible-playbook --syntax-check` passes. `run-docker-tests.sh` ran on Debian 12, Rocky Linux 9 (with vault-style secrets and a `security.users` table), openSUSE Leap 15.6 and Arch Linux (with the `code` extra and the opt-in `python` grammar, plus the monitoring role on Debian and Arch): the first run applied the changes, the second run and the `--check --diff` run reported `changed=0` on every host, and no secret appeared in the output.
