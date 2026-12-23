# Monitoring and Incident Response

This chapter describes how to observe a running platform: the metrics exposed by the API, the Prometheus alerting and recording rules with the reasoning behind each threshold, the Grafana dashboard, log collection, and the incident procedures (runbooks) that the alerts link to. Installation of the components is covered in the previous chapter.

All files live under `deploy/monitoring/`. Metric names are frozen by the interface contract (`docs/architecture/CONTRACTS.md`, section 5); `tests/unit/test_deploy_monitoring.py` checks that the dashboard and the rules use only those names.

## Architecture

Everything runs on the platform host, with no cloud dependency. Prometheus scrapes three kinds of targets on loopback; Grafana and Loki are optional.

```mermaid
flowchart LR
    API["local-rag API<br/>127.0.0.1:8780/metrics"]
    NODE["node_exporter<br/>127.0.0.1:9100"]
    GPU["GPU exporter<br/>nvidia_gpu_exporter :9835<br/>or DCGM exporter :9400"]
    PROM["Prometheus<br/>127.0.0.1:9090<br/>rules and alerts"]
    AM["Alertmanager (optional)"]
    GRAF["Grafana<br/>127.0.0.1:3000"]
    JRNL["journald<br/>local-rag-api, -mcp, -index"]
    ALLOY["Grafana Alloy"]
    LOKI["Loki (optional)"]
    PROM -->|"scrape"| API
    PROM -->|"scrape"| NODE
    PROM -->|"scrape"| GPU
    PROM --> AM
    GRAF -->|"PromQL"| PROM
    ALLOY -->|"loki.source.journal"| JRNL
    ALLOY --> LOKI
    GRAF -->|"LogQL"| LOKI
```
*Figure: Local monitoring stack. Every component listens on loopback.*

The API serves `/metrics` without authentication to loopback clients only (contract, section 5). Prometheus must therefore run on the same host, and the reverse proxy must never publish the path; both proxy examples return HTTP 404 for it.

## Metrics

### Application metrics

*Table: Metrics exposed by the API (CONTRACTS.md, section 5).*

| Metric | Type | Labels | Use |
|---|---|---|---|
| `local_rag_build_info` | gauge | `version` | Deployed version |
| `local_rag_http_requests_total` | counter | `route`, `method`, `status` | Traffic and error rate |
| `local_rag_http_request_duration_seconds` | histogram | `route` | HTTP latency |
| `local_rag_retrieval_duration_seconds` | histogram | `mode` | Retrieval latency |
| `local_rag_llm_request_duration_seconds` | histogram | `model` | LLM latency |
| `local_rag_llm_errors_total` | counter | `model`, `kind` | LLM failures |
| `local_rag_llm_tokens_total` | counter | `model`, `type` | Prompt and completion tokens |
| `local_rag_context_truncation_suspected_total` | counter | `model` | Silent context truncation |
| `local_rag_answers_without_sources_total` | counter | none | Ungrounded answers |
| `local_rag_index_chunks` | gauge | `collection` | Index size |
| `local_rag_index_files` | gauge | `collection` | Index size |
| `local_rag_index_last_success_timestamp_seconds` | gauge | `collection` | Index freshness |
| `local_rag_watch_up` | gauge | none | Watcher alive (fresh heartbeat) |
| `local_rag_watch_heartbeat_timestamp_seconds` | gauge | none | Last watcher heartbeat |
| `local_rag_watch_watched_directories` | gauge | `collection` | inotify watches in use |
| `local_rag_watch_pending_paths` | gauge | `collection` | Reindexing backlog |
| `local_rag_watch_last_event_timestamp_seconds` | gauge | `collection` | Last file event |
| `local_rag_watch_mode` | gauge | `collection`, `mode` | Watch mode of a collection |

The watcher (`local-rag-watch.service`, previous chapter) exposes no HTTP endpoint. It rewrites its status file, `/var/lib/local-rag/watch-status.json`, every `watch.heartbeat_s` (15 s by default), and the API derives the six `local_rag_watch_*` gauges from that file at scrape time (contract, sections 2.1 and 5). `local_rag_watch_up` is 1 when the heartbeat is younger than three periods (45 s by default), so a stopped, hung, or crashed watcher reads as 0 even though its last file is still on disk. `local_rag_watch_mode` is 1 for the current mode of each collection: `inotify` (real time), `poll` (network or FUSE filesystem, or watch limit reached), `disabled` (`watch = false`), or `error`. `local_rag_watch_watched_directories`, summed over collections, is the number of inotify watches the watcher holds against `fs.inotify.max_user_watches`.

The `kind` label of `local_rag_llm_errors_total` takes the values `unreachable`, `timeout`, `http` and `format` (contract, section 3.1). The rules assume that the `route` label carries the route template (`/api/v1/ask`), not the raw URL.

### Host and GPU metrics

node_exporter provides disk and memory metrics (`node_filesystem_*`, `node_memory_*`). For NVIDIA GPUs, two maintained exporters exist; as of 2026-12-18, both published a release that month:

- [NVIDIA DCGM exporter](https://github.com/NVIDIA/dcgm-exporter), maintained by NVIDIA (release 4.10.0 on 2026-11-30). It relies on the Data Center GPU Manager and exports `DCGM_FI_*` metrics; its [installation guide](https://docs.nvidia.com/datacenter/dcgm/latest/installation/install-dcgm-exporter.html) uses port 9400 and requires a GPU listed in the DCGM support matrix. Its default counters include `DCGM_FI_DEV_GPU_TEMP_CELSIUS`, `DCGM_FI_DEV_FB_USED_BYTES` and `DCGM_FI_DEV_FB_CAPACITY_BYTES` ([default-counters.csv](https://github.com/NVIDIA/dcgm-exporter/blob/main/etc/default-counters.csv)).
- [nvidia_gpu_exporter](https://github.com/utkuozdemir/nvidia_gpu_exporter), a community project (release v2.2.0 on 2026-12-08) that its author describes as maintained in spare time. It reads NVML or `nvidia-smi`, listens on port 9835, and exports `nvidia_smi_*` metrics such as `nvidia_smi_temperature_gpu`, `nvidia_smi_memory_used_bytes` and `nvidia_smi_memory_total_bytes` ([METRICS.md](https://github.com/utkuozdemir/nvidia_gpu_exporter/blob/master/docs/METRICS.md)).

The provided `prometheus.yml` enables nvidia_gpu_exporter, which suits a workstation or a single server with any card that `nvidia-smi` supports, and keeps a commented DCGM job for data-center GPUs. Enable one of the two. The GPU alerts accept either metric family.

## Prometheus configuration and rules

`deploy/monitoring/prometheus.yml` scrapes Prometheus itself, the API (`local-rag-api` job), node_exporter (`node`) and the GPU exporter (`nvidia-gpu`), every 15 s, and loads `rules/local-rag.rules.yml`. The rules file has four groups: recording rules, application alerts, host alerts and GPU alerts.

*Table: Recording rules.*

| Rule | Expression (summary) |
|---|---|
| `local_rag:http_requests:rate5m` | Request rate by route and status |
| `local_rag:http_errors:ratio_rate5m` | Share of 5xx responses over 5 min |
| `local_rag:http_request_duration_seconds:p95_5m` | HTTP p95 by route |
| `local_rag:retrieval_duration_seconds:p95_5m` | Retrieval p95 by mode |
| `local_rag:llm_request_duration_seconds:p95_5m` | LLM p95 by model |
| `local_rag:answers_without_sources:ratio_rate1h` | Answers without sources over successful `ask` and chat completions, 1 h |

### Alerts and thresholds

The thresholds are starting points chosen for a single-host deployment, not values taken from a publication. Each line states the reasoning so that operators can adapt it to their own baseline.

*Table: Alerts and the reasoning behind their thresholds.*

| Alert | Condition | Severity | Reasoning |
|---|---|---|---|
| `LocalRagApiDown` | `up == 0` for 2 min | critical | Two minutes absorb a restart (`RestartSec=5s`) without paging |
| `LocalRagLlmUnreachable` | `unreachable` or `timeout` errors for 5 min | critical | Every question fails while the LLM is down; 5 min skips a model reload |
| `LocalRagLlmProtocolErrors` | More than 5 `http` or `format` errors in 15 min | warning | Points to a missing model or an incompatible server, not an outage |
| `LocalRagHighErrorRate` | Over 5% of 5xx for 10 min, with at least 0.05 req/s | warning | The traffic floor avoids alerts on one failure out of a few requests |
| `LocalRagSearchLatencyHigh` | `/api/v1/search` p95 over 2 s for 10 min | warning | Search involves no generation; seconds mean an index or disk problem |
| `LocalRagLlmLatencyHigh` | LLM p95 over 240 s for 15 min | warning | 80% of the default `llm.timeout_s` (300 s): timeouts are next |
| `LocalRagContextTruncationSuspected` | Any suspected truncation in 1 h | warning | Truncation is silent and degrades every answer; one event is enough |
| `LocalRagAnswersWithoutSources` | Over 30% for 30 min, at least 20 answers per hour | warning | Signals an empty or stale index, strict ACLs or out-of-corpus usage |
| `LocalRagIndexStale` | Last success older than 26 h | warning | Daily timer plus 2 h margin for the random delay and run time |
| `LocalRagIndexEmpty` | `local_rag_index_chunks == 0` for 30 min | warning | Wrong path, missing read permission or filters that exclude everything |
| `LocalRagWatcherDown` | `local_rag_watch_up == 0` for 5 min | warning | Changes still reach the index through the daily timer, so this is not critical; 5 min absorb a restart (`RestartSec=5s`) and the initial watch setup |
| `LocalRagWatcherPollingFallback` | `local_rag_watch_mode{mode="poll"} == 1` for 30 min, per collection | info | Expected on NFS, CIFS, or sshfs; on a local disk it means the watch limit is exhausted |
| `LocalRagWatcherCollectionError` | `local_rag_watch_mode{mode="error"} == 1` for 10 min, per collection | warning | The collection is neither watched nor polled: usually a sandbox or permission problem |
| `HostDiskAlmostFull` | Under 10% free for 15 min | warning | Leaves room for a backup and a reindexing run |
| `HostDiskWillFillIn24h` | Linear prediction over 6 h reaches 0 within 24 h | warning | Catches a growing log, backup or model directory early |
| `HostMemoryLow` | Under 5% available for 10 min | warning | The LLM server is the first OOM victim |
| `ExporterDown` | `up == 0` for 5 min on node or GPU jobs | warning | Without exporters, host and GPU alerts go silent |
| `GpuMemoryAlmostFull` | Over 95% used for 10 min | warning | A second model or a longer context will fail or spill into RAM |
| `GpuTemperatureHigh` | Over 85 °C for 5 min | warning | Conservative default; compare with the slowdown temperature of the card |

Streaming routes (`/api/v1/ask`, `/v1/chat/completions`) are excluded from the HTTP latency alert because their duration is the whole generation; `LocalRagLlmLatencyHigh` covers them. For the GPU temperature, `nvidia-smi -q -d TEMPERATURE` prints the "GPU Slowdown Temp" of the card: set the threshold a few degrees below it.

### Rule tests

`deploy/monitoring/tests/local-rag.rules.test.yml` feeds synthetic series to `promtool test rules`. Each alert is tested in its firing case, with exact labels and annotations, and the most error-prone ones also in their quiet case: a high error ratio with negligible traffic, a slow streaming route, and an index success 25 h old. Without a local `promtool`, the official image works:

```bash
docker run --rm -v "$PWD/deploy/monitoring:/m:ro" -w /m --entrypoint promtool prom/prometheus \
    test rules tests/local-rag.rules.test.yml
```

On 2026-12-18, with promtool 3.17.0: `check rules` found 22 rules, `test rules` reported SUCCESS, and `check config` accepted `prometheus.yml` with its rule file. On 2026-12-19, after the three watcher alerts were added (firing and quiet cases: heartbeat back, a collection polled for only 10 min), promtool 3.17.0 found 25 rules and `test rules` reported SUCCESS.

## Dashboard

`deploy/monitoring/grafana/dashboards/local-rag.json` (UID `local-rag-overview`) is provisioned from files:

- `grafana/provisioning/datasources/local-rag.yml` declares the Prometheus data source with UID `local-rag-prometheus` at `http://127.0.0.1:9090`;
- `grafana/provisioning/dashboards/local-rag.yml` loads the JSON files from `/var/lib/grafana/dashboards/local-rag`.

*Table: Dashboard rows and panels.*

| Row | Panels |
|---|---|
| Overview | Version, requests per second, 5xx share, answers without sources, oldest index |
| HTTP | Requests by route and status, p50 and p95 latency by route |
| Retrieval and LLM | Retrieval p95 by mode, LLM p50 and p95, LLM errors by kind, tokens per second, suspected truncations, answers without sources |
| Index | Chunks, files and age of the last success per collection |
| Watcher | Watcher up, age of the last heartbeat, watch mode by collection (table), watched directories, pending paths, time since the last file event |

The dashboard uses exactly the eighteen metrics of the contract: the unit test fails if a panel references another metric or if a contract metric is missing. Host and GPU panels are left to the community dashboards of node_exporter and of the chosen GPU exporter. The provisioning was checked on 2026-12-18 in a Grafana 13.4.0 container: the dashboard loaded with its folder and the data source was created.

## Logs

The services log to journald with fixed identifiers (`SyslogIdentifier=`): `local-rag-api`, `local-rag-mcp`, `local-rag-index`, `local-rag-watch` (and `local-rag-backup`). The watcher writes one logfmt-style line per event (`key=value` pairs), which `journalctl -t local-rag-watch | grep collection=docs` filters easily.

```bash
journalctl -t local-rag-api -t local-rag-mcp -f
journalctl -u local-rag-index.service --since yesterday
journalctl -t local-rag-api -p warning -b
```

`deploy/monitoring/journald/50-local-rag.conf` is an example journald drop-in (persistent storage, size cap, retention, rate limit). Its settings apply to the whole host journal.

To centralize logs in Loki, use Grafana Alloy. Promtail reached end of life on March 2, 2026 and its feature development moved to Alloy, as stated on the [Promtail documentation page](https://grafana.com/docs/loki/latest/send-data/promtail/). `deploy/monitoring/alloy/config.alloy` reads the journal with the [`loki.source.journal`](https://grafana.com/docs/alloy/latest/reference/components/loki/loki.source.journal/) component, one source per identifier, maps the `_SYSTEMD_UNIT`, `SYSLOG_IDENTIFIER`, priority and host fields to labels, and pushes to a local Loki at `127.0.0.1:3100`. `alloy validate` and `alloy fmt` (Alloy v1.23.0) accept it.

By default, the API does not log the text of questions (`api.log_questions = false`): questions can contain personal data.

## Runbooks

Each alert carries a `runbook` annotation that points to one of the sections below. Every procedure starts with the same three steps: read the alert labels, look at the dashboard over the last hours, and read the service journal.

```mermaid
flowchart TD
    A["Alert received"] --> B{"Service up?"}
    B -->|"no"| C["API unreachable runbook"]
    B -->|"yes"| D{"LLM errors?"}
    D -->|"yes"| E["LLM unreachable runbook"]
    D -->|"no"| F{"Quality alert?"}
    F -->|"truncation or no sources"| G["Context truncation or<br/>answers without sources"]
    F -->|"no"| H["Host runbooks:<br/>disk, memory, GPU"]
```
*Figure: Triage order. Availability first, then the LLM, then answer quality, then host resources.*

### API unreachable

1. `systemctl status local-rag-api` and `journalctl -u local-rag-api -b -n 100`.
2. A restart loop with a configuration error: check that the file loads, as the service account: `sudo -u local-rag env LOCAL_RAG_CONFIG=/etc/local-rag/config.toml /opt/local-rag/.venv/bin/python -c 'from local_rag.config import load_config; load_config()'`. Restore the previous version if needed: the admin UI and the Ansible role keep backups of the file.
3. "Address already in use": find the process with `ss -ltnp 'sport = :8780'`.
4. The service refuses to start off loopback without a token: check `api.host` and `secrets.env`.
5. If the service is healthy but Prometheus cannot scrape, check `curl -s http://127.0.0.1:8780/metrics | head`.

### LLM unreachable

1. Identify the server from `llm.base_url` and query it: `curl -s <base_url>/models`.
2. `unreachable`: the server is stopped or listens elsewhere (`systemctl status ollama`, `ss -ltnp`).
3. `timeout`: the model is loading, the GPU is saturated or the context is too long; compare with `LocalRagLlmLatencyHigh` and the GPU panels.
4. `http` or `format`: the model name is wrong (compare `llm.model` with the list returned by `<base_url>/models`), or the server is not OpenAI-compatible on this route.
5. The webchat and RAG-as-a-model fail during the outage. Lexical search (`/api/v1/search` in `bm25` or `exact` mode) and the MCP search tools keep working; vector search also fails if the embeddings are served by the same server.

### Error rate

1. Find the route and status: the "Requests by route and status" panel, or `local_rag:http_requests:rate5m`.
2. 5xx on `ask` or chat completions usually follow an LLM incident: see the runbook above.
3. 5xx on search or collections: look for SQLite errors (`database is locked`, disk full) in the journal.
4. After a deployment, roll back (previous wheel, or `local-rag-backup restore` if the index is damaged).

### Latency

1. Search latency: check disk I/O (node_exporter), the index size, and whether a reindexing run overlaps (`systemctl status local-rag-index`).
2. LLM latency: check GPU memory and utilization; a model partly offloaded to the CPU is much slower. Reduce `retrieval.k`, `llm.max_tokens` or the model size.
3. Make sure that only one large model is loaded at a time.

### Context truncation

The API counts a suspected truncation when the number of prompt tokens equals a typical default context size, which suggests that the server cut the prompt silently.

1. Read the model's context size on the server: Ollama `num_ctx`, llama-server `--ctx-size`, vLLM `--max-model-len`.
2. Set the server to the context you need, then set the same value in `llm.context_window`.
3. If memory does not allow it, reduce `retrieval.k` or the chunk size so that the prompt fits.

### Answers without sources

1. Check the collections: `local-rag collections` and the "Chunks by collection" panel. An empty collection triggers `LocalRagIndexEmpty`.
2. Check freshness: `LocalRagIndexStale` and `systemctl list-timers 'local-rag-*'`.
3. Check the ACLs: the groups of the callers must match the `groups` of the collections.
4. If the questions are out of scope, the alert reflects usage, not a fault: adjust the threshold.

### Stale index

1. `systemctl status local-rag-index.service local-rag-index.timer` and `journalctl -u local-rag-index.service -n 200`.
2. Exit code 5: `security.users` is set without `[security.users.local-rag] admin = true`.
3. Permission errors on a source tree under `/home`: install the read-sources drop-in and the ACL (previous chapter).
4. Run it by hand: `systemctl start local-rag-index.service`, then follow the journal.
5. The timer is `Persistent=true`: a run missed while the host was off happens at boot.

### Disk

1. `df -h` and `du -xsh /var/lib/local-rag/* /var/log/journal`.
2. Backups: lower `--keep` in `local-rag-backup.service` (drop-in) and move older copies off the host.
3. Journal: `journalctl --vacuum-size=1G`, and set `SystemMaxUse=` (journald drop-in example).
4. Model weights: remove unused models from the LLM server.

### Memory

1. `free -h` and the top resident processes (`ps aux --sort=-rss | head`).
2. The LLM server usually dominates: use a smaller or more quantized model, or a shorter context.
3. Check `journalctl -k | grep -i oom` for kernel OOM kills.

### Exporters

1. `systemctl status prometheus-node-exporter` (the unit name depends on the distribution) or the GPU exporter service.
2. `curl -s http://127.0.0.1:9100/metrics | head`, or port 9835 or 9400 for the GPU exporter.
3. A GPU exporter that fails after a driver update usually needs a restart.

### GPU

1. `nvidia-smi` for memory, temperature and the processes that use the card.
2. Memory: unload idle models (Ollama `keep_alive`), avoid running the embedding model, the reranker and the LLM on a GPU that cannot hold all three.
3. Temperature: check fans and airflow; compare with the slowdown temperature reported by `nvidia-smi -q -d TEMPERATURE`, and lower the power limit if needed.

### Watcher down

`local_rag_watch_up` has been 0 for 5 min: the watcher status file has not been refreshed for more than three heartbeat periods. New and changed files are not reindexed until the next `local-rag-index.timer` run.

1. `systemctl status local-rag-watch` and `journalctl -u local-rag-watch -b -n 200`.
2. `inactive (dead)` or `failed` with status 2 or 5: the unit does not restart on these codes (`RestartPreventExitStatus=2 5`). Code 2 is a configuration error: check that the file loads (see the "API unreachable" runbook). Code 5 is an access refusal: with `security.users` set, the `local-rag` account needs `admin = true`. Fix the cause, then `systemctl restart local-rag-watch`.
3. `Watchdog timeout` in the journal: the process stopped sending `WATCHDOG=1` within `WatchdogSec=60`; systemd killed and restarted it. Repeated timeouts point to a hung indexing batch (slow embeddings server, locked SQLite database): check `LocalRagLlmUnreachable` and the API journal.
4. The unit is `activating` for minutes: setting up watches on a very large tree takes time before `READY=1` (`TimeoutStartSec=5min`). Reduce the watched trees with `exclude`, or set `watch = false` on the largest collection.
5. The service is active but the metric stays at 0: compare `heartbeat_at` in `/var/lib/local-rag/watch-status.json` with the current time, and check that `watch.status_file` is the same file for the API and the watcher.

### Watcher polling fallback

A collection has been in `poll` mode for 30 min. Changes are still indexed, but only every `watch.poll_fallback_s` (300 s by default), and each poll walks the whole tree. This alert is informational.

1. Find the cause in the journal: `journalctl -t local-rag-watch | grep -i poll`.
2. Network or FUSE filesystem (NFS, CIFS/SMB, sshfs, `fuse.*`): inotify does not see changes made by other hosts, so polling is the expected mode. Silence the alert for that collection, or lower `watch.poll_fallback_s` if the delay matters.
3. Local filesystem: the watch limit is exhausted. Compare the "Watched directories" panel with `cat /proc/sys/fs/inotify/max_user_watches`, then raise the limit as described in the previous chapter (sysctl drop-in, or the `local_rag_inotify_max_user_watches` Ansible variable) and restart the watcher.
4. Reduce the number of watched directories: exclude generated trees (`**/node_modules/**`, `**/.git/**`, build outputs).

### Watcher collection error

A collection has been in `error` mode for 10 min: it is neither watched nor polled.

1. Read the reason: `last_error` of the collection in `/var/lib/local-rag/watch-status.json`, or `GET /api/v1/admin/watch` with the admin token.
2. Path missing or unreadable by the service: under `/home`, install the read-sources drop-in for `local-rag-watch.service` too, and grant the ACL (previous chapter). Check with `sudo -u local-rag ls <path>`.
3. Path removed on purpose: delete the collection from the admin UI, or set `watch = false`.
4. After the fix, `systemctl restart local-rag-watch` (a drop-in change needs `systemctl daemon-reload` first).
