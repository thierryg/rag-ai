# Deployment artifacts

Operations guide: `docs/chapters/21-installation-operations.md` (install, update, backup, proxy, uninstall) and `docs/chapters/22-monitoring.md` (metrics, alerts, dashboard, logs, runbooks). Locations, ports and metric names: `docs/architecture/CONTRACTS.md`.

| Path | Content |
|---|---|
| `../install.sh` | Installer: dry run by default, `--system` or `--user`, `--yes` to apply |
| `config/` | `config.example.toml` (every key, commented, no secret) and `secrets.env.example` (names only) |
| `systemd/system/`, `systemd/user/` | Hardened api, mcp, index and backup units and timers |
| `systemd/dropins/` | Drop-in to read sources under `/home` |
| `backup/local-rag-backup` | Hot SQLite backup, integrity check, rotation, restore |
| `proxy/` | Caddy and nginx examples (TLS, headers, SSE, `/metrics` blocked) |
| `monitoring/` | `prometheus.yml`, rules and their promtool tests, Grafana provisioning and dashboard, Alloy and journald examples |
| `ansible/` | `site.yml`, roles `local_rag` and `local_rag_monitoring`, container tests |

Checks:

```bash
shellcheck install.sh
python3 -m unittest tests.unit.test_deploy_config tests.unit.test_deploy_backup tests.unit.test_deploy_monitoring
docker run --rm -v "$PWD/deploy/monitoring:/m:ro" -w /m --entrypoint promtool prom/prometheus test rules tests/local-rag.rules.test.yml
(cd deploy/ansible && ansible-lint --profile production && ansible-playbook --syntax-check site.yml)
LOCAL_RAG_DOCKER_TESTS=1 python3 -m unittest tests.integration.test_deploy_install   # slow, needs docker
deploy/ansible/tests/run-docker-tests.sh                                             # slow, needs docker
```
