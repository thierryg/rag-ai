"""Static checks of the Docker Compose stack (compose.yaml, deploy/docker/).

Parses the YAML with PyYAML when available; the textual checks run everywhere.
The runtime checks (build, start, ask, watcher, MCP, Prometheus, Grafana) are
described in chapter 21, "Validation of the compose stack".
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCKER = ROOT / "deploy" / "docker"
COMPOSE = ROOT / "compose.yaml"
OVERRIDES = ["compose.gpu.yaml", "compose.host-llm.yaml", "compose.subnet.yaml", "compose.local.yaml",
             "compose.llamacpp.yaml", "compose.local-ai.yaml", "compose.local-ai-host.yaml"]

try:
    import yaml
except ImportError:  # pragma: no cover - depends on the interpreter
    yaml = None


class ComposeText(unittest.TestCase):
    def setUp(self):
        self.text = COMPOSE.read_text(encoding="utf-8")

    def test_published_ports_are_loopback_only(self):
        ports = re.findall(r'"(\S*:\S*:\d+)"', self.text)
        self.assertTrue(ports, "no published port found")
        for p in ports:
            self.assertTrue(p.startswith("127.0.0.1:"), p)
        self.assertNotRegex(self.text, r'^\s*-\s*"?\d+:\d+', "port published on all interfaces")

    def test_no_inline_secret(self):
        for line in self.text.splitlines():
            if re.search(r"(TOKEN|PASSWORD|SECRET)[A-Z_]*\s*:", line) and "_FILE" not in line \
                    and "__FILE" not in line:
                self.fail(f"inline secret: {line.strip()}")
        self.assertIn("deploy/docker/secrets/", (ROOT / ".gitignore").read_text(encoding="utf-8"))

    def test_referenced_files_exist(self):
        for rel in re.findall(r"\./(deploy/[\w./-]+)", self.text):
            self.assertTrue((ROOT / rel.split(":")[0]).exists(), rel)
        for name in OVERRIDES:
            self.assertTrue((DOCKER / name).exists(), name)


@unittest.skipIf(yaml is None, "PyYAML not installed")
class ComposeModel(unittest.TestCase):
    def setUp(self):
        self.c = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))

    def test_rag_service_is_hardened(self):
        rag = self.c["services"]["local-rag"]
        self.assertTrue(rag["read_only"])
        self.assertEqual(rag["cap_drop"], ["ALL"])
        self.assertIn("no-new-privileges:true", rag["security_opt"])
        self.assertTrue(any(v.endswith(":/sources:ro") for v in rag["volumes"]))
        self.assertTrue(any(v.endswith("config.toml:ro") for v in rag["volumes"]))

    def test_tokens_come_from_secret_files(self):
        env = self.c["services"]["local-rag"]["environment"]
        for var in ("LOCAL_RAG_API_TOKEN", "LOCAL_RAG_ADMIN_TOKEN", "LOCAL_RAG_MCP_TOKEN"):
            self.assertNotIn(var, env)
            self.assertTrue(env[f"{var}_FILE"].startswith("/run/secrets/"))

    def test_monitoring_is_opt_in(self):
        for name in ("prometheus", "grafana"):
            self.assertEqual(self.c["services"][name]["profiles"], ["monitoring"])

    def test_overrides_parse(self):
        class Loader(yaml.SafeLoader):
            pass
        # Compose-specific merge tags (!reset, !override) are plain values for this check.
        for tag in ("!reset", "!override"):
            Loader.add_constructor(tag, lambda loader, node: None)
        for name in OVERRIDES:
            self.assertIsInstance(yaml.load((DOCKER / name).read_text(encoding="utf-8"), Loader), dict)


class ImageFiles(unittest.TestCase):
    def test_dockerfile_runs_unprivileged(self):
        text = (DOCKER / "Dockerfile").read_text(encoding="utf-8")
        users = re.findall(r"^USER\s+(\S+)", text, re.M)
        self.assertEqual(users[-1], "local-rag")
        self.assertIn("HEALTHCHECK", text)

    def test_entrypoint_is_executable_and_does_not_echo_secrets(self):
        ep = DOCKER / "docker-entrypoint.sh"
        self.assertTrue(ep.stat().st_mode & stat.S_IXUSR)
        text = ep.read_text(encoding="utf-8")
        self.assertNotRegex(text, r"echo[^\n]*\$value")
        self.assertIn('exec "$@"', text)

    def test_container_config(self):
        cfg = tomllib.loads((DOCKER / "config.toml").read_text(encoding="utf-8"))
        self.assertEqual(cfg["security"]["source_roots"], ["/sources"])
        self.assertEqual(cfg["collections"]["docs"]["path"], "/sources")
        self.assertIn("http://local-rag:8780", cfg["api"]["allowed_origins"])
        self.assertNotIn("token", str(cfg.get("api", {})).lower().replace("token_env", ""))

    def test_dockerignore_whitelists_context(self):
        lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[1] if lines[0].startswith("#") else lines[0], "**")


class LocalStack(unittest.TestCase):
    """deploy/docker/rag-local.sh + compose.local.yaml + config.local.toml (local test stack)."""

    def test_local_config_has_docs_and_code_collections(self):
        cfg = tomllib.loads((DOCKER / "config.local.toml").read_text(encoding="utf-8"))
        cols = cfg["collections"]
        self.assertEqual(cols["docs"]["path"], "/sources/docs")
        self.assertEqual(cols["code"]["path"], "/sources/code")
        self.assertIn("*.md", cols["docs"]["include"])
        self.assertIn("*.py", cols["code"]["include"])
        self.assertEqual(cfg["security"]["source_roots"], ["/sources"])
        self.assertNotIn("token", str(cfg.get("api", {})).lower())
        # CPU hosts: small embedding batches with a long timeout (a timed-out batch stalls indexing).
        self.assertLessEqual(cfg["embeddings"]["batch_size"], 8)
        self.assertGreaterEqual(cfg["embeddings"]["timeout_s"], 600)

    def test_override_uses_its_own_index_volume(self):
        text = (DOCKER / "compose.local.yaml").read_text(encoding="utf-8")
        self.assertIn("rag-data-local:/var/lib/local-rag", text)

    def test_override_keeps_sources_read_only_and_secrets_in_files(self):
        text = (DOCKER / "compose.local.yaml").read_text(encoding="utf-8")
        mounts = [m for m in re.findall(r"^\s*-\s*(.+)$", text, re.M) if "/sources" in m or "config.toml" in m]
        self.assertEqual(len(mounts), 4)
        for m in mounts:
            self.assertTrue(m.endswith(":ro"), m)
        self.assertNotIn("ports:", text)
        self.assertEqual(len(re.findall(r"/secrets/\w+\.token", text)), 3)

    def test_launcher_is_executable_and_never_echoes_tokens(self):
        script = DOCKER / "rag-local.sh"
        self.assertTrue(script.stat().st_mode & stat.S_IXUSR)
        text = script.read_text(encoding="utf-8")
        self.assertIn("set -euo pipefail", text)
        self.assertNotRegex(text, r"echo[^\n]*\$tok")
        for cmd in ("up", "test", "search", "ask", "status", "down", "purge"):
            self.assertRegex(text, rf"(?m)^\s*{cmd}\)", cmd)

    def test_root_wrappers_call_the_launcher(self):
        for name, cmd in (("docker-up.sh", "rag-local.sh\" up"), ("docker-down.sh", "rag-local.sh\" down")):
            script = ROOT / name
            self.assertTrue(script.stat().st_mode & stat.S_IXUSR, name)
            self.assertIn(cmd, script.read_text(encoding="utf-8"), name)

    def test_smoke_test_is_stdlib_only(self):
        text = (DOCKER / "smoke_test.py").read_text(encoding="utf-8")
        imports = set(re.findall(r"^(?:import|from)\s+([\w.]+)", text, re.M))
        self.assertLessEqual(imports, {"__future__", "argparse", "json", "sys", "time",
                                       "urllib.error", "urllib.request", "pathlib"})


class LlamaCppStack(unittest.TestCase):
    """deploy/docker/compose.llamacpp.yaml: llama-server LLM + embeddings + reranker for RAG."""

    def setUp(self) -> None:
        self.text = (DOCKER / "compose.llamacpp.yaml").read_text(encoding="utf-8")

    def test_three_servers_one_per_role(self):
        for svc, flag in (("llm", "--jinja"), ("embed", "--embedding"), ("rerank", "--reranking")):
            self.assertRegex(self.text, rf"(?ms)^  {svc}:\n.*?- {flag}\b", svc)

    def test_servers_are_not_published_and_hardened(self):
        self.assertNotRegex(self.text, r"(?m)^\s*ports:")
        for key in ("read_only: true", "cap_drop: [ALL]", "no-new-privileges:true", "LLAMA_CACHE: /models"):
            self.assertIn(key, self.text)

    def test_rag_uses_them_with_reranking(self):
        for line in ("LOCAL_RAG_LLM_URL: http://llm:8080/v1", "LOCAL_RAG_EMBED_URL: http://embed:8080/v1",
                     "LOCAL_RAG_RERANK_URL: http://rerank:8080/v1", 'LOCAL_RAG_RERANK: "true"'):
            self.assertIn(line, self.text)
        self.assertIn("rag-data-llamacpp:/var/lib/local-rag", self.text)   # own index
        self.assertRegex(self.text, r"(?ms)^  ollama:\n\s+profiles:")       # Ollama not started

    def test_launcher_option(self):
        text = (DOCKER / "rag-local.sh").read_text(encoding="utf-8")
        self.assertIn("--llamacpp) engine=llamacpp", text)
        self.assertIn('files+=(-f "$here/compose.llamacpp.yaml")', text)

    def test_config_reaches_a_running_container(self):
        """A single bind-mounted file keeps its inode: rewrite in place, then recreate local-rag."""
        text = (DOCKER / "rag-local.sh").read_text(encoding="utf-8")
        self.assertIn('cat "$here/config.local.toml" >"$runtime/config.toml"', text)
        self.assertNotIn('install -m 0644 "$here/config.local.toml"', text)
        self.assertIn("--force-recreate local-rag", text)

    def test_rerank_budget_fits_a_cpu(self):
        import tomllib
        rr = tomllib.loads((DOCKER / "config.local.toml").read_text(encoding="utf-8"))["rerank"]
        self.assertLessEqual(rr["candidates"], 12)
        self.assertGreaterEqual(rr["timeout_s"], 60)


class LocalAiStack(unittest.TestCase):
    """compose.local-ai*.yaml and docker-{up,down}-with{,out}-llm.sh: models served by local-ai."""

    def test_no_llm_container_and_own_index(self):
        for name in ("compose.local-ai.yaml", "compose.local-ai-host.yaml"):
            text = (DOCKER / name).read_text(encoding="utf-8")
            for svc in ("ollama", "ollama-pull"):
                self.assertRegex(text, rf"(?m)^  {svc}:\n\s+profiles:", name)
            self.assertIn("rag-data-local-ai:/var/lib/local-rag", text)

    def test_single_external_network(self):
        """A second network was sometimes lost when the container was recreated."""
        text = (DOCKER / "compose.local-ai.yaml").read_text(encoding="utf-8")
        self.assertRegex(text, r"(?s)\nnetworks:\n.*?  default:\n    external: true")
        self.assertNotRegex(text, r"(?m)^    networks:")

    def test_key_is_a_secret_file(self):
        text = (DOCKER / "compose.local-ai-host.yaml").read_text(encoding="utf-8")
        self.assertIn("LOCAL_RAG_LLM_KEY_FILE: /run/secrets/local_ai_key", text)
        self.assertIn("LOCAL_RAG_LLM_KEY", (DOCKER / "docker-entrypoint.sh").read_text(encoding="utf-8"))

    def test_wrappers(self):
        for name, call in (("docker-up-with-llm.sh", 'docker-up.sh" "$@"'),
                           ("docker-up-without-llm.sh", 'docker-up.sh" --local-ai "$@"'),
                           ("docker-down-with-llm.sh", 'rag-local.sh" expect with-llm'),
                           ("docker-down-without-llm.sh", 'rag-local.sh" expect without-llm')):
            script = ROOT / name
            self.assertTrue(script.stat().st_mode & stat.S_IXUSR, name)
            self.assertIn(call, script.read_text(encoding="utf-8"), name)


@unittest.skipUnless(shutil.which("bash") and shutil.which("rsync"), "bash and rsync needed")
class LauncherSources(unittest.TestCase):
    """rag-local.sh up --source, with fake docker, curl and findmnt commands."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.home, self.run_dir = self.base / "home", self.base / "runtime"
        repo = self.base / "repo"
        (repo / "deploy").mkdir(parents=True)
        shutil.copytree(DOCKER, repo / "deploy" / "docker", ignore=shutil.ignore_patterns("secrets"))
        (repo / "docs" / "chapters").mkdir(parents=True)
        (repo / "src").mkdir()
        self.script = repo / "deploy" / "docker" / "rag-local.sh"
        for d in ("My Wiki", "notes", ".ssh"):
            (self.home / d).mkdir(parents=True)
        (self.home / "notes" / "a.md").write_text("x", encoding="utf-8")
        stubs = self.base / "bin"
        stubs.mkdir()
        for name, body in (("docker", f'echo "$*" >>"{self.base}/docker.log"'), ("curl", "exit 0"),
                           ("findmnt", 'echo "${FAKE_FS:-ext4}"')):
            (stubs / name).write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
            (stubs / name).chmod(0o755)
        self.env = {**os.environ, "HOME": str(self.home), "RAG_RUNTIME": str(self.run_dir),
                    "PATH": f"{stubs}:{os.environ['PATH']}"}
        self.yaml = self.run_dir / "compose.sources.yaml"

    def up(self, *args, ok=True, **env):
        r = subprocess.run(["bash", str(self.script), "up", "--no-build", *args], env={**self.env, **env},
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode == 0, ok, r.stdout + r.stderr)
        return r.stdout + r.stderr

    def mounts(self):
        return dict(re.findall(r'read_only: true, target: (\S+), source: (".*")}', self.yaml.read_text(encoding="utf-8")))

    def test_mounts_are_read_only_remembered_and_forgotten(self):
        self.up("--source", str(self.home / "My Wiki"), "--source", "n=~/notes")
        want = {"/sources/my-wiki": json.dumps(str(self.home / "My Wiki")),
                "/sources/n": json.dumps(str(self.home / "notes"))}
        self.assertEqual(self.mounts(), want)
        self.assertIn(str(self.yaml), (self.base / "docker.log").read_text(encoding="utf-8"))
        self.assertIn("Reusing", self.up())
        self.assertEqual(self.mounts(), want)
        self.up("--source", str(self.home / "notes"))
        self.assertEqual(list(self.mounts()), ["/sources/notes"])
        self.assertFalse((self.run_dir / "sources" / "n").exists())
        self.up("--no-source")
        self.assertFalse(self.yaml.exists())
        self.assertTrue((self.home / "notes" / "a.md").exists())

    def test_fuse_source_is_copied(self):
        self.up("--source", str(self.home / "notes"), FAKE_FS="fuse.sshfs")
        copy = self.run_dir / "sources" / "notes"
        self.assertEqual(self.mounts(), {"/sources/notes": json.dumps(str(copy))})
        self.assertTrue((copy / "a.md").exists())
        self.up("--no-source")
        self.assertFalse(copy.exists())
        self.assertTrue((self.home / "notes" / "a.md").exists())

    def test_interrupted_copy_is_removed_and_keys_are_not_copied(self):
        (self.home / "notes" / "vm" / ".ssh").mkdir(parents=True)
        (self.home / "notes" / "vm" / ".ssh" / "id").write_text("k", encoding="utf-8")
        (self.home / "notes" / ".bash_history").write_text("h", encoding="utf-8")
        rsync = self.base / "bin" / "rsync"
        rsync.write_text(f'#!/bin/sh\n"{shutil.which("rsync")}" "$@"\ncase "$*" in *notes*) exit 20;; esac\n', encoding="utf-8")
        rsync.chmod(0o755)
        self.up("--source", str(self.home / "notes"), ok=False, FAKE_FS="fuse.sshfs")
        copy = self.run_dir / "sources" / "notes"
        self.assertEqual(sorted(str(p.relative_to(copy)) for p in copy.rglob("*")), ["a.md", "vm"])
        rsync.unlink()
        self.up("--source", str(self.home / "My Wiki"))
        self.assertFalse(copy.exists())
        self.assertEqual(list(self.mounts()), ["/sources/my-wiki"])

    def test_refusals_change_nothing(self):
        (self.home / "remote" / ".ssh").mkdir(parents=True)
        for args in (["--source", str(self.home)], ["--source", str(self.base)], ["--source", "/"],
                     ["--source", str(self.home / ".ssh")], ["--source", str(self.home / "remote")], ["--source", str(self.home / "missing")],
                     ["--source", f"docs={self.home}/notes"], ["--source", str(self.home / "notes"), "--no-source"],
                     ["--source", f"x={self.home}/notes", "--source", f"x={self.home}/My Wiki"]):
            self.up(*args, ok=False)
            self.assertFalse(self.run_dir.exists(), args)


if __name__ == "__main__":
    unittest.main()
