"""install.sh --portable DIR: self-contained install, end to end.

Fast checks (always run, no network): dry run, refusal of a non-empty foreign directory,
uninstall guard (marker file required).

Real install (opt-in, needs network access to PyPI for the server/mcp dependencies, or a
wheelhouse):

    LOCAL_RAG_PORTABLE_TESTS=1 python3 -m unittest tests.integration.test_deploy_portable -v
    LOCAL_RAG_WHEELHOUSE=/path/to/wheelhouse ...     # offline: install.sh --wheelhouse

The real install runs with HOME, XDG_* and TMPDIR pointed at empty temporary directories
and checks that they stay empty, then (when "local-rag up" exists) starts the platform in
the background, waits for /healthz, drops a file into a watched source, waits until the
watcher has indexed it, finds it with "local-rag search", and stops everything.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INSTALL = ROOT / "install.sh"
REAL = os.environ.get("LOCAL_RAG_PORTABLE_TESTS") == "1" or bool(os.environ.get("LOCAL_RAG_WHEELHOUSE"))


def snapshot(path: Path) -> set[str]:
    """Relative paths of every entry under *path*."""
    return {str(p.relative_to(path)) for p in path.rglob("*")}


def source_tree_state() -> dict[str, float]:
    """Build artifacts an in-place build would create or touch in the repository."""
    state: dict[str, float] = {}
    for pattern in ("build", "src/*.egg-info", "src/*.egg-info/*"):
        for p in ROOT.glob(pattern):
            state[str(p.relative_to(ROOT))] = p.stat().st_mtime
    return state


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class PortableFastTest(unittest.TestCase):
    """No pip, no network: argument handling and safety guards."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="lr-portable-fast-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def run_install(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "NO_COLOR": "1"}
        return subprocess.run(["bash", str(INSTALL), *args], capture_output=True, text=True,
                              env=env, timeout=120, check=False)

    def test_dry_run_changes_nothing(self):
        target = self.tmp / "rag"
        r = self.run_install("--portable", str(target), "--sources", str(self.tmp))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("[plan]", r.stdout)
        self.assertIn(f"{target}/bin/local-rag up", r.stdout)
        self.assertIn(f"{target}/bin/local-rag token admin", r.stdout)
        self.assertIn("http://127.0.0.1:8780/admin", r.stdout)
        self.assertFalse(target.exists())

    def test_refuses_foreign_non_empty_directory(self):
        (self.tmp / "keep.txt").write_text("x")
        r = self.run_install("--portable", str(self.tmp), "--yes")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertEqual(snapshot(self.tmp), {"keep.txt"})

    def test_uninstall_requires_marker(self):
        (self.tmp / "keep.txt").write_text("x")
        r = self.run_install("--portable", str(self.tmp), "--uninstall", "--yes")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertTrue((self.tmp / "keep.txt").exists())

    def test_option_conflicts(self):
        self.assertEqual(self.run_install("--portable", str(self.tmp / "x"), "--user").returncode, 2)
        self.assertEqual(self.run_install("--user", "--sources", "/srv").returncode, 2)
        self.assertEqual(self.run_install("--portable", str(self.tmp / "x"), "--purge").returncode, 2)
        self.assertEqual(self.run_install("--portable", "/").returncode, 2)


@unittest.skipUnless(REAL, "set LOCAL_RAG_PORTABLE_TESTS=1 or LOCAL_RAG_WHEELHOUSE (pip install, slow)")
class PortableInstallTest(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.base = Path(tempfile.mkdtemp(prefix="lr-portable-"))
        cls.home = cls.base / "home"
        cls.tmpdir = cls.base / "tmp"
        cls.dir = cls.base / "rag"
        cls.src = cls.base / "sources" / "Team Docs"
        for d in (cls.home, cls.tmpdir, cls.src):
            d.mkdir(parents=True)
        (cls.src / "intro.md").write_text("# Intro\n\nThe portable install keeps everything in one directory.\n")
        cls.env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8", "NO_COLOR": "1",
            "HOME": str(cls.home), "TMPDIR": str(cls.tmpdir),
            "XDG_CONFIG_HOME": str(cls.home / ".config"), "XDG_DATA_HOME": str(cls.home / ".local/share"),
            "XDG_CACHE_HOME": str(cls.home / ".cache"), "XDG_STATE_HOME": str(cls.home / ".local/state"),
            "PIP_NO_CACHE_DIR": "1",
        }
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "no_proxy", "NO_PROXY"):
            if key in os.environ:
                cls.env[key] = os.environ[key]
        cls.repo_before = source_tree_state()
        args = ["bash", str(INSTALL), "--portable", str(cls.dir), "--sources", str(cls.src), "--yes"]
        if os.environ.get("LOCAL_RAG_WHEELHOUSE"):
            args += ["--wheelhouse", os.environ["LOCAL_RAG_WHEELHOUSE"]]
        cls.first = subprocess.run(args, capture_output=True, text=True, env=cls.env, timeout=1800, check=False)
        cls.second = subprocess.run(args, capture_output=True, text=True, env=cls.env, timeout=1800, check=False)
        cls.supervisor_started = False

    @classmethod
    def tearDownClass(cls) -> None:
        wrapper = cls.dir / "bin" / "local-rag"
        if cls.supervisor_started and wrapper.exists():
            subprocess.run([str(wrapper), "down"], env=cls.env, capture_output=True, timeout=60, check=False)
        shutil.rmtree(cls.base, ignore_errors=True)

    def lr(self, *args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
        return subprocess.run([str(self.dir / "bin" / "local-rag"), *args], capture_output=True, text=True,
                              env=self.env, timeout=timeout, check=False)

    def test_1_install(self):
        out = self.first.stdout + self.first.stderr
        self.assertEqual(self.first.returncode, 0, out[-4000:])
        self.assertEqual(self.second.returncode, 0, (self.second.stdout + self.second.stderr)[-4000:])
        for rel in (".local-rag-portable", ".venv/bin/local-rag", "config.toml", "secrets.env", "README.txt",
                    "bin/local-rag", "data", "data/sources.toml"):
            self.assertTrue((self.dir / rel).exists(), rel)
        self.assertFalse((self.dir / ".build").exists(), "temporary build directory left behind")
        self.assertEqual((self.dir / "secrets.env").stat().st_mode & 0o777, 0o600)
        secrets = dict(line.split("=", 1) for line in (self.dir / "secrets.env").read_text().split())
        self.assertEqual(set(secrets), {"LOCAL_RAG_API_TOKEN", "LOCAL_RAG_ADMIN_TOKEN", "LOCAL_RAG_MCP_TOKEN"})
        for value in secrets.values():
            self.assertGreaterEqual(len(value), 32)
            self.assertNotIn(value, out + self.second.stdout + self.second.stderr, "secret printed")
        config = (self.dir / "config.toml").read_text()
        data = self.dir / "data"
        for line in (f'db = "{data}/index.db"', f'data_dir = "{data}"', f'sources_file = "{data}/sources.toml"',
                     f'status_file = "{data}/watch-status.json"', f'code_grammar_dir = "{data}/grammars"'):
            self.assertIn(line, config)
        self.assertNotIn("[collections.", config)
        self.assertIn("[collections.team-docs]", (data / "sources.toml").read_text())
        self.assertIn("(already done) source team-docs", self.second.stdout)

    def test_2_nothing_written_outside_dir(self):
        self.assertEqual(self.first.returncode, 0)
        self.assertEqual(snapshot(self.home), set(), "files written to HOME")
        self.assertEqual(snapshot(self.tmpdir), set(), "files left in TMPDIR")
        self.assertEqual(source_tree_state(), self.repo_before, "build artifacts written to the source tree")

    def test_3_up_watch_search_down(self):
        self.assertEqual(self.first.returncode, 0)
        if self.lr("up", "--help").returncode != 0:
            self.skipTest("'local-rag up' is not available in this version of the CLI")
        # Deterministic run: BM25 only, whatever the host's Ollama serves.
        cfg = self.dir / "config.toml"
        cfg.write_text(cfg.read_text().replace("enabled = true            # bge-m3", "enabled = false  # bge-m3"))
        port = free_port()
        r = self.lr("up", "--background", "--port", str(port), timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        type(self).supervisor_started = True
        deadline = time.monotonic() + 90
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                    if resp.status == 200:
                        break
            except OSError:
                pass
            self.assertLess(time.monotonic(), deadline, "API not healthy after 90 s")
            time.sleep(1)
        self.assertEqual(self.lr("ps").returncode, 0)
        token = self.lr("token", "admin")
        self.assertEqual(token.returncode, 0, token.stderr)
        self.assertGreaterEqual(len(token.stdout.strip()), 32)

        word = "quokkaportablewatch"
        (self.src / "new-file.md").write_text(f"# New\n\nThe {word} appears only in this file.\n")
        deadline = time.monotonic() + 120
        while True:
            hit = self.lr("search", word, "--mode", "bm25", timeout=60)
            if hit.returncode == 0 and "new-file.md" in hit.stdout:
                break
            self.assertLess(time.monotonic(), deadline,
                            f"watcher did not index the new file within 120 s:\n{hit.stdout}\n{hit.stderr}")
            time.sleep(2)

        r = self.lr("down", timeout=90)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        type(self).supervisor_started = False
        self.assertEqual(self.lr("ps").returncode, 3)

    def test_4_uninstall(self):
        self.assertEqual(self.first.returncode, 0)
        if type(self).supervisor_started:
            self.lr("down", timeout=90)
        r = subprocess.run(["bash", str(INSTALL), "--portable", str(self.dir), "--uninstall", "--yes"],
                           capture_output=True, text=True, env=self.env, timeout=120, check=False)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse(self.dir.exists())
        self.assertTrue((self.src / "intro.md").exists(), "sources must never be deleted")


if __name__ == "__main__":
    unittest.main()
