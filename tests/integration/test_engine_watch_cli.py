"""End-to-end: ``local-rag watch`` as a subprocess, then ``local-rag search`` finds new files.

Also measures the save-to-searchable latency (printed on stderr) and exercises the local
supervisor (``local-rag up --background`` / ``ps`` / ``down``) when uvicorn is installed.

    python3 -m unittest discover -s tests/integration -p 'test_engine_watch*.py'
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import signal
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
LINUX = sys.platform.startswith("linux")


def wait_until(pred, timeout: float = 15.0, step: float = 0.05):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = pred()
        if value:
            return value
        time.sleep(step)
    return pred()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(LINUX, "inotify is Linux-only")
class WatchCliTest(unittest.TestCase):
    debounce_s = 2.0              # the shipped default: the measured latency is the real one

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(subprocess.run, ["rm", "-rf", str(self.tmp)])
        self.docs = self.tmp / "docs"
        self.docs.mkdir()
        (self.docs / "seed.md").write_text("# Seed\nseedword\n")
        self.data = self.tmp / "data"
        self.config = self.tmp / "config.toml"
        self.config.write_text(f"""
[paths]
db = "{self.data}/index.db"
[watch]
debounce_s = {self.debounce_s}
heartbeat_s = 1
[collections.docs]
path = "{self.docs}"
groups = ["public"]
""")
        home = self.tmp / "home"
        home.mkdir()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("LOCAL_RAG_", "XDG_"))}
        self.env.update(LOCAL_RAG_CONFIG=str(self.config), HOME=str(home), NO_COLOR="1",
                        PYTHONPATH=str(ROOT / "src"), PYTHONUNBUFFERED="1")
        self.env.pop("NOTIFY_SOCKET", None)
        self.procs: list[subprocess.Popen] = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    p.wait(10)
            if p.poll() is None:
                p.kill()
                p.wait()

    def cli(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        r = subprocess.run([sys.executable, "-m", "local_rag", *args], env=self.env, capture_output=True,
                           text=True, timeout=60)
        if check and r.returncode != 0:
            self.fail(f"local-rag {' '.join(args)} -> {r.returncode}\n{r.stdout}\n{r.stderr}")
        return r

    def start_watch(self, *extra: str) -> subprocess.Popen:
        log = open(self.tmp / "watch.log", "w")
        p = subprocess.Popen([sys.executable, "-m", "local_rag", "watch", *extra], env=self.env,
                             stdout=log, stderr=log)
        log.close()
        self.procs.append(p)
        status = self.data / "watch-status.json"

        def ready():
            with contextlib.suppress(OSError, ValueError):
                s = json.loads(status.read_text())
                c = s["collections"].get("docs", {})
                return c.get("mode") == "inotify" and c.get("last_index_at") and s
            return None
        self.assertTrue(wait_until(ready, 20), (self.tmp / "watch.log").read_text())
        return p

    def search(self, word: str, *extra: str) -> list[str]:
        r = self.cli("search", word, "--json", "-m", "bm25", *extra)
        return [h["path"] for h in json.loads(r.stdout)]

    def indexed(self, rel: str) -> bool:
        con = sqlite3.connect(f"file:{self.data}/index.db?mode=ro", uri=True, timeout=5)
        try:
            return con.execute("SELECT 1 FROM files WHERE path = ?", (rel,)).fetchone() is not None
        except sqlite3.OperationalError:
            return False
        finally:
            con.close()

    def test_new_files_become_searchable(self):
        p = self.start_watch()
        self.assertEqual(self.search("seedword"), ["seed.md"])          # initial incremental rescan
        latencies = []
        for i in range(5):
            rel = f"sub{i}/note{i}.md"
            (self.docs / f"sub{i}").mkdir()
            t0 = time.monotonic()
            (self.docs / rel).write_text(f"# Note\nwatchword{i} appears here\n")
            self.assertTrue(wait_until(lambda: self.indexed(rel), 15), rel)
            latencies.append(time.monotonic() - t0)
            self.assertEqual(self.search(f"watchword{i}"), [rel])
            time.sleep(0.3)
        print(f"\nsave-to-searchable latency (debounce_s={self.debounce_s}): "
              f"median {statistics.median(latencies):.2f} s, max {max(latencies):.2f} s, "
              f"samples {[round(x, 2) for x in latencies]}", file=sys.stderr)
        self.assertLess(max(latencies), self.debounce_s + 5)
        # Deletion, then a collection added through the managed sources file.
        (self.docs / "seed.md").unlink()
        self.assertTrue(wait_until(lambda: self.search("seedword") == [], 15))
        other = self.tmp / "other"
        other.mkdir()
        from local_rag import sources
        from local_rag.config import load_config
        sources.upsert(load_config([self.config]), "other", {"path": str(other), "groups": ["public"]})
        time.sleep(0.5)
        (other / "o.md").write_text("otherword\n")
        self.assertTrue(wait_until(lambda: self.search("otherword", "-c", "other") == ["o.md"], 20))
        # Clean stop on SIGTERM.
        p.send_signal(signal.SIGTERM)
        self.assertEqual(p.wait(15), 0)
        log = (self.tmp / "watch.log").read_text()
        self.assertIn("event=stopped", log)
        self.assertNotIn("watchword", log)                              # never logs file contents

    def test_once(self):
        r = subprocess.run([sys.executable, "-m", "local_rag", "watch", "--once"], env=self.env,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        status = json.loads((self.data / "watch-status.json").read_text())
        self.assertTrue(status["collections"]["docs"]["last_index_ok"])
        self.assertEqual(self.search("seedword"), ["seed.md"])

    def test_access_denied_exit_code(self):
        with open(self.config, "a") as fh:
            fh.write("[security.users.somebody-else]\nadmin = true\n")
        r = subprocess.run([sys.executable, "-m", "local_rag", "watch", "--once"], env=self.env,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 5, r.stderr)


@unittest.skipUnless(LINUX and importlib.util.find_spec("uvicorn") and importlib.util.find_spec("starlette"),
                     "local-rag serve needs the [server] extra")
class SupervisorTest(unittest.TestCase):
    setUp = WatchCliTest.setUp
    tearDown = WatchCliTest.tearDown
    cli = WatchCliTest.cli
    search = WatchCliTest.search
    debounce_s = 0.5

    def test_up_background_ps_down(self):
        port = free_port()
        r = self.cli("up", "--background", "--port", str(port))
        self.assertIn(f"http://127.0.0.1:{port}/admin", r.stdout)
        self.addCleanup(self.cli, "down", check=False)
        logfile = self.data / "logs" / "local-rag.log"

        def healthy():
            with contextlib.suppress(OSError):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                    return resp.status == 200
            return False
        self.assertTrue(wait_until(healthy, 30), logfile.read_text() if logfile.exists() else "no log")
        ps = json.loads(self.cli("ps", "--json").stdout)
        self.assertTrue(ps["running"])
        self.assertEqual(set(ps["children"]), {"serve", "watch"})
        self.assertEqual(self.cli("up", "--background", "--port", str(port), check=False).returncode, 1)
        (self.docs / "dropped.md").write_text("droppedword\n")
        self.assertTrue(wait_until(lambda: self.search("droppedword") == ["dropped.md"], 20))
        self.assertIn("stopped", self.cli("down").stdout)
        self.assertEqual(self.cli("ps", check=False).returncode, 3)
        self.assertFalse(healthy())
        for pid in (c["pid"] for c in ps["children"].values()):
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)
        log = logfile.read_text()
        self.assertIn("watch | ", log)
        self.assertIn("serve | ", log)

    def test_token(self):
        self.env["LOCAL_RAG_ADMIN_TOKEN"] = "abc123"
        r = self.cli("token", "admin")
        self.assertEqual(r.stdout.strip(), "abc123")
        self.assertIn("secret", r.stderr)
        del self.env["LOCAL_RAG_ADMIN_TOKEN"]
        self.assertEqual(self.cli("token", "admin", check=False).returncode, 1)


if __name__ == "__main__":
    unittest.main()
