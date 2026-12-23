"""End-to-end test of runtime-managed sources: real uvicorn, no LLM needed.

Starts ``python -m local_rag.api.server`` on a free port with a temporary
configuration, then:

1. adds a source through ``POST /api/v1/admin/sources`` on a temporary directory;
2. waits for the initial indexing job;
3. finds a file's content through ``POST /api/v1/search`` (BM25);
4. edits the include globs, which starts a reindex that drops excluded files;
5. deletes the source with ``?purge_index=1``: the collection is gone.

It also reads the admin SSE stream (``/api/v1/admin/events``) over a real socket.
Skipped when Starlette/uvicorn are missing.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "e2e-api-token-" + os.urandom(6).hex()
ADMIN = "e2e-admin-token-" + os.urandom(6).hex()

try:
    import starlette  # noqa: F401
    import uvicorn  # noqa: F401
    HAVE_SERVER = True
except ImportError:  # pragma: no cover
    HAVE_SERVER = False


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(HAVE_SERVER, "starlette/uvicorn missing: pip install -e .[server]")
class TestSourcesEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="local-rag-sources-e2e-")
        tmp = Path(cls.tmp.name)
        cls.src = tmp / "src"
        cls.src.mkdir()
        (cls.src / "guide.md").write_text("# Guide\n\nThe quokka migration runs every Tuesday.\n", encoding="utf-8")
        (cls.src / "draft.txt").write_text("Draft about the narwhal budget.\n", encoding="utf-8")
        (tmp / "data").mkdir()
        cfg = tmp / "config.toml"
        # the LLM URL points to a closed port: search does not need it
        cfg.write_text(f'[paths]\ndb = "{tmp}/data/index.db"\n\n[llm]\nbase_url = "http://127.0.0.1:9/v1"\n'
                       '\n[retrieval]\nmode = "bm25"\n', encoding="utf-8")
        cls.port = free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        env = {k: v for k, v in os.environ.items() if not k.startswith("LOCAL_RAG_")}
        env.update({"LOCAL_RAG_API_TOKEN": TOKEN, "LOCAL_RAG_ADMIN_TOKEN": ADMIN,
                    "PYTHONPATH": str(ROOT / "src"), "XDG_DATA_HOME": str(tmp / "xdg")})
        cls.log = open(tmp / "server.log", "w+")
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "local_rag.api.server", "--host", "127.0.0.1", "--port", str(cls.port),
             "--config", str(cfg)], env=env, stdout=cls.log, stderr=subprocess.STDOUT)
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(cls.base + "/healthz", timeout=1):
                    return
            except OSError:
                if cls.proc.poll() is not None:
                    break
                time.sleep(0.1)
        cls.tearDownClass()
        raise RuntimeError("the server did not start")

    @classmethod
    def tearDownClass(cls):
        if cls.proc.poll() is None:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
                cls.proc.wait()
        cls.log.close()
        cls.tmp.cleanup()

    def call(self, method: str, path: str, body=None, token=ADMIN):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data, method=method,
                                     headers={"Authorization": f"Bearer {token}",
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, json.load(exc)

    def wait_job(self, job_id: str) -> dict:
        deadline = time.time() + 30
        while time.time() < deadline:
            _, data = self.call("GET", f"/api/v1/admin/index/{job_id}")
            if data["job"]["state"] in ("done", "error"):
                return data["job"]
            time.sleep(0.1)
        self.fail("indexing job did not finish")

    def search(self, query: str) -> list[dict]:
        status, data = self.call("POST", "/api/v1/search", {"query": query, "mode": "bm25"}, token=TOKEN)
        self.assertEqual(status, 200, data)
        return data["hits"]

    def test_add_index_search_edit_purge(self):
        status, data = self.call("POST", "/api/v1/admin/sources",
                                 {"name": "field", "path": str(self.src), "groups": ["public"],
                                  "schedule": "manual", "watch": True})
        self.assertEqual(status, 201, data)
        self.assertEqual(self.wait_job(data["job_id"])["state"], "done")
        self.assertTrue(any(h["collection"] == "field" for h in self.search("quokka")))
        self.assertTrue(self.search("narwhal"))

        status, data = self.call("PUT", "/api/v1/admin/sources/field", {"include": ["*.md"]})
        self.assertEqual(status, 200, data)
        self.assertEqual(data["changed"], ["include"])
        self.assertEqual(self.wait_job(data["job_id"])["state"], "done")
        self.assertFalse(self.search("narwhal"))
        self.assertTrue(self.search("quokka"))

        status, data = self.call("DELETE", "/api/v1/admin/sources/field?purge_index=1")
        self.assertEqual(status, 400)
        status, data = self.call("DELETE", "/api/v1/admin/sources/field?purge_index=1", {"confirm": "field"})
        self.assertEqual(status, 200, data)
        self.assertTrue(data["purged"])
        self.assertFalse(self.search("quokka"))
        _, data = self.call("GET", "/api/v1/admin/sources")
        self.assertNotIn("field", [s["name"] for s in data["sources"]])
        _, cols = self.call("GET", "/api/v1/collections", token=TOKEN)
        self.assertEqual(cols["collections"], [])

    def test_sse_stream_delivers_notifications(self):
        req = urllib.request.Request(self.base + "/api/v1/admin/events",
                                     headers={"Authorization": f"Bearer {ADMIN}",
                                              "Accept": "text/event-stream"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertTrue(resp.headers["Content-Type"].startswith("text/event-stream"))
            self.assertEqual(resp.readline().decode().strip(), "retry: 3000")
            status, data = self.call("POST", "/api/v1/admin/sources/check-path", {"path": str(self.src)})
            self.assertTrue(data["ok"])
            # trigger an event from another request
            status, _ = self.call("POST", "/api/v1/admin/sources",
                                  {"name": "ssetest", "path": str(self.src), "schedule": "manual"})
            self.assertEqual(status, 201)
            titles, deadline = [], time.time() + 10
            while time.time() < deadline and "Source ssetest added" not in titles:
                line = resp.readline().decode()
                if line.startswith("data: "):
                    titles.append(json.loads(line[6:])["title"])
            self.assertIn("Source ssetest added", titles)
        # cleanup
        deadline = time.time() + 30
        while time.time() < deadline:
            st, _ = self.call("DELETE", "/api/v1/admin/sources/ssetest?purge_index=1", {"confirm": "ssetest"})
            if st != 409:
                break
            time.sleep(0.2)


if __name__ == "__main__":
    unittest.main()
