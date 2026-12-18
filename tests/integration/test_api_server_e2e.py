"""End-to-end API test: real uvicorn + real Ollama.

Starts ``python -m local_rag.api.server`` on a free port with a temporary index,
asks a question (native SSE) and queries ``/v1/chat/completions`` with an
"openai-like" client written with urllib.

Skipped when Starlette/uvicorn or Ollama (127.0.0.1:11434, model qwen2.5:0.5b)
are missing.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

OLLAMA = os.environ.get("LOCAL_RAG_TEST_OLLAMA", "http://127.0.0.1:11434/v1")
MODEL = os.environ.get("LOCAL_RAG_TEST_MODEL", "qwen2.5:0.5b")
TOKEN = "e2e-api-token-" + os.urandom(6).hex()
ADMIN = "e2e-admin-token-" + os.urandom(6).hex()

try:
    import starlette  # noqa: F401
    import uvicorn  # noqa: F401
    HAVE_SERVER = True
except ImportError:  # pragma: no cover
    HAVE_SERVER = False


def ollama_ready() -> bool:
    try:
        with urllib.request.urlopen(OLLAMA + "/models", timeout=2) as r:
            return any(m.get("id") == MODEL for m in json.load(r).get("data", []))
    except (OSError, ValueError):
        return False


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(url: str, *, data=None, token=TOKEN, timeout=180, accept="application/json"):
    headers = {"Accept": accept}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = None
    if data is not None:
        body = json.dumps(data).encode()
        headers["Content-Type"] = "application/json"
    return urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=timeout)


class OpenAILikeClient:
    """Minimal client shaped like the ``openai`` SDK (chat.completions.create), using urllib."""

    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url, self.api_key = base_url.rstrip("/"), api_key

    def create(self, *, model: str, messages: list[dict], stream: bool = False):
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            json.dumps({"model": model, "messages": messages, "stream": stream}).encode(),
            {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        resp = urllib.request.urlopen(req, timeout=300)
        if not stream:
            with resp:
                return json.load(resp)
        return self._iter(resp)

    @staticmethod
    def _iter(resp):
        with resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    return
                yield json.loads(line[6:])


@unittest.skipUnless(HAVE_SERVER, "starlette/uvicorn absents : pip install -e .[server]")
@unittest.skipUnless(ollama_ready(), f"Ollama or model {MODEL} missing")
class TestApiEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from local_rag.config import load_config
        from local_rag.service import Principal, RagService

        cls.tmp = tempfile.TemporaryDirectory(prefix="local-rag-e2e-")
        tmp = Path(cls.tmp.name)
        docs = tmp / "docs"
        docs.mkdir()
        shutil.copy(ROOT / "docs" / "chapters" / "17-reference-implementation.md", docs)
        db = tmp / "index.db"
        cfg_file = tmp / "config.toml"
        cfg_file.write_text(f'[paths]\ndb = "{db}"\n\n[llm]\nbase_url = "{OLLAMA}"\nmodel = "{MODEL}"\n'
                            f'max_tokens = 200\n\n[collections.docs]\npath = "{docs}"\ngroups = ["public"]\n',
                            encoding="utf-8")
        svc = RagService(load_config([cfg_file]))
        svc.index_collection("docs", docs, principal=Principal("setup", admin=True))
        svc.close()

        cls.port = free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        env = {k: v for k, v in os.environ.items() if not k.startswith("LOCAL_RAG_")}
        env.update({"LOCAL_RAG_API_TOKEN": TOKEN, "LOCAL_RAG_ADMIN_TOKEN": ADMIN,
                    "PYTHONPATH": str(ROOT / "src")})
        cls.log = open(tmp / "server.log", "w+")
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "local_rag.api.server", "--host", "127.0.0.1", "--port", str(cls.port),
             "--config", str(cfg_file)], env=env, stdout=cls.log, stderr=subprocess.STDOUT)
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
        cls.log.seek(0)
        cls.server_log = cls.log.read()
        cls.log.close()
        cls.tmp.cleanup()

    def test_readyz(self):
        with urllib.request.urlopen(self.base + "/readyz", timeout=10) as r:
            self.assertEqual(json.load(r), {"status": "ready", "checks": {"index": True, "llm": True}})

    def test_auth_required(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request(self.base + "/api/v1/collections", token=None)
        self.assertEqual(ctx.exception.code, 401)
        ctx.exception.close()

    def test_ask_stream_end_to_end_with_sources(self):
        resp = request(self.base + "/api/v1/ask", accept="text/event-stream",
                       data={"question": "Which CLI clients does the MCP server support?",
                             "stream": True})
        events = []
        with resp:
            self.assertTrue(resp.headers["Content-Type"].startswith("text/event-stream"))
            event = None
            for raw in resp:
                line = raw.decode().rstrip("\n")
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    events.append((event, json.loads(line[6:])))
        kinds = [e for e, _ in events]
        self.assertEqual(kinds[0], "sources", kinds)
        self.assertEqual(kinds[-1], "done", kinds)
        sources = events[0][1]["sources"]
        self.assertTrue(sources)
        self.assertTrue(sources[0]["citation"].startswith("docs:17-reference-implementation.md:"))
        answer = "".join(d["text"] for e, d in events if e == "delta")
        self.assertTrue(answer.strip())
        self.assertEqual(events[-1][1]["model"], MODEL)
        # the returned citation opens through /api/v1/source
        s = sources[0]
        q = urllib.parse.urlencode({"collection": s["collection"], "path": s["path"],
                                    "start": s["start_line"], "end": s["end_line"]})
        with request(self.base + "/api/v1/source?" + q) as r:
            self.assertTrue(json.load(r)["text"])

    def test_openai_like_client(self):
        client = OpenAILikeClient(self.base + "/v1", TOKEN)
        with request(self.base + "/v1/models") as r:
            ids = [m["id"] for m in json.load(r)["data"]]
        self.assertEqual(ids, ["local-rag", "local-rag:docs"])

        done = client.create(model="local-rag:docs",
                             messages=[{"role": "user", "content": "How does the SQLite FTS5 index work?"}])
        self.assertEqual(done["object"], "chat.completion")
        content = done["choices"][0]["message"]["content"]
        self.assertRegex(content, r"\n\nSources:\n\[1\] docs:17-reference-implementation\.md:\d+-\d+")

        chunks = list(client.create(model="local-rag", stream=True,
                                    messages=[{"role": "user", "content": "How do I start the MCP server?"}]))
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(c["object"] == "chat.completion.chunk" for c in chunks))
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        self.assertIn("Sources:", text)

    def test_metrics_after_traffic(self):
        with urllib.request.urlopen(self.base + "/healthz", timeout=5):
            pass
        with urllib.request.urlopen(self.base + "/metrics", timeout=5) as r:
            text = r.read().decode()
        self.assertIn('local_rag_http_requests_total{route="/healthz",method="GET",status="200"}', text)
        self.assertIn('local_rag_index_chunks{collection="docs"}', text)

    def test_logs_never_contain_tokens_or_questions(self):
        request(self.base + "/api/v1/search", data={"query": "question-secrete-zebra"}).close()
        time.sleep(0.2)
        log = Path(self.tmp.name, "server.log").read_text()
        self.assertIn('"event": "request"', log)
        self.assertNotIn(TOKEN, log)
        self.assertNotIn(ADMIN, log)
        self.assertNotIn("zebra", log)


if __name__ == "__main__":
    unittest.main()
