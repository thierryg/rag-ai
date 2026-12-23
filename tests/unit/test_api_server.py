"""Unit tests of the HTTP API (src/local_rag/api) with ``starlette.testclient``.

The engine is the real ``RagService`` on a temporary index; the LLM server
is a fake OpenAI-compatible server (stdlib) running in a thread.
Skipped when Starlette is not installed (run with the venv: ``server`` extra).
"""

from __future__ import annotations

import http.server
import json
import os
import re
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

try:
    from starlette.testclient import TestClient
    HAVE_STARLETTE = True
except ImportError:  # pragma: no cover
    HAVE_STARLETTE = False

API_TOKEN = "test-api-token-0123456789"
ADMIN_TOKEN = "test-admin-token-9876543210"
BASE = "http://127.0.0.1:8780"
LOCAL = ("127.0.0.1", 50000)
REMOTE = ("192.0.2.10", 50000)

DOC_PUBLIC = "# Guide\n\nThe backup service uses restic.\nRetention is 30 days.\n"
DOC_SECRET = "# Budget\n\nThe confidential backup budget is 42 kEUR.\n"


class FakeLLM(http.server.BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible server: /models and /chat/completions (JSON or SSE)."""

    deltas = ["The backup ", "uses restic ", "[1]."]
    requests: list[dict] = []

    def log_message(self, *args):  # silence
        pass

    def _json(self, code: int, obj) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": "fake-model", "object": "model"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeLLM.requests.append(payload)
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for d in self.deltas:
                chunk = {"choices": [{"index": 0, "delta": {"content": d}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self._json(200, {"choices": [{"message": {"role": "assistant", "content": "".join(self.deltas)}}],
                             "usage": {"prompt_tokens": 120, "completion_tokens": 8}})


def start_fake_llm() -> tuple[http.server.ThreadingHTTPServer, str]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


@unittest.skipUnless(HAVE_STARLETTE, "starlette absent : pip install -e .[server]")
class ApiTestCase(unittest.TestCase):
    llm_url: str
    llm: http.server.ThreadingHTTPServer

    @classmethod
    def setUpClass(cls):
        cls.llm, cls.llm_url = start_fake_llm()
        cls.tmp = tempfile.TemporaryDirectory(prefix="local-rag-api-")
        base = Path(cls.tmp.name)
        (base / "pub").mkdir()
        (base / "pub" / "guide.md").write_text(DOC_PUBLIC, encoding="utf-8")
        (base / "sec").mkdir()
        (base / "sec" / "budget.md").write_text(DOC_SECRET, encoding="utf-8")
        cls.base = base

    @classmethod
    def tearDownClass(cls):
        cls.llm.shutdown()
        cls.llm.server_close()
        cls.tmp.cleanup()

    def make(self, *, api_token=API_TOKEN, admin_token=ADMIN_TOKEN, api_overrides=None, llm_url=None,
             config_path=None, client=LOCAL):
        from local_rag.api.server import create_app
        from local_rag.config import load_config
        from local_rag.service import Principal, RagService

        env = {k: v for k, v in os.environ.items() if k not in ("LOCAL_RAG_API_TOKEN", "LOCAL_RAG_ADMIN_TOKEN",
                                                                 "LOCAL_RAG_CONFIG")}
        if api_token:
            env["LOCAL_RAG_API_TOKEN"] = api_token
        if admin_token:
            env["LOCAL_RAG_ADMIN_TOKEN"] = admin_token
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

        cfg = load_config([])
        cfg["paths"]["db"] = str(Path(tempfile.mkdtemp(dir=self.tmp.name)) / "index.db")
        cfg["llm"]["base_url"] = llm_url or self.llm_url
        cfg["llm"]["model"] = "fake-model"
        cfg["collections"] = {"docs": {"path": str(self.base / "pub"), "groups": ["public"]},
                              "finance": {"path": str(self.base / "sec"), "groups": ["finance"]}}
        cfg["api"].update(api_overrides or {})
        svc = RagService(cfg)
        self.addCleanup(svc.close)
        admin = Principal("setup", admin=True)
        svc.index_collection("docs", self.base / "pub", principal=admin)
        svc.index_collection("finance", self.base / "sec", principal=admin)
        self.svc = svc
        app = create_app(svc, cfg, config_path=config_path)
        c = TestClient(app, base_url=BASE, client=client, raise_server_exceptions=False)
        c.__enter__()
        self.addCleanup(c.__exit__, None, None, None)
        return c

    @staticmethod
    def auth(token=API_TOKEN):
        return {"Authorization": f"Bearer {token}"}


class TestAuth(ApiTestCase):
    def test_healthz_is_public(self):
        c = self.make()
        r = c.get("/healthz")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

    def test_api_requires_token(self):
        c = self.make()
        r = c.get("/api/v1/collections")
        self.assertEqual(r.status_code, 401)
        self.assertIn("Bearer", r.headers["www-authenticate"])
        self.assertEqual(r.json()["error"]["code"], "unauthorized")
        self.assertEqual(c.get("/api/v1/collections", headers=self.auth("wrong")).status_code, 401)
        self.assertEqual(c.get("/api/v1/collections", headers={"Authorization": API_TOKEN}).status_code, 401)
        self.assertEqual(c.get("/api/v1/collections", headers=self.auth()).status_code, 200)

    def test_admin_requires_admin_token(self):
        c = self.make()
        self.assertEqual(c.get("/api/v1/admin/status").status_code, 401)
        r = c.get("/api/v1/admin/status", headers=self.auth(API_TOKEN))
        self.assertEqual(r.status_code, 403)
        self.assertEqual(r.json()["error"]["code"], "forbidden")
        self.assertEqual(c.get("/api/v1/admin/config", headers=self.auth(API_TOKEN)).status_code, 403)
        self.assertEqual(c.put("/api/v1/admin/config", content="x=1", headers=self.auth(API_TOKEN)).status_code,
                         403)
        self.assertEqual(c.post("/api/v1/admin/index", json={"collection": "docs"},
                                headers=self.auth(API_TOKEN)).status_code, 403)
        r = c.get("/api/v1/admin/status", headers=self.auth(ADMIN_TOKEN))
        self.assertEqual(r.status_code, 200, r.text)

    def test_admin_disabled_without_admin_token(self):
        c = self.make(admin_token=None)
        r = c.get("/api/v1/admin/status", headers=self.auth(API_TOKEN))
        self.assertEqual(r.status_code, 403)
        self.assertEqual(r.json()["error"]["code"], "admin_disabled")

    def test_admin_token_is_admin_principal_on_api(self):
        c = self.make()
        names = {x["name"] for x in c.get("/api/v1/collections", headers=self.auth(ADMIN_TOKEN)).json()["collections"]}
        self.assertEqual(names, {"docs", "finance"})

    def test_anonymous_on_loopback_without_api_token(self):
        c = self.make(api_token=None)
        r = c.get("/api/v1/collections")
        self.assertEqual(r.status_code, 200)
        self.assertEqual([x["name"] for x in r.json()["collections"]], ["docs"])
        # a presented but invalid token is still rejected
        self.assertEqual(c.get("/api/v1/collections", headers=self.auth("bad")).status_code, 401)

    def test_startup_refused_off_loopback_without_token(self):
        from local_rag.api.server import check_startup, main
        from local_rag.config import load_config
        with mock.patch.dict(os.environ, {"LOCAL_RAG_CONFIG": "/nonexistent.toml"}, clear=True):
            cfg = load_config([])
            self.assertIsNotNone(check_startup("0.0.0.0", cfg))
            self.assertIsNone(check_startup("127.0.0.1", cfg))
            self.assertIsNone(check_startup("::1", cfg))
            with mock.patch("sys.stderr"):
                self.assertEqual(main(["--host", "0.0.0.0", "--port", "1"]), 2)
        with mock.patch.dict(os.environ, {"LOCAL_RAG_API_TOKEN": "same", "LOCAL_RAG_ADMIN_TOKEN": "same"}, clear=True):
            self.assertIn("differ", check_startup("127.0.0.1", load_config([])))
        with mock.patch.dict(os.environ, {"LOCAL_RAG_API_TOKEN": "t"}, clear=True):
            self.assertIsNone(check_startup("0.0.0.0", load_config([])))


class TestHostOrigin(ApiTestCase):
    def test_rebinding_host_rejected(self):
        c = self.make()
        r = c.get("/healthz", headers={"Host": "attacker.example:8780"})
        self.assertEqual(r.status_code, 421)
        self.assertEqual(r.json()["error"]["code"], "invalid_host")
        for host in ("127.0.0.1:8780", "localhost:8780", "[::1]:8780", "localhost"):
            self.assertEqual(c.get("/healthz", headers={"Host": host}).status_code, 200, host)

    def test_origin_checked(self):
        c = self.make()
        r = c.get("/api/v1/collections", headers={**self.auth(), "Origin": "http://attacker.example"})
        self.assertEqual(r.status_code, 403)
        self.assertEqual(r.json()["error"]["code"], "invalid_origin")
        self.assertEqual(c.get("/api/v1/collections", headers={**self.auth(), "Origin": "null"}).status_code, 403)
        ok = c.get("/api/v1/collections", headers={**self.auth(), "Origin": "http://127.0.0.1:8780"})
        self.assertEqual(ok.status_code, 200)

    def test_allowed_origins_extend_hosts(self):
        c = self.make(api_overrides={"allowed_origins": ["https://rag.example.org"]})
        r = c.get("/api/v1/collections", headers={**self.auth(), "Host": "rag.example.org",
                                                  "Origin": "https://rag.example.org"})
        self.assertEqual(r.status_code, 200)


class TestSecurityHeaders(ApiTestCase):
    def test_csp_and_headers(self):
        c = self.make()
        for path in ("/", "/admin", "/static/app.js", "/healthz", "/api/v1/collections", "/nope"):
            r = c.get(path)
            csp = r.headers.get("content-security-policy", "")
            self.assertIn("default-src 'self'", csp, path)
            self.assertIn("frame-ancestors 'none'", csp, path)
            self.assertNotIn("unsafe-inline", csp, path)
            self.assertNotIn("unsafe-eval", csp, path)
            self.assertEqual(r.headers.get("x-content-type-options"), "nosniff", path)
            self.assertEqual(r.headers.get("referrer-policy"), "no-referrer", path)
        self.assertEqual(c.get("/api/v1/collections", headers=self.auth()).headers["cache-control"], "no-store")

    def test_static_files_have_no_inline_code_nor_external_resources(self):
        static = ROOT / "src" / "local_rag" / "api" / "static"
        for html in static.glob("*.html"):
            text = html.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"<script(?![^>]*\bsrc=)[^>]*>", text), html.name)
            self.assertIsNone(re.search(r"\sstyle\s*=", text), html.name)
            self.assertIsNone(re.search(r"\son[a-z]+\s*=", text), html.name)
            self.assertIsNone(re.search(r"<style", text), html.name)
        text_suffixes = {".html", ".js", ".css", ".svg", ".webmanifest"}
        for f in static.rglob("*"):               # brand/ included; binary icons skipped
            if not f.is_file() or f.suffix not in text_suffixes:
                continue
            text = f.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"(src|href)\s*=\s*[\"']?(https?:)?//", text), f.name)
            self.assertNotIn("@import", text, f.name)
            if f.suffix == ".js":
                self.assertNotRegex(text, r"\.(innerHTML|outerHTML)\s*=|insertAdjacentHTML|document\.write",
                                    f.name)
                self.assertNotIn("localStorage", text, f.name)

    def test_homogeneous_json_errors(self):
        c = self.make()
        for r in (c.get("/nope"), c.post("/healthz"), c.post("/api/v1/search", headers=self.auth(), content="{"),
                  c.get("/api/v1/collections")):
            body = r.json()
            self.assertEqual(set(body), {"error"})
            self.assertTrue({"message", "type", "code", "status"} <= set(body["error"]))
            self.assertEqual(body["error"]["status"], r.status_code)


class TestLimits(ApiTestCase):
    def test_body_size_limit(self):
        c = self.make(api_overrides={"max_body_bytes": 512})
        r = c.post("/api/v1/search", headers=self.auth(), json={"query": "x" * 2000})
        self.assertEqual(r.status_code, 413)
        self.assertEqual(r.json()["error"]["code"], "payload_too_large")

        def chunked():
            yield b'{"query": "'
            yield b"x" * 2000
            yield b'"}'
        r = c.post("/api/v1/search", headers=self.auth(), content=chunked())
        self.assertEqual(r.status_code, 413)

    def test_rate_limit_per_ip(self):
        c = self.make(api_overrides={"rate_limit_per_minute": 3})
        codes = [c.get("/api/v1/collections", headers=self.auth()).status_code for _ in range(5)]
        self.assertEqual(codes[:3], [200, 200, 200])
        self.assertEqual(codes[3], 429)
        r = c.get("/api/v1/collections", headers=self.auth())
        self.assertGreaterEqual(int(r.headers["retry-after"]), 1)
        self.assertEqual(c.get("/healthz").status_code, 200)        # outside the rate-limited scope

    def test_rate_limiter_refills(self):
        from local_rag.api.security import RateLimiter
        now = [0.0]
        rl = RateLimiter(60, clock=lambda: now[0])
        self.assertTrue(all(rl.check("a") == 0 for _ in range(60)))
        self.assertGreater(rl.check("a"), 0)
        self.assertEqual(rl.check("b"), 0)
        now[0] += 1.0
        self.assertEqual(rl.check("a"), 0)


class TestSearchAskSource(ApiTestCase):
    def test_search(self):
        c = self.make()
        r = c.post("/api/v1/search", headers=self.auth(), json={"query": "restic backup"})
        self.assertEqual(r.status_code, 200, r.text)
        hits = r.json()["hits"]
        self.assertTrue(hits)
        self.assertTrue(all(h["collection"] == "docs" for h in hits))
        self.assertEqual(c.post("/api/v1/search", headers=self.auth(), json={"query": "budget",
                                                                             "collections": ["finance"]}).status_code,
                         403)
        self.assertEqual(c.post("/api/v1/search", headers=self.auth(), json={"query": ""}).status_code, 400)
        self.assertEqual(c.post("/api/v1/search", headers=self.auth(), json={"query": "x", "mode": "magic"}).status_code,
                         400)
        self.assertEqual(c.post("/api/v1/search", headers=self.auth(), json={"query": "x", "k": 0}).status_code, 400)

    def test_ask_json(self):
        c = self.make()
        r = c.post("/api/v1/ask", headers=self.auth(), json={"question": "Which backup tool?"})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertIn("restic", body["answer"])
        self.assertEqual(body["model"], "fake-model")
        self.assertTrue(body["sources"])
        self.assertTrue(body["sources"][0]["citation"].startswith("docs:guide.md:"))

    def test_ask_stream_sse(self):
        c = self.make()
        r = c.post("/api/v1/ask", headers=self.auth(), json={"question": "backup restic", "stream": True})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.headers["content-type"].startswith("text/event-stream"))
        events = re.findall(r"event: (\w+)\ndata: (.*)\n\n", r.text)
        kinds = [e for e, _ in events]
        self.assertEqual(kinds[0], "sources")
        self.assertEqual(kinds[-1], "done")
        self.assertIn("delta", kinds)
        text = "".join(json.loads(d)["text"] for e, d in events if e == "delta")
        self.assertEqual(text, "".join(FakeLLM.deltas))

    def test_ask_stream_denied_before_streaming(self):
        c = self.make()
        r = c.post("/api/v1/ask", headers=self.auth(), json={"question": "budget", "collections": ["finance"],
                                                             "stream": True})
        self.assertEqual(r.status_code, 403)
        self.assertEqual(r.json()["error"]["code"], "access_denied")

    def test_ask_llm_unreachable(self):
        c = self.make(llm_url="http://127.0.0.1:9/v1")
        r = c.post("/api/v1/ask", headers=self.auth(), json={"question": "backup"})
        self.assertEqual(r.status_code, 502)
        self.assertEqual(r.json()["error"]["code"], "llm_unavailable")
        r = c.post("/api/v1/ask", headers=self.auth(), json={"question": "backup", "stream": True})
        self.assertEqual(r.status_code, 200)
        self.assertIn("event: error", r.text)

    def test_source_acl(self):
        c = self.make()
        q = {"collection": "docs", "path": "guide.md", "start": 1, "end": 4}
        r = c.get("/api/v1/source", params=q, headers=self.auth())
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn("restic", r.json()["text"])
        denied = c.get("/api/v1/source", params={**q, "collection": "finance", "path": "budget.md"},
                       headers=self.auth())
        self.assertEqual(denied.status_code, 403)
        self.assertNotIn("42", denied.text)
        ok_admin = c.get("/api/v1/source", params={**q, "collection": "finance", "path": "budget.md"},
                         headers=self.auth(ADMIN_TOKEN))
        self.assertEqual(ok_admin.status_code, 200)
        traversal = c.get("/api/v1/source", params={**q, "path": "../sec/budget.md"}, headers=self.auth())
        self.assertEqual(traversal.status_code, 404)
        self.assertNotIn("42", traversal.text)
        self.assertEqual(c.get("/api/v1/source", params={**q, "start": "x"}, headers=self.auth()).status_code, 400)
        self.assertEqual(c.get("/api/v1/source", params={**q, "start": 5, "end": 2}, headers=self.auth()).status_code,
                         400)
        self.assertEqual(c.get("/api/v1/source", params=q).status_code, 401)

    def test_readyz(self):
        c = self.make()
        r = c.get("/readyz")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["checks"], {"index": True, "llm": True})
        down = self.make(llm_url="http://127.0.0.1:9/v1")
        r = down.get("/readyz")
        self.assertEqual(r.status_code, 503)
        self.assertFalse(r.json()["checks"]["llm"])


class TestOpenAICompat(ApiTestCase):
    def test_models(self):
        c = self.make()
        ids = [m["id"] for m in c.get("/v1/models", headers=self.auth()).json()["data"]]
        self.assertEqual(ids, ["local-rag", "local-rag:docs"])

    def test_chat_completion_non_streamed(self):
        c = self.make()
        r = c.post("/v1/chat/completions", headers=self.auth(), json={
            "model": "local-rag:docs",
            "messages": [{"role": "system", "content": "be brief"},
                         {"role": "user", "content": "previous question"},
                         {"role": "assistant", "content": "previous answer"},
                         {"role": "user", "content": [{"type": "text", "text": "Which backup tool?"}]}]})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["object"], "chat.completion")
        self.assertTrue(body["id"].startswith("chatcmpl-"))
        self.assertEqual(body["model"], "local-rag:docs")
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertRegex(choice["message"]["content"], r"\n\nSources:\n\[1\] docs:guide\.md:\d+-\d+")
        self.assertEqual(body["usage"], {"prompt_tokens": 120, "completion_tokens": 8, "total_tokens": 128})
        # the question sent to the LLM is the last user message
        self.assertIn("Which backup tool?", FakeLLM.requests[-1]["messages"][-1]["content"])

    def test_chat_completion_stream_exact_format(self):
        c = self.make()
        r = c.post("/v1/chat/completions", headers=self.auth(),
                   json={"model": "local-rag", "stream": True,
                         "messages": [{"role": "user", "content": "backup restic"}]})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.headers["content-type"].startswith("text/event-stream"))
        self.assertTrue(r.text.endswith("data: [DONE]\n\n"))
        blocks = r.text.split("\n\n")
        self.assertEqual(blocks[-1], "")
        lines = blocks[:-1]
        self.assertTrue(all(b.startswith("data: ") and "\n" not in b for b in lines), lines)
        self.assertEqual(lines[-1], "data: [DONE]")
        chunks = [json.loads(b[6:]) for b in lines[:-1]]
        ids = {ch["id"] for ch in chunks}
        self.assertEqual(len(ids), 1)
        self.assertTrue(ids.pop().startswith("chatcmpl-"))
        for ch in chunks:
            self.assertEqual(set(ch), {"id", "object", "created", "model", "system_fingerprint", "choices"})
            self.assertEqual(ch["object"], "chat.completion.chunk")
            self.assertIsInstance(ch["created"], int)
            self.assertEqual(ch["model"], "local-rag")
            self.assertEqual(len(ch["choices"]), 1)
            self.assertEqual(set(ch["choices"][0]), {"index", "delta", "logprobs", "finish_reason"})
            self.assertEqual(ch["choices"][0]["index"], 0)
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
        self.assertEqual(chunks[-1]["choices"][0], {"index": 0, "delta": {}, "logprobs": None, "finish_reason": "stop"})
        self.assertTrue(all(ch["choices"][0]["finish_reason"] is None for ch in chunks[:-1]))
        content = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks)
        self.assertTrue(content.startswith("".join(FakeLLM.deltas)))
        self.assertRegex(content, r"\n\nSources:\n\[1\] docs:guide\.md:\d+-\d+$")

    def test_chat_completion_errors(self):
        c = self.make()
        msgs = [{"role": "user", "content": "budget"}]
        r = c.post("/v1/chat/completions", headers=self.auth(), json={"model": "local-rag:finance", "messages": msgs})
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["error"]["code"], "model_not_found")
        r = c.post("/v1/chat/completions", headers=self.auth(), json={"model": "gpt-4o", "messages": msgs})
        self.assertEqual(r.status_code, 404)
        r = c.post("/v1/chat/completions", headers=self.auth(),
                   json={"model": "local-rag", "messages": [{"role": "system", "content": "x"}]})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(c.post("/v1/chat/completions", json={"messages": msgs}).status_code, 401)


class TestAdminIndex(ApiTestCase):
    def test_background_index_job(self):
        c = self.make()
        (self.base / "pub" / "extra.md").write_text("# Extra\n\nLog rotation.\n", encoding="utf-8")
        self.addCleanup((self.base / "pub" / "extra.md").unlink)
        r = c.post("/api/v1/admin/index", headers=self.auth(ADMIN_TOKEN), json={"collection": "docs"})
        self.assertEqual(r.status_code, 202, r.text)
        job_id = r.json()["job"]["id"]
        self.assertEqual(r.headers["location"], f"/api/v1/admin/index/{job_id}")
        deadline = time.time() + 10
        while time.time() < deadline:
            job = c.get(f"/api/v1/admin/index/{job_id}", headers=self.auth(ADMIN_TOKEN)).json()["job"]
            if job["state"] in ("done", "error"):
                break
            time.sleep(0.05)
        self.assertEqual(job["state"], "done", job)
        self.assertEqual(job["report"]["indexed"], 1)
        jobs = c.get("/api/v1/admin/index", headers=self.auth(ADMIN_TOKEN)).json()["jobs"]
        self.assertEqual(jobs[0]["id"], job_id)
        self.assertEqual(c.get("/api/v1/admin/index/nope", headers=self.auth(ADMIN_TOKEN)).status_code, 404)
        r = c.post("/api/v1/admin/index", headers=self.auth(ADMIN_TOKEN), json={"collection": "inconnue"})
        self.assertEqual(r.status_code, 400)

    def test_status(self):
        c = self.make()
        st = c.get("/api/v1/admin/status", headers=self.auth(ADMIN_TOKEN)).json()
        self.assertEqual({x["name"] for x in st["collections"]}, {"docs", "finance"})
        self.assertTrue(st["llm"]["reachable"])
        self.assertEqual(st["llm"]["models"], ["fake-model"])
        self.assertFalse(st["embeddings"]["enabled"])
        self.assertFalse(st["rerank"]["enabled"])


if __name__ == "__main__":
    unittest.main()
