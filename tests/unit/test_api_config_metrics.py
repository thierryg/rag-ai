"""Tests of configuration editing (admin) and Prometheus metrics.

``src/local_rag/metrics.py`` and ``api/config_admin.py`` only use the standard
library; only the classes going through HTTP require Starlette.
"""

from __future__ import annotations

import os
import re
import stat
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from local_rag.metrics import Metrics  # noqa: E402

from test_api_server import (ADMIN_TOKEN, API_TOKEN, HAVE_STARLETTE, LOCAL, REMOTE,  # noqa: E402
                             ApiTestCase)

CONTRACT_METRICS = {
    "local_rag_build_info": "gauge",
    "local_rag_http_requests_total": "counter",
    "local_rag_http_request_duration_seconds": "histogram",
    "local_rag_retrieval_duration_seconds": "histogram",
    "local_rag_llm_request_duration_seconds": "histogram",
    "local_rag_llm_errors_total": "counter",
    "local_rag_llm_tokens_total": "counter",
    "local_rag_context_truncation_suspected_total": "counter",
    "local_rag_answers_without_sources_total": "counter",
    "local_rag_index_chunks": "gauge",
    "local_rag_index_files": "gauge",
    "local_rag_index_last_success_timestamp_seconds": "gauge",
    "local_rag_watch_up": "gauge",
    "local_rag_watch_heartbeat_timestamp_seconds": "gauge",
    "local_rag_watch_watched_directories": "gauge",
    "local_rag_watch_pending_paths": "gauge",
    "local_rag_watch_last_event_timestamp_seconds": "gauge",
    "local_rag_watch_mode": "gauge",
}

GOOD_TOML = """[llm]
base_url = "http://127.0.0.1:11434/v1"
model = "qwen2.5:0.5b"
api_key_env = "LOCAL_RAG_LLM_KEY"
max_tokens = 512

[api]
token_env = "LOCAL_RAG_API_TOKEN"

[collections.docs]
path = "/srv/docs"
groups = ["public"]
"""


def emit_all(m: Metrics) -> None:
    m.on_event("retrieval", {"mode": "bm25", "seconds": 0.012, "hits": 3, "collections": ["docs"]})
    m.on_event("llm", {"model": "qwen", "seconds": 1.5, "prompt_tokens": 100, "completion_tokens": 20})
    m.on_event("llm_error", {"model": "qwen", "kind": "timeout"})
    m.on_event("truncation_suspected", {"model": "qwen", "prompt_tokens": 2048})
    m.on_event("no_sources", {"question_chars": 12})
    m.on_event("index", {"collection": "docs", "seconds": 2.0, "files": 4, "chunks": 40, "ok": True})
    m.on_event("access_denied", {"principal": "api", "collections": ["finance"]})


class TestMetricsRegistry(unittest.TestCase):
    def test_contract_names_types_and_labels(self):
        m = Metrics("9.9.9")
        emit_all(m)
        m.observe_http("/healthz", "GET", 200, 0.003)
        text = m.render()
        for name, kind in CONTRACT_METRICS.items():
            self.assertRegex(text, rf"(?m)^# TYPE {name} {kind}$")
            self.assertRegex(text, rf"(?m)^# HELP {name} .+$")
        self.assertRegex(text, r'(?m)^local_rag_build_info\{version="9\.9\.9"\} 1$')
        self.assertRegex(text, r'(?m)^local_rag_http_requests_total\{route="/healthz",method="GET",status="200"\} 1$')
        self.assertRegex(text, r'(?m)^local_rag_http_request_duration_seconds_bucket\{route="/healthz",le="0\.005"\} 1$')
        self.assertRegex(text, r'(?m)^local_rag_http_request_duration_seconds_bucket\{route="/healthz",le="\+Inf"\} 1$')
        self.assertRegex(text, r'(?m)^local_rag_http_request_duration_seconds_count\{route="/healthz"\} 1$')
        self.assertRegex(text, r'(?m)^local_rag_retrieval_duration_seconds_count\{mode="bm25"\} 1$')
        self.assertRegex(text, r'(?m)^local_rag_llm_request_duration_seconds_sum\{model="qwen"\} 1\.5$')
        self.assertRegex(text, r'(?m)^local_rag_llm_errors_total\{model="qwen",kind="timeout"\} 1$')
        self.assertRegex(text, r'(?m)^local_rag_llm_tokens_total\{model="qwen",type="prompt"\} 100$')
        self.assertRegex(text, r'(?m)^local_rag_llm_tokens_total\{model="qwen",type="completion"\} 20$')
        self.assertRegex(text, r'(?m)^local_rag_context_truncation_suspected_total\{model="qwen"\} 1$')
        self.assertRegex(text, r'(?m)^local_rag_answers_without_sources_total 1$')
        self.assertRegex(text, r'(?m)^local_rag_index_chunks\{collection="docs"\} 40$')
        self.assertRegex(text, r'(?m)^local_rag_index_files\{collection="docs"\} 4$')
        self.assertRegex(text, r'(?m)^local_rag_index_last_success_timestamp_seconds\{collection="docs"\} \d+(\.\d+)?$')
        # no family other than the contract ones
        families = set(re.findall(r"(?m)^# TYPE (\S+) ", text))
        self.assertEqual(families, set(CONTRACT_METRICS))
        # every sample line follows the text format grammar
        sample = re.compile(r'^[a-zA-Z_:][a-zA-Z0-9_:]*(\{([a-zA-Z_]\w*="([^"\\\n]|\\.)*",?)*\})? '
                            r'(-?\d+(\.\d+)?(e[+-]?\d+)?|\+Inf|NaN)$')
        for line in text.splitlines():
            if not line.startswith("#"):
                self.assertRegex(line, sample)

    def test_label_escaping_and_thread_safety(self):
        m = Metrics("1")
        m.on_event("llm_error", {"model": 'a"b\\c\nd', "kind": "http"})
        self.assertIn('model="a\\"b\\\\c\\nd"', m.render())

        def work():
            for _ in range(1000):
                m.observe_http("/x", "GET", 200, 0.01)
        threads = [threading.Thread(target=work) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(m.http_requests.value(route="/x", method="GET", status="200"), 8000)
        self.assertEqual(m.http_duration.count(route="/x"), 8000)

    def test_listener_on_service_events(self):
        class Svc:
            listeners: list = []

            def emit(self, event, **data):
                for fn in self.listeners:
                    fn(event, data)
        svc, m = Svc(), Metrics("1")
        m.attach(svc)
        svc.emit("no_sources", question_chars=3)
        self.assertEqual(m.no_sources.value(), 1)


@unittest.skipUnless(HAVE_STARLETTE, "starlette absent")
class TestMetricsEndpoint(ApiTestCase):
    def test_loopback_without_auth_and_http_instrumentation(self):
        c = self.make()
        c.get("/healthz")
        self.svc.emit("no_sources", question_chars=5)
        r = c.get("/metrics")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.headers["content-type"].startswith("text/plain; version=0.0.4"))
        text = r.text
        for name, kind in CONTRACT_METRICS.items():
            self.assertRegex(text, rf"(?m)^# TYPE {name} {kind}$")
        self.assertRegex(text, r'(?m)^local_rag_http_requests_total\{route="/healthz",method="GET",status="200"\} 1$')
        self.assertRegex(text, r'(?m)^local_rag_index_chunks\{collection="docs"\} \d+$')
        self.assertRegex(text, r'(?m)^local_rag_index_files\{collection="finance"\} 1$')
        self.assertRegex(text, r"(?m)^local_rag_answers_without_sources_total 1$")
        # the route is a template, not the raw path (bounded cardinality)
        c.get("/api/v1/admin/index/abc123", headers={"Authorization": f"Bearer {ADMIN_TOKEN}"})
        c.get("/static/app.js")
        c.get("/does/not/exist")
        text = c.get("/metrics").text
        self.assertIn('route="/api/v1/admin/index/{job_id:str}"', text)
        self.assertIn('route="/static"', text)
        self.assertIn('route="unmatched"', text)
        self.assertNotIn("abc123", text)

    def test_remote_requires_bearer(self):
        c = self.make(client=REMOTE)
        self.assertEqual(c.get("/metrics").status_code, 401)
        self.assertEqual(c.get("/metrics", headers={"Authorization": f"Bearer {API_TOKEN}"}).status_code, 200)

    def test_forwarded_loopback_requires_bearer(self):
        c = self.make(client=LOCAL)
        self.assertEqual(c.get("/metrics", headers={"X-Forwarded-For": "203.0.113.5"}).status_code, 401)
        self.assertEqual(c.get("/metrics", headers={"Forwarded": "for=203.0.113.5"}).status_code, 401)


class TestSecretScan(unittest.TestCase):
    def test_plaintext_secrets_detected(self):
        from local_rag.api.config_admin import find_plaintext_secrets, validate_toml
        self.assertEqual(find_plaintext_secrets({"llm": {"api_key": "sk-123"}}), ["llm.api_key"])
        self.assertTrue(find_plaintext_secrets({"api": {"token": "abc"}}))
        self.assertTrue(find_plaintext_secrets({"x": {"admin_password": "p"}}))
        self.assertTrue(find_plaintext_secrets({"x": {"apiKey": "p"}}))
        self.assertTrue(find_plaintext_secrets({"x": [{"secret": "p"}]}))
        self.assertTrue(find_plaintext_secrets({"api": {"token_env": "abc def"}}))
        self.assertTrue(find_plaintext_secrets({"llm": {"api_key_env": "sk-live-123"}}))
        # false positives to avoid
        self.assertEqual(find_plaintext_secrets({"llm": {"max_tokens": 10, "api_key_env": "LOCAL_RAG_LLM_KEY"},
                                                 "retrieval": {"rrf_k": 60}, "x": {"keywords": ["a"]}}), [])
        self.assertTrue(validate_toml(GOOD_TOML).ok, validate_toml(GOOD_TOML).errors)

    def test_type_and_syntax_errors(self):
        from local_rag.api.config_admin import validate_toml
        v = validate_toml("[llm\nmodel = 1")
        self.assertFalse(v.ok)
        self.assertIn("invalid TOML", v.errors[0])
        v = validate_toml('[llm]\nmax_tokens = "beaucoup"\n[api]\nport = 70000\n[collections.x]\ngroups = "a"\n')
        joined = "\n".join(v.errors)
        self.assertIn("llm.max_tokens", joined)
        self.assertIn("api.port", joined)
        self.assertIn("collections.x.path", joined)
        self.assertIn("collections.x.groups", joined)
        v = validate_toml('[llm]\ntemperature = 0\nfoo = 1\n[mystery]\na = 1\n')
        self.assertTrue(v.ok, v.errors)
        self.assertEqual(len(v.warnings), 2)


@unittest.skipUnless(HAVE_STARLETTE, "starlette absent")
class TestAdminConfig(ApiTestCase):
    def setUp(self):
        self.cfg_dir = Path(tempfile.mkdtemp(dir=self.tmp.name))
        self.cfg_file = self.cfg_dir / "config.toml"
        self.original = "[llm]\nmodel = \"old\"\n"
        self.cfg_file.write_text(self.original, encoding="utf-8")
        os.chmod(self.cfg_file, 0o640)

    def put(self, c, text, *, dry=False, token=ADMIN_TOKEN):
        return c.put("/api/v1/admin/config" + ("?dry_run=1" if dry else ""), content=text.encode(),
                     headers={"Authorization": f"Bearer {token}", "Content-Type": "application/toml"})

    def test_get(self):
        c = self.make(config_path=self.cfg_file)
        r = c.get("/api/v1/admin/config", headers={"Authorization": f"Bearer {ADMIN_TOKEN}"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["toml"], self.original)
        self.assertTrue(body["writable"])
        self.assertEqual(body["path"], str(self.cfg_file.resolve()))

    def test_plaintext_secret_refused_and_file_untouched(self):
        c = self.make(config_path=self.cfg_file)
        r = self.put(c, '[llm]\nmodel = "x"\napi_key = "sk-0123456789"\n')
        self.assertEqual(r.status_code, 422)
        err = r.json()["error"]
        self.assertEqual(err["code"], "invalid_config")
        self.assertTrue(any("llm.api_key" in e for e in err["details"]["errors"]))
        self.assertNotIn("sk-0123456789", r.text)
        self.assertEqual(self.cfg_file.read_text(), self.original)
        self.assertEqual(list(self.cfg_dir.glob("*.bak")), [])

    def test_invalid_toml_refused(self):
        c = self.make(config_path=self.cfg_file)
        r = self.put(c, "[llm\n")
        self.assertEqual(r.status_code, 422)
        self.assertEqual(self.cfg_file.read_text(), self.original)

    def test_dry_run_does_not_write(self):
        c = self.make(config_path=self.cfg_file)
        r = self.put(c, GOOD_TOML, dry=True)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.json()["dry_run"])
        self.assertEqual(self.cfg_file.read_text(), self.original)

    def test_backup_and_atomic_write(self):
        c = self.make(config_path=self.cfg_file)
        inode_before = self.cfg_file.stat().st_ino
        r = self.put(c, GOOD_TOML)
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertTrue(body["restart_required"])
        self.assertEqual(self.cfg_file.read_text(), GOOD_TOML)
        backup = Path(body["backup"])
        self.assertRegex(backup.name, r"^config\.toml\.\d{8}T\d{6}Z(\.\d+)?\.bak$")
        self.assertEqual(backup.read_text(), self.original)
        # replaced via rename (new inode), mode kept, no leftover temporary file
        self.assertNotEqual(self.cfg_file.stat().st_ino, inode_before)
        self.assertEqual(stat.S_IMODE(self.cfg_file.stat().st_mode), 0o640)
        self.assertEqual([p.name for p in self.cfg_dir.iterdir() if p.name.endswith(".tmp")], [])
        # second write within the same second: distinct backup
        r2 = self.put(c, GOOD_TOML.replace("512", "256"))
        self.assertEqual(r2.status_code, 200)
        self.assertNotEqual(r2.json()["backup"], body["backup"])
        self.assertEqual(len(list(self.cfg_dir.glob("*.bak"))), 2)
        # JSON {"toml": ...} is accepted too
        r3 = c.put("/api/v1/admin/config", json={"toml": GOOD_TOML},
                   headers={"Authorization": f"Bearer {ADMIN_TOKEN}"})
        self.assertEqual(r3.status_code, 200, r3.text)

    @unittest.skipIf(os.geteuid() == 0, "root bypasses file system permissions")
    def test_read_only_directory_gives_clear_error(self):
        c = self.make(config_path=self.cfg_file)
        os.chmod(self.cfg_dir, 0o555)
        self.addCleanup(os.chmod, self.cfg_dir, 0o755)
        r = self.put(c, GOOD_TOML)
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["error"]["code"], "config_not_writable")
        self.assertIn("permission", r.json()["error"]["message"])
        self.assertEqual(self.cfg_file.read_text(), self.original)
        g = c.get("/api/v1/admin/config", headers={"Authorization": f"Bearer {ADMIN_TOKEN}"}).json()
        self.assertFalse(g["writable"])

    def test_no_designated_file(self):
        c = self.make(config_path=None)
        r = self.put(c, GOOD_TOML)
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["error"]["code"], "config_not_designated")

    def test_requires_admin(self):
        c = self.make(config_path=self.cfg_file)
        self.assertEqual(self.put(c, GOOD_TOML, token=API_TOKEN).status_code, 403)
        self.assertEqual(self.cfg_file.read_text(), self.original)


if __name__ == "__main__":
    unittest.main()
