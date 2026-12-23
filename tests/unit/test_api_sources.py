"""Tests of the admin shell routes: sources, watcher, events (SSE), hardware, models, security.

Each test builds a temporary installation: a ``config.toml`` named by ``LOCAL_RAG_CONFIG``
(so that any configuration reload sees the same files), a managed sources file and a
fake watcher status file next to the index. Helpers that need no HTTP layer
(``sources_admin``, ``events``, watch metrics) are tested without Starlette.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from local_rag.api import sources_admin  # noqa: E402
from local_rag.api.events import EventBus, WatchMonitor, service_listener  # noqa: E402
from local_rag.metrics import Metrics  # noqa: E402

from test_api_server import ADMIN_TOKEN, API_TOKEN, BASE, HAVE_STARLETTE, LOCAL, start_fake_llm  # noqa: E402

if HAVE_STARLETTE:
    from starlette.testclient import TestClient


def write_status(path: Path, *, age: float = 1.0, collections: dict | None = None, **extra) -> None:
    now = time.time()
    data = {"pid": 4242, "started_at": now - 100, "heartbeat_at": now - age,
            "inotify": {"max_user_watches": 65536, "watches_used": 12},
            "collections": collections or {}, "errors": []}
    data.update(extra)
    path.write_text(json.dumps(data), encoding="utf-8")


def coll_status(mode="inotify", pending=0, files_indexed=0, last_error=None):
    return {"path": "/x", "mode": mode, "watched_dirs": 3, "pending": pending,
            "last_event_at": time.time() - 5, "last_index_at": time.time() - 4, "last_index_ok": True,
            "last_error": last_error, "files_indexed": files_indexed, "files_deleted": 0}


# ----------------------------------------------------------------------------- pure helpers


class TestWatchMetrics(unittest.TestCase):
    def test_absent_file_gives_up_zero_and_no_series(self):
        m = Metrics("1")
        m.set_watch_status(None, 15)
        text = m.render()
        self.assertRegex(text, r"(?m)^local_rag_watch_up 0$")
        self.assertNotRegex(text, r"(?m)^local_rag_watch_heartbeat_timestamp_seconds ")
        self.assertNotIn('local_rag_watch_mode{', text)
        self.assertNotIn('local_rag_watch_pending_paths{', text)

    def test_fresh_and_stale_heartbeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            from local_rag.metrics import read_watch_status
            f = Path(tmp) / "watch-status.json"
            write_status(f, age=2, collections={"docs": coll_status("poll", pending=7)})
            status, reason = read_watch_status(f)
            self.assertIsNone(reason)
            m = Metrics("1")
            m.set_watch_status(status, 15)
            text = m.render()
            self.assertRegex(text, r"(?m)^local_rag_watch_up 1$")
            self.assertRegex(text, r"(?m)^local_rag_watch_heartbeat_timestamp_seconds \d+(\.\d+)?$")
            self.assertRegex(text, r'(?m)^local_rag_watch_pending_paths\{collection="docs"\} 7$')
            self.assertRegex(text, r'(?m)^local_rag_watch_watched_directories\{collection="docs"\} 3$')
            self.assertRegex(text, r'(?m)^local_rag_watch_mode\{collection="docs",mode="poll"\} 1$')
            self.assertRegex(text, r'(?m)^local_rag_watch_mode\{collection="docs",mode="inotify"\} 0$')
            self.assertRegex(text, r'(?m)^local_rag_watch_last_event_timestamp_seconds\{collection="docs"\} ')
            # 3 x heartbeat_s = 45 s: a 50 s old heartbeat is stale
            write_status(f, age=50, collections={"docs": coll_status()})
            m.set_watch_status(read_watch_status(f)[0], 15)
            self.assertRegex(m.render(), r"(?m)^local_rag_watch_up 0$")

    def test_invalid_status_file(self):
        from local_rag.metrics import read_watch_status
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "s.json"
            f.write_text("{not json", encoding="utf-8")
            status, reason = read_watch_status(f)
            self.assertIsNone(status)
            self.assertIn("invalid", reason)
            self.assertEqual(read_watch_status(Path(tmp) / "missing.json"), (None, "no status file"))

    def test_iso_timestamps_accepted(self):
        from local_rag.metrics import to_timestamp
        self.assertAlmostEqual(to_timestamp("1970-01-01T00:01:00Z"), 60.0)
        self.assertEqual(to_timestamp(12.5), 12.5)
        self.assertIsNone(to_timestamp(None))
        self.assertIsNone(to_timestamp("nope"))


class TestSourcesHelpers(unittest.TestCase):
    def test_field_errors(self):
        fields = sources_admin.field_errors([
            "name must match [a-z0-9][a-z0-9_-]{0,63}", "path overlaps a denied location: /etc",
            "/nope does not exist or is not visible", "schedule must be one of daily, hourly, manual",
            "unknown fields: color", "groups must not be empty (use [\"public\"] for everyone)"])
        self.assertEqual(set(fields), {"name", "path", "schedule", "_", "groups"})
        self.assertEqual(len(fields["path"]), 2)

    def test_file_estimate_is_capped(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(30):
                Path(tmp, f"f{i}.md").write_text("x")
            (Path(tmp) / ".git").mkdir()
            Path(tmp, ".git", "objects").write_text("x")
            full = sources_admin.file_estimate(tmp)
            self.assertEqual((full["files"], full["capped"]), (30, False))
            capped = sources_admin.file_estimate(tmp, max_entries=10)
            self.assertTrue(capped["capped"])
            self.assertLess(capped["files"], 30)

    def test_sandbox_hint(self):
        hint = sources_admin.sandbox_hint("/home/nobody-xyz/projects/doc", ["... does not exist"])
        self.assertIsNotNone(hint)
        self.assertIn("BindReadOnlyPaths=/home/nobody-xyz/projects/doc", hint["dropin"])
        self.assertIn("ProtectHome=tmpfs", hint["dropin"])
        self.assertIn("setfacl -R -m g:local-rag:rX /home/nobody-xyz/projects/doc", hint["acl"])
        self.assertIn("setfacl -m g:local-rag:x /home/nobody-xyz /home/nobody-xyz/projects", hint["acl"])
        self.assertIn("ProtectHome", hint["reason"])
        self.assertIn("/etc/systemd/system/local-rag-api.service.d/10-read-sources.conf", hint["dropin_paths"])
        self.assertIsNone(sources_admin.sandbox_hint("/srv/nothing-here", ["does not exist"]))
        self.assertIsNone(sources_admin.sandbox_hint("/root/x", ["path overlaps a denied location: /root"]))
        self.assertIsNone(sources_admin.sandbox_hint("relative/path", []))


class TestEventBus(unittest.TestCase):
    def test_ring_buffer_ids_and_throttle(self):
        bus = EventBus(capacity=3)
        for i in range(5):
            bus.publish("info", "t", f"e{i}")
        self.assertEqual([e["title"] for e in bus.since(0)], ["e2", "e3", "e4"])
        self.assertEqual([e["id"] for e in bus.since(4)], [5])
        self.assertEqual(bus.last_id, 5)
        self.assertIsNotNone(bus.publish("error", "x", "a", throttle_key="k", throttle_s=60))
        self.assertIsNone(bus.publish("error", "x", "a", throttle_key="k", throttle_s=60))
        ev = bus.publish("bogus", "x", "b")
        self.assertEqual(ev["level"], "info")
        self.assertEqual(set(ev), {"id", "ts", "level", "source", "title", "message", "link_app"})

    def test_watch_monitor_transitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "watch-status.json"
            bus = EventBus()
            mon = WatchMonitor(bus)
            mon.poll(str(f), 15)                                    # baseline: absent, no event
            self.assertEqual(bus.since(0), [])
            write_status(f, collections={"docs": coll_status("inotify", files_indexed=10)})
            mon.poll(str(f), 15)
            write_status(f, collections={"docs": coll_status("poll", files_indexed=12)})
            mon.poll(str(f), 15)
            write_status(f, age=500, collections={"docs": coll_status("poll", files_indexed=12)})
            mon.poll(str(f), 15)
            titles = [e["title"] for e in bus.since(0)]
            self.assertEqual(titles, ["Watcher is up", "docs: watch mode poll", "docs: 2 files indexed",
                                      "Watcher is down"])
            self.assertEqual(bus.since(0)[1]["level"], "warning")

    def test_service_listener(self):
        bus = EventBus()
        fn = service_listener(bus)
        fn("llm_error", {"model": "m", "kind": "timeout"})
        fn("retrieval", {"fallback": "lexical_only", "reason": "embeddings_disabled"})
        fn("retrieval", {"fallback": "lexical_only", "reason": "embedding server down"})
        self.assertEqual([e["source"] for e in bus.since(0)], ["llm", "embeddings"])


class TestShellStaticFiles(unittest.TestCase):
    """CSP-compatible shell: no inline code or style, no HTML injection, no remote resource."""

    STATIC = ROOT / "src" / "local_rag" / "api" / "static"

    def test_scripts_and_apps(self):
        import re
        html = (self.STATIC / "admin.html").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r'<script src="([^"]+)"', html),
                         ["/static/common.js", "/static/shell.js", "/static/admin.js"])
        admin = (self.STATIC / "admin.js").read_text(encoding="utf-8")
        ids = re.findall(r'Shell\.register\(\{\s*id: "([a-z]+)"', admin)
        self.assertEqual(ids, ["dashboard", "sources", "index", "search", "models", "config", "watcher", "security"])
        # the webchat reuses the shared chat component instead of a copy
        self.assertIn("LR.createChat(", (self.STATIC / "app.js").read_text(encoding="utf-8"))
        self.assertIn("function createChat(", (self.STATIC / "common.js").read_text(encoding="utf-8"))

    def test_no_inline_style_eval_or_html_injection(self):
        import re
        for f in self.STATIC.glob("*.js"):
            text = f.read_text(encoding="utf-8")
            self.assertNotRegex(text, r"setAttribute\(\s*[\"']style", f.name)
            self.assertNotRegex(text, r"\.style\s*=|cssText", f.name)
            self.assertNotRegex(text, r"\beval\(|new Function\(|\.(innerHTML|outerHTML)\s*=|insertAdjacentHTML", f.name)
            self.assertNotIn("localStorage", text, f.name)
            # style changes go through CSS custom properties only
            for m in re.finditer(r"\.style\.(\w+)", text):
                self.assertEqual(m.group(1), "setProperty", f.name)
        css = (self.STATIC / "style.css").read_text(encoding="utf-8")
        self.assertNotRegex(css, r"url\(\s*[\"']?(https?:)?//")

    def test_brand_assets_are_local_and_declared(self):
        import json
        import re
        for page in ("index.html", "admin.html"):
            html = (self.STATIC / page).read_text(encoding="utf-8")
            for tag in ('<link rel="icon" href="/static/favicon.svg" type="image/svg+xml">',
                        '<link rel="icon" href="/static/favicon.ico" sizes="any">',
                        '<link rel="apple-touch-icon" href="/static/brand/icon-180.png">',
                        '<link rel="manifest" href="/static/site.webmanifest">'):
                self.assertIn(tag, html, page)
            self.assertEqual(len(re.findall(r'<meta name="theme-color"', html)), 2, page)
            self.assertIn('src="/static/brand/mark.svg"', html, page)
            self.assertNotIn("\u25c6", html, page)
            for ref in re.findall(r'(?:src|href)="([^"]+)"', html):
                if ref.startswith("/static/"):
                    self.assertTrue((self.STATIC / ref[len("/static/"):]).is_file(), ref)
                else:
                    self.assertFalse(re.match(r"(https?:)?//", ref), ref)
        manifest = json.loads((self.STATIC / "site.webmanifest").read_text(encoding="utf-8"))
        for icon in manifest["icons"]:
            self.assertTrue((self.STATIC / icon["src"][len("/static/"):]).is_file(), icon["src"])
        # SVG assets: no script, no external reference (the xmlns URI is a name, not a fetch)
        for svg in [self.STATIC / "favicon.svg", *sorted((self.STATIC / "brand").glob("*.svg"))]:
            text = svg.read_text(encoding="utf-8")
            self.assertNotRegex(text, r"<script|on\w+=", svg.name)
            self.assertNotRegex(re.sub(r'xmlns(:\w+)?="[^"]*"', "", text), r"https?://", svg.name)


# ----------------------------------------------------------------------------- HTTP


@unittest.skipUnless(HAVE_STARLETTE, "starlette absent: pip install -e .[server]")
class SourcesApiCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.llm, cls.llm_url = start_fake_llm()

    @classmethod
    def tearDownClass(cls):
        cls.llm.shutdown()
        cls.llm.server_close()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="local-rag-sources-")
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.base = base
        (base / "data").mkdir()
        (base / "docs").mkdir()
        (base / "docs" / "guide.md").write_text("# Guide\n\nBackups use restic.\n", encoding="utf-8")
        (base / "new").mkdir()
        (base / "new" / "notes.md").write_text("# Notes\n\nThe zeppelin hangar opens at dawn.\n",
                                               encoding="utf-8")
        (base / "new" / "skip.txt").write_text("plain text about kumquats\n", encoding="utf-8")
        self.cfg_file = base / "config.toml"
        self.cfg_file.write_text(
            f'[paths]\ndb = "{base}/data/index.db"\n\n[llm]\nbase_url = "{self.llm_url}"\nmodel = "fake-model"\n\n'
            f'[watch]\nheartbeat_s = 15\n\n[security]\ndenied_source_paths = ["/etc", "/proc"]\n\n'
            f'[collections.docs]\npath = "{base}/docs"\ngroups = ["public"]\n', encoding="utf-8")
        self.status_file = base / "data" / "watch-status.json"
        env = {k: v for k, v in os.environ.items() if not k.startswith("LOCAL_RAG_")}
        env.update({"LOCAL_RAG_API_TOKEN": API_TOKEN, "LOCAL_RAG_ADMIN_TOKEN": ADMIN_TOKEN,
                    "LOCAL_RAG_CONFIG": str(self.cfg_file)})
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

        from local_rag.api.server import create_app
        from local_rag.config import load_config
        from local_rag.service import Principal, RagService
        cfg = load_config([self.cfg_file])
        self.assertEqual(cfg["watch"]["status_file"], str(self.status_file))
        svc = RagService(cfg)
        self.addCleanup(svc.close)
        svc.index_collection("docs", base / "docs", principal=Principal("setup", admin=True))
        self.svc = svc
        self.app = create_app(svc, cfg)
        c = TestClient(self.app, base_url=BASE, client=LOCAL, raise_server_exceptions=False)
        c.__enter__()
        self.addCleanup(c.__exit__, None, None, None)
        self.c = c
        self.h = {"Authorization": f"Bearer {ADMIN_TOKEN}"}

    def wait_job(self, job_id: str) -> dict:
        deadline = time.time() + 15
        while time.time() < deadline:
            job = self.c.get(f"/api/v1/admin/index/{job_id}", headers=self.h).json()["job"]
            if job["state"] in ("done", "error"):
                return job
            time.sleep(0.05)
        self.fail("job did not finish")

    def add(self, name="notes", **over):
        body = {"name": name, "path": str(self.base / "new"), "groups": ["public"], "include": [],
                "exclude": [], "watch": True, "schedule": "manual", "description": "Field notes"}
        body.update(over)
        return self.c.post("/api/v1/admin/sources", headers=self.h, json=body)


class TestSourcesAuth(SourcesApiCase):
    ROUTES = [("GET", "/api/v1/admin/sources"), ("POST", "/api/v1/admin/sources"),
              ("PUT", "/api/v1/admin/sources/docs"), ("DELETE", "/api/v1/admin/sources/docs"),
              ("POST", "/api/v1/admin/sources/check-path"),
              ("POST", "/api/v1/admin/sources/browse"), ("POST", "/api/v1/admin/sources/docs/reindex"),
              ("GET", "/api/v1/admin/watch"), ("GET", "/api/v1/admin/events"), ("GET", "/api/v1/admin/hardware"),
              ("GET", "/api/v1/admin/models/recommend"), ("GET", "/api/v1/admin/security"),
              ("GET", "/api/v1/admin/metrics")]

    def test_401_and_403(self):
        for method, path in self.ROUTES:
            r = self.c.request(method, path, json={})
            self.assertEqual(r.status_code, 401, (method, path))
            r = self.c.request(method, path, json={}, headers={"Authorization": f"Bearer {API_TOKEN}"})
            self.assertEqual(r.status_code, 403, (method, path))

    def test_host_origin_and_body_limit(self):
        r = self.c.get("/api/v1/admin/sources", headers={**self.h, "Host": "evil.example"})
        self.assertEqual(r.status_code, 421)
        r = self.c.post("/api/v1/admin/sources", headers={**self.h, "Origin": "http://evil.example"}, json={})
        self.assertEqual(r.status_code, 403)
        r = self.c.post("/api/v1/admin/sources", headers=self.h,
                        content=b'{"name": "' + b"x" * (2 * 1024 * 1024) + b'"}')
        self.assertEqual(r.status_code, 413)


class TestSourcesCrud(SourcesApiCase):
    def test_list_has_config_source_and_watch_state(self):
        write_status(self.status_file, collections={"docs": coll_status("inotify", pending=2)})
        data = self.c.get("/api/v1/admin/sources", headers=self.h).json()
        self.assertEqual([s["name"] for s in data["sources"]], ["docs"])
        docs = data["sources"][0]
        self.assertEqual(docs["managed_by"], "config")
        self.assertFalse(docs["editable"])
        self.assertTrue(docs["path_visible"])
        self.assertEqual(docs["index"]["files"], 1)
        self.assertGreater(docs["index"]["chunks"], 0)
        self.assertEqual(docs["watcher"]["mode"], "inotify")
        self.assertEqual(docs["watcher"]["pending"], 2)
        self.assertTrue(data["watch"]["up"])
        self.assertEqual(data["watch"]["inotify"]["watches_used"], 12)
        self.assertEqual(data["warnings"], [])
        for key in ("groups", "include", "exclude", "watch", "schedule", "description"):
            self.assertIn(key, docs)

    def test_create_index_update_reindex_delete(self):
        r = self.add()
        self.assertEqual(r.status_code, 201, r.text)
        body = r.json()
        self.assertEqual(body["source"]["managed_by"], "admin")
        self.assertTrue(body["job_id"])
        self.assertTrue(any("watcher is not running" in w for w in body["warnings"]))
        self.assertEqual(self.wait_job(body["job_id"])["state"], "done")
        managed = (self.base / "data" / "sources.toml").read_text(encoding="utf-8")
        self.assertIn("[collections.notes]", managed)
        hits = self.c.post("/api/v1/search", headers={"Authorization": f"Bearer {API_TOKEN}"},
                           json={"query": "zeppelin", "collections": ["notes"], "mode": "bm25"}).json()["hits"]
        self.assertTrue(hits)
        row = next(s for s in self.c.get("/api/v1/admin/sources", headers=self.h).json()["sources"]
                   if s["name"] == "notes")
        self.assertTrue(row["editable"])
        self.assertEqual(row["index"]["files"], 2)
        self.assertIsNotNone(row["index"]["last_indexed_at"])
        # duplicate
        self.assertEqual(self.add().status_code, 409)
        # update: description only -> no job
        r = self.c.put("/api/v1/admin/sources/notes", headers=self.h, json={"description": "Updated"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["changed"], ["description"])
        self.assertIsNone(r.json()["job_id"])
        # update include globs -> reindex job, .txt file dropped
        r = self.c.put("/api/v1/admin/sources/notes", headers=self.h, json={"include": ["*.md"]})
        self.assertEqual(r.json()["changed"], ["include"])
        self.assertEqual(self.wait_job(r.json()["job_id"])["state"], "done")
        row = next(s for s in self.c.get("/api/v1/admin/sources", headers=self.h).json()["sources"]
                   if s["name"] == "notes")
        self.assertEqual(row["index"]["files"], 1)
        # explicit reindex
        r = self.c.post("/api/v1/admin/sources/notes/reindex", headers=self.h)
        self.assertEqual(r.status_code, 202)
        self.wait_job(r.json()["job_id"])
        self.assertEqual(self.c.post("/api/v1/admin/sources/nope/reindex", headers=self.h).status_code, 404)
        # renaming refused
        r = self.c.put("/api/v1/admin/sources/notes", headers=self.h, json={"name": "other"})
        self.assertEqual(r.status_code, 400)
        # purge requires the confirmation body
        r = self.c.request("DELETE", "/api/v1/admin/sources/notes?purge_index=1", headers=self.h)
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["code"], "confirmation_required")
        r = self.c.request("DELETE", "/api/v1/admin/sources/notes?purge_index=1", headers=self.h,
                           json={"confirm": "wrong"})
        self.assertEqual(r.status_code, 400)
        r = self.c.request("DELETE", "/api/v1/admin/sources/notes?purge_index=1", headers=self.h,
                           json={"confirm": "notes"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), {"removed": "notes", "definition_removed": True, "purged": True,
                                    "warnings": []})
        names = [s["name"] for s in self.c.get("/api/v1/admin/sources", headers=self.h).json()["sources"]]
        self.assertEqual(names, ["docs"])
        self.assertNotIn("notes", [c["name"] for c in self.svc.collections(self.app.state.ctx.admin_principal)])
        self.assertTrue((self.base / "data" / "sources.toml.bak").exists())
        # events were published for the whole workflow
        titles = [e["title"] for e in self.app.state.ctx.events.since(0)]
        for t in ("Source notes added", "Indexing of notes started", "Indexing of notes finished",
                  "Source notes updated", "Source notes removed"):
            self.assertIn(t, titles)

    def test_delete_without_purge_keeps_index_then_orphan_purge(self):
        job = self.add().json()["job_id"]
        self.wait_job(job)
        r = self.c.delete("/api/v1/admin/sources/notes", headers=self.h)
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()["purged"])
        self.assertTrue(r.json()["warnings"])
        row = next(s for s in self.c.get("/api/v1/admin/sources", headers=self.h).json()["sources"]
                   if s["name"] == "notes")
        self.assertEqual(row["managed_by"], "index")
        self.assertEqual(self.c.delete("/api/v1/admin/sources/notes", headers=self.h).status_code, 404)
        r = self.c.request("DELETE", "/api/v1/admin/sources/notes?purge_index=1", headers=self.h,
                           json={"confirm": "notes"})
        self.assertEqual(r.json()["purged"], True)
        self.assertEqual(r.json()["definition_removed"], False)

    def test_validation_errors_422(self):
        r = self.add(name="Bad Name!", path="/etc", schedule="weekly", groups=[])
        self.assertEqual(r.status_code, 422)
        err = r.json()["error"]
        self.assertEqual(err["code"], "invalid_source")
        errors = err["details"]["errors"]
        self.assertTrue(any(e.startswith("name") for e in errors))
        self.assertTrue(any("denied location" in e for e in errors))
        self.assertTrue(any(e.startswith("schedule") for e in errors))
        self.assertTrue(any(e.startswith("groups") for e in errors))
        self.assertEqual(set(err["details"]["fields"]), {"name", "path", "schedule", "groups"})
        self.assertEqual(self.c.post("/api/v1/admin/sources", headers=self.h, json={}).status_code, 422)
        r = self.add(color="red")
        self.assertEqual(r.status_code, 422)
        self.assertIn("unknown fields: color", r.json()["error"]["details"]["errors"])
        self.assertEqual(self.add(path=str(self.base / "missing")).status_code, 422)
        self.assertFalse((self.base / "data" / "sources.toml").exists())
        # index directory itself is denied
        self.assertEqual(self.add(path=str(self.base / "data")).status_code, 422)

    def test_config_source_is_read_only(self):
        r = self.c.put("/api/v1/admin/sources/docs", headers=self.h, json={"description": "x"})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["error"]["code"], "source_read_only")
        self.assertEqual(self.c.delete("/api/v1/admin/sources/docs", headers=self.h).status_code, 409)
        self.assertEqual(self.add(name="docs").status_code, 409)
        self.assertEqual(self.c.put("/api/v1/admin/sources/nope", headers=self.h, json={}).status_code, 404)
        # reindex is allowed on a config source
        r = self.c.post("/api/v1/admin/sources/docs/reindex", headers=self.h)
        self.assertEqual(r.status_code, 202)
        self.wait_job(r.json()["job_id"])

    def test_shadowed_and_invalid_sources_file_warnings(self):
        sf = self.base / "data" / "sources.toml"
        sf.write_text(f'[collections.docs]\npath = "{self.base}/new"\n', encoding="utf-8")
        data = self.c.get("/api/v1/admin/sources", headers=self.h).json()
        self.assertTrue(any("shadowed" in w for w in data["warnings"]))
        sf.write_text("[collections.x\n", encoding="utf-8")
        data = self.c.get("/api/v1/admin/sources", headers=self.h).json()
        self.assertTrue(data["warnings"])

    def test_external_change_is_visible(self):
        """A source added by another process (CLI) shows up without restart."""
        sf = self.base / "data" / "sources.toml"
        sf.write_text(f'[collections.cli]\npath = "{self.base}/new"\n', encoding="utf-8")
        names = [s["name"] for s in self.c.get("/api/v1/admin/sources", headers=self.h).json()["sources"]]
        self.assertIn("cli", names)


class TestCheckPathAndWatch(SourcesApiCase):
    def test_check_path(self):
        r = self.c.post("/api/v1/admin/sources/check-path", headers=self.h, json={"path": str(self.base / "new")})
        body = r.json()
        self.assertTrue(body["ok"], body)
        self.assertEqual(body["file_estimate"]["files"], 2)
        self.assertIsNone(body["sandbox_hint"])
        body = self.c.post("/api/v1/admin/sources/check-path", headers=self.h, json={"path": "/etc"}).json()
        self.assertFalse(body["ok"])
        self.assertIsNone(body["file_estimate"])
        body = self.c.post("/api/v1/admin/sources/check-path", headers=self.h,
                           json={"path": "/home/nobody-xyz/docs"}).json()
        self.assertFalse(body["ok"])
        self.assertIn("BindReadOnlyPaths=/home/nobody-xyz/docs", body["sandbox_hint"]["dropin"])
        self.assertEqual(self.c.post("/api/v1/admin/sources/check-path", headers=self.h,
                                     json={"path": 3}).status_code, 400)
        body = self.c.post("/api/v1/admin/sources/check-path", headers=self.h, json={"path": "rel"}).json()
        self.assertEqual(body["errors"], ["path must be an absolute directory path"])

    def browse(self, path=""):
        r = self.c.post("/api/v1/admin/sources/browse", headers=self.h, json={"path": path})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_browse_lists_directories_only(self):
        (self.base / ".hidden").mkdir()
        (self.base / "Alpha").mkdir()
        d = self.browse(str(self.base))
        self.assertEqual([x["name"] for x in d["directories"]], [".hidden", "Alpha", "data", "docs", "new"])
        by = {x["name"]: x for x in d["directories"]}
        self.assertTrue(by[".hidden"]["hidden"])
        self.assertEqual(by["data"]["problem"], "denied location")        # holds the index
        self.assertIsNone(by["docs"]["problem"])
        self.assertFalse(d["selectable"])                                  # parent of the index
        d = self.browse(str(self.base / "new"))
        self.assertTrue(d["selectable"])
        self.assertEqual((d["directories"], d["parent"]), ([], str(self.base)))

    def test_static_files_are_revalidated(self):
        r = self.c.get("/static/admin.js")
        self.assertEqual((r.status_code, r.headers["cache-control"]), (200, "no-cache"))
        r = self.c.get("/static/admin.js", headers={"If-None-Match": r.headers["etag"]})
        self.assertEqual((r.status_code, r.headers["cache-control"]), (304, "no-cache"))

    def test_browse_falls_back_and_validates(self):
        d = self.browse(str(self.base / "new" / "missing" / "deeper"))
        self.assertEqual(d["path"], str(self.base / "new"))
        self.assertIn("missing", d["notice"])
        self.assertEqual(self.browse("rel")["path"], "/")
        d = self.browse("/etc")
        self.assertEqual(d["path"], "/")
        self.assertIn("denied location", d["notice"])
        for bad in (3, "x" * 5000, "/a\0b"):
            r = self.c.post("/api/v1/admin/sources/browse", headers=self.h, json={"path": bad})
            self.assertEqual(r.status_code, 400)

    def test_browse_stays_inside_source_roots(self):
        (self.base / "docs" / "sub").mkdir()
        (self.base / "docs" / "escape").symlink_to(self.base / "new")
        cfg = {"paths": {"db": str(self.base / "data" / "index.db")},
               "security": {"source_roots": [str(self.base / "docs")], "denied_source_paths": []}}
        d = sources_admin.browse(cfg, "")
        self.assertEqual((d["path"], d["parent"]), (str(self.base / "docs"), None))
        self.assertEqual({x["name"]: x["problem"] for x in d["directories"]},
                         {"escape": "outside the allowed roots", "sub": None})
        for outside in (str(self.base / "new"), str(self.base / "docs" / ".."), str(self.base / "docs" / "escape")):
            d = sources_admin.browse(cfg, outside)
            self.assertEqual(d["path"], str(self.base / "docs"), outside)
            self.assertIn("outside the allowed roots", d["notice"])
        cfg["security"]["source_roots"].append(str(self.base / "new"))
        d = sources_admin.browse(cfg, "")
        self.assertIsNone(d["path"])
        self.assertEqual(len(d["directories"]), 2)
        self.assertEqual(sources_admin.browse(cfg, str(self.base / "new"))["parent"], "")

    def test_watch_route(self):
        r = self.c.get("/api/v1/admin/watch", headers=self.h)
        self.assertEqual(r.status_code, 200)
        self.assertEqual((r.json()["up"], r.json()["reason"]), (False, "no status file"))
        write_status(self.status_file, collections={"docs": coll_status()})
        data = self.c.get("/api/v1/admin/watch", headers=self.h).json()
        self.assertTrue(data["up"])
        self.assertLess(data["age_s"], 5)
        self.assertEqual(data["pid"], 4242)
        self.assertIn("docs", data["collections"])
        write_status(self.status_file, age=100)
        data = self.c.get("/api/v1/admin/watch", headers=self.h).json()
        self.assertFalse(data["up"])
        self.assertIn("stale", data["reason"])

    def test_metrics_endpoint_reads_status_file(self):
        text = self.c.get("/metrics").text
        self.assertRegex(text, r"(?m)^local_rag_watch_up 0$")
        self.assertNotIn("local_rag_watch_mode{", text)
        write_status(self.status_file, collections={"docs": coll_status("inotify", pending=4)})
        text = self.c.get("/metrics").text
        self.assertRegex(text, r"(?m)^local_rag_watch_up 1$")
        self.assertRegex(text, r'(?m)^local_rag_watch_pending_paths\{collection="docs"\} 4$')
        write_status(self.status_file, age=46, collections={"docs": coll_status()})
        self.assertRegex(self.c.get("/metrics").text, r"(?m)^local_rag_watch_up 0$")


class TestBrandRoutes(SourcesApiCase):
    def test_favicon_manifest_and_csp(self):
        from local_rag.api.server import create_app
        app = create_app(self.svc, self.svc.cfg, config_path=self.cfg_file)
        with TestClient(app, base_url=BASE, client=LOCAL) as c:
            r = c.get("/favicon.ico")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers["content-type"], "image/x-icon")
            self.assertEqual(r.content[:4], b"\x00\x00\x01\x00")      # ICO header
            r = c.get("/static/site.webmanifest")
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.headers["content-type"].startswith("application/manifest+json"))
            self.assertEqual(r.json()["start_url"], "/admin")
            for path in ("/static/favicon.svg", "/static/brand/mark.svg"):
                r = c.get(path)
                self.assertEqual(r.status_code, 200, path)
                self.assertTrue(r.headers["content-type"].startswith("image/svg+xml"), path)
            self.assertEqual(c.get("/static/brand/icon-180.png").headers["content-type"], "image/png")
            csp = c.get("/admin").headers["content-security-policy"]
        for directive in ("default-src 'self'", "img-src 'self'", "manifest-src 'self'", "script-src 'self'"):
            self.assertIn(directive, csp)
        self.assertNotIn("unsafe-inline", csp)


class TestEventsAndShellRoutes(SourcesApiCase):
    def test_sse_replay_and_last_event_id(self):
        ev = self.app.state.ctx.events
        ev.publish("info", "test", "first")
        ev.publish("error", "test", "second", "details", link_app="index")
        r = self.c.get("/api/v1/admin/events?drain=1", headers=self.h)
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.headers["content-type"].startswith("text/event-stream"))
        frames = [f for f in r.text.split("\n\n") if "data: " in f]
        events = [json.loads(f.split("data: ", 1)[1]) for f in frames]
        self.assertEqual([e["title"] for e in events][-2:], ["first", "second"])
        last = events[-1]
        self.assertEqual(last["level"], "error")
        self.assertEqual(last["link_app"], "index")
        self.assertIn(f"id: {last['id']}", frames[-1])
        ev.publish("success", "test", "third")
        r = self.c.get("/api/v1/admin/events?drain=1", headers={**self.h, "Last-Event-ID": str(last["id"])})
        titles = [json.loads(f.split("data: ", 1)[1])["title"] for f in r.text.split("\n\n") if "data: " in f]
        self.assertEqual(titles, ["third"])
        # an id from before a restart (larger than the buffer's) replays everything
        r = self.c.get("/api/v1/admin/events?drain=1", headers={**self.h, "Last-Event-ID": "999999"})
        self.assertIn("third", r.text)

    def test_config_saved_event(self):
        cfg_text = self.cfg_file.read_text(encoding="utf-8")
        from local_rag.api.server import create_app
        app = create_app(self.svc, self.svc.cfg, config_path=self.cfg_file)
        with TestClient(app, base_url=BASE, client=LOCAL) as c:
            r = c.put("/api/v1/admin/config", headers=self.h, content=cfg_text)
            self.assertEqual(r.status_code, 200, r.text)
            r = c.get("/api/v1/admin/events?drain=1", headers=self.h)
        self.assertIn('"title": "Configuration saved"', r.text)
        self.assertIn('"link_app": "config"', r.text)

    def test_config_save_applies_live_when_service_watches_the_file(self):
        from local_rag.api.server import create_app
        from local_rag.config import load_config
        from local_rag.service import RagService
        svc = RagService(load_config([self.cfg_file]), config_paths=[self.cfg_file])
        self.addCleanup(svc.close)
        text = self.cfg_file.read_text(encoding="utf-8") + "\n[retrieval]\nmode = \"bm25\"\n"
        app = create_app(svc, svc.cfg, config_path=self.cfg_file)
        with TestClient(app, base_url=BASE, client=LOCAL) as c:
            r = c.put("/api/v1/admin/config", headers=self.h, content=text)
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertTrue(body["applied"])
        self.assertFalse(body["restart_required"], body)
        self.assertEqual(svc.cfg["retrieval"]["mode"], "bm25")

    def test_metrics_snapshot(self):
        snap = self.c.get("/api/v1/admin/metrics", headers=self.h).json()
        for key in ("questions", "llm_requests", "llm_errors", "http_requests", "ts"):
            self.assertIn(key, snap)
        self.c.post("/api/v1/ask", headers={"Authorization": f"Bearer {API_TOKEN}"},
                    json={"question": "restic?"})
        snap2 = self.c.get("/api/v1/admin/metrics", headers=self.h).json()
        self.assertEqual(snap2["questions"], snap["questions"] + 1)
        self.assertEqual(snap2["llm_requests"], snap["llm_requests"] + 1)

    def test_security_view_never_shows_secrets(self):
        data = self.c.get("/api/v1/admin/security", headers=self.h).json()
        text = json.dumps(data)
        self.assertNotIn(API_TOKEN, text)
        self.assertNotIn(ADMIN_TOKEN, text)
        tokens = {t["env"]: t["set"] for t in data["tokens"]}
        self.assertTrue(tokens["LOCAL_RAG_API_TOKEN"])
        self.assertTrue(tokens["LOCAL_RAG_ADMIN_TOKEN"])
        self.assertFalse(tokens["LOCAL_RAG_MCP_TOKEN"])
        self.assertEqual(data["collections"], [{"name": "docs", "groups": ["public"], "managed_by": "config"}])
        self.assertEqual(data["policy"]["denied_source_paths"], ["/etc", "/proc"])

    def test_hardware_cached_and_models_recommend(self):
        from local_rag import hardware
        from local_rag.hardware import CPUInfo, GPUInfo, HardwareReport, MemInfo
        fake = HardwareReport(cpu=CPUInfo(model="Test CPU", logical_cpus=8, physical_cores=4),
                              memory=MemInfo(total_bytes=32 * 1024 ** 3, available_bytes=20 * 1024 ** 3),
                              gpus=[GPUInfo(vendor="nvidia", name="Test GPU", vram_total_bytes=8 * 1024 ** 3)],
                              disk=None)
        servers = [{"label": "Ollama", "url": "http://127.0.0.1:11434", "models": ["qwen2.5:0.5b"],
                    "endpoints": {"/v1/chat/completions": {"status": 400, "present": True}},
                    "clients": [{"client": "OpenCode", "requires": "/v1/chat/completions", "usable": True}]}]
        with mock.patch.object(hardware, "detect", return_value=fake) as det, \
                mock.patch.object(hardware, "probe_servers", return_value=servers):
            r = self.c.get("/api/v1/admin/hardware", headers=self.h)
            self.assertEqual(r.status_code, 200, r.text)
            data = r.json()
            self.assertFalse(data["cached"])
            self.assertEqual(data["hardware"]["cpu"]["model"], "Test CPU")
            self.assertEqual(data["servers"][0]["label"], "Ollama")
            self.assertEqual(data["configured"][0]["role"], "llm")
            self.assertTrue(data["configured"][0]["reachable"])
            self.assertTrue(self.c.get("/api/v1/admin/hardware", headers=self.h).json()["cached"])
            self.assertEqual(det.call_count, 1)
            r = self.c.get("/api/v1/admin/models/recommend?users=1&context=8192", headers=self.h)
            self.assertEqual(r.status_code, 200, r.text)
            rec = r.json()
            self.assertEqual([x["use"] for x in rec["results"]], ["chat", "code", "embedding", "rerank"])
            self.assertEqual(rec["configured"][0]["role"], "llm")
            self.assertIn("vram", rec["budgets"])
            self.assertEqual(self.c.get("/api/v1/admin/models/recommend?users=0", headers=self.h).status_code, 400)
            self.assertEqual(self.c.get("/api/v1/admin/models/recommend?users=x", headers=self.h).status_code, 400)


if __name__ == "__main__":
    unittest.main()
