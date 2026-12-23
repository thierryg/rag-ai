"""inotify watcher (local_rag.watcher): real inotify on temporary directories, stdlib only."""

from __future__ import annotations

import copy
import json
import os
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from local_rag import sources  # noqa: E402
from local_rag import watcher as W  # noqa: E402
from local_rag.config import DEFAULTS  # noqa: E402
from local_rag.service import Principal, RagService  # noqa: E402

ADMIN = Principal("watcher", frozenset({"public"}), admin=True)
LINUX = sys.platform.startswith("linux")


def wait_until(pred, timeout: float = 8.0, step: float = 0.05) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return bool(pred())


@unittest.skipUnless(LINUX, "inotify is Linux-only")
class WatcherBase(unittest.TestCase):
    debounce = 0.2
    rescan_on_start = True
    watcher_kw: dict = {}

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.root = self.tmp / "docs"
        self.root.mkdir()
        (self.root / "seed.md").write_text("# Seed\nseedword\n")
        self.cfg = copy.deepcopy(DEFAULTS)
        data = self.tmp / "data"
        self.cfg["paths"].update(db=str(data / "idx.db"), sources_file=str(data / "sources.toml"))
        self.cfg["watch"].update(debounce_s=self.debounce, heartbeat_s=1, status_file=str(data / "status.json"),
                                 poll_fallback_s=1, rescan_on_start=self.rescan_on_start)
        self.cfg["collections"] = {"docs": {"path": str(self.root), "groups": ["public"],
                                            "exclude": ["*.log"], "managed_by": "config"}}
        self.customize()
        self.svc = RagService(self.cfg)
        self.addCleanup(self.svc.close)
        self.events: list[dict] = []
        self.svc.listeners.append(lambda e, d: self.events.append(d) if e == "index" else None)
        self.w = W.Watcher(self.svc, principal=ADMIN, **self.watcher_kw)
        self.addCleanup(self.w.close)
        self.thread: threading.Thread | None = None

    def customize(self):
        pass

    def start(self):
        self.thread = threading.Thread(target=self.w.run, daemon=True)
        self.thread.start()
        # Ready: collection set up and, with rescan_on_start, its initial rescan finished.
        self.assertTrue(wait_until(lambda: "docs" in self.w.cols and not self.w.cols["docs"].rescan
                                   and self.w.busy_since is None
                                   and (self.w.cols["docs"].last_index_at or not self.rescan_on_start)))
        self.addCleanup(self.stop)

    def stop(self):
        if self.thread is not None:
            self.w.stop()
            self.thread.join(10)
            self.assertFalse(self.thread.is_alive())
            self.thread = None

    def indexed(self, coll: str = "docs") -> set[str]:
        with self.svc.index._lock:
            return {r[0] for r in self.svc.index.conn.execute(
                "SELECT path FROM files WHERE collection = ?", (coll,))}

    def found(self, word: str) -> list[str]:
        return [h.path for h in self.svc.search(word, principal=ADMIN, mode="bm25")]

    def watch_batches(self) -> list[dict]:
        return [e for e in self.events if e.get("trigger") == "watch" and "indexed" in e]


class EventsTest(WatcherBase):
    def test_create_modify_delete(self):
        self.start()
        self.assertEqual(self.indexed(), {"seed.md"})              # rescan_on_start
        p = self.root / "note.md"
        p.write_text("# Note\nfirstword\n")
        self.assertTrue(wait_until(lambda: self.found("firstword") == ["note.md"]))
        p.write_text("# Note\nsecondword\n")
        self.assertTrue(wait_until(lambda: self.found("secondword") == ["note.md"]))
        self.assertEqual(self.found("firstword"), [])
        p.unlink()
        self.assertTrue(wait_until(lambda: self.indexed() == {"seed.md"}))

    def test_atomic_save_by_rename(self):
        self.start()
        tmp = self.root / ".report.md.swp"
        tmp.write_text("# Report\natomicword\n")
        os.replace(tmp, self.root / "report.md")
        self.assertTrue(wait_until(lambda: self.found("atomicword") == ["report.md"]))
        self.assertNotIn(".report.md.swp", self.indexed())

    def test_new_populated_subdirectory_and_later_files(self):
        self.start()
        staging = self.tmp / "staging"
        (staging / "deep" / "deeper").mkdir(parents=True)
        (staging / "s1.md").write_text("stagedone\n")
        (staging / "deep" / "deeper" / "s2.md").write_text("stagedtwo\n")
        os.rename(staging, self.root / "pkg")                       # arrives already populated
        self.assertTrue(wait_until(lambda: {"pkg/s1.md", "pkg/deep/deeper/s2.md"} <= self.indexed()))
        (self.root / "pkg" / "deep" / "deeper" / "s3.md").write_text("stagedthree\n")
        self.assertTrue(wait_until(lambda: "pkg/deep/deeper/s3.md" in self.indexed()))
        self.assertIn(self.root / "pkg" / "deep" / "deeper", self.w.cols["docs"].dirs)

    def test_mkdir_p_then_write(self):
        self.start()
        d = self.root / "x" / "y" / "z"
        d.mkdir(parents=True)
        (d / "f.md").write_text("nestedword\n")
        self.assertTrue(wait_until(lambda: "x/y/z/f.md" in self.indexed()))

    def test_directory_move_and_delete(self):
        for sub in ("keep", "gone"):
            (self.root / sub).mkdir()
            (self.root / sub / f"{sub}.md").write_text(f"{sub}word\n")
        self.start()
        self.assertEqual(self.indexed(), {"seed.md", "keep/keep.md", "gone/gone.md"})
        os.rename(self.root / "keep", self.root / "kept")              # move within the root
        shutil.rmtree(self.root / "gone")                              # delete
        self.assertTrue(wait_until(lambda: self.indexed() == {"seed.md", "kept/keep.md"}))
        self.assertNotIn(self.root / "keep", self.w.cols["docs"].dirs)
        self.assertIn(self.root / "kept", self.w.cols["docs"].dirs)
        os.rename(self.root / "kept", self.tmp / "out")                # move out of the root
        self.assertTrue(wait_until(lambda: self.indexed() == {"seed.md"}))
        (self.tmp / "out" / "after.md").write_text("outside\n")        # no longer watched
        time.sleep(self.debounce * 3)
        self.assertEqual(self.indexed(), {"seed.md"})

    def test_debounce_merges_rapid_writes(self):
        self.start()
        self.svc.cfg["watch"]["debounce_s"] = 1.0                     # robust on a loaded machine
        self.events.clear()
        for i in range(30):
            (self.root / f"burst{i}.md").write_text(f"burstword {i}\n")
            (self.root / "same.md").write_text(f"same {i}\n")
        self.assertTrue(wait_until(lambda: len(self.indexed()) == 32))
        time.sleep(0.5)
        batches = self.watch_batches()
        self.assertEqual(len(batches), 1, batches)
        self.assertEqual(batches[0]["indexed"], 31)

    def test_editor_temp_files_ignored(self):
        self.start()
        self.events.clear()
        for name in (".note.md.swp", "note.md~", ".#note.md", "4913", "upload.tmp", "#note.md#"):
            (self.root / name).write_text("temporary\n")
        time.sleep(self.debounce * 4)
        self.assertEqual(self.w.cols["docs"].pending, set())
        self.assertEqual(self.watch_batches(), [])

    def test_exclusions(self):
        self.start()
        (self.root / "node_modules" / "lib").mkdir(parents=True)
        (self.root / "node_modules" / "lib" / "m.md").write_text("modword\n")
        (self.root / "app.log").write_text("logword\n")
        (self.root / "ok.md").write_text("okword\n")
        self.assertTrue(wait_until(lambda: "ok.md" in self.indexed()))
        time.sleep(self.debounce * 2)
        self.assertEqual(self.indexed(), {"seed.md", "ok.md"})
        self.assertFalse(any("node_modules" in str(d) for d in self.w.cols["docs"].dirs))

    def test_status_file_format(self):
        self.start()
        status_file = Path(self.cfg["watch"]["status_file"])
        self.assertTrue(wait_until(status_file.exists))
        data = json.loads(status_file.read_text())
        self.assertEqual(set(data), {"pid", "started_at", "heartbeat_at", "inotify", "collections", "errors"})
        self.assertEqual(set(data["inotify"]), {"max_user_watches", "watches_used"})
        coll = data["collections"]["docs"]
        self.assertLessEqual({"path", "mode", "watched_dirs", "pending", "last_event_at", "last_index_at",
                              "last_index_ok", "last_error", "files_indexed", "files_deleted"}, set(coll))
        self.assertEqual(coll["mode"], "inotify")
        self.assertEqual(coll["path"], str(self.root.resolve()))
        self.assertEqual(data["pid"], os.getpid())
        self.assertIsInstance(data["heartbeat_at"], float)
        first = data["heartbeat_at"]
        self.assertTrue(wait_until(lambda: json.loads(status_file.read_text())["heartbeat_at"] > first, 4))
        self.assertEqual([p.name for p in status_file.parent.glob("status.json.*")], [])   # atomic, no leftovers

    def test_root_deleted_then_restored(self):
        self.start()
        shutil.rmtree(self.root)
        self.assertTrue(wait_until(lambda: self.w.cols["docs"].mode == "error"))
        self.assertIn("root", self.w.cols["docs"].last_error)
        self.assertEqual(self.indexed(), {"seed.md"})                 # index content is never dropped
        self.root.mkdir()
        (self.root / "back.md").write_text("backword\n")
        self.assertTrue(wait_until(lambda: self.w.cols["docs"].mode == "inotify", 6))
        self.assertTrue(wait_until(lambda: self.indexed() == {"back.md"}))

    def test_clean_shutdown_flushes_pending(self):
        self.cfg["watch"]["debounce_s"] = 30                           # would never fire by itself
        self.start()
        (self.root / "late.md").write_text("lateword\n")
        self.assertTrue(wait_until(lambda: self.w.cols["docs"].pending))
        self.stop()
        self.assertIn("late.md", self.indexed())


class OverflowTest(WatcherBase):
    rescan_on_start = False

    def test_overflow_triggers_incremental_rescan(self):
        self.w.sync_collections(initial=True)
        self.assertEqual(self.indexed(), set())
        (self.root / "lost.md").write_text("lostword\n")
        (self.root / "newdir").mkdir()
        (self.root / "newdir" / "n.md").write_text("n\n")
        time.sleep(0.1)
        self.w.ino.read()                                              # events lost by the kernel
        self.w.handle([(-1, W.IN_Q_OVERFLOW, 0, "")])
        self.assertTrue(self.w.cols["docs"].rescan)
        self.w.tick()
        self.assertEqual(self.indexed(), {"seed.md", "lost.md", "newdir/n.md"})
        self.assertIn(self.root / "newdir", self.w.cols["docs"].dirs)  # watches resynchronized
        self.assertEqual(self.events[-1]["trigger"], "watch")


class PollFallbackTest(WatcherBase):
    watcher_kw = {"max_user_watches": 2}

    def customize(self):
        for i in range(3):
            (self.root / f"d{i}").mkdir()

    def test_watch_limit_switches_to_polling(self):
        self.start()
        st = self.w.cols["docs"]
        self.assertEqual(st.mode, "poll")
        self.assertIn("max_user_watches", st.reason)
        self.assertEqual(st.dirs, {})
        (self.root / "d1" / "polled.md").write_text("pollword\n")
        self.assertTrue(wait_until(lambda: "d1/polled.md" in self.indexed(), 5))
        status = self.w.status()
        self.assertEqual(status["collections"]["docs"]["mode"], "poll")
        self.assertEqual(status["inotify"]["max_user_watches"], 2)


class EnospcTest(WatcherBase):
    def test_enospc_switches_to_polling(self):
        real = self.w.ino.add_watch

        def limited(path, mask):
            if mask == W.DIR_MASK and len(self.w.owners) >= 1:
                raise OSError(28, "No space left on device", str(path))
            return real(path, mask)
        self.w.ino.add_watch = limited
        (self.root / "sub").mkdir()
        self.w.sync_collections(initial=True)
        self.assertEqual(self.w.cols["docs"].mode, "poll")
        self.assertIn("ENOSPC", self.w.cols["docs"].reason)
        self.assertEqual(self.w.owners, {})                            # partial watches released


class NetworkFsTest(WatcherBase):
    def customize(self):
        self.watcher_kw = {"mountinfo": (
            "22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n"
            f"40 22 0:50 / {self.root} rw,relatime shared:9 - nfs4 srv:/export rw,vers=4.2\n")}

    def test_network_filesystem_is_polled(self):
        self.w.sync_collections(initial=True)
        st = self.w.cols["docs"]
        self.assertEqual(st.mode, "poll")
        self.assertIn("nfs4", st.reason)


class RegistryTest(WatcherBase):
    def test_collection_added_through_sources_while_running(self):
        self.start()
        other = self.tmp / "other"
        other.mkdir()
        (other / "pre.md").write_text("preexisting\n")
        admin_cfg = copy.deepcopy(self.svc.cfg)
        sources.upsert(admin_cfg, "other", {"path": str(other), "groups": ["public"]})
        self.assertTrue(wait_until(lambda: "other" in self.w.cols and self.w.cols["other"].mode == "inotify"))
        self.assertTrue(wait_until(lambda: self.indexed("other") == {"pre.md"}))   # initial index
        (other / "fresh.md").write_text("freshword\n")
        self.assertTrue(wait_until(lambda: "fresh.md" in self.indexed("other")))
        # Update: watch = false stops watching; removal keeps the index content.
        sources.upsert(admin_cfg, "other", {"path": str(other), "groups": ["public"], "watch": False})
        self.assertTrue(wait_until(lambda: self.w.cols["other"].mode == "disabled"))
        sources.delete(admin_cfg, "other")
        self.assertTrue(wait_until(lambda: "other" not in self.w.cols))
        self.assertEqual(self.indexed("other"), {"pre.md", "fresh.md"})

    def test_global_switch(self):
        self.svc.cfg["watch"]["enabled"] = False
        self.w.sync_collections(initial=True)
        self.assertEqual(self.w.cols["docs"].mode, "disabled")


class ServiceReloadTest(WatcherBase):
    def test_service_sees_new_collection_without_restart(self):
        other = self.tmp / "other"
        other.mkdir()
        sources.upsert(copy.deepcopy(self.svc.cfg), "other", {"path": str(other), "groups": ["team"]})
        self.svc._next_reload_check = 0                                # skip the 2 s throttle
        self.svc.index_collection("other", other, principal=ADMIN)
        self.assertEqual(self.svc.cfg["collections"]["other"]["groups"], ["team"])
        self.assertNotIn("other", self.svc.allowed_collections(Principal("bob", frozenset({"public"}))))
        self.assertIn("other", self.svc.allowed_collections(Principal("tom", frozenset({"team"}))))

    def test_reload_config_returns_warnings(self):
        Path(self.cfg["paths"]["sources_file"]).write_text("[collections.docs]\npath = '/x'\n")
        warnings = self.svc.reload_config()
        self.assertTrue(any("shadowed" in w for w in warnings), warnings)
        Path(self.cfg["paths"]["sources_file"]).write_text("not = [valid")
        self.assertTrue(self.svc.reload_config())

    def test_reload_from_config_files(self):
        conf = self.tmp / "config.toml"
        conf.write_text(f'[paths]\ndb = "{self.tmp}/data/idx.db"\n[collections.docs]\npath = "{self.root}"\n'
                        'groups = ["public"]\n')
        svc = RagService(config_paths=[conf])
        self.addCleanup(svc.close)
        self.assertEqual(svc.cfg["collections"]["docs"]["groups"], ["public"])
        time.sleep(0.01)
        conf.write_text(f'[paths]\ndb = "{self.tmp}/data/idx.db"\n[collections.docs]\npath = "{self.root}"\n'
                        'groups = ["dev"]\n')
        self.assertTrue(svc.config_changed())
        self.assertEqual(svc.reload_config(), [])
        self.assertEqual(svc.cfg["collections"]["docs"]["groups"], ["dev"])
        conf.write_text("broken = [")
        self.assertIn("not reloaded", svc.reload_config()[0])
        self.assertEqual(svc.cfg["collections"]["docs"]["groups"], ["dev"])   # previous config kept

    def test_index_paths_requires_admin_and_emits_watch_event(self):
        from local_rag.service import AccessDenied
        with self.assertRaises(AccessDenied):
            self.svc.index_paths("docs", [self.root / "seed.md"], principal=Principal("eve"))
        rep = self.svc.index_paths("docs", [self.root / "seed.md"], principal=ADMIN)
        self.assertEqual(rep.indexed, 1)
        self.assertEqual(self.events[-1]["trigger"], "watch")
        self.assertTrue(self.events[-1]["ok"])


class HelpersTest(unittest.TestCase):
    def test_parse_events(self):
        buf = struct.pack("iIII", 1, W.IN_CLOSE_WRITE, 0, 16) + b"a.md".ljust(16, b"\0")
        buf += struct.pack("iIII", -1, W.IN_Q_OVERFLOW, 0, 0)
        self.assertEqual(W.parse_events(buf), [(1, W.IN_CLOSE_WRITE, 0, "a.md"), (-1, W.IN_Q_OVERFLOW, 0, "")])

    def test_mountinfo(self):
        text = ("22 1 8:1 / / rw - ext4 /dev/sda1 rw\n"
                "30 22 0:40 / /mnt/my\\040share rw shared:2 - cifs //srv/s rw\n"
                "31 22 0:41 / /home/u/remote rw - fuse.sshfs u@h: rw\n")
        self.assertEqual(W.filesystem_type(Path("/mnt/my share/docs"), text), "cifs")
        self.assertEqual(W.filesystem_type(Path("/home/u/remote/x"), text), "fuse.sshfs")
        self.assertEqual(W.filesystem_type(Path("/home/u/remotex"), text), "ext4")
        self.assertTrue(W.is_network_fs("fuse.sshfs") and W.is_network_fs("nfs4"))
        self.assertFalse(W.is_network_fs("ext4") or W.is_network_fs("fuseblk"))

    def test_editor_patterns(self):
        for name in (".a.md.swp", "a.md~", ".#a.md", "4913", "x.tmp", "#a#", "sedAb12Cd"):
            self.assertTrue(W.is_editor_temp(name), name)
        for name in ("a.md", "main.py", "tmp.md", "notes.txt"):
            self.assertFalse(W.is_editor_temp(name), name)

    def test_collapse(self):
        self.assertEqual(W.Watcher.collapse(["/r/a/x", "/r/a", "/r/ab", "/r/a/y/z"]), ["/r/a", "/r/ab"])

    def test_logfmt_never_needs_contents(self):
        self.assertEqual(W.logfmt("batch", collection="docs", paths=3, seconds=0.12345, error="a b"),
                         'event=batch collection=docs paths=3 seconds=0.123 error="a b"')

    @unittest.skipUnless(LINUX, "AF_UNIX datagram")
    def test_sd_notify(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        srv.bind(str(tmp / "notify"))
        self.addCleanup(srv.close)
        n = W.SystemdNotifier({"NOTIFY_SOCKET": str(tmp / "notify"), "WATCHDOG_USEC": "2000000",
                               "WATCHDOG_PID": str(os.getpid())})
        self.addCleanup(n.close)
        self.assertEqual(n.watchdog_s, 2.0)
        self.assertTrue(n.notify("READY=1"))
        self.assertEqual(srv.recv(100), b"READY=1")
        self.assertEqual(W.SystemdNotifier({"WATCHDOG_USEC": "5", "WATCHDOG_PID": "1"}).watchdog_s, 0.0)
        self.assertFalse(W.SystemdNotifier({}).notify("READY=1"))


@unittest.skipUnless(LINUX, "inotify is Linux-only")
class SystemdLoopTest(WatcherBase):
    def customize(self):
        self.sock_path = self.tmp / "notify"
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.srv.bind(str(self.sock_path))
        self.srv.settimeout(5)
        self.addCleanup(self.srv.close)
        self.watcher_kw = {"notifier": W.SystemdNotifier({"NOTIFY_SOCKET": str(self.sock_path),
                                                          "WATCHDOG_USEC": "400000"})}

    def test_ready_watchdog_status_stopping(self):
        self.start()
        seen: set[str] = set()
        while not {"READY=1", "WATCHDOG=1", "STATUS"} <= seen:
            for line in self.srv.recv(4096).decode().splitlines():
                seen.add(line.split("=")[0] if line.startswith("STATUS=") else line)
        self.stop()
        msgs = []
        with_timeout = time.monotonic() + 3
        while time.monotonic() < with_timeout and "STOPPING=1" not in msgs:
            msgs += self.srv.recv(4096).decode().splitlines()
        self.assertIn("STOPPING=1", msgs)


if __name__ == "__main__":
    unittest.main()
