"""Real tests of the deploy/backup/local-rag-backup script (temporary SQLite database)."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy" / "backup" / "local-rag-backup"


def run(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True,
                          input=stdin, check=False, timeout=60)


def make_db(path: Path, rows: int = 2000) -> None:
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, body TEXT)")
    con.executemany("INSERT INTO chunks(body) VALUES (?)", [(f"chunk {i} " * 20,) for i in range(rows)])
    con.commit()
    con.close()


def count(path: Path) -> int:
    con = sqlite3.connect(path)
    try:
        return con.execute("SELECT count(*) FROM chunks").fetchone()[0]
    finally:
        con.close()


class BackupTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.db = self.dir / "index.db"
        self.dest = self.dir / "backups"
        make_db(self.db)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def backup(self) -> Path:
        r = run("backup", "--db", str(self.db), "--dest", str(self.dest), "--keep", "3")
        self.assertEqual(r.returncode, 0, r.stderr)
        return Path(r.stdout.strip())

    def test_hot_backup_during_writes(self):
        stop = threading.Event()

        def writer() -> None:
            con = sqlite3.connect(self.db, timeout=30)
            while not stop.is_set():
                con.execute("INSERT INTO chunks(body) VALUES ('concurrent')")
                con.commit()
            con.close()

        t = threading.Thread(target=writer)
        t.start()
        try:
            out = self.backup()
        finally:
            stop.set()
            t.join()
        self.assertTrue(out.is_file())
        self.assertGreaterEqual(count(out), 2000)
        self.assertTrue(Path(f"{out}.sha256").is_file())
        self.assertIn("integrity_check=ok", run("verify", str(out)).stderr)
        # standalone copy: no WAL journal
        con = sqlite3.connect(out)
        self.assertEqual(con.execute("PRAGMA journal_mode").fetchone()[0], "delete")
        con.close()
        self.assertEqual(out.stat().st_mode & 0o007, 0, "backup readable by other")

    def test_rotation_keeps_n(self):
        for _ in range(5):
            self.backup()
        self.assertEqual(len(list(self.dest.glob("index-*.db"))), 3)
        self.assertEqual(len(list(self.dest.glob("index-*.db.sha256"))), 3)

    def test_verify_detects_corruption(self):
        out = self.backup()
        data = bytearray(out.read_bytes())
        data[5000:5100] = b"\xff" * 100
        out.write_bytes(bytes(data))
        self.assertEqual(run("verify", str(out)).returncode, 3)

    def test_restore_requires_confirmation(self):
        out = self.backup()
        r = run("restore", str(out), "--db", str(self.db), "--no-service-check", stdin="")
        self.assertEqual(r.returncode, 5, r.stderr)
        self.assertEqual(count(self.db), 2000)

    def test_restore(self):
        out = self.backup()
        con = sqlite3.connect(self.db)
        con.execute("DELETE FROM chunks")
        con.commit()
        con.close()
        r = run("restore", str(out), "--db", str(self.db), "--no-service-check", "--yes")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(count(self.db), 2000)
        self.assertEqual(len(list(self.dir.glob("index.db.pre-restore-*"))), 1)

    def test_missing_db(self):
        r = run("backup", "--db", str(self.dir / "absent.db"), "--dest", str(self.dest))
        self.assertEqual(r.returncode, 1)


if __name__ == "__main__":
    unittest.main()
