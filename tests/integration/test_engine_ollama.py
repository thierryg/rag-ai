"""Engine integration tests against a real local embeddings server (Ollama by default).

Skipped cleanly when the server is unreachable or the embedding model is not installed.

    LOCAL_RAG_EMBED_URL=http://127.0.0.1:11434/v1 LOCAL_RAG_EMBED_MODEL=nomic-embed-text \\
        .venv/bin/python -m unittest discover -s tests/integration -p 'test_engine_*.py'
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from local_rag.config import DEFAULTS  # noqa: E402
from local_rag.embeddings import EmbeddingClient, EmbeddingConfig  # noqa: E402
from local_rag.service import Principal, RagService  # noqa: E402

URL = os.environ.get("LOCAL_RAG_EMBED_URL", "http://127.0.0.1:11434/v1").rstrip("/")
MODEL = os.environ.get("LOCAL_RAG_EMBED_MODEL", "nomic-embed-text")
ADMIN = Principal("it", frozenset({"public"}), admin=True)


def _available() -> str | None:
    try:
        with urllib.request.urlopen(URL + "/models", timeout=3) as r:
            ids = {m["id"] for m in json.loads(r.read()).get("data", [])}
    except (OSError, ValueError, KeyError):
        return f"embeddings server unreachable ({URL})"
    if MODEL not in ids and f"{MODEL}:latest" not in ids:
        return f"embedding model {MODEL!r} not installed"
    return None


SKIP = _available()

DOCS = {
    "voiture.md": "# Transport\nLa voiture électrique recharge sa batterie pendant la nuit au garage.\n",
    "cuisine.md": "# Recettes\nFaire revenir les oignons dans le beurre avant d'ajouter la crème.\n",
    "noyau.md": "# Noyau\nLe pilote alloue le tampon circulaire avec kmalloc_array.\n",
}


@unittest.skipIf(SKIP, SKIP or "")
class OllamaEngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.root = cls.tmp / "docs"
        cls.root.mkdir()
        for name, text in DOCS.items():
            (cls.root / name).write_text(text, encoding="utf-8")
        cfg = copy.deepcopy(DEFAULTS)
        cfg["paths"]["db"] = str(cls.tmp / "idx.db")
        cfg["embeddings"].update(enabled=True, base_url=URL, model=MODEL, api_key_env="",
                                 query_prefix="search_query: ", document_prefix="search_document: ")
        cfg["collections"] = {"docs": {"path": str(cls.root)}}
        cls.cfg = cfg
        cls.svc = RagService(cfg)
        cls.report = cls.svc.index_collection("docs", cls.root, principal=ADMIN)

    @classmethod
    def tearDownClass(cls):
        cls.svc.close()

    def test_dimension_and_batches(self):
        c = EmbeddingClient(EmbeddingConfig(base_url=URL, model=MODEL, batch_size=2))
        vecs = c.embed(["un", "deux", "trois"])
        self.assertEqual(len(vecs), 3)
        self.assertGreater(c.detect_dimension(), 0)
        self.assertEqual(c.requests, 2)

    def test_index_and_vector_search(self):
        self.assertEqual(self.report.embedded, 3)
        stats = self.svc.vectors.stats()["docs"]
        self.assertEqual((stats["vectors"], stats["missing"]), (3, 0))
        hits = self.svc.search("automobile branchée sur une prise", principal=ADMIN, mode="vector", k=1)
        self.assertEqual(hits[0].path, "voiture.md")

    def test_hybrid_combines_both(self):
        hits = self.svc.search("kmalloc_array", principal=ADMIN, mode="hybrid", k=3)
        self.assertEqual(hits[0].path, "noyau.md")
        self.assertEqual(len({h.citation for h in hits}), len(hits))

    def test_cli_index_all_status_and_search(self):
        conf = self.tmp / "config.toml"
        conf.write_text(
            f'[paths]\ndb = "{self.tmp / "cli.db"}"\n'
            f'[embeddings]\nenabled = true\nbase_url = "{URL}"\nmodel = "{MODEL}"\n'
            f'[collections.docs]\npath = "{self.root}"\n'
            f'[collections.missing]\npath = "{self.tmp / "nope"}"\n', encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), LOCAL_RAG_CONFIG=str(conf), NO_COLOR="1")
        env.pop("LOCAL_RAG_DB", None)

        def run(*args):
            return subprocess.run([sys.executable, "-m", "local_rag", *args], env=env,
                                  capture_output=True, text=True, timeout=300)
        r = run("index", "--all")
        self.assertEqual(r.returncode, 1, r.stderr)              # one collection fails -> exit != 0
        self.assertIn("missing", r.stderr)
        conf.write_text(conf.read_text().split("[collections.missing]")[0], encoding="utf-8")
        r = run("index", "--all")
        self.assertEqual(r.returncode, 0, r.stderr)
        r = run("status", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        st = json.loads(r.stdout)
        self.assertEqual(st["vectors"]["docs"]["vectors"], 3)
        self.assertEqual(st["schema_version"], 2)
        r = run("search", "automobile", "--mode", "vector", "--json", "-n", "1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)[0]["path"], "voiture.md")


@unittest.skipUnless(shutil.which("unshare"), "unshare absent")
class OfflineCodeChunkerTest(unittest.TestCase):
    """The AST chunker must never reach the network at run time (grammar downloads are explicit)."""

    def test_no_network_needed(self):
        probe = subprocess.run(["unshare", "-rn", "true"], capture_output=True)
        if probe.returncode != 0:
            self.skipTest("network namespaces unavailable")
        code = ("from local_rag.code_chunker import CodeChunker, cached_grammars\n"
                "c = CodeChunker(max_lines=10)\n"
                "chunks = c('def f():\\n    return 1\\n\\nfn = 2\\n', 'python', 'a.py')\n"
                "c('int main(void) { return 0; }\\n', 'c', 'a.c')\n"
                "print(sorted(c.stats), len(chunks), cached_grammars())\n")
        r = subprocess.run(["unshare", "-rn", sys.executable, "-c", code], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONPATH=str(ROOT / "src")), timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("DownloadError", r.stderr)


if __name__ == "__main__":
    unittest.main()
