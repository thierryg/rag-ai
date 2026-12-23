"""RagService facade with the full engine: modes, RRF, reranking, embeddings, events, ACL."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from test_engine_fakes import FakeServer, closed_port_url

from local_rag.config import DEFAULTS
from local_rag.embeddings import EmbeddingError
from local_rag.index import IndexError_
from local_rag.rag import LLMError
from local_rag.service import AccessDenied, IndexAllError, Principal, RagService
from local_rag.vectors import ModelMismatch

ADMIN = Principal("root", frozenset({"public"}), admin=True)
USER = Principal("alice", frozenset({"public"}))

DOCS = {
    "auto.md": "# Automobiles\nLa voiture électrique recharge sa batterie la nuit.\n",
    "chien.md": "# Animaux\nLe chien garde la maison et aboie.\n",
    "kv.md": "# Inférence\nPagedAttention gère le KV cache par blocs.\n",
}


class EngineBase(unittest.TestCase):
    embeddings = True

    def setUp(self):
        self.srv = FakeServer()
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "docs"
        self.root.mkdir()
        for name, text in DOCS.items():
            (self.root / name).write_text(text, encoding="utf-8")
        self.cfg = copy.deepcopy(DEFAULTS)
        self.cfg["paths"]["db"] = str(self.tmp / "idx.db")
        self.cfg["llm"]["base_url"] = self.srv.url
        self.cfg["embeddings"].update(enabled=self.embeddings, base_url=self.srv.url, model="fake-embed",
                                      api_key_env="", batch_size=2)
        self.cfg["rerank"].update(enabled=False, base_url=self.srv.url, model="fake-rerank", api_key_env="")
        self.cfg["collections"] = {"docs": {"path": str(self.root), "groups": ["public"]}}
        self.svc = RagService(self.cfg)
        self.events: list[tuple[str, dict]] = []
        self.svc.listeners.append(lambda e, d: self.events.append((e, d)))
        self.svc.listeners.append(lambda e, d: 1 / 0)            # a failing observer is ignored

    def tearDown(self):
        self.svc.close()
        self.srv.close()

    def ev(self, name: str) -> list[dict]:
        return [d for e, d in self.events if e == name]


class IndexAndModesTest(EngineBase):
    def test_index_computes_embeddings_incrementally(self):
        rep = self.svc.index_collection("docs", self.root, principal=ADMIN)
        self.assertEqual((rep.indexed, rep.embedded), (3, 3))
        self.assertEqual(self.ev("index")[-1] | {"seconds": 0},
                         {"collection": "docs", "seconds": 0, "files": 3, "chunks": 3, "ok": True,
                          "indexed": 3, "deleted": 0, "embedded": 3, "trigger": "manual"})
        n_embed_calls = self.srv.paths().count("/v1/embeddings")
        rep = self.svc.index_collection("docs", self.root, principal=ADMIN)
        self.assertEqual((rep.indexed, rep.embedded), (0, 0))
        self.assertEqual(self.srv.paths().count("/v1/embeddings"), n_embed_calls)   # nothing recomputed
        (self.root / "kv.md").write_text("# Inférence\nRadixAttention partage le préfixe.\n", encoding="utf-8")
        rep = self.svc.index_collection("docs", self.root, principal=ADMIN)
        self.assertEqual((rep.indexed, rep.embedded), (1, 1))

    def test_modes(self):
        self.svc.index_collection("docs", self.root, principal=ADMIN)
        # Paraphrase with no shared word: only vector search finds it.
        self.assertEqual(self.svc.search("automobile", principal=USER, mode="bm25"), [])
        vec = self.svc.search("automobile", principal=USER, mode="vector", k=1)
        self.assertEqual(vec[0].path, "auto.md")
        hyb = self.svc.search("automobile chien", principal=USER, mode="hybrid", k=3)
        self.assertEqual(len({h.citation for h in hyb}), len(hyb))
        self.assertEqual({h.path for h in hyb[:2]}, {"auto.md", "chien.md"})
        exact = self.svc.search("PagedAttention", principal=USER, mode="exact")
        self.assertEqual(exact[0].citation, "docs:kv.md:1-2")
        r = self.ev("retrieval")[-1]
        self.assertEqual((r["mode"], r["hits"], r["collections"]), ("exact", 1, ["docs"]))
        self.assertIn("seconds", r)
        with self.assertRaises(IndexError_):
            self.svc.search("x", principal=USER, mode="nope")

    def test_default_mode_is_hybrid_from_config(self):
        self.svc.index_collection("docs", self.root, principal=ADMIN)
        self.svc.search("chien", principal=USER)
        r = self.ev("retrieval")[-1]
        self.assertEqual((r["mode"], r["effective_mode"]), ("hybrid", "hybrid"))
        self.assertNotIn("fallback", r)

    def test_embedding_server_down_is_an_error_in_hybrid(self):
        self.svc.index_collection("docs", self.root, principal=ADMIN)
        self.svc.cfg["embeddings"]["base_url"] = closed_port_url()
        self.svc._embedder = None
        with self.assertRaises(EmbeddingError):
            self.svc.search("chien", principal=USER, mode="hybrid")

    def test_model_change_refused_then_reembed(self):
        self.svc.index_collection("docs", self.root, principal=ADMIN)
        self.svc.cfg["embeddings"]["model"] = "autre-modele"
        self.svc._embedder = None
        with self.assertRaises(ModelMismatch):
            self.svc.index_collection("docs", self.root, principal=ADMIN)
        self.assertFalse(self.ev("index")[-1]["ok"])
        with self.assertRaises(ModelMismatch):
            self.svc.search("chien", principal=USER, mode="vector")
        rep = self.svc.index_collection("docs", self.root, principal=ADMIN, reembed=True)
        self.assertEqual(rep.embedded, 3)
        self.assertEqual(self.svc.search("chien", principal=USER, mode="vector", k=1)[0].path, "chien.md")

    def test_rerank_and_fallback(self):
        self.svc.index_collection("docs", self.root, principal=ADMIN)
        self.svc.cfg["rerank"]["enabled"] = True
        hits = self.svc.search("chien maison", principal=USER, mode="hybrid", k=2)
        self.assertEqual(hits[0].path, "chien.md")
        self.assertIn("/v1/rerank", self.srv.paths())
        self.assertTrue(self.ev("retrieval")[-1]["reranked"])
        rrf_order = [h.citation for h in self.svc.search("chien maison", principal=USER, mode="hybrid",
                                                          k=3, rerank=False)]
        self.srv.rerank_status = 503
        fallback = [h.citation for h in self.svc.search("chien maison", principal=USER, mode="hybrid", k=3)]
        self.assertEqual(fallback, rrf_order)                    # RRF order kept
        self.assertEqual(self.ev("rerank_error")[-1], {"model": "fake-rerank", "kind": "http"})
        self.assertFalse(self.ev("retrieval")[-1]["reranked"])

    def test_index_all_and_failure_exit(self):
        self.cfg["collections"]["missing"] = {"path": str(self.tmp / "nope")}
        with self.assertRaises(IndexAllError) as cm:
            self.svc.index_all(ADMIN)
        self.assertIn("docs", cm.exception.reports)
        self.assertIn("missing", cm.exception.failures)
        del self.cfg["collections"]["missing"]
        self.assertEqual(list(self.svc.index_all(ADMIN)), ["docs"])
        with self.assertRaises(AccessDenied):
            self.svc.index_all(USER)


class HybridWithoutEmbeddingsTest(EngineBase):
    embeddings = False

    def test_hybrid_falls_back_to_lexical_and_says_so(self):
        rep = self.svc.index_collection("docs", self.root, principal=ADMIN)
        self.assertEqual(rep.embedded, 0)
        self.assertNotIn("/v1/embeddings", self.srv.paths())
        hits = self.svc.search("chien", principal=USER, mode="hybrid")
        self.assertEqual(hits[0].path, "chien.md")
        r = self.ev("retrieval")[-1]
        self.assertEqual((r["fallback"], r["reason"], r["effective_mode"]),
                         ("lexical_only", "embeddings_disabled", "bm25"))
        with self.assertRaises(EmbeddingError):
            self.svc.search("chien", principal=USER, mode="vector")


class AskEventsTest(EngineBase):
    embeddings = False

    def test_llm_event_and_truncation(self):
        self.svc.index_collection("docs", self.root, principal=ADMIN)
        ans = self.svc.ask("chien", principal=USER)
        self.assertEqual(ans.sources[0].path, "chien.md")
        llm = self.ev("llm")[-1]
        self.assertEqual((llm["prompt_tokens"], llm["completion_tokens"]), (100, 10))
        self.assertEqual(self.ev("truncation_suspected"), [])
        for pt in (2048, 4096, 8192, 9000):
            self.srv.usage = {"prompt_tokens": pt, "completion_tokens": 1}
            self.svc.ask("chien", principal=USER)
            self.assertEqual(self.ev("truncation_suspected")[-1]["prompt_tokens"], pt)
        self.cfg["llm"]["context_window"] = 32768
        self.srv.usage = {"prompt_tokens": 9000, "completion_tokens": 1}
        before = len(self.ev("truncation_suspected"))
        self.svc.ask("chien", principal=USER)
        self.assertEqual(len(self.ev("truncation_suspected")), before)

    def test_no_sources_and_stream(self):
        self.svc.index_collection("docs", self.root, principal=ADMIN)
        list(self.svc.ask_stream("zzzz introuvable", principal=USER))
        self.assertEqual(self.ev("no_sources"), [{"question_chars": len("zzzz introuvable")}])

    def test_stream_reports_usage_and_llm_event(self):
        self.svc.index_collection("docs", self.root, principal=ADMIN)
        events = list(self.svc.ask_stream("chien", principal=USER))
        self.assertEqual([e["type"] for e in events], ["sources", "delta", "delta", "done"])
        self.assertEqual("".join(e["text"] for e in events if e["type"] == "delta"), "Réponse [1].")
        done = events[-1]
        self.assertEqual((done["prompt_tokens"], done["completion_tokens"]), (100, 10))
        self.assertTrue(self.srv.requests[-1][1]["stream_options"]["include_usage"])
        llm = self.ev("llm")[-1]
        self.assertEqual((llm["prompt_tokens"], llm["completion_tokens"]), (100, 10))

    def test_llm_error_event(self):
        self.svc.index_collection("docs", self.root, principal=ADMIN)
        self.cfg["llm"]["base_url"] = closed_port_url()
        with self.assertRaises(LLMError):
            self.svc.ask("chien", principal=USER)
        self.assertEqual(self.ev("llm_error")[-1]["kind"], "unreachable")


class AclTest(EngineBase):
    embeddings = False

    def test_groups_filter_and_access_denied_event(self):
        self.svc.index_collection("docs", self.root, principal=ADMIN)
        self.cfg["collections"]["docs"]["groups"] = ["rh"]
        self.assertEqual(self.svc.collections(USER), [])
        self.assertEqual(self.svc.search("chien", principal=USER), [])
        with self.assertRaises(AccessDenied):
            self.svc.search("chien", principal=USER, collections=["docs"])
        self.assertEqual(self.ev("access_denied")[-1], {"principal": "alice", "collections": ["docs"]})
        rh = Principal("bob", frozenset({"rh"}))
        self.assertEqual(self.svc.search("chien", principal=rh)[0].path, "chien.md")
        with self.assertRaises(AccessDenied):
            self.svc.index_collection("docs", self.root, principal=rh)
        with self.assertRaises(AccessDenied):
            self.svc.read_lines("docs", "chien.md", 1, 2, principal=USER)

    def test_local_principal_from_config(self):
        import local_rag.acl as acl
        me = acl.os_user()
        p = self.svc.local_principal()
        self.assertEqual((p.name, p.groups, p.admin), (me, frozenset({"public"}), True))   # single-user
        self.cfg["security"]["users"] = {me: {"groups": ["dev", "public"]}, "autre": {"admin": True}}
        p = self.svc.local_principal()
        self.assertEqual((p.groups, p.admin), (frozenset({"dev", "public"}), False))
        self.cfg["security"]["users"][me]["admin"] = True
        self.assertTrue(self.svc.local_principal().admin)
        self.assertFalse(self.svc.local_principal(admin=False).admin)
        self.cfg["security"]["users"] = {"autre": {}}
        self.cfg["security"]["default_groups"] = ["invite"]
        self.assertEqual(self.svc.local_principal().groups, frozenset({"invite"}))


class StatusTest(EngineBase):
    def test_status_without_network(self):
        self.svc.index_collection("docs", self.root, principal=ADMIN)
        n = len(self.srv.requests)
        st = self.svc.status()
        self.assertEqual(len(self.srv.requests), n)
        self.assertEqual(st["schema_version"], 2)
        self.assertEqual(st["vectors"]["docs"]["vectors"], 3)
        self.assertIn(st["vector_backend"], ("numpy", "stdlib"))


if __name__ == "__main__":
    unittest.main()
