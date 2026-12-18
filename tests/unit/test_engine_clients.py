"""HTTP embeddings and reranking clients against a fake local server (no network)."""

from __future__ import annotations

import unittest

from test_engine_fakes import DIM, FakeServer, closed_port_url, fake_embedding

from local_rag.embeddings import EmbeddingClient, EmbeddingConfig, EmbeddingError, document_text
from local_rag.rerank import RerankClient, RerankConfig, RerankError


class EmbeddingClientTest(unittest.TestCase):
    def setUp(self):
        self.srv = FakeServer()

    def tearDown(self):
        self.srv.close()

    def client(self, **kw) -> EmbeddingClient:
        return EmbeddingClient(EmbeddingConfig(base_url=self.srv.url, model="fake-embed", **kw))

    def test_batches_order_and_dimension(self):
        c = self.client(batch_size=3)
        texts = [f"texte numéro {i}" for i in range(7)]
        vecs = c.embed(texts)
        self.assertEqual(len(vecs), 7)
        self.assertEqual(len(self.srv.requests), 3)                     # 3 + 3 + 1
        self.assertEqual([len(p["input"]) for _, p in self.srv.requests], [3, 3, 1])
        # The server returns vectors out of order: the order is restored from "index".
        self.assertAlmostEqual(vecs[5][0], fake_embedding("texte numéro 5")[0])
        self.assertEqual(c.dimension, DIM)
        self.assertEqual(c.detect_dimension(), DIM)
        self.assertEqual(self.srv.requests[0][1]["model"], "fake-embed")

    def test_prefixes(self):
        c = self.client(query_prefix="search_query: ", document_prefix="search_document: ")
        c.embed_query("où ?")
        c.embed_documents(["a", "b"])
        self.assertEqual(self.srv.requests[0][1]["input"], ["search_query: où ?"])
        self.assertEqual(self.srv.requests[1][1]["input"], ["search_document: a", "search_document: b"])

    def test_expected_dimension_is_checked(self):
        c = self.client(dimensions=128)
        with self.assertRaises(EmbeddingError) as cm:
            c.embed(["x"])
        self.assertEqual(cm.exception.kind, "dimension")

    def test_http_error_and_unreachable_and_timeout(self):
        self.srv.embed_status = 500
        with self.assertRaises(EmbeddingError) as cm:
            self.client().embed(["x"])
        self.assertEqual(cm.exception.kind, "http")
        bad = EmbeddingClient(EmbeddingConfig(base_url=closed_port_url(), timeout=2))
        with self.assertRaises(EmbeddingError) as cm:
            bad.embed(["x"])
        self.assertEqual(cm.exception.kind, "unreachable")
        self.srv.embed_status, self.srv.delay = 200, 1.0
        with self.assertRaises(EmbeddingError) as cm:
            self.client(timeout=0.2).embed(["x"])
        self.assertEqual(cm.exception.kind, "timeout")

    def test_long_text_truncated_and_empty_text_kept(self):
        self.client(max_chars=10).embed(["a" * 50, ""])
        self.assertEqual(self.srv.requests[0][1]["input"], ["a" * 10, " "])

    def test_from_section_reads_config_keys(self):
        cfg = EmbeddingConfig.from_section({"base_url": "http://h/v1", "model": "m", "batch_size": 4,
                                            "query_prefix": "q: ", "dimensions": 768, "api_key_env": ""})
        self.assertEqual((cfg.batch_size, cfg.query_prefix, cfg.dimensions, cfg.api_key), (4, "q: ", 768, None))

    def test_document_text_header(self):
        self.assertEqual(document_text("a.md", "Titre", "corps"), "a.md › Titre\ncorps")


class RerankClientTest(unittest.TestCase):
    def setUp(self):
        self.srv = FakeServer()

    def tearDown(self):
        self.srv.close()

    def client(self, url=None) -> RerankClient:
        return RerankClient(RerankConfig(base_url=url or self.srv.url, model="fake-rerank", timeout=2))

    def test_jina_format_request_and_response(self):
        out = self.client().rerank("tampon circulaire", ["rien à voir", "le tampon circulaire est alloué"])
        self.assertEqual(out[0][0], 1)
        path, payload = self.srv.requests[0]
        self.assertEqual(path, "/v1/rerank")
        self.assertEqual(set(payload), {"model", "query", "documents"})
        self.assertEqual(payload["model"], "fake-rerank")

    def test_root_route_fallback_and_tei_format(self):
        self.srv.rerank_root_only = True
        self.srv.rerank_format = "tei"
        out = self.client().rerank("chien", ["chat", "chien"], top_n=1)
        self.assertEqual(out, [(1, out[0][1])])
        self.assertEqual(self.srv.paths(), ["/v1/rerank", "/rerank"])
        self.assertEqual(self.srv.requests[-1][1]["top_n"], 1)

    def test_errors(self):
        with self.assertRaises(RerankError) as cm:
            self.client(closed_port_url()).rerank("q", ["a", "b"])
        self.assertEqual(cm.exception.kind, "unreachable")
        self.srv.rerank_status = 503
        with self.assertRaises(RerankError) as cm:
            self.client().rerank("q", ["a", "b"])
        self.assertEqual(cm.exception.kind, "http")
        with self.assertRaises(RerankError) as cm:
            RerankClient._parse(b'{"results": [{"index": 9, "relevance_score": 1}]}', 2)
        self.assertEqual(cm.exception.kind, "format")
        self.assertEqual(self.client().rerank("q", []), [])


if __name__ == "__main__":
    unittest.main()
