"""Fake local HTTP server (thread) for engine tests: embeddings, reranking, chat.

No network access: listens on 127.0.0.1, ephemeral port. This module contains no test;
it is imported by the other ``test_engine_*.py`` modules.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DIM = 64
_WORD = re.compile(r"\w+", re.UNICODE)

# Synonyms: simulate the semantic ability of a real model (paraphrase with no shared word).
SYNONYMS = {"voiture": "automobile", "auto": "automobile", "car": "automobile",
            "chien": "canin", "dog": "canin"}


def fake_embedding(text: str, dim: int = DIM) -> list[float]:
    """Deterministic hashed bag of words; synonyms share the same component."""
    v = [0.0] * dim
    for w in _WORD.findall(text.lower()):
        w = SYNONYMS.get(w, w)
        h = int(hashlib.sha256(w.encode()).hexdigest(), 16)
        v[h % dim] += 1.0 if (h >> 8) & 1 else -1.0
    if not any(v):
        v[0] = 1.0
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


class FakeServer:
    """Settings that tests may change: ``dim``, ``rerank_status``, ``usage``,
    ``rerank_root_only`` (only the ``/rerank`` route exists), ``delay``."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict]] = []
        self.dim = DIM
        self.embed_status = 200
        self.rerank_status = 200
        self.rerank_root_only = False
        self.rerank_format = "jina"
        self.usage = {"prompt_tokens": 100, "completion_tokens": 10}
        self.delay = 0.0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):          # silence
                pass

            def _json(self, code: int, obj) -> None:
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(n) or b"{}")
                outer.requests.append((self.path, payload))
                if outer.delay:
                    time.sleep(outer.delay)
                if self.path == "/v1/embeddings":
                    if outer.embed_status != 200:
                        return self._json(outer.embed_status, {"error": "boom"})
                    inputs = payload["input"] if isinstance(payload["input"], list) else [payload["input"]]
                    data = [{"object": "embedding", "index": i, "embedding": fake_embedding(t, outer.dim)}
                            for i, t in enumerate(inputs)]
                    return self._json(200, {"object": "list", "data": list(reversed(data)),
                                            "model": payload["model"]})
                if self.path in ("/v1/rerank", "/rerank"):
                    if self.path == "/v1/rerank" and outer.rerank_root_only:
                        return self._json(404, {"error": "not found"})
                    if outer.rerank_status != 200:
                        return self._json(outer.rerank_status, {"error": "boom"})
                    q = set(_WORD.findall(payload["query"].lower()))
                    scored = []
                    for i, d in enumerate(payload["documents"]):
                        words = _WORD.findall(d.lower())
                        overlap = sum(1 for w in words if w in q) / (1 + len(words))
                        scored.append((i, round(min(1.0, overlap * 5), 6)))
                    scored.sort(key=lambda p: -p[1])
                    if payload.get("top_n"):
                        scored = scored[:payload["top_n"]]
                    if outer.rerank_format == "tei":
                        return self._json(200, [{"index": i, "score": s} for i, s in scored])
                    return self._json(200, {"model": payload.get("model"), "object": "list",
                                            "usage": {"prompt_tokens": 1},
                                            "results": [{"index": i, "relevance_score": s} for i, s in scored]})
                if self.path == "/v1/chat/completions" and payload.get("stream"):
                    chunks = [{"choices": [{"delta": {"content": "Réponse "}}]},
                              {"choices": [{"delta": {"content": "[1]."}}]}]
                    if (payload.get("stream_options") or {}).get("include_usage"):
                        chunks.append({"choices": [], "usage": outer.usage})
                    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(body.encode())))
                    self.end_headers()
                    self.wfile.write(body.encode())
                    return None
                if self.path == "/v1/chat/completions":
                    return self._json(200, {"choices": [{"message": {"role": "assistant",
                                                                      "content": "Réponse [1]."}}],
                                            "usage": outer.usage})
                return self._json(404, {"error": "not found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.handle_error = lambda *a: None        # client gone (timeout test): stay silent
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def paths(self) -> list[str]:
        return [p for p, _ in self.requests]

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def closed_port_url() -> str:
    """URL of a closed local port (server unavailable)."""
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}/v1"

# Expected engine warnings (fallback, truncation) must not clutter the test output.
import logging  # noqa: E402

logging.getLogger("local_rag").setLevel(logging.CRITICAL)
