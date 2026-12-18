"""OpenAI-compatible embeddings client (``POST {base_url}/embeddings``), stdlib only.

Target servers: Ollama (``/v1/embeddings``), llama-server (``--embedding``), vLLM, TEI
(OpenAI route), LocalAI. Request and response format::

    → {"model": "...", "input": ["text 1", "text 2"]}
    ← {"data": [{"index": 0, "embedding": [...]}, ...], "model": "...", "usage": {...}}

* Sent in batches of ``batch_size`` texts; order restored from ``index``.
* Asymmetric query / document prefixes (E5: ``query: `` / ``passage: ``;
  nomic-embed-text: ``search_query: `` / ``search_document: ``), taken from the configuration.
* Dimension detected from the first response; ``dimensions > 0`` in the configuration is a
  check (error if the server returns something else). This parameter is **not** sent to the
  server: not every server accepts it.
* Explicit errors (``EmbeddingError.kind``: ``unreachable``, ``timeout``, ``http``,
  ``format``, ``dimension``), maximum delay ``timeout_s`` per request.
"""

from __future__ import annotations

import json
import math
import socket
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .config import secret


class EmbeddingError(RuntimeError):
    def __init__(self, message: str, kind: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class EmbeddingConfig:
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "nomic-embed-text"
    api_key: str | None = None
    dimensions: int = 0
    batch_size: int = 32
    query_prefix: str = ""
    document_prefix: str = ""
    timeout: float = 120.0
    max_chars: int = 6000            # text truncated beyond this (embedding model context)

    @classmethod
    def from_section(cls, sec: dict[str, Any]) -> EmbeddingConfig:
        return cls(base_url=sec.get("base_url", cls.base_url), model=sec.get("model", cls.model),
                   api_key=secret(sec), dimensions=int(sec.get("dimensions", 0) or 0),
                   batch_size=max(1, int(sec.get("batch_size", 32) or 32)),
                   query_prefix=sec.get("query_prefix", "") or "",
                   document_prefix=sec.get("document_prefix", "") or "",
                   timeout=float(sec.get("timeout_s", 120) or 120),
                   max_chars=int(sec.get("max_chars", 6000) or 6000))


class EmbeddingClient:
    def __init__(self, cfg: EmbeddingConfig) -> None:
        self.cfg = cfg
        self.dimension: int | None = cfg.dimensions or None
        self.requests = 0

    @property
    def model(self) -> str:
        return self.cfg.model

    def embed_query(self, text: str) -> list[float]:
        return self.embed([self.cfg.query_prefix + text])[0]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embed([self.cfg.document_prefix + t for t in texts])

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        bs = self.cfg.batch_size
        for i in range(0, len(texts), bs):
            out += self._request([t[:self.cfg.max_chars] or " " for t in texts[i:i + bs]])
        return out

    def detect_dimension(self) -> int:
        """Model dimension (one probe request if it is not known yet)."""
        if self.dimension is None:
            self.embed(["dimension probe"])
        assert self.dimension is not None
        return self.dimension

    def _request(self, batch: list[str]) -> list[list[float]]:
        url = self.cfg.base_url.rstrip("/") + "/embeddings"
        body = json.dumps({"model": self.cfg.model, "input": batch}).encode()
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        req = urllib.request.Request(url, body, headers, method="POST")
        self.requests += 1
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            exc.close()
            raise EmbeddingError(f"HTTP {exc.code} from {url} (model {self.cfg.model!r}): {detail}",
                                 "http") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise EmbeddingError(f"timed out ({self.cfg.timeout}s) on {url}", "timeout") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise EmbeddingError(f"timed out ({self.cfg.timeout}s) on {url}", "timeout") from exc
            raise EmbeddingError(f"embeddings server unreachable ({url}): {exc.reason}",
                                 "unreachable") from exc
        try:
            data = json.loads(raw)
            items = sorted(data["data"], key=lambda d: d.get("index", 0))
            vectors = [[float(x) for x in d["embedding"]] for d in items]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError(f"embeddings response does not match the OpenAI format: {raw[:200]!r}",
                                 "format") from exc
        if len(vectors) != len(batch):
            raise EmbeddingError(f"{len(vectors)} vectors received for {len(batch)} texts", "format")
        for v in vectors:
            if not v or not all(math.isfinite(x) for x in v):
                raise EmbeddingError("empty or non-finite vector received", "format")
            if self.dimension is None:
                self.dimension = len(v)
            elif len(v) != self.dimension:
                raise EmbeddingError(f"dimension {len(v)} received, {self.dimension} expected "
                                     f"(model {self.cfg.model!r})", "dimension")
        return vectors


def document_text(path: str, heading: str, content: str) -> str:
    """Text embedded for a chunk: context header (path, heading) then content."""
    head = path + (f" › {heading}" if heading else "")
    return f"{head}\n{content}"
