"""Reranking client for llama-server (llama.cpp) started with ``--reranking``.

Format reference (server documentation, section "POST /reranking"):
https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

* Routes: ``/reranking`` and its aliases ``/rerank``, ``/v1/rerank``, ``/v1/reranking``.
* The server requires a reranking model (for example bge-reranker-v2-m3) and the
  ``--reranking`` option (or ``--embedding --pooling rank``).
* Jina-format request (``documents`` field)::

      {"model": "...", "query": "...", "documents": ["doc 0", "doc 1"], "top_n": 2}

* Jina response: object ``{model, object, usage, results: [{index, relevance_score}]}``,
  sorted by decreasing score and truncated to ``top_n``; the score is a probability in [0, 1].
  The TEI format (``texts`` field) returns a bare array ``[{index, score}]``: it is also
  accepted when parsing, for robustness.

The client tries ``{base_url}/rerank`` then, on 404 and if ``base_url`` ends with ``/v1``,
``{root}/rerank``.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .config import secret

DOC_URL = "https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md"


class RerankError(RuntimeError):
    def __init__(self, message: str, kind: str) -> None:
        super().__init__(message)
        self.kind = kind                 # unreachable, timeout, http, format


@dataclass(frozen=True)
class RerankConfig:
    base_url: str = "http://127.0.0.1:9932/v1"
    model: str = "bge-reranker-v2-m3"
    api_key: str | None = None
    timeout: float = 30.0
    max_chars: int = 4000

    @classmethod
    def from_section(cls, sec: dict[str, Any]) -> RerankConfig:
        return cls(base_url=sec.get("base_url", cls.base_url), model=sec.get("model", cls.model),
                   api_key=secret(sec), timeout=float(sec.get("timeout_s", 30) or 30),
                   max_chars=int(sec.get("max_chars", 4000) or 4000))


class RerankClient:
    def __init__(self, cfg: RerankConfig) -> None:
        self.cfg = cfg

    def _urls(self) -> list[str]:
        base = self.cfg.base_url.rstrip("/")
        urls = [base + "/rerank"]
        if base.endswith("/v1"):
            urls.append(base[:-3] + "/rerank")
        return urls

    def rerank(self, query: str, documents: Sequence[str], top_n: int | None = None) -> list[tuple[int, float]]:
        """Return ``[(document index, score)]`` sorted by decreasing score."""
        if not documents:
            return []
        payload: dict[str, Any] = {"model": self.cfg.model, "query": query,
                                   "documents": [d[:self.cfg.max_chars] for d in documents]}
        if top_n:
            payload["top_n"] = int(top_n)
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        last: RerankError | None = None
        for url in self._urls():
            try:
                with urllib.request.urlopen(urllib.request.Request(url, body, headers, method="POST"),
                                            timeout=self.cfg.timeout) as resp:
                    return self._parse(resp.read(), len(documents))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:300]
                exc.close()
                last = RerankError(f"HTTP {exc.code} from {url}: {detail}", "http")
                if exc.code == 404:
                    continue
                raise last from exc
            except (TimeoutError, socket.timeout) as exc:
                raise RerankError(f"timed out ({self.cfg.timeout}s) on {url}", "timeout") from exc
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                    raise RerankError(f"timed out ({self.cfg.timeout}s) on {url}", "timeout") from exc
                raise RerankError(f"reranker unreachable ({url}): {exc.reason}", "unreachable") from exc
        assert last is not None
        raise last

    @staticmethod
    def _parse(raw: bytes, n_docs: int) -> list[tuple[int, float]]:
        try:
            data = json.loads(raw)
            items = data["results"] if isinstance(data, dict) else data
            out = []
            for it in items:
                score = it["relevance_score"] if "relevance_score" in it else it["score"]
                idx = int(it["index"])
                if not 0 <= idx < n_docs:
                    raise ValueError(f"index {idx} out of range")
                out.append((idx, float(score)))
        except (ValueError, KeyError, TypeError) as exc:
            raise RerankError(f"reranking response does not match the documented format ({DOC_URL}): {raw[:200]!r}",
                              "format") from exc
        out.sort(key=lambda p: -p[1])
        return out
