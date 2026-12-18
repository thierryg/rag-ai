"""Ranking fusion with Reciprocal Rank Fusion (Cormack, Clarke and Büttcher, 2009).

``RRF(d) = Σ_r w_r / (k + rank_r(d))``, ranks start at 1, ``k = 60`` by default.
Only ranks matter: BM25 scores (unbounded) and cosine scores (narrow range) need no
normalization. A document present in several lists appears only once in the result
(deduplication by chunk identifier).
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import replace
from typing import TypeVar

from .index import SearchHit

K = TypeVar("K", bound=Hashable)

DEFAULT_RRF_K = 60


def rrf(ranked_lists: Sequence[Sequence[K]], k: int = DEFAULT_RRF_K,
        weights: Sequence[float] | None = None) -> list[tuple[K, float]]:
    """Fuse ranked lists (best first). Return ``[(id, score)]`` sorted by decreasing score;
    ties keep the order of first appearance. An identifier repeated within one list is
    counted only at its best rank."""
    if k < 0:
        raise ValueError("k must be non-negative")
    weights = list(weights) if weights is not None else [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("one weight per list is required")
    scores: dict[K, float] = {}
    for w, lst in zip(weights, ranked_lists):
        seen: set[K] = set()
        for rank, doc in enumerate(lst, start=1):
            if doc in seen:
                continue
            seen.add(doc)
            scores[doc] = scores.get(doc, 0.0) + w / (k + rank)
    order = {d: i for i, d in enumerate(scores)}
    return sorted(scores.items(), key=lambda kv: (-kv[1], order[kv[0]]))


def hit_key(h: SearchHit) -> tuple[str, str, int, int]:
    """Stable chunk identifier: (collection, path, start, end)."""
    return (h.collection, h.path, h.start_line, h.end_line)


def fuse_hits(lexical: Sequence[SearchHit], vector: Sequence[SearchHit], *, k: int = DEFAULT_RRF_K,
              limit: int | None = None, weights: tuple[float, float] = (1.0, 1.0)) -> list[SearchHit]:
    """RRF fusion of two ``SearchHit`` lists; the hit score becomes the RRF score.
    For duplicates, the lexical (highlighted) snippet is preferred."""
    by_key: dict[tuple[str, str, int, int], SearchHit] = {}
    for h in list(vector) + list(lexical):          # lexical overwrites: highlighted snippet
        by_key[hit_key(h)] = h
    fused = rrf([[hit_key(h) for h in lexical], [hit_key(h) for h in vector]], k=k, weights=weights)
    out = [replace(by_key[key], score=round(score, 6)) for key, score in fused]
    return out[:limit] if limit else out
