"""Retrieval evaluation of the engine on a gold set (format: docs/chapters/13-evaluation.md).

Indexes the frozen corpus ``tests/eval/corpus`` (collection ``chapters``) through
``RagService`` (same code path as production), then computes, per retrieval mode:

* Recall@k (k = 1, 5, 10): share of gold passages overlapped by the top-k hits;
* MRR@10: reciprocal rank of the first hit that overlaps a gold passage;
* nDCG@10: exponential gain ``2^grade - 1``; each gold passage is credited once;
* median retrieval latency.

A hit is relevant when it is in the same file and its line range overlaps the gold range.

Modes: ``bm25``, ``vector``, ``hybrid`` and ``hybrid+rerank`` (only with ``--rerank-url``
pointing at a reachable llama-server ``--reranking``).

    python3 tests/eval/run_eval.py --embed-model nomic-embed-text \\
        --query-prefix "search_query: " --doc-prefix "search_document: " \\
        --db /tmp/eval-nomic.db --json results.json

Requires an OpenAI-compatible embeddings server (default: Ollama on 127.0.0.1:11434).
The database is reused between runs: only missing vectors are computed.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from local_rag.config import DEFAULTS  # noqa: E402
from local_rag.service import Principal, RagService  # noqa: E402

ADMIN = Principal("eval", frozenset({"public"}), admin=True)
COLLECTION = "chapters"


def load_gold(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def overlaps(hit, gp: dict) -> bool:
    s, e = gp["lines"]
    return hit.path == gp["path"] and hit.start_line <= e and hit.end_line >= s


def metrics(hits: list, gold: list[dict], ks=(1, 5, 10)) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in ks:
        found = sum(1 for gp in gold if any(overlaps(h, gp) for h in hits[:k]))
        out[f"recall@{k}"] = found / len(gold)
    rr = 0.0
    for rank, h in enumerate(hits[:10], 1):
        if any(overlaps(h, gp) for gp in gold):
            rr = 1.0 / rank
            break
    out["mrr@10"] = rr
    credited: set[int] = set()
    dcg = 0.0
    for rank, h in enumerate(hits[:10], 1):
        best = max(((gp["grade"], i) for i, gp in enumerate(gold) if i not in credited and overlaps(h, gp)),
                   default=None)
        if best:
            credited.add(best[1])
            dcg += (2 ** best[0] - 1) / math.log2(rank + 1)
    ideal = sorted((gp["grade"] for gp in gold), reverse=True)[:10]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    out["ndcg@10"] = dcg / idcg if idcg else 0.0
    return out


def build_service(args) -> RagService:
    cfg = copy.deepcopy(DEFAULTS)
    cfg["paths"]["db"] = str(args.db)
    cfg["embeddings"].update(enabled=True, base_url=args.embed_url, model=args.embed_model,
                             query_prefix=args.query_prefix, document_prefix=args.doc_prefix,
                             batch_size=args.batch_size, api_key_env="")
    cfg["rerank"].update(enabled=False, base_url=args.rerank_url or cfg["rerank"]["base_url"],
                         model=args.rerank_model, api_key_env="")
    cfg["retrieval"].update(k=10, code_chunker="lines")
    cfg["collections"] = {COLLECTION: {"path": str(args.corpus), "groups": ["public"]}}
    return RagService(cfg)


def main() -> int:
    ap = argparse.ArgumentParser(description="Retrieval evaluation (Recall@k, MRR, nDCG@10)")
    ap.add_argument("--gold", type=Path, default=HERE / "gold.jsonl")
    ap.add_argument("--corpus", type=Path, default=HERE / "corpus")
    ap.add_argument("--db", type=Path, required=True, help="evaluation index (reused between runs)")
    ap.add_argument("--embed-url", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--embed-model", default="nomic-embed-text")
    ap.add_argument("--query-prefix", default="")
    ap.add_argument("--doc-prefix", default="")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--rerank-url", default="", help="llama-server --reranking base URL; empty = skip")
    ap.add_argument("--rerank-model", default="bge-reranker-v2-m3")
    ap.add_argument("--modes", nargs="*", default=["bm25", "vector", "hybrid"])
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    gold = load_gold(args.gold)
    svc = build_service(args)
    t0 = time.perf_counter()
    rep = svc.index_collection(COLLECTION, args.corpus, principal=ADMIN)
    t_index = time.perf_counter() - t0
    stats = svc.vectors.stats().get(COLLECTION, {})
    print(f"index: {rep.indexed} files indexed, {rep.chunks} new chunks, {getattr(rep, 'embedded', 0)} vectors "
          f"computed in {t_index:.1f} s; collection: {stats}", flush=True)

    modes = list(args.modes)
    if args.rerank_url:
        modes.append("hybrid+rerank")
    results: dict[str, dict] = {}
    per_question: dict[str, list] = {}
    for mode in modes:
        base, rerank = (mode.split("+")[0], True) if "+" in mode else (mode, False)
        rows, lat = [], []
        for item in gold:
            t = time.perf_counter()
            hits = svc.search(item["question"], principal=ADMIN, collections=[COLLECTION], k=10,
                              mode=base, rerank=rerank)
            lat.append(time.perf_counter() - t)
            m = metrics(hits, item["gold_passages"])
            rows.append({"id": item["id"], "type": item.get("type", ""), **m,
                         "top3": [h.citation for h in hits[:3]]})
        keys = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")
        agg = {key: round(statistics.fmean(r[key] for r in rows), 3) for key in keys}
        agg["median_latency_s"] = round(statistics.median(lat), 4)
        # Breakdown: "paraphrase" questions share few words with the passage; the others do.
        for seg, sel in (("paraphrase", lambda r: r["type"] == "paraphrase"),
                         ("lexical", lambda r: r["type"] != "paraphrase")):
            sub = [r for r in rows if sel(r)]
            if sub:
                agg[f"{seg}_n"] = len(sub)
                agg[f"{seg}_recall@10"] = round(statistics.fmean(r["recall@10"] for r in sub), 3)
                agg[f"{seg}_mrr@10"] = round(statistics.fmean(r["mrr@10"] for r in sub), 3)
        results[mode], per_question[mode] = agg, rows
        print(f"{mode:<14} " + "  ".join(f"{k}={v}" for k, v in agg.items()), flush=True)
    svc.close()
    if args.json:
        args.json.write_text(json.dumps({"config": {k: str(v) for k, v in vars(args).items()},
                                         "questions": len(gold), "chunks": stats, "results": results,
                                         "per_question": per_question}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
