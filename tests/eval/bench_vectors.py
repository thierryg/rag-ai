"""Brute-force vector search benchmark (src/local_rag/vectors.py).

Measures the exact top-k cosine search latency on synthetic normalized float32 vectors
(default dimension 768) for the stdlib backend and, when importable, the numpy backend.
Optionally measures the end-to-end SQLite store (insert, first load, cached query).

    python3 tests/eval/bench_vectors.py                       # 10k, 50k, 200k
    python3 tests/eval/bench_vectors.py --sizes 10000 --sqlite 10000 50000 --json out.json

Synthetic data: 10,000 distinct random vectors tiled to the requested size (brute-force
cost does not depend on the values). Reported times are medians over ``--queries`` queries.
"""

from __future__ import annotations

import argparse
import array
import json
import platform
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from local_rag.vectors import FlatMatrix, SQLiteVectorStore, normalize, numpy_available  # noqa: E402


def base_block(n: int, dim: int, seed: int = 0) -> array.array:
    rnd = random.Random(seed)
    data = array.array("f")
    for _ in range(n):
        data.extend(normalize([rnd.gauss(0.0, 1.0) for _ in range(dim)]))
    return data


def tiled(block: array.array, n_block: int, n: int, dim: int) -> array.array:
    reps, rest = divmod(n, n_block)
    data = block * reps
    data.extend(block[:rest * dim])
    return data


def time_queries(matrix: FlatMatrix, queries: list[array.array], k: int) -> float:
    times = []
    for q in queries:
        t0 = time.perf_counter()
        matrix.top_k(q, k)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def bench_flat(sizes: list[int], dim: int, n_queries: int, k: int) -> list[dict]:
    n_block = min(10_000, max(sizes))
    block = base_block(n_block, dim)
    queries = [normalize([random.Random(100 + i).gauss(0, 1) for _ in range(dim)]) for i in range(n_queries)]
    rows = []
    for n in sizes:
        data = tiled(block, n_block, n, dim)
        ids = list(range(n))
        backends = [("stdlib", False)] + ([("numpy", True)] if numpy_available() else [])
        for name, use_np in backends:
            m = FlatMatrix(ids, data, dim, use_numpy=use_np)
            m.top_k(queries[0], k)                          # warm-up
            med = time_queries(m, queries, k)
            rows.append({"vectors": n, "dim": dim, "backend": name, "median_query_s": round(med, 4),
                         "matrix_mib": round(len(data) * 4 / 2**20, 1)})
            print(f"{n:>8} x {dim}  {name:<6}  median {med * 1000:9.1f} ms/query  "
                  f"({len(data) * 4 / 2**20:.0f} MiB)", flush=True)
    return rows


def bench_sqlite(sizes: list[int], dim: int, k: int) -> list[dict]:
    """Insert n vectors into a real index database, then time first (cold) and cached queries."""
    from local_rag.index import LexicalIndex
    rows = []
    block = base_block(min(10_000, max(sizes)), dim, seed=1)
    q = normalize([random.Random(7).gauss(0, 1) for _ in range(dim)])
    for n in sizes:
        tmp = Path(tempfile.mkdtemp())
        with LexicalIndex(tmp / "bench.db") as idx:
            conn = idx.conn
            with conn:
                conn.execute("INSERT INTO collections VALUES ('bench', ?)", (str(tmp),))
                conn.execute("INSERT INTO files(collection, path, sha256, size, mtime, language) "
                             "VALUES ('bench', 'f', 'x', 0, 0, 'text')")
                conn.executemany("INSERT INTO chunks(file_id, ordinal, start_line, end_line, heading, content) "
                                 "VALUES (1, ?, 1, 1, '', '')", [(i,) for i in range(n)])
            ids = [r[0] for r in conn.execute("SELECT id FROM chunks ORDER BY id")]
            store = SQLiteVectorStore(conn, idx._lock)
            nb = len(block) // dim
            t0 = time.perf_counter()
            for start in range(0, n, 5000):
                part = ids[start:start + 5000]
                store.put("bench", "synthetic", [(cid, block[(i % nb) * dim:(i % nb + 1) * dim])
                                                 for i, cid in enumerate(part, start)])
            t_put = time.perf_counter() - t0
            t0 = time.perf_counter()
            store.search(q, ["bench"], k)
            t_cold = time.perf_counter() - t0
            t0 = time.perf_counter()
            store.search(q, ["bench"], k)
            t_warm = time.perf_counter() - t0
            size = (tmp / "bench.db").stat().st_size + sum(
                p.stat().st_size for p in tmp.glob("bench.db-*"))
        rows.append({"vectors": n, "dim": dim, "insert_s": round(t_put, 2), "first_query_s": round(t_cold, 3),
                     "cached_query_s": round(t_warm, 4), "db_mib": round(size / 2**20, 1),
                     "backend": "numpy" if numpy_available() else "stdlib"})
        print(f"sqlite {n:>8}: insert {t_put:.1f} s, first query (load) {t_cold:.2f} s, "
              f"cached {t_warm * 1000:.1f} ms, db {size / 2**20:.0f} MiB", flush=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", type=int, nargs="*", default=[10_000, 50_000, 200_000])
    ap.add_argument("--sqlite", type=int, nargs="*", default=[], help="sizes for the end-to-end SQLite run")
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--queries", type=int, default=5)
    ap.add_argument("-k", type=int, default=40)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    env = {"python": platform.python_version(), "machine": platform.machine(),
           "processor": platform.processor() or "unknown", "numpy": numpy_available()}
    print(json.dumps(env))
    out = {"env": env, "flat": bench_flat(args.sizes, args.dim, args.queries, args.k) if args.sizes else [],
           "sqlite": bench_sqlite(args.sqlite, args.dim, args.k) if args.sqlite else []}
    if args.json:
        args.json.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
