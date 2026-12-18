"""Recommendations on three synthetic hardware profiles: CPU 16 GiB, GPU 8 GiB, GPU 24 GiB.

No network, no real detection: profiles come from ``local_rag.models.PROFILES``.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from local_rag import models as M  # noqa: E402
from local_rag.hardware import GIB  # noqa: E402

CPU16, GPU8, GPU24 = M.PROFILES["cpu16"], M.PROFILES["gpu8"], M.PROFILES["gpu24"]


def chat(id_, params, *, active=None, tools=True, lic="permissive", layers=32, kv=8, hd=128, engines=None):
    m = {"id": id_, "kind": "chat", "params_total": params, "num_layers": layers, "num_attention_heads": 32,
         "num_kv_heads": kv, "head_dim": hd, "context_length": 131072, "license": "apache-2.0",
         "license_class": lic, "engines": engines or ["llama.cpp", "ollama", "vllm"],
         "gguf_repos": [f"{id_}-GGUF"], "ollama_tag": id_.split("/")[1].lower() + ":latest"}
    if active:
        m["params_active_b"] = active
    if tools:
        m["tool_calling"] = True
        m["tool_calling_source"] = "test"
    return m


SYNTH = [
    chat("t/small-3b", 3_000_000_000),
    chat("t/mid-8b", 8_000_000_000),
    chat("t/mid-8b-notools", 8_100_000_000, tools=False),
    chat("t/big-31b", 31_000_000_000, layers=48),
    chat("t/moe-30b-a3b", 30_000_000_000, active=3.0, layers=48, kv=4),
    chat("t/huge-120b", 120_000_000_000, layers=36),
    chat("t/restricted-14b", 14_000_000_000, lic="restricted", layers=40),
    {"id": "t/emb-0.6b", "kind": "embedding", "params_total": 600_000_000, "license": "mit",
     "license_class": "permissive", "engines": ["llama.cpp", "ollama"], "gguf_repos": ["t/emb-GGUF"],
     "ollama_tag": "emb:0.6b"},
    {"id": "t/emb-8b", "kind": "embedding", "params_total": 7_500_000_000, "license": "mit",
     "license_class": "permissive", "engines": ["llama.cpp"], "gguf_repos": ["t/emb8-GGUF"]},
    {"id": "t/rr-0.6b", "kind": "reranker", "params_total": 600_000_000, "license": "apache-2.0",
     "license_class": "permissive", "engines": ["llama.cpp", "vllm"], "gguf_repos": ["t/rr-GGUF"]},
]


def ids(res):
    return [r["id"] for r in res["recommendations"]]


class ProfileCPU16Test(unittest.TestCase):
    def test_engine_is_llamacpp_on_cpu(self):
        res = M.recommend(SYNTH, CPU16, "chat")
        self.assertEqual(res["engine"], "llama.cpp")
        self.assertIn("no usable GPU", res["engine_why"])

    def test_chat_only_cpu_friendly(self):
        res = M.recommend(SYNTH, CPU16, "chat")
        budget = M.budgets(CPU16)["ram"]
        self.assertEqual(budget, int((16 - 4) * GIB * 0.8))
        for r in res["recommendations"]:
            self.assertEqual(r["placement"], "cpu")
            self.assertLessEqual(r["estimate"]["total_bytes"], budget)
        self.assertNotIn("t/big-31b", ids(res))       # does not fit in 9.6 GiB
        self.assertNotIn("t/huge-120b", ids(res))
        self.assertEqual(ids(res)[0], "t/mid-8b")      # the largest that fits, with tools

    def test_moe_rejected_only_when_too_big(self):
        res = M.recommend(SYNTH, CPU16, "chat")
        reasons = dict(res["rejected"])
        self.assertIn("t/moe-30b-a3b", reasons)        # 30B weights: > 9.6 GiB
        self.assertIn("memory", reasons["t/moe-30b-a3b"])

    def test_embedding_small_on_cpu(self):
        res = M.recommend(SYNTH, CPU16, "embedding")
        self.assertEqual(ids(res), ["t/emb-0.6b"])
        self.assertIn("throughput", dict(res["rejected"])["t/emb-8b"])

    def test_tools_preferred(self):
        res = M.recommend(SYNTH, CPU16, "chat", top=5)
        self.assertLess(ids(res).index("t/mid-8b"), ids(res).index("t/mid-8b-notools"))


class ProfileGPU8Test(unittest.TestCase):
    def test_engine_llamacpp_single_user(self):
        res = M.recommend(SYNTH, GPU8, "chat")
        self.assertEqual(res["engine"], "llama.cpp")

    def test_full_gpu_first(self):
        res = M.recommend(SYNTH, GPU8, "chat", top=10)
        recs = res["recommendations"]
        self.assertEqual(recs[0]["placement"], "gpu")
        self.assertLessEqual(recs[0]["estimate"]["total_bytes"], int(8 * GIB * 0.9))
        self.assertEqual(recs[0]["id"], "t/mid-8b")
        places = [r["placement"] for r in recs]
        self.assertEqual(places, sorted(places, key=["gpu", "cpu", "hybrid"].index))

    def test_moe_hybrid_allowed_dense_big_rejected(self):
        res = M.recommend(SYNTH, GPU8, "chat", top=10)
        self.assertIn("t/moe-30b-a3b", ids(res))                 # 3B active: acceptable
        self.assertIn("t/big-31b", dict(res["rejected"]))         # dense 31B: too slow outside VRAM

    def test_vllm_not_chosen_below_16gib(self):
        res = M.recommend(SYNTH, GPU8, "chat", users=8)
        self.assertEqual(res["engine"], "llama.cpp")
        self.assertIn("not enough VRAM", res["engine_why"])


class ProfileGPU24Test(unittest.TestCase):
    def test_single_user_llamacpp(self):
        res = M.recommend(SYNTH, GPU24, "chat")
        self.assertEqual(res["engine"], "llama.cpp")
        self.assertEqual(res["recommendations"][0]["id"], "t/big-31b")   # 31B in Q4_K_M: 21.4 GiB estimated ≤ 21.6
        self.assertEqual(res["recommendations"][0]["placement"], "gpu")

    def test_multi_user_vllm(self):
        res = M.recommend(SYNTH, GPU24, "chat", users=4)
        self.assertEqual(res["engine"], "vllm")
        self.assertIn("PagedAttention", res["engine_why"])
        for r in res["recommendations"]:
            self.assertEqual(r["placement"], "gpu")
            self.assertIn(r["quant"], ("BF16", "INT4-AWQ/GPTQ"))
            self.assertTrue(r["command"].startswith(("vllm serve", "# look for")))
        self.assertIn("t/huge-120b", dict(res["rejected"]))

    def test_license_filter(self):
        res = M.recommend(SYNTH, GPU24, "chat", license_classes=("restricted",))
        self.assertEqual(ids(res), ["t/restricted-14b"])

    def test_rerank(self):
        res = M.recommend(SYNTH, GPU24, "rerank")
        self.assertEqual(ids(res), ["t/rr-0.6b"])
        self.assertIn("--reranking", res["recommendations"][0]["command"])
        self.assertIn("--port 9932", res["recommendations"][0]["command"])


class RealCatalogSmokeTest(unittest.TestCase):
    def test_every_profile_gets_chat_and_embedding(self):
        cat = M.models()
        for name, prof in M.PROFILES.items():
            for use in ("chat", "code", "embedding", "rerank"):
                res = M.recommend(cat, prof, use)
                self.assertTrue(res["recommendations"], f"{name}/{use}: no recommendation")
                for r in res["recommendations"]:
                    self.assertTrue(r["why"])


class CLITest(unittest.TestCase):
    def run_cli(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = M.main(argv)
        return code, buf.getvalue()

    def test_pull_prints_and_never_executes(self):
        with mock.patch.object(subprocess, "run", side_effect=AssertionError("execution forbidden")), \
             mock.patch.object(subprocess, "Popen", side_effect=AssertionError("execution forbidden")):
            code, out = self.run_cli(["pull", "Qwen/Qwen3-8B", "--engine", "ollama"])
            self.assertEqual(code, 0)
            self.assertIn("ollama pull qwen3:8b", out)
            code, out = self.run_cli(["pull", "Qwen/Qwen3-8B", "--engine", "llama.cpp", "--quant", "Q5_K_M"])
            self.assertIn("llama-server -hf ", out)
            self.assertIn(":Q5_K_M", out)

    def test_recommend_json_profile(self):
        code, out = self.run_cli(["recommend", "--profile", "gpu8", "--use", "chat", "--json"])
        self.assertEqual(code, 0)
        d = json.loads(out)
        self.assertEqual(d["results"][0]["engine"], "llama.cpp")
        self.assertEqual(d["results"][0]["label"], "estimate — validate under real load")

    def test_list_fits_profile(self):
        code, out = self.run_cli(["list", "--fits", "--profile", "cpu16", "--kind", "chat", "--json"])
        rows = json.loads(out)
        self.assertTrue(rows)
        self.assertTrue(all(r["placement"] == "cpu" for r in rows))

    def test_show_unknown(self):
        with mock.patch("sys.stderr", io.StringIO()):
            self.assertEqual(self.run_cli(["show", "nope/nope"])[0], 1)


if __name__ == "__main__":
    unittest.main()
