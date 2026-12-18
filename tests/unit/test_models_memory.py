"""Memory estimation (src/local_rag/models.py) on hand-checked examples.

Reference examples:

* KV cache of Qwen2.5-0.5B (24 layers, 2 KV heads, head dimension 64) in f16:
  2 × 24 × 2 × 64 × 32,768 × 2 bytes = 402,653,184 bytes = 384 MiB, identical to the value
  logged by llama.cpp inside Ollama ("KV self size = 384.00 MiB" for kv_size = 32768);
  for 8,192 tokens: 96 MiB ("KV buffer size = 96.00 MiB");
* weights of Llama-3.1-8B (8,030,261,248 parameters) in Q4_K_M (4.8944 bits/weight, table in
  llama.cpp tools/quantize/README.md): 8,030,261,248 / 8 × 4.8944 = 4,912,913,831 bytes
  ≈ 4.58 GiB, consistent with the 4.58 GiB size published in that same table.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from local_rag import models as M  # noqa: E402
from local_rag.hardware import GIB, MIB  # noqa: E402

QWEN05 = {"id": "t/qwen05", "kind": "chat", "params_total": 494_032_768, "num_layers": 24,
          "num_attention_heads": 14, "num_kv_heads": 2, "hidden_size": 896, "context_length": 32768}
LLAMA8 = {"id": "t/llama8", "kind": "chat", "params_total": 8_030_261_248, "num_layers": 32,
          "num_attention_heads": 32, "num_kv_heads": 8, "head_dim": 128, "context_length": 131072}


class KVCacheTest(unittest.TestCase):
    def test_qwen05_matches_llamacpp_log(self):
        kv, notes = M.kv_cache_bytes(QWEN05, 32768)
        self.assertEqual(kv, 402_653_184)
        self.assertEqual(kv, 384 * MIB)
        self.assertIn("head_dim = hidden_size / num_attention_heads", notes)  # 896 / 14 = 64
        self.assertEqual(M.kv_cache_bytes(QWEN05, 8192)[0], 96 * MIB)

    def test_llama8_8k_is_one_gib(self):
        self.assertEqual(M.kv_cache_bytes(LLAMA8, 8192)[0], 1 * GIB)  # 2×32×8×128×8192×2

    def test_kv_quantized_q8_0(self):
        kv, _ = M.kv_cache_bytes(LLAMA8, 8192, "q8_0")
        self.assertEqual(kv, int(GIB / 2 * 8.5 / 8))

    def test_sliding_window_layers(self):
        m = {"id": "t/oss", "kind": "chat", "num_layers": 24, "num_attention_heads": 64, "num_kv_heads": 8,
             "head_dim": 64, "sliding_window": 128,
             "layer_types": {"sliding_attention": 12, "full_attention": 12}}
        kv, notes = M.kv_cache_bytes(m, 8192)
        self.assertEqual(kv, 2 * 12 * 8 * 64 * 8192 * 2 + 2 * 12 * 8 * 64 * 128 * 2)  # 204 472 320
        self.assertTrue(any("sliding-window" in n for n in notes))

    def test_linear_attention_layers_have_no_kv(self):
        m = {"id": "t/hyb", "kind": "chat", "num_layers": 32, "num_attention_heads": 16, "num_kv_heads": 4,
             "head_dim": 256, "layer_types": {"linear_attention": 24, "full_attention": 8}}
        self.assertEqual(M.kv_cache_bytes(m, 8192)[0], 268_435_456)  # 2×8×4×256×8192×2

    def test_mla_latent_cache(self):
        m = {"id": "t/mla", "kind": "code", "num_layers": 27, "num_attention_heads": 16, "num_kv_heads": 16,
             "kv_lora_rank": 512, "qk_rope_head_dim": 64}
        self.assertEqual(M.kv_cache_bytes(m, 8192)[0], 27 * 576 * 8192 * 2)  # 254 803 968

    def test_unknown_dims(self):
        kv, notes = M.kv_cache_bytes({"id": "t/x", "kind": "chat"}, 8192)
        self.assertIsNone(kv)
        self.assertTrue(notes)


class EstimateTest(unittest.TestCase):
    def test_weights_q4_k_m_llama8(self):
        self.assertEqual(M.weights_bytes(LLAMA8["params_total"], M.QUANT_BITS["Q4_K_M"]), 4_912_913_831)
        self.assertAlmostEqual(4_912_913_831 / GIB, 4.58, places=2)

    def test_full_estimate_llama8(self):
        e = M.estimate(LLAMA8, "Q4_K_M", 8192)
        w = 4_912_913_831
        self.assertEqual(e.weights_bytes, w)
        self.assertEqual(e.kv_bytes, GIB)
        self.assertEqual(e.overhead_bytes, int(0.5 * GIB + 0.10 * w))
        self.assertEqual(e.total_bytes, w + GIB + int(0.5 * GIB + 0.10 * w))
        self.assertEqual(e.to_dict()["label"], "estimate")

    def test_context_capped_by_model(self):
        e = M.estimate(QWEN05, "Q8_0", 10**6)
        self.assertEqual(e.context, 32768)

    def test_parallel_sequences_multiply_kv(self):
        self.assertEqual(M.estimate(LLAMA8, "Q4_K_M", 8192, parallel=4).kv_bytes, 4 * GIB)

    def test_encoder_has_no_kv(self):
        e = M.estimate({"id": "t/e", "kind": "embedding", "params_total": 568_000_000}, "Q8_0", 8192)
        self.assertEqual(e.kv_bytes, 0)

    def test_unknown_params(self):
        self.assertIsNone(M.estimate({"id": "t/u", "kind": "chat"}).total_bytes)

    def test_quant_table_from_llamacpp(self):
        self.assertEqual(M.QUANT_BITS["Q4_K_M"], 4.8944)
        self.assertEqual(M.QUANT_BITS["Q8_0"], 8.5008)
        q = M.QUANT_BITS
        self.assertTrue(q["Q3_K_M"] < q["Q4_K_M"] < q["Q5_K_M"] < q["Q6_K"] < q["Q8_0"] < q["F16"])


if __name__ == "__main__":
    unittest.main()
