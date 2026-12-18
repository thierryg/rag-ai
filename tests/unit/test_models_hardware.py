"""Tests for hardware diagnostics (src/local_rag/hardware.py) — stdlib, no external network."""

from __future__ import annotations

import io
import json
import sys
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from local_rag import hardware as hw  # noqa: E402
from test_models_fixtures import (CPUINFO_ARM, CPUINFO_AVX512_AMX, CPUINFO_NO_AVX2, LSPCI_MM,  # noqa: E402
                                  MEMINFO, NVIDIA_SMI_NA, NVIDIA_SMI_TWO, ROCM_SMI_JSON)


class ParseCpuinfoTest(unittest.TestCase):
    def test_xeon_avx512_amx(self):
        c = hw.parse_cpuinfo(CPUINFO_AVX512_AMX)
        self.assertEqual(c.model, "Intel(R) Xeon(R) Gold 6430")
        self.assertEqual(c.logical_cpus, 4)
        self.assertEqual(c.physical_cores, 2)
        self.assertEqual(c.sockets, 1)
        self.assertTrue(c.avx2)
        self.assertTrue(c.avx512)
        self.assertIn("avx512_bf16", c.avx512_flags)
        self.assertTrue(c.amx)
        self.assertEqual(c.amx_flags, ["amx_bf16", "amx_int8", "amx_tile"])

    def test_old_cpu_without_avx2(self):
        c = hw.parse_cpuinfo(CPUINFO_NO_AVX2)
        self.assertEqual(c.model, "Intel(R) Core(TM)2 Duo CPU E8400 @ 3.00GHz")  # whitespace normalized
        self.assertFalse(c.avx2)
        self.assertFalse(c.avx512)
        self.assertFalse(c.amx)
        self.assertEqual(c.physical_cores, 2)

    def test_arm_features_key(self):
        c = hw.parse_cpuinfo(CPUINFO_ARM)
        self.assertEqual(c.logical_cpus, 2)
        self.assertEqual(c.model, "inconnu")
        self.assertFalse(c.avx2)

    def test_empty(self):
        c = hw.parse_cpuinfo("")
        self.assertEqual((c.logical_cpus, c.physical_cores), (0, 0))


class ParseMeminfoTest(unittest.TestCase):
    def test_values_in_bytes(self):
        m = hw.parse_meminfo(MEMINFO)
        self.assertEqual(m.total_bytes, 16303740 * 1024)
        self.assertEqual(m.available_bytes, 11534336 * 1024)
        self.assertEqual(m.swap_total_bytes, 2097148 * 1024)

    def test_fallback_memfree(self):
        m = hw.parse_meminfo("MemTotal: 1000 kB\nMemFree: 500 kB\n")
        self.assertEqual(m.available_bytes, 500 * 1024)


class ParseGpuTest(unittest.TestCase):
    def test_nvidia_two_gpus(self):
        g = hw.parse_nvidia_smi(NVIDIA_SMI_TWO)
        self.assertEqual(len(g), 2)
        self.assertEqual(g[0].name, "NVIDIA GeForce RTX 4090")
        self.assertEqual(g[0].vram_total_bytes, 24564 * hw.MIB)
        self.assertEqual(g[0].vram_used_bytes, 1024 * hw.MIB)
        self.assertEqual(g[0].driver, "550.54.15")
        self.assertEqual(g[0].compute_capability, "8.9")
        self.assertEqual(g[1].vram_total_bytes, 4096 * hw.MIB)

    def test_nvidia_not_available_memory(self):
        g = hw.parse_nvidia_smi(NVIDIA_SMI_NA)
        self.assertEqual(len(g), 1)
        self.assertIsNone(g[0].vram_total_bytes)
        self.assertEqual(g[0].compute_capability, "12.1")

    def test_nvidia_garbage(self):
        self.assertEqual(hw.parse_nvidia_smi("NVIDIA-SMI has failed\n"), [])

    def test_rocm(self):
        g = hw.parse_rocm_smi(ROCM_SMI_JSON)
        self.assertEqual(len(g), 1)
        self.assertEqual(g[0].vendor, "amd")
        self.assertEqual(g[0].vram_total_bytes, 25753026560)
        self.assertEqual(g[0].driver, "6.8.0")
        self.assertEqual(hw.parse_rocm_smi("pas du json"), [])

    def test_lspci_amd_vendor(self):
        g = hw.parse_lspci('03:00.0 "VGA compatible controller" "Advanced Micro Devices, Inc. [AMD/ATI]" "Navi 31"\n')
        self.assertEqual(g[0].vendor, "amd")

    def test_lspci(self):
        g = hw.parse_lspci(LSPCI_MM)
        self.assertEqual([x.vendor for x in g], ["intel", "nvidia"])  # the audio device is ignored
        self.assertIn("RTX A500", g[1].name)

    def test_report_vram_helpers(self):
        rep = hw.HardwareReport(cpu=hw.CPUInfo(), memory=hw.MemInfo(), disk=None,
                                gpus=hw.parse_nvidia_smi(NVIDIA_SMI_TWO) + hw.parse_rocm_smi(ROCM_SMI_JSON))
        self.assertEqual(rep.nvidia_vram_bytes, (24564 + 4096) * hw.MIB)
        self.assertEqual(rep.best_gpu_vram_bytes, 24564 * hw.MIB)  # 25 757 220 864 > 25 753 026 560 (AMD)
        again = hw.HardwareReport.from_dict(json.loads(json.dumps(rep.to_dict())))
        self.assertEqual(again.best_gpu_vram_bytes, rep.best_gpu_vram_bytes)


class EndpointClassificationTest(unittest.TestCase):
    def test_classify(self):
        self.assertTrue(hw.classify_endpoint(400, '{"error": "bad"}'))
        self.assertTrue(hw.classify_endpoint(422, ""))
        self.assertTrue(hw.classify_endpoint(404, '{"error":{"message":"model \\"x\\" not found"}}'))
        self.assertFalse(hw.classify_endpoint(404, "404 page not found"))
        self.assertFalse(hw.classify_endpoint(405, ""))
        self.assertIsNone(hw.classify_endpoint(0, ""))

    def test_usable_clients(self):
        eps = {"/v1/chat/completions": {"present": True}, "/v1/messages": {"present": False},
               "/v1/responses": {"present": True}}
        cl = {c["client"]: c["usable"] for c in hw.usable_clients(eps)}
        self.assertFalse(cl["Claude Code"])
        self.assertTrue(cl["OpenAI Codex CLI"])
        self.assertTrue(cl["OpenCode"])
        self.assertFalse(cl["local-rag reranker"])


class _FakeOllama(BaseHTTPRequestHandler):
    """Mimics an old Ollama: chat/embeddings present, responses/messages/rerank absent."""

    def log_message(self, *a):  # silence
        pass

    def _send(self, code, body):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            return self._send(200, json.dumps({"data": [{"id": "qwen2.5:0.5b"}]}))
        if self.path == "/api/version":
            return self._send(200, json.dumps({"version": "0.6.2"}))
        return self._send(404, "404 page not found")

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path in ("/v1/chat/completions", "/v1/embeddings"):
            return self._send(400, json.dumps({"error": {"message": "invalid"}}))
        return self._send(404, "404 page not found")


class ProbeServerTest(unittest.TestCase):
    def test_probe_fake_server_on_loopback(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllama)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            info = hw.probe_server("127.0.0.1", srv.server_address[1], "Ollama", timeout=2)
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual(info["models"], ["qwen2.5:0.5b"])
        self.assertEqual(info["version"], "0.6.2")
        present = {k: v["present"] for k, v in info["endpoints"].items()}
        self.assertEqual(present, {"/v1/chat/completions": True, "/v1/responses": False,
                                   "/v1/messages": False, "/v1/embeddings": True, "/v1/rerank": False})

    def test_probe_closed_port_returns_none(self):
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        self.assertIsNone(hw.probe_server("127.0.0.1", port, "x", timeout=1))


class RenderTest(unittest.TestCase):
    def _rep(self):
        return hw.HardwareReport(cpu=hw.parse_cpuinfo(CPUINFO_NO_AVX2), memory=hw.parse_meminfo(MEMINFO),
                                 gpus=[], disk=hw.DiskInfo("/tmp/x", 100 * hw.GIB, 10 * hw.GIB))

    def test_no_color_and_warnings(self):
        with mock.patch.object(hw.Style, "enabled", False):
            txt = hw.render_text(self._rep(), [])
        self.assertNotIn("\033[", txt)
        self.assertIn("no GPU detected", txt)
        self.assertIn("no server listening", txt)

    def test_main_json(self):
        with mock.patch.object(hw, "detect", return_value=self._rep()):
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(hw.main(["--json"]), 0)
        d = json.loads(buf.getvalue())
        self.assertEqual(d["memory"]["total_bytes"], 16303740 * 1024)
        self.assertNotIn("servers", d)


if __name__ == "__main__":
    unittest.main()
