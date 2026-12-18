"""Schema of the src/local_rag/data/models.toml catalog — stdlib, no network."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from local_rag import models as M  # noqa: E402

REQUIRED = ("id", "kind", "publisher", "url", "license", "license_class", "verified_at", "engines", "notes")


class CatalogSchemaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = M.load_catalog()
        cls.models = cls.data["model"]

    def test_header(self):
        self.assertEqual(self.data["schema_version"], 1)
        self.assertRegex(self.data["verified_at"], r"^\d{4}-\d{2}-\d{2}$")

    def test_size_and_kinds(self):
        self.assertGreaterEqual(len(self.models), 40)
        self.assertLessEqual(len(self.models), 70)
        kinds = {m["kind"] for m in self.models}
        self.assertEqual(kinds, set(M.KINDS))

    def test_required_fields(self):
        for m in self.models:
            for k in REQUIRED:
                self.assertIn(k, m, f"{m.get('id')}: missing field {k}")

    def test_ids_unique_and_shaped(self):
        ids = [m["id"] for m in self.models]
        self.assertEqual(len(ids), len(set(ids)))
        for i in ids:
            self.assertRegex(i, r"^[\w.-]+/[\w.-]+$", "an id must be a Hugging Face repository <org>/<name>")

    def test_licenses_and_classes(self):
        for m in self.models:
            self.assertTrue(m["license"].strip(), m["id"])
            self.assertIn(m["license_class"], M.LICENSE_CLASSES, m["id"])
            if m["license"] == "other":
                self.assertTrue(m.get("license_name"), f"{m['id']}: license \"other\" without license_name")

    def test_restricted_families_flagged(self):
        for m in self.models:
            lic = (m.get("license_name") or m["license"]).lower()
            if lic.startswith(("llama", "gemma")):
                self.assertEqual(m["license_class"], "restricted", m["id"])
            if lic.startswith("cc-by-nc") or lic in ("mnpl", "mrl"):
                self.assertEqual(m["license_class"], "non-commercial", m["id"])

    def test_urls_https(self):
        for m in self.models:
            for k in ("url", "config_source", "ollama_url", "license_link"):
                if m.get(k):
                    self.assertTrue(m[k].startswith("https://"), f"{m['id']}: {k}={m[k]}")
            self.assertEqual(m["url"], f"https://huggingface.co/{m['id']}")

    def test_dates_and_no_invented_release_date(self):
        for m in self.models:
            self.assertEqual(m["verified_at"], "2026-12-18")
            self.assertNotIn("release_date", m)
            if "hf_created_at" in m:
                self.assertRegex(m["hf_created_at"], r"^\d{4}-\d{2}-\d{2}T")

    def test_typed_values(self):
        for m in self.models:
            for k in ("params_total", "context_length", "dimension", "num_layers", "num_kv_heads", "head_dim"):
                if k in m:
                    self.assertIsInstance(m[k], int, f"{m['id']}: {k}")
                    self.assertGreater(m[k], 0)
            self.assertTrue(set(m["engines"]) <= {"llama.cpp", "ollama", "vllm", "sglang"}, m["id"])
            if "ollama" in m["engines"]:
                self.assertRegex(m["ollama_tag"], r"^[\w.-]+:[\w.-]+$")
            for repo in m.get("gguf_repos", []):
                self.assertIn("gguf", repo.lower(), f"{m['id']}: {repo}")

    def test_missing_data_is_explained(self):
        for m in self.models:
            if "params_total" not in m and "base_model_params_total" not in m:
                self.assertTrue(any("parameter" in n for n in m["notes"]), m["id"])
            if m["kind"] == "embedding" and "dimension" not in m:
                self.assertTrue(m["notes"], m["id"])

    def test_moe_active_params_come_from_repo_name(self):
        for m in self.models:
            if "params_active_b" in m:
                self.assertTrue(re.search(r"-A\d+(\.\d+)?B", m["id"]), m["id"])
                self.assertLess(m["params_active_b"] * 1e9, m["params_total"])


if __name__ == "__main__":
    unittest.main()
