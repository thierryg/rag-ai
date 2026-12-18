"""Validation of deploy/config/config.example.toml and secrets.env.example (CONTRACTS.md §2)."""

from __future__ import annotations

import os
import re
import sys
import tomllib
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from local_rag.config import DEFAULTS, load_config  # noqa: E402

EXAMPLE = ROOT / "deploy" / "config" / "config.example.toml"
SECRETS = ROOT / "deploy" / "config" / "secrets.env.example"
SECRET_VARS = {"LOCAL_RAG_API_TOKEN", "LOCAL_RAG_ADMIN_TOKEN", "LOCAL_RAG_MCP_TOKEN"}


class ConfigExampleTest(unittest.TestCase):
    def setUp(self) -> None:
        env = {k: v for k, v in os.environ.items() if not k.startswith("LOCAL_RAG_")}
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.raw = tomllib.loads(EXAMPLE.read_text(encoding="utf-8"))
        self.cfg = load_config([EXAMPLE])

    def test_loads(self):
        self.assertEqual(self.cfg["paths"]["db"], "/var/lib/local-rag/index.db")
        self.assertEqual(self.cfg["api"]["port"], 8780)
        self.assertEqual(self.cfg["mcp"]["port"], 8765)
        self.assertEqual(self.cfg["api"]["host"], "127.0.0.1")

    def test_every_default_key_is_documented(self):
        """The example is complete: every DEFAULTS key appears, with the same type."""
        for section, values in DEFAULTS.items():
            self.assertIn(section, self.raw, section)
            if not isinstance(values, dict) or section == "collections":
                continue
            for key, default in values.items():
                self.assertIn(key, self.raw[section], f"{section}.{key}")
                self.assertIsInstance(self.raw[section][key], type(default), f"{section}.{key}")

    def test_no_unknown_keys(self):
        for section, values in self.raw.items():
            self.assertIn(section, DEFAULTS, section)
            if section != "collections":
                for key in values:
                    self.assertIn(key, DEFAULTS[section], f"{section}.{key}")

    def test_collections_schema(self):
        allowed = {"path", "groups", "include", "exclude", "schedule"}
        self.assertTrue(self.cfg["collections"])
        for name, col in self.cfg["collections"].items():
            self.assertLessEqual(set(col), allowed, name)
            self.assertTrue(Path(col["path"]).is_absolute(), name)

    def test_env_keys_name_variables(self):
        for section in ("llm", "embeddings", "rerank", "api", "mcp"):
            for key, val in self.cfg[section].items():
                if key.endswith("_env"):
                    self.assertRegex(val, r"^LOCAL_RAG_[A-Z_]+$", f"{section}.{key}")
        names = {self.cfg["api"]["token_env"], self.cfg["api"]["admin_token_env"], self.cfg["mcp"]["token_env"]}
        self.assertEqual(names, SECRET_VARS)

    def test_no_secret_in_toml(self):
        text = EXAMPLE.read_text(encoding="utf-8")
        for pat in (r"(?i)^\s*(token|password|secret|api_key)\s*=", r"[A-Za-z0-9_\-]{40,}"):
            self.assertIsNone(re.search(pat, text, re.M), pat)


class SecretsExampleTest(unittest.TestCase):
    def test_names_only(self):
        assigned = {}
        for line in SECRETS.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, _, value = line.partition("=")
            assigned[name] = value
        self.assertEqual(set(assigned), SECRET_VARS)
        self.assertTrue(all(v == "" for v in assigned.values()), "value present in the example")


if __name__ == "__main__":
    unittest.main()
