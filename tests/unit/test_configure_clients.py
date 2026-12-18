"""Tests du générateur de configuration des clients (tools/configure_clients.py)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("configure_clients", ROOT / "tools" / "configure_clients.py")
cc = importlib.util.module_from_spec(_spec)
sys.modules["configure_clients"] = cc
_spec.loader.exec_module(cc)

S = cc.Settings(python="/opt/rag/bin/python", db="/srv/rag/index.db")


def art(client_id: str, name: str) -> cc.Artifact:
    return next(a for a in cc.CLIENTS[client_id].artifacts(S) if a.name == name)


class SchemaTest(unittest.TestCase):
    """Vérifie les clés exactes documentées par chaque éditeur."""

    def test_every_artifact_parses(self):
        for cid, client in cc.CLIENTS.items():
            for a in client.artifacts(S):
                with self.subTest(client=cid, file=a.name):
                    if a.fmt == "json":
                        json.loads(a.content)
                    elif a.fmt == "toml":
                        tomllib.loads(a.content)
                    self.assertNotIn("s3cret", a.content)

    def test_opencode_v2(self):
        cfg = json.loads(art("opencode", "opencode.json").content)
        local = cfg["mcp"]["servers"]["local-rag"]
        self.assertEqual(local["type"], "local")
        self.assertEqual(local["command"][:3], ["/opt/rag/bin/python", "-m", "local_rag.mcp_server"])
        self.assertFalse(cfg["mcp"]["servers"]["local-rag-http"]["oauth"])
        self.assertIn("{env:", cfg["providers"]["local"]["settings"]["apiKey"])
        self.assertEqual(cfg["model"], "local/qwen3-coder")

    def test_claude_code(self):
        mcp = json.loads(art("claude-code", ".mcp.json").content)["mcpServers"]
        self.assertEqual(mcp["local-rag"]["type"], "stdio")
        self.assertEqual(mcp["local-rag-http"]["type"], "http")
        self.assertEqual(mcp["local-rag-http"]["headers"]["Authorization"], "Bearer ${LOCAL_RAG_MCP_TOKEN}")
        env = json.loads(art("claude-code", "settings.local.json").content)["env"]
        for k in ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                  "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"):
            self.assertIn(k, env)
        self.assertNotIn("/v1", env["ANTHROPIC_BASE_URL"])  # Claude Code ajoute /v1/messages

    def test_gemini_family_transport_keys(self):
        for cid in ("gemini-cli", "qwen-code"):
            servers = json.loads(art(cid, "settings.json").content)["mcpServers"]
            self.assertIn("command", servers["local-rag"])
            self.assertIn("httpUrl", servers["local-rag-http"])  # url = SSE, httpUrl = Streamable HTTP
            self.assertNotIn("url", servers["local-rag-http"])

    def test_antigravity_uses_server_url(self):
        servers = json.loads(art("antigravity", "mcp_config.json").content)["mcpServers"]
        self.assertIn("serverUrl", servers["local-rag-http"])

    def test_codex_responses_wire_api(self):
        cfg = tomllib.loads(art("codex", "config.toml").content)
        self.assertEqual(cfg["model_providers"]["localllm"]["wire_api"], "responses")
        self.assertEqual(cfg["mcp_servers"]["local_rag"]["args"][:2], ["-m", "local_rag.mcp_server"])
        self.assertEqual(cfg["mcp_servers"]["local_rag_http"]["bearer_token_env_var"], "LOCAL_RAG_MCP_TOKEN")
        self.assertFalse(cfg["analytics"]["enabled"])

    def test_cline_http_type_is_explicit(self):
        servers = json.loads(art("cline", "cline_mcp_settings.json").content)["mcpServers"]
        self.assertEqual(servers["local-rag-http"]["type"], "streamableHttp")

    def test_aider_has_no_mcp(self):
        self.assertIn("openai/qwen3-coder", art("aider", ".aider.conf.yml").content)


class PythonPathTest(unittest.TestCase):
    def test_env_only_when_pythonpath_given(self):
        sp = cc.Settings(python="python3", db="/x.db", pythonpath="/repo/src")
        for cid in cc.CLIENTS:
            for a in cc.CLIENTS[cid].artifacts(sp):
                if a.fmt == "toml":
                    self.assertEqual(tomllib.loads(a.content)["mcp_servers"]["local_rag"]["env"],
                                     {"PYTHONPATH": "/repo/src"})
        self.assertIn("PYTHONPATH: \"/repo/src\"", art_for("continue", "local-rag.yaml", sp).content)
        self.assertNotIn("PYTHONPATH", art("continue", "local-rag.yaml").content)
        self.assertNotIn("env", json.loads(art("claude-code", ".mcp.json").content)["mcpServers"]["local-rag"])


def art_for(cid, name, settings):
    return next(a for a in cc.CLIENTS[cid].artifacts(settings) if a.name == name)


class MergeInstallTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_merge_preserves_user_entries_and_detects_conflicts(self):
        existing = {"mcpServers": {"github": {"command": "gh-mcp"}}, "other": 1}
        gen = {"mcpServers": {"local-rag": {"command": "x"}}}
        merged = cc.merge_json(existing, gen, ("mcpServers",), force=False)
        self.assertEqual(set(merged["mcpServers"]), {"github", "local-rag"})
        self.assertEqual(merged["other"], 1)
        with self.assertRaises(cc.InstallError):
            cc.merge_json(merged, {"mcpServers": {"local-rag": {"command": "y"}}}, ("mcpServers",), False)
        cc.merge_json(merged, {"mcpServers": {"local-rag": {"command": "y"}}}, ("mcpServers",), True)

    def test_dry_run_writes_nothing(self):
        out = io.StringIO()
        written = cc.install(cc.CLIENTS["claude-code"], S, "project", self.dir, False, False, out)
        self.assertEqual(written, [])
        self.assertFalse((self.dir / ".mcp.json").exists())
        self.assertIn("[dry run]", out.getvalue())

    def test_apply_merges_and_backs_up(self):
        target = self.dir / ".mcp.json"
        target.write_text(json.dumps({"mcpServers": {"github": {"command": "gh"}}}))
        cc.install(cc.CLIENTS["claude-code"], S, "project", self.dir, True, False, io.StringIO())
        data = json.loads(target.read_text())
        self.assertEqual(set(data["mcpServers"]), {"github", "local-rag", "local-rag-http"})
        self.assertEqual(len(list(self.dir.glob(".mcp.json.bak-*"))), 1)
        self.assertTrue((self.dir / ".claude" / "settings.local.json").exists())

    def test_invalid_json_is_never_overwritten(self):
        target = self.dir / ".mcp.json"
        target.write_text("{ broken")
        with self.assertRaises(cc.InstallError):
            cc.install(cc.CLIENTS["claude-code"], S, "project", self.dir, True, False, io.StringIO())
        self.assertEqual(target.read_text(), "{ broken")

    def test_non_json_existing_file_requires_manual_merge(self):
        (self.dir / ".aider.conf.yml").write_text("model: x\n")
        with self.assertRaises(cc.InstallError):
            cc.install(cc.CLIENTS["aider"], S, "project", self.dir, True, False, io.StringIO())


if __name__ == "__main__":
    unittest.main()
