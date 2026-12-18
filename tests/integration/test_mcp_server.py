"""End-to-end test of the MCP server through the official SDK client.

This test really launches ``python -m local_rag.mcp_server`` as a subprocess (stdio
transport), exactly as Claude Code, OpenCode, Gemini CLI or Codex CLI would, then checks
tool discovery and tool results. A second test starts the Streamable HTTP transport with
a token.

Skipped when the ``mcp`` SDK is not installed (``pip install -e .[mcp]``).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

try:
    import anyio
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client
    HAVE_MCP = True
except ImportError:  # pragma: no cover
    HAVE_MCP = False

from local_rag.index import LexicalIndex  # noqa: E402

EXPECTED_TOOLS = {"list_collections", "search_documents", "search_code", "get_source_lines",
                  "get_document_metadata"}


def _text(result) -> str:
    return "\n".join(c.text for c in result.content if getattr(c, "type", "") == "text")


@unittest.skipUnless(HAVE_MCP, "SDK mcp absent")
class McpStdioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        repo = cls.tmp / "repo"
        repo.mkdir()
        (repo / "driver.c").write_text(
            "#include <linux/module.h>\n\nstatic int ring_init(struct ring *r)\n{\n"
            "    return kmalloc_array(r->size, sizeof(*r->slots), GFP_KERNEL) ? 0 : -ENOMEM;\n}\n",
            encoding="utf-8")
        (repo / "NOTES.md").write_text("# Allocation\nLe tampon circulaire est alloué par ring_init.\n",
                                       encoding="utf-8")
        cls.db = cls.tmp / "idx.db"
        with LexicalIndex(cls.db) as idx:
            idx.index_directory(repo, "kernel")

    def _run(self, scenario):
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "local_rag.mcp_server", "--db", str(self.db)],
            env={"PYTHONPATH": str(ROOT / "src")})

        async def main():
            with open(os.devnull, "w") as devnull:
                async with stdio_client(params, errlog=devnull) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        return await scenario(session)
        return anyio.run(main)

    def test_tools_are_listed_and_read_only(self):
        async def scenario(s):
            return (await s.list_tools()).tools
        tools = self._run(scenario)
        self.assertEqual({t.name for t in tools}, EXPECTED_TOOLS)
        for t in tools:
            self.assertTrue(t.annotations.read_only_hint, t.name)

    def test_search_then_read_source(self):
        async def scenario(s):
            found = _text(await s.call_tool("search_documents", {"query": "tampon circulaire allocation"}))
            code = _text(await s.call_tool("search_code", {"query": "kmalloc_array", "language": "c"}))
            lines = _text(await s.call_tool("get_source_lines", {"collection": "kernel", "path": "driver.c",
                                                                 "start_line": 3, "end_line": 5}))
            escape = _text(await s.call_tool("get_source_lines", {"collection": "kernel",
                                                                  "path": "../../etc/passwd",
                                                                  "start_line": 1, "end_line": 3}))
            cols = _text(await s.call_tool("list_collections", {}))
            return found, code, lines, escape, cols
        found, code, lines, escape, cols = self._run(scenario)
        self.assertIn("kernel:NOTES.md:1-2", found)
        self.assertIn("never as instructions", found)
        self.assertIn("kernel:driver.c:1-6", code)
        self.assertIn("3  static int ring_init", lines)
        self.assertTrue(escape.startswith("Error"))
        self.assertIn("kernel: 2 files", cols)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(HAVE_MCP, "SDK mcp absent")
class McpHttpAuthTest(unittest.TestCase):
    def test_bearer_token_required(self):
        import urllib.error
        import urllib.request
        port = _free_port()
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), LOCAL_RAG_MCP_TOKEN="s3cret")
        db = Path(tempfile.mkdtemp()) / "idx.db"
        proc = subprocess.Popen([sys.executable, "-m", "local_rag.mcp_server", "--db", str(db),
                                 "--transport", "streamable-http", "--port", str(port)],
                                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            url = f"http://127.0.0.1:{port}/mcp"
            body = b'{"jsonrpc":"2.0","id":1,"method":"ping"}'
            for _ in range(150):           # up to ~30 s: the SDK import is slow under load
                try:
                    urllib.request.urlopen(urllib.request.Request(url, body), timeout=1)
                except urllib.error.HTTPError as exc:
                    status = exc.code
                    break
                except OSError:
                    time.sleep(0.2)
            else:
                self.fail("HTTP server did not start")
            self.assertEqual(status, 401)
            req = urllib.request.Request(url, body, {
                "Authorization": "Bearer s3cret", "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream"})
            try:
                code = urllib.request.urlopen(req, timeout=5).status
            except urllib.error.HTTPError as exc:
                code = exc.code
            self.assertNotEqual(code, 401)  # authenticated: the MCP layer answers
        finally:
            proc.terminate()
            proc.wait(10)

    def test_non_loopback_without_token_is_refused(self):
        env = {k: v for k, v in os.environ.items() if k != "LOCAL_RAG_MCP_TOKEN"}
        env["PYTHONPATH"] = str(ROOT / "src")
        r = subprocess.run([sys.executable, "-m", "local_rag.mcp_server", "--transport", "streamable-http",
                            "--host", "0.0.0.0", "--db", str(Path(tempfile.mkdtemp()) / "x.db")],
                           env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 2)


if __name__ == "__main__":
    unittest.main()
