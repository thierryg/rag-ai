"""Compatibilité protocolaire du serveur LLM local avec les clients CLI.

Interroge le serveur désigné par ``LOCAL_RAG_LLM_URL`` (défaut : Ollama sur
127.0.0.1:11434) sur les trois protocoles utilisés par les clients :

* ``/v1/chat/completions`` (OpenAI) — OpenCode, Qwen Code, Continue, Cline, Goose, Aider ;
* ``/v1/responses`` (OpenAI Responses) — **obligatoire pour Codex CLI** ;
* ``/v1/messages`` (Anthropic) — **obligatoire pour Claude Code**.

Un protocole absent (404/405) fait *échouer* le test correspondant avec un
message explicite indiquant les clients concernés : c'est une information
d'exploitation, pas un bug de la plateforme. Toute la classe est ignorée si
aucun serveur n'écoute.

    LOCAL_RAG_LLM_URL=http://127.0.0.1:8080/v1 LOCAL_RAG_LLM_MODEL=qwen3-coder \\
        python3 -m unittest tests/integration/test_llm_endpoints.py -v
"""

from __future__ import annotations

import json
import os
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from local_rag.index import LexicalIndex  # noqa: E402
from local_rag.rag import LLMConfig, ask  # noqa: E402

BASE = os.environ.get("LOCAL_RAG_LLM_URL", "http://127.0.0.1:11434/v1").rstrip("/")
ROOT_URL = BASE.removesuffix("/v1")


def _model() -> str | None:
    if os.environ.get("LOCAL_RAG_LLM_MODEL"):
        return os.environ["LOCAL_RAG_LLM_MODEL"]
    try:
        with urllib.request.urlopen(BASE + "/models", timeout=3) as r:
            ids = [m["id"] for m in json.loads(r.read()).get("data", [])]
            chat = [i for i in ids if not any(w in i.lower() for w in ("embed", "bge-", "rerank"))]
            return chat[0] if chat else None
    except (OSError, ValueError, KeyError, IndexError):
        return None


MODEL = _model()


def post(path: str, payload: dict, headers: dict | None = None) -> tuple[int, dict]:
    req = urllib.request.Request(ROOT_URL + path, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, {}


@unittest.skipUnless(MODEL, f"aucun serveur LLM joignable sur {BASE}")
class LLMProtocolTest(unittest.TestCase):
    def test_openai_chat_completions(self):
        status, data = post("/v1/chat/completions", {"model": MODEL, "max_tokens": 8,
                                                     "messages": [{"role": "user", "content": "Réponds: ok"}]})
        self.assertEqual(status, 200, "OpenAI Chat Completions absent : OpenCode, Qwen Code, Continue, "
                                      "Cline, Goose et Aider ne pourront pas utiliser ce serveur")
        self.assertIn("content", data["choices"][0]["message"])

    def test_openai_responses_for_codex(self):
        status, data = post("/v1/responses", {"model": MODEL, "input": "Réponds: ok", "max_output_tokens": 16})
        self.assertNotIn(status, (404, 405), "endpoint /v1/responses absent : Codex CLI (wire_api="
                                             "\"responses\") ne peut pas utiliser ce serveur — mettre à jour "
                                             "le moteur (llama-server, Ollama récent, vLLM)")
        self.assertEqual(status, 200)
        self.assertIn("output", data)

    def test_anthropic_messages_for_claude_code(self):
        status, data = post("/v1/messages", {"model": MODEL, "max_tokens": 16,
                                             "messages": [{"role": "user", "content": "Réponds: ok"}]},
                            {"x-api-key": "local", "anthropic-version": "2023-06-01"})
        self.assertNotIn(status, (404, 405), "endpoint /v1/messages absent : Claude Code ne peut pas "
                                             "utiliser ce serveur — mettre à jour le moteur ou passer par "
                                             "une passerelle Anthropic-compatible")
        self.assertEqual(status, 200)
        self.assertEqual(data.get("type"), "message")

    def test_end_to_end_rag_with_citations(self):
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        (tmp / "doc").mkdir()
        (tmp / "doc" / "proc.md").write_text(
            "# Procédure de sauvegarde\nLa sauvegarde de l'index Qdrant utilise les snapshots, "
            "déclenchés chaque nuit à 02:00 par le timer systemd rag-backup.timer.\n", encoding="utf-8")
        with LexicalIndex(tmp / "i.db") as idx:
            idx.index_directory(tmp / "doc", "ops")
            ans = ask(idx, "Quand la sauvegarde de l'index est-elle déclenchée ?",
                      LLMConfig(base_url=BASE, model=MODEL, max_tokens=128), k=2)
        self.assertEqual([h.citation for h in ans.sources], ["ops:proc.md:1-2"])
        self.assertTrue(ans.text.strip())
        self.assertGreater(ans.usage.get("prompt_tokens", 0), 0)


if __name__ == "__main__":
    unittest.main()
