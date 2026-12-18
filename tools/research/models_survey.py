#!/usr/bin/env python3
"""Reproducible collection of the model catalog ``src/local_rag/data/models.toml``.

Every factual value in the catalog is **fetched** from public sources, never typed in by hand:

* Hugging Face API ``/api/models/<id>?expand[]=…``: license (``cardData``),
  parameter count (``safetensors.total``), ``createdAt`` (exported as
  ``hf_created_at``), ``gated``, declared languages, ``pipeline_tag``,
  ``config.architectures`` and the *chat template* (tool-calling detection);
* ``https://huggingface.co/<id>/raw/main/config.json`` (or ``params.json`` for
  Mistral-format repositories): context, layers, KV heads, dimension…;
* Hugging Face API ``/api/models?filter=base_model:quantized:<id>&filter=gguf``:
  derived GGUF repositories, sorted by downloads;
* Ollama library ``https://ollama.com/library/<name>/tags`` and the model page:
  tag existence and displayed capabilities (``tools``, ``vision``…);
* engine registries: ``convert_hf_to_gguf.py`` and the ``conversion/`` package (llama.cpp),
  ``vllm/model_executor/models/registry.py`` (vLLM), ``python/sglang/srt/models``
  (SGLang): is the architecture listed?

What is entered by hand (``CANDIDATES``) is limited to the choice of repositories, the
use category, the human-readable publisher name and *candidate* Ollama names (verified
afterwards). Data that cannot be found stays absent and the reason is added to ``notes``.

No personal data is sent: generic User-Agent, no token.
No model weights are downloaded (JSON/HTML metadata only).

Usage ::

    python3 tools/research/models_survey.py collect        # fill the cache
    python3 tools/research/models_survey.py render         # write the TOML
    python3 tools/research/models_survey.py check          # compare TOML and cache
    python3 tools/research/models_survey.py all            # collect + render

Options: ``--cache-dir`` (default ``$XDG_CACHE_HOME/local-rag/models-survey``),
``--max-age`` in hours (default 72; 0 forces re-verification),
``--verified-at`` (ISO date written to the TOML, default: today).

Dependencies: Python >= 3.11 standard library only.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "src" / "local_rag" / "data" / "models.toml"
USER_AGENT = "local-rag-platform-models-survey/1.0"
HTTP_TIMEOUT = 30

HF_API = "https://huggingface.co/api/models/"
HF_SEARCH = "https://huggingface.co/api/models?"
HF_RAW = "https://huggingface.co/{id}/raw/main/{file}"
OLLAMA = "https://ollama.com/library/"
LLAMACPP_CONVERT = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/convert_hf_to_gguf.py"
VLLM_REGISTRY = "https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/registry.py"
LLAMACPP_CONVERSION_DIR = "https://api.github.com/repos/ggml-org/llama.cpp/contents/conversion"
LLAMACPP_RAW = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/conversion/"
SGLANG_MODELS_DIR = "https://api.github.com/repos/sgl-project/sglang/contents/python/sglang/srt/models"
SGLANG_RAW = "https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/"

KINDS = ("chat", "code", "embedding", "reranker", "vlm", "asr")

# --------------------------------------------------------------------------- #
# Editorial selection: chosen repositories, category, publisher, candidate Ollama names.
# No numeric value here: everything else is collected.
# --------------------------------------------------------------------------- #
C = dict  # readability
CANDIDATES: list[dict[str, Any]] = [
    # --- chat: general-purpose, multilingual ------------------------------- #
    C(id="Qwen/Qwen3-4B-Instruct-2507", kind="chat", publisher="Alibaba Qwen", ollama=["qwen3:4b-instruct", "qwen3:4b-instruct-2507-q4_K_M"]),
    C(id="Qwen/Qwen3-8B", kind="chat", publisher="Alibaba Qwen", ollama=["qwen3:8b"]),
    C(id="Qwen/Qwen3-30B-A3B-Instruct-2507", kind="chat", publisher="Alibaba Qwen", ollama=["qwen3:30b-a3b-instruct-2507-q4_K_M", "qwen3:30b-instruct"]),
    C(id="Qwen/Qwen3.5-9B", kind="chat", publisher="Alibaba Qwen", ollama=["qwen3.5:9b"]),
    C(id="Qwen/Qwen3.6-27B", kind="chat", publisher="Alibaba Qwen", ollama=["qwen3.6:27b"]),
    C(id="Qwen/Qwen3.6-35B-A3B", kind="chat", publisher="Alibaba Qwen", ollama=["qwen3.6:35b-a3b", "qwen3.6:35b"]),
    C(id="mistralai/Ministral-3-8B-Instruct-2512", kind="chat", publisher="Mistral AI", ollama=["ministral-3:8b"]),
    C(id="mistralai/Ministral-3-14B-Instruct-2512", kind="chat", publisher="Mistral AI", ollama=["ministral-3:14b"]),
    C(id="mistralai/Mistral-Small-3.2-24B-Instruct-2506", kind="chat", publisher="Mistral AI", ollama=["mistral-small3.2:24b"]),
    C(id="mistralai/Mistral-Small-4-119B-2603", kind="chat", publisher="Mistral AI", ollama=["mistral-small4:119b", "mistral-small4:latest"]),
    C(id="meta-llama/Llama-3.1-8B-Instruct", kind="chat", publisher="Meta", ollama=["llama3.1:8b"]),
    C(id="meta-llama/Llama-3.3-70B-Instruct", kind="chat", publisher="Meta", ollama=["llama3.3:70b"]),
    C(id="google/gemma-4-12B-it", kind="chat", publisher="Google", ollama=["gemma4:12b"]),
    C(id="google/gemma-4-26B-A4B-it", kind="chat", publisher="Google", ollama=["gemma4:26b", "gemma4:26b-a4b"]),
    C(id="google/gemma-4-31B-it", kind="chat", publisher="Google", ollama=["gemma4:31b"]),
    C(id="openai/gpt-oss-20b", kind="chat", publisher="OpenAI", ollama=["gpt-oss:20b"]),
    C(id="openai/gpt-oss-120b", kind="chat", publisher="OpenAI", ollama=["gpt-oss:120b"]),
    C(id="ibm-granite/granite-4.0-h-small", kind="chat", publisher="IBM", ollama=["granite4:small-h"]),
    C(id="HuggingFaceTB/SmolLM3-3B", kind="chat", publisher="Hugging Face", ollama=[]),
    C(id="utter-project/EuroLLM-9B-Instruct-2512", kind="chat", publisher="UTTER (EuroLLM consortium)", ollama=[]),
    C(id="OpenLLM-France/Luciole-8B-Instruct-1.1", kind="chat", publisher="OpenLLM-France", ollama=[]),
    # --- code ---------------------------------------------------------------- #
    C(id="Qwen/Qwen2.5-Coder-7B-Instruct", kind="code", publisher="Alibaba Qwen", ollama=["qwen2.5-coder:7b"]),
    C(id="Qwen/Qwen2.5-Coder-32B-Instruct", kind="code", publisher="Alibaba Qwen", ollama=["qwen2.5-coder:32b"]),
    C(id="Qwen/Qwen3-Coder-30B-A3B-Instruct", kind="code", publisher="Alibaba Qwen", ollama=["qwen3-coder:30b"]),
    C(id="Qwen/Qwen3-Coder-Next", kind="code", publisher="Alibaba Qwen", ollama=["qwen3-coder-next:latest", "qwen3-coder-next:80b"]),
    C(id="mistralai/Devstral-Small-2-24B-Instruct-2512", kind="code", publisher="Mistral AI", ollama=["devstral-small-2:24b"]),
    C(id="mistralai/Codestral-22B-v0.1", kind="code", publisher="Mistral AI", ollama=["codestral:22b"]),
    C(id="deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct", kind="code", publisher="DeepSeek", ollama=["deepseek-coder-v2:16b"]),
    # --- embedding ----------------------------------------------------------- #
    C(id="BAAI/bge-m3", kind="embedding", publisher="BAAI", ollama=["bge-m3:567m", "bge-m3:latest"]),
    C(id="Qwen/Qwen3-Embedding-0.6B", kind="embedding", publisher="Alibaba Qwen", ollama=["qwen3-embedding:0.6b"]),
    C(id="Qwen/Qwen3-Embedding-4B", kind="embedding", publisher="Alibaba Qwen", ollama=["qwen3-embedding:4b"]),
    C(id="Qwen/Qwen3-Embedding-8B", kind="embedding", publisher="Alibaba Qwen", ollama=["qwen3-embedding:8b"]),
    C(id="intfloat/multilingual-e5-large-instruct", kind="embedding", publisher="Microsoft (intfloat)", ollama=[]),
    C(id="nomic-ai/nomic-embed-text-v1.5", kind="embedding", publisher="Nomic AI", ollama=["nomic-embed-text:v1.5"]),
    C(id="nomic-ai/nomic-embed-code", kind="embedding", publisher="Nomic AI", ollama=[]),
    C(id="jinaai/jina-embeddings-v3", kind="embedding", publisher="Jina AI", ollama=[]),
    C(id="jinaai/jina-code-embeddings-1.5b", kind="embedding", publisher="Jina AI", ollama=[]),
    C(id="google/embeddinggemma-300m", kind="embedding", publisher="Google", ollama=["embeddinggemma:300m"]),
    C(id="Snowflake/snowflake-arctic-embed-l-v2.0", kind="embedding", publisher="Snowflake", ollama=["snowflake-arctic-embed2:568m"]),
    C(id="ibm-granite/granite-embedding-278m-multilingual", kind="embedding", publisher="IBM", ollama=["granite-embedding:278m"]),
    # --- reranker ------------------------------------------------------------ #
    C(id="BAAI/bge-reranker-v2-m3", kind="reranker", publisher="BAAI", ollama=[]),
    C(id="Qwen/Qwen3-Reranker-0.6B", kind="reranker", publisher="Alibaba Qwen", ollama=[]),
    C(id="Qwen/Qwen3-Reranker-4B", kind="reranker", publisher="Alibaba Qwen", ollama=[]),
    C(id="jinaai/jina-reranker-v2-base-multilingual", kind="reranker", publisher="Jina AI", ollama=[]),
    C(id="mixedbread-ai/mxbai-rerank-base-v2", kind="reranker", publisher="Mixedbread", ollama=[]),
    C(id="Alibaba-NLP/gte-multilingual-reranker-base", kind="reranker", publisher="Alibaba NLP", ollama=[]),
    # --- vlm: OCR, documents, ColPali/ColQwen -------------------------------- #
    C(id="vidore/colpali-v1.3", kind="vlm", publisher="ILLUIN / vidore", ollama=[]),
    C(id="vidore/colqwen2.5-v0.2", kind="vlm", publisher="ILLUIN / vidore", ollama=[]),
    C(id="Qwen/Qwen2.5-VL-7B-Instruct", kind="vlm", publisher="Alibaba Qwen", ollama=["qwen2.5vl:7b"]),
    C(id="Qwen/Qwen3-VL-8B-Instruct", kind="vlm", publisher="Alibaba Qwen", ollama=["qwen3-vl:8b"]),
    C(id="ibm-granite/granite-docling-258M", kind="vlm", publisher="IBM", ollama=[]),
    C(id="deepseek-ai/DeepSeek-OCR", kind="vlm", publisher="DeepSeek", ollama=["deepseek-ocr:3b", "deepseek-ocr:latest"]),
    C(id="PaddlePaddle/PaddleOCR-VL", kind="vlm", publisher="Baidu PaddlePaddle", ollama=[]),
    C(id="allenai/olmOCR-2-7B-1025", kind="vlm", publisher="Allen Institute for AI", ollama=[]),
    # --- asr ----------------------------------------------------------------- #
    C(id="openai/whisper-large-v3", kind="asr", publisher="OpenAI", ollama=[]),
    C(id="openai/whisper-large-v3-turbo", kind="asr", publisher="OpenAI", ollama=[]),
    C(id="nvidia/parakeet-tdt-0.6b-v3", kind="asr", publisher="NVIDIA", ollama=[]),
    C(id="mistralai/Voxtral-Mini-3B-2507", kind="asr", publisher="Mistral AI", ollama=[]),
    C(id="Qwen/Qwen3-ASR-1.7B", kind="asr", publisher="Alibaba Qwen", ollama=[]),
    C(id="kyutai/stt-1b-en_fr", kind="asr", publisher="Kyutai", ollama=[]),
]

# License classification (Hugging Face ``cardData.license`` identifiers, or
# ``license_name`` when the license is ``other``).
PERMISSIVE = {"apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause", "cc-by-4.0", "cc-by-sa-4.0",
              "cc0-1.0", "unlicense", "isc", "bsl-1.0", "mpl-2.0"}
NON_COMMERCIAL_PREFIXES = ("cc-by-nc", "mnpl", "mrl", "qwen-research", "deepseek-research")
RESTRICTED_PREFIXES = ("llama", "gemma", "openrail", "bigscience", "bigcode-openrail", "qwen",
                       "deepseek", "nvidia", "health-ai-developer-foundations", "creativeml", "apple")


def license_class(lic: str | None, name: str | None) -> tuple[str | None, str | None]:
    """Return (class, note). ``None`` when the license is unknown."""
    key = (name if lic == "other" and name else lic or "").lower()
    if not key:
        return None, None
    if key in PERMISSIVE:
        return "permissive", None
    if key.startswith(NON_COMMERCIAL_PREFIXES):
        return "non-commercial", None
    if key.startswith(RESTRICTED_PREFIXES):
        return "restricted", None
    return "restricted", f"license \"{key}\" not classified automatically: classified as restricted out of caution"


# --------------------------------------------------------------------------- #
# HTTP with on-disk cache
# --------------------------------------------------------------------------- #
class Fetcher:
    def __init__(self, cache_dir: Path, max_age_h: float, offline: bool = False):
        self.dir = cache_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_age = max_age_h * 3600
        self.offline = offline

    def _path(self, url: str) -> Path:
        return self.dir / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".json")

    def get(self, url: str) -> tuple[int, str]:
        """(HTTP status, body). Status 0 = network error. Result is cached."""
        p = self._path(url)
        if p.exists():
            rec = json.loads(p.read_text(encoding="utf-8"))
            if self.offline or time.time() - rec["t"] < self.max_age:
                return rec["status"], rec["body"]
        if self.offline:
            return 0, ""
        status, body = 0, ""
        for attempt in range(3):
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
            try:
                with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as r:
                    status, body = r.status, r.read().decode("utf-8", "replace")
                break
            except urllib.error.HTTPError as exc:
                status, body = exc.code, ""
                if exc.code != 429:
                    break
                time.sleep(5 * (attempt + 1))
            except (OSError, TimeoutError):
                status, body = 0, ""
                time.sleep(2)
        if status:  # network errors are not cached
            p.write_text(json.dumps({"url": url, "t": time.time(), "status": status, "body": body}),
                         encoding="utf-8")
        return status, body

    def json(self, url: str) -> tuple[int, Any]:
        status, body = self.get(url)
        if status == 200:
            try:
                return status, json.loads(body)
            except ValueError:
                return -1, None
        return status, None


# --------------------------------------------------------------------------- #
# Collection
# --------------------------------------------------------------------------- #
CFG_KEYS = {
    "context_length": ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length",
                       "max_sequence_length", "n_ctx"),
    "hidden_size": ("hidden_size", "d_model", "n_embd", "dim"),
    "num_layers": ("num_hidden_layers", "n_layers", "n_layer", "num_layers"),
    "num_attention_heads": ("num_attention_heads", "n_heads", "n_head"),
    "num_kv_heads": ("num_key_value_heads", "n_kv_heads", "num_kv_heads", "multi_query_group_num"),
    "head_dim": ("head_dim",),
    "num_experts": ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"),
    "num_experts_per_tok": ("num_experts_per_tok", "moe_topk", "num_experts_per_token", "top_k_experts"),
    "sliding_window": ("sliding_window",),
    "global_head_dim": ("global_head_dim",),
    "num_global_kv_heads": ("num_global_key_value_heads",),
    "qk_rope_head_dim": ("qk_rope_head_dim",),
}


def _pick(cfg: dict, keys: tuple[str, ...]) -> tuple[Any, str | None]:
    for k in keys:
        v = cfg.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return v, k
    return None, None


def config_facts(cfg: dict) -> dict[str, Any]:
    """Extract useful dimensions. Also looks inside ``text_config`` (VLMs, Gemma 3/4…)."""
    out: dict[str, Any] = {}
    scopes = [("", cfg)]
    for sub in ("text_config", "llm_config", "language_config", "thinker_config", "decoder"):
        if isinstance(cfg.get(sub), dict):
            scopes.append((sub + ".", cfg[sub]))
            if sub == "thinker_config" and isinstance(cfg[sub].get("text_config"), dict):
                scopes.append(("thinker_config.text_config.", cfg[sub]["text_config"]))
    for field, keys in CFG_KEYS.items():
        for prefix, scope in reversed(scopes):  # the text sub-model takes precedence
            v, k = _pick(scope, keys)
            if v is not None:
                out[field] = int(v)
                out[field + "_key"] = prefix + k
                break
    layer_types = None
    for _, scope in scopes:
        if isinstance(scope.get("layer_types"), list):
            layer_types = scope["layer_types"]
    if layer_types:
        counts: dict[str, int] = {}
        for t in layer_types:
            counts[str(t)] = counts.get(str(t), 0) + 1
        out["layer_types"] = counts
    for _, scope in scopes:
        for rk in ("rope_scaling", "rope_parameters"):
            rs = scope.get(rk)
            if isinstance(rs, dict) and rs.get("original_max_position_embeddings"):
                out["rope_original_context"] = int(rs["original_max_position_embeddings"])
        if scope.get("kv_lora_rank"):
            out["kv_lora_rank"] = int(scope["kv_lora_rank"])
        if scope.get("use_sliding_window") is False:
            out.pop("sliding_window", None)
        if scope.get("attention_k_eq_v") is True:
            out["attention_k_eq_v"] = True
    return out


def active_from_id(model_id: str) -> float | None:
    """Active parameters declared by the publisher in the repository name (``-A3B`` pattern)."""
    m = re.search(r"-A(\d+(?:\.\d+)?)B(?:-|$)", model_id.split("/")[-1])
    return float(m.group(1)) if m else None


def collect_engines(f: Fetcher) -> dict[str, Any]:
    # llama.cpp split its conversion script into a ``conversion/`` package:
    # concatenate the legacy script and every module of the package.
    _, convert = f.get(LLAMACPP_CONVERT)
    _, conv_listing = f.json(LLAMACPP_CONVERSION_DIR)
    for item in conv_listing or []:
        name = item.get("name", "") if isinstance(item, dict) else ""
        if name.endswith(".py"):
            _, src = f.get(LLAMACPP_RAW + name)
            convert += "\n" + src
    _, registry = f.get(VLLM_REGISTRY)
    _, listing = f.json(SGLANG_MODELS_DIR)
    sglang_files = [x["name"] for x in listing or [] if x.get("name", "").endswith(".py")]
    return {"llama.cpp": convert, "vllm": registry, "sglang_files": sglang_files}


def sglang_supports(f: Fetcher, files: list[str], arch: str, model_type: str | None) -> bool | None:
    if not files:
        return None
    stems = {model_type or ""}
    base = (model_type or "").split("_")[0]
    cand = [n for n in files if base and n.startswith(base)]
    for name in cand[:12]:
        status, src = f.get(SGLANG_RAW + name)
        if status == 200 and re.search(rf"\b{re.escape(arch)}\b", src) and "EntryClass" in src:
            return True
    del stems
    return False


def ollama_lookup(f: Fetcher, tags: list[str]) -> tuple[str | None, list[str], str | None]:
    """First candidate tag present in the Ollama library, with its displayed capabilities."""
    for tag in tags:
        name = tag.split(":")[0]
        status, html = f.get(OLLAMA + urllib.parse.quote(name) + "/tags")
        if status != 200:
            continue
        if f'/library/{tag}"' not in html and f"/library/{tag}'" not in html:
            continue
        _, page = f.get(OLLAMA + urllib.parse.quote(name))
        caps = sorted(set(re.findall(
            r'<span[^>]*text-indigo-600[^>]*>\s*(tools|thinking|vision|embedding|audio)\s*</span>', page)))
        return tag, caps, OLLAMA + name
    return None, [], None


# Derivatives that are not plain quantizations of the original model.
EXCLUDED_GGUF = re.compile(r"uncensor|abliterat|heretic|nsfw|roleplay|merge|distill", re.I)
VARIANT_WORDS = ("turbo", "mini", "lite", "tiny", "small", "large", "nano", "trimmed")
TRUSTED_QUANTIZERS = ("ggml-org", "unsloth", "bartowski", "lmstudio-community")


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _gguf_rank(repo: str, model_id: str) -> int:
    owner = repo.split("/")[0]
    if owner == model_id.split("/")[0]:
        return 0
    if owner in TRUSTED_QUANTIZERS:
        return 1 + TRUSTED_QUANTIZERS.index(owner)
    return 9


def collect_one(f: Fetcher, cand: dict, engines: dict) -> dict[str, Any]:
    mid = cand["id"]
    rec: dict[str, Any] = {"id": mid, "kind": cand["kind"], "publisher": cand["publisher"], "notes": []}
    notes = rec["notes"]
    q = "&".join(f"expand[]={x}" for x in ("cardData", "safetensors", "createdAt", "gated", "config",
                                             "pipeline_tag", "author", "tags", "library_name"))
    status, api = f.json(HF_API + mid + "?" + q)
    if status != 200 or not api:
        rec["error"] = f"Hugging Face API: status {status}"
        return rec
    rec["hf_author"] = api.get("author")
    rec["url"] = f"https://huggingface.co/{mid}"
    card = api.get("cardData") or {}
    lic = card.get("license")
    if isinstance(lic, list):
        lic = lic[0] if lic else None
    rec["license"] = lic
    if lic == "other":
        rec["license_name"] = card.get("license_name")
        link = card.get("license_link")
        if link and not link.startswith("http"):
            # link relative to the repository (e.g. "LICENSE"): make it absolute
            link = f"https://huggingface.co/{mid}/blob/main/{link.lstrip('./')}"
        rec["license_link"] = link
    if not lic:
        tag_lic = [t.split(":", 1)[1] for t in api.get("tags", []) if t.startswith("license:")]
        if tag_lic:
            rec["license"] = tag_lic[0]
            notes.append("license read from repository tags (cardData.license missing)")
        else:
            notes.append("license not declared in repository metadata")
    cls, cls_note = license_class(rec.get("license"), rec.get("license_name"))
    rec["license_class"] = cls
    if cls_note:
        notes.append(cls_note)
    rec["gated"] = bool(api.get("gated"))
    rec["hf_created_at"] = api.get("createdAt")
    rec["pipeline_tag"] = api.get("pipeline_tag")
    langs = card.get("language")
    if isinstance(langs, str):
        langs = [langs]
    if langs:
        rec["languages"] = [str(x) for x in langs]
    else:
        notes.append("languages not declared in the model card (cardData.language)")
    st = api.get("safetensors") or {}
    if st.get("total"):
        rec["params_total"] = int(st["total"])
        rec["safetensors_dtypes"] = sorted((st.get("parameters") or {}).keys())
    else:
        notes.append("parameter count missing (no safetensors metadata)")
    act = active_from_id(mid)
    if act:
        rec["params_active_b"] = act
        rec["params_active_source"] = "repository name (-A<n>B pattern)"
    cfg_api = api.get("config") or {}
    archs = cfg_api.get("architectures") or []
    rec["architecture"] = archs[0] if archs else None
    rec["model_type"] = cfg_api.get("model_type")
    tpl = ((cfg_api.get("tokenizer_config") or {}).get("chat_template"))
    if isinstance(tpl, list):
        tpl = " ".join(str(x.get("template", "")) for x in tpl if isinstance(x, dict))
    if cand["kind"] in ("chat", "code", "vlm") and isinstance(tpl, str) and re.search(r"\btools\b", tpl):
        # Only presence is asserted: a template without "tools" does not prove lack of support.
        rec["tool_calling"] = True
        rec["tool_calling_source"] = "chat_template (tokenizer_config) handles the tools variable"

    # config.json (or params.json for Mistral format)
    s, cfg = f.json(HF_RAW.format(id=mid, file="config.json"))
    src = "config.json"
    if s != 200 or not isinstance(cfg, dict):
        s2, cfg2 = f.json(HF_RAW.format(id=mid, file="params.json"))
        if s2 == 200 and isinstance(cfg2, dict):
            cfg, src = cfg2, "params.json"
        else:
            cfg = None
            s3, adapter = f.json(HF_RAW.format(id=mid, file="adapter_config.json"))
            if s3 == 200 and isinstance(adapter, dict) and adapter.get("base_model_name_or_path"):
                base = adapter["base_model_name_or_path"]
                rec["base_model"] = base
                rec.pop("tool_calling", None)
                rec.pop("tool_calling_source", None)
                notes.append(f"LoRA adapter (adapter_config.json) applied to {base}; used through the "
                             "colpali-engine library, not through a chat server")
                sb, bapi = f.json(HF_API + base + "?expand[]=safetensors")
                if sb == 200 and bapi and (bapi.get("safetensors") or {}).get("total"):
                    rec["base_model_params_total"] = int(bapi["safetensors"]["total"])
            else:
                notes.append(f"config.json not accessible (HTTP {s})"
                             + (": gated repository" if s in (401, 403) else ""))
    if isinstance(cfg, dict):
        facts = config_facts(cfg)
        rec["config_source"] = HF_RAW.format(id=mid, file=src)
        if not rec.get("architecture") and isinstance(cfg.get("architectures"), list) and cfg["architectures"]:
            rec["architecture"] = cfg["architectures"][0]
        rec["model_type"] = rec.get("model_type") or cfg.get("model_type")
        for k, v in facts.items():
            rec[k] = v
        if "context_length" in rec:
            rec["context_length_source"] = f"{src}:{rec.pop('context_length_key')}"
        for k in list(rec):
            if k.endswith("_key"):
                rec.pop(k)
        if cand["kind"] == "embedding" and rec.get("hidden_size"):
            rec["dimension"] = rec["hidden_size"]
            rec["dimension_source"] = f"{src}: hidden_size (native dimension, before any Matryoshka truncation)"
        if cand["kind"] in ("chat", "code") and not rec.get("context_length"):
            notes.append("longueur de contexte absente de la configuration")

    if rec.get("num_experts") and not rec.get("params_active_b"):
        notes.append("MoE: active parameter count missing from collected metadata "
                     "(see the model card)")
    if cand["kind"] == "embedding" and not rec.get("dimension"):
        notes.append("embedding dimension not collected")

    # derived GGUF repositories
    s, lst = f.json(HF_SEARCH + urllib.parse.urlencode(
        [("filter", f"base_model:quantized:{mid}"), ("filter", "gguf"), ("sort", "downloads"),
         ("direction", "-1"), ("limit", "20")]))
    short = _norm(mid.split("/")[-1])
    repos = [m["id"] for m in lst or [] if isinstance(m, dict) and not EXCLUDED_GGUF.search(m["id"])
             and "gguf" in m["id"].lower() and short in _norm(m["id"].split("/")[-1])
             and not any(w in m["id"].lower() and w not in mid.lower() for w in VARIANT_WORDS)]
    official = mid + "-GGUF"
    s, _ = f.json(HF_API + official)
    if s == 200 and official not in repos:
        repos.insert(0, official)
    rec["gguf_repos"] = sorted(repos, key=lambda r: (_gguf_rank(r, mid), repos.index(r)))[:4]

    if not rec.get("params_total") and not rec.get("base_model"):
        for repo in rec["gguf_repos"]:
            sg_, gapi = f.json(HF_API + repo + "?expand[]=gguf")
            g = (gapi or {}).get("gguf") or {}
            if sg_ == 200 and g.get("total"):
                rec["params_total"] = int(g["total"])
                rec["params_total_source"] = f"GGUF metadata of repository {repo} (Hugging Face API)"
                notes[:] = [n for n in notes if not n.startswith("parameter count missing")]
                break
    if cand["kind"] in ("chat", "code", "vlm", "embedding", "reranker") and not rec.get("context_length"):
        for repo in rec["gguf_repos"]:
            sg_, gapi = f.json(HF_API + repo + "?expand[]=gguf")
            g = (gapi or {}).get("gguf") or {}
            if sg_ == 200 and g.get("context_length"):
                rec["context_length"] = int(g["context_length"])
                rec["context_length_source"] = f"GGUF metadata of repository {repo} (Hugging Face API)"
                break

    # Ollama
    tag, caps, page = ollama_lookup(f, cand.get("ollama", []))
    if tag:
        rec["ollama_tag"] = tag
        rec["ollama_capabilities"] = caps
        rec["ollama_url"] = page
        if cand["kind"] in ("chat", "code", "vlm") and "tools" in caps and not rec.get("tool_calling"):
            rec["tool_calling"] = True
            rec["tool_calling_source"] = "\"tools\" capability displayed by the Ollama library"
    elif cand.get("ollama"):
        notes.append("candidate Ollama tags not found: " + ", ".join(cand["ollama"]))

    # engines
    eng, ev = [], []
    arch = rec.get("architecture")
    registered = bool(arch and engines.get("llama.cpp")
                      and re.search(rf'register\([^)]*"{re.escape(arch)}"', engines["llama.cpp"]))
    if arch == "WhisperForConditionalGeneration":
        notes.append("Whisper: registration in the llama.cpp converter covers the audio encoder of "
                     "multimodal models; standalone transcription belongs to whisper.cpp (not verified here)")
    elif registered:
        eng.append("llama.cpp")
        ev.append("llama.cpp: architecture registered in the HF→GGUF converter (conversion/)")
    elif rec["gguf_repos"]:
        notes.append("GGUF repositories published but architecture missing from the llama.cpp HF→GGUF "
                     "converter: llama.cpp compatibility not confirmed")
    if rec.get("ollama_tag"):
        eng.append("ollama")
        ev.append("Ollama: tag present in the library")
    if arch and engines.get("vllm") and f'"{arch}"' in engines["vllm"]:
        eng.append("vllm")
        ev.append("vLLM: architecture present in registry.py")
    if arch:
        sg = sglang_supports(f, engines.get("sglang_files", []), arch, rec.get("model_type"))
        if sg:
            eng.append("sglang")
            ev.append("SGLang: architecture class exported (EntryClass)")
    else:
        notes.append("unknown architecture: engine compatibility cannot be checked against registries")
    rec["engines"] = eng
    rec["engines_evidence"] = ev
    return rec


def collect(f: Fetcher, workers: int = 4) -> list[dict]:
    engines = collect_engines(f)
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(collect_one, f, c, engines) for c in CANDIDATES]
        return [fu.result() for fu in futs]


# --------------------------------------------------------------------------- #
# TOML rendering (minimal serializer: the stdlib can only read TOML)
# --------------------------------------------------------------------------- #
ORDER = ["id", "kind", "publisher", "hf_author", "url", "license", "license_name", "license_link",
         "license_class", "gated", "hf_created_at", "pipeline_tag", "params_total", "params_total_source", "params_active_b",
         "params_active_source", "safetensors_dtypes", "architecture", "model_type", "context_length",
         "context_length_source", "rope_original_context", "dimension", "dimension_source", "hidden_size",
         "num_layers", "num_attention_heads", "num_kv_heads", "head_dim", "num_experts",
         "num_experts_per_tok", "sliding_window", "global_head_dim", "num_global_kv_heads",
         "attention_k_eq_v", "kv_lora_rank", "qk_rope_head_dim", "layer_types", "config_source",
         "base_model", "base_model_params_total",
         "languages", "tool_calling", "tool_calling_source", "gguf_repos", "ollama_tag",
         "ollama_capabilities", "ollama_url", "engines", "engines_evidence", "verified_at", "notes"]


def _val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(_val(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{json.dumps(k)} = {_val(x)}" for k, x in v.items()) + " }"
    raise TypeError(type(v))


def render(records: list[dict], verified_at: str) -> str:
    lines = [
        "# Open model catalog — GENERATED by tools/research/models_survey.py, do not edit by hand.",
        "# Sources: Hugging Face API, repository config.json, Ollama library, llama.cpp/vLLM/SGLang registries.",
        "# Data that could not be found is absent; the reason is given in `notes`.",
        "# `hf_created_at` is the Hugging Face repository creation date, NOT a release date.",
        "",
        "schema_version = 1",
        f'verified_at = "{verified_at}"',
        "",
    ]
    for rec in sorted(records, key=lambda r: (KINDS.index(r["kind"]), r["id"].lower())):
        if rec.get("error"):
            continue
        rec = dict(rec, verified_at=verified_at)
        lines.append("[[model]]")
        for k in ORDER:
            v = rec.get(k)
            if v is None or v == [] or v == {}:
                if k in ("notes", "engines"):
                    lines.append(f"{k} = []")
                continue
            lines.append(f"{k} = {_val(v)}")
        lines.append("")
    return "\n".join(lines)


def check(records: list[dict], catalog: Path) -> int:
    data = tomllib.loads(catalog.read_text(encoding="utf-8"))
    have = {m["id"]: m for m in data.get("model", [])}
    fresh = {r["id"]: r for r in records if not r.get("error")}
    diffs = 0
    for mid in sorted(set(have) | set(fresh)):
        a, b = have.get(mid), fresh.get(mid)
        if a is None or b is None:
            print(f"{mid}: {'missing from TOML' if a is None else 'missing from collection'}")
            diffs += 1
            continue
        for k in ORDER:
            if k in ("verified_at",):
                continue
            va, vb = a.get(k), b.get(k)
            if vb in ([], {}):
                vb = None
            if va in ([], {}) and k != "notes":
                va = None
            if k in ("notes", "engines"):
                va, vb = va or [], vb or []
            if va != vb:
                print(f"{mid}: {k}: TOML={va!r} collected={vb!r}")
                diffs += 1
    print(f"{diffs} difference(s)")
    return 1 if diffs else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("action", choices=["collect", "render", "check", "all"])
    xdg = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    p.add_argument("--cache-dir", type=Path, default=xdg / "local-rag" / "models-survey")
    p.add_argument("--max-age", type=float, default=72.0, help="maximum cache age, in hours")
    p.add_argument("--verified-at", default=dt.date.today().isoformat())
    p.add_argument("--output", type=Path, default=CATALOG)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    offline = a.action in ("render", "check")
    f = Fetcher(a.cache_dir, a.max_age, offline=offline)
    records = collect(f, a.workers)
    errors = [r for r in records if r.get("error")]
    for r in errors:
        print(f"ERROR {r['id']}: {r['error']}", file=sys.stderr)
    if a.action == "check":
        return check(records, a.output)
    if a.action in ("render", "all"):
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(render(records, a.verified_at), encoding="utf-8")
        tomllib.loads(a.output.read_text(encoding="utf-8"))  # syntax check
        print(f"{len(records) - len(errors)} models written to {a.output}")
    else:
        print(f"{len(records) - len(errors)} models collected, {len(errors)} error(s); cache: {a.cache_dir}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
