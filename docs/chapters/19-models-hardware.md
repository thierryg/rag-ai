# Models and hardware sizing

This chapter answers a practical question: **which open-weight models can this machine serve, with which inference engine, and with how much memory?** It describes the model catalog shipped with the platform (`src/local_rag/data/models.toml`), the memory estimation used by `local-rag models`, and the hardware diagnostics of `local-rag doctor`.

Every factual value in the catalog (license, parameter count, context length, attention dimensions, GGUF repositories, Ollama tags, engine support) was **collected** on 2026-12-18 by the script `tools/research/models_survey.py`, from the public Hugging Face API, the `config.json` file of each repository, the [Ollama library](https://ollama.com/library) and the model registries of llama.cpp, vLLM and SGLang. Nothing was typed in from memory. Missing data stays missing, and a `notes` field explains why. The comparison tables in this chapter are **generated from the catalog**: regenerate them rather than editing them by hand.

Model releases move fast. Several repositories in the catalog were created in 2026, and some had been published only a few weeks before the verification date. Re-run the survey before any deployment decision:

```bash
python3 tools/research/models_survey.py all      # collect + write models.toml
python3 tools/research/models_survey.py check    # compare models.toml with the cache
```

## How the catalog is built

The survey script sends only anonymous requests, with a generic User-Agent and no token. It never downloads model weights: it reads JSON and HTML metadata only, and caches every response on disk so that a run is reproducible.

```mermaid
flowchart LR
    A["CANDIDATES list<br/>(repository ids, use category)"] --> B["Hugging Face API<br/>/api/models/id"]
    A --> C["config.json or params.json"]
    A --> D["HF search<br/>base_model:quantized + gguf"]
    A --> E["Ollama library<br/>/library/name/tags"]
    F["Engine registries<br/>llama.cpp, vLLM, SGLang"] --> G["Record per model"]
    B --> G
    C --> G
    D --> G
    E --> G
    G --> H["models.toml<br/>(generated)"]
    H --> I["local-rag models<br/>list, show, recommend"]
```
*Figure: data flow of the catalog survey; only the candidate list is curated by hand.*

*Table: origin of each catalog field.*

| Field | Source | Remark |
|---|---|---|
| `license`, `license_name` | `cardData.license` (HF API) | `other` is completed by `license_name` |
| `params_total` | `safetensors.total` (HF API) | GGUF metadata as a fallback, marked in `params_total_source` |
| `params_active_b` | repository name (`-A3B` pattern) | only when the publisher encodes it in the name |
| `hf_created_at` | `createdAt` (HF API) | repository creation date, **not** a release date |
| `context_length` | `max_position_embeddings` in `config.json` | source key stored in `context_length_source` |
| `num_layers`, `num_kv_heads`, `head_dim` | `config.json` (or `text_config`) | used by the KV cache estimate |
| `tool_calling` | chat template handles `tools`, or Ollama `tools` capability | only presence is asserted |
| `engines` | llama.cpp converter, vLLM `registry.py`, SGLang `EntryClass`, Ollama tag | evidence kept in `engines_evidence` |

Two limits of this approach matter. First, **gated repositories** (Meta Llama, `google/embeddinggemma-300m`, `utter-project/EuroLLM-9B-Instruct-2512`) refuse anonymous access to `config.json`, so their attention dimensions are missing and the KV cache cannot be estimated. Second, presence of an architecture in an engine registry proves that the engine knows the architecture, not that every feature (vision, audio, tool calling) works.

## Model families by use

A RAG platform uses up to four model families at the same time. Each has its own sizing rules.

- **Chat (generation) models** read the retrieved passages and write the cited answer. Their memory is dominated by the weights and by the KV cache, which grows with the context window. Agentic clients (Claude Code, Codex CLI, OpenCode) also need reliable **tool calling** (function calling).
- **Code models** are chat models tuned on source code; the same sizing rules apply. Agentic coding clients need long contexts and tool calling.
- **Embedding models** turn passages and queries into vectors for dense retrieval [@karpukhin2020; @reimers2019]. They are small encoders (or small decoders used as encoders); the dimension fixes the vector index size. Multilingual models matter for French corpora: BGE-M3 [@chen2024] and multilingual E5 [@wang2022] are designed for it. The MTEB benchmark [@muennighoff2022] compares them; its scores are not reproduced here.
- **Rerankers** (cross-encoders) rescore the top candidates of the first retrieval stage [@nogueira2019]. They are called on every query with tens of passages, so their latency matters more than their size.
- **Vision-language models (VLMs)** read scanned documents. ColPali [@faysse2024] and ColQwen [@colqwen2024] embed page images directly for late-interaction retrieval; OCR-oriented VLMs (Granite Docling, DeepSeek-OCR, PaddleOCR-VL, olmOCR) convert pages to text before indexing.
- **Speech recognition (ASR)** models such as Whisper [@radford2022] transcribe audio and video before indexing.

## Comparison tables

The tables below are generated from `models.toml`. "Tools" means that the chat template handles a `tools` variable or that the Ollama library displays the `tools` capability; a dash means "not attested", not "unsupported". "Params" is the safetensors element count reported by Hugging Face. For multimodal repositories, it includes the vision or audio encoder. Active parameters are given only when the repository name encodes them.

### Chat models

*Table: general-purpose chat models in the catalog (generated from `models.toml`, verified 2026-12-18).*

| Repository | License (class) | Params (active) | Context | Tools | Ollama tag |
|---|---|---|---|---|---|
| `google/gemma-4-12B-it` | apache-2.0 (permissive) | 12.0B | 262144 | yes | `gemma4:12b` |
| `google/gemma-4-26B-A4B-it` | apache-2.0 (permissive) | 25.8B (4B) | 262144 | yes | `gemma4:26b` |
| `google/gemma-4-31B-it` | apache-2.0 (permissive) | 31.3B | 262144 | yes | `gemma4:31b` |
| `HuggingFaceTB/SmolLM3-3B` | apache-2.0 (permissive) | 3.1B | 65536 | — | — |
| `ibm-granite/granite-4.0-h-small` | apache-2.0 (permissive) | 32.2B | 131072 | yes | `granite4:small-h` |
| `meta-llama/Llama-3.1-8B-Instruct` | llama3.1 (restricted) | 8.0B | 131072 | yes | `llama3.1:8b` |
| `meta-llama/Llama-3.3-70B-Instruct` | llama3.3 (restricted) | 70.6B | 131072 | yes | `llama3.3:70b` |
| `mistralai/Ministral-3-14B-Instruct-2512` | apache-2.0 (permissive) | 13.9B | 262144 | yes | `ministral-3:14b` |
| `mistralai/Ministral-3-8B-Instruct-2512` | apache-2.0 (permissive) | 8.9B | 262144 | yes | `ministral-3:8b` |
| `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | apache-2.0 (permissive) | 24.0B | 131072 | yes | `mistral-small3.2:24b` |
| `mistralai/Mistral-Small-4-119B-2603` | apache-2.0 (permissive) | 119.4B | 1048576 | — | — |
| `openai/gpt-oss-120b` | apache-2.0 (permissive) | 116.8B | 131072 | yes | `gpt-oss:120b` |
| `openai/gpt-oss-20b` | apache-2.0 (permissive) | 20.9B | 131072 | yes | `gpt-oss:20b` |
| `OpenLLM-France/Luciole-8B-Instruct-1.1` | apache-2.0 (permissive) | 8.1B | 131072 | — | — |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | apache-2.0 (permissive) | 30.5B (3B) | 262144 | yes | `qwen3:30b-a3b-instruct-2507-q4_K_M` |
| `Qwen/Qwen3-4B-Instruct-2507` | apache-2.0 (permissive) | 4.0B | 262144 | yes | `qwen3:4b-instruct` |
| `Qwen/Qwen3-8B` | apache-2.0 (permissive) | 8.2B | 40960 | yes | `qwen3:8b` |
| `Qwen/Qwen3.5-9B` | apache-2.0 (permissive) | 9.7B | 262144 | yes | `qwen3.5:9b` |
| `Qwen/Qwen3.6-27B` | apache-2.0 (permissive) | 27.8B | 262144 | yes | `qwen3.6:27b` |
| `Qwen/Qwen3.6-35B-A3B` | apache-2.0 (permissive) | 36.0B (3B) | 262144 | yes | `qwen3.6:35b-a3b` |
| `utter-project/EuroLLM-9B-Instruct-2512` | apache-2.0 (permissive) | 9.2B | 32768 | — | — |

### Code models

*Table: code models in the catalog (generated from `models.toml`, verified 2026-12-18).*

| Repository | License (class) | Params (active) | Context | Tools | Ollama tag |
|---|---|---|---|---|---|
| `deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct` | deepseek-license (restricted) | 15.7B | 163840 | — | `deepseek-coder-v2:16b` |
| `mistralai/Codestral-22B-v0.1` | mnpl (non-commercial) | 22.2B | 32768 | — | `codestral:22b` |
| `mistralai/Devstral-Small-2-24B-Instruct-2512` | apache-2.0 (permissive) | 24.0B | 393216 | yes | `devstral-small-2:24b` |
| `Qwen/Qwen2.5-Coder-32B-Instruct` | apache-2.0 (permissive) | 32.8B | 32768 | yes | `qwen2.5-coder:32b` |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | apache-2.0 (permissive) | 7.6B | 32768 | yes | `qwen2.5-coder:7b` |
| `Qwen/Qwen3-Coder-30B-A3B-Instruct` | apache-2.0 (permissive) | 30.5B (3B) | 262144 | yes | `qwen3-coder:30b` |
| `Qwen/Qwen3-Coder-Next` | apache-2.0 (permissive) | 79.7B | 262144 | yes | `qwen3-coder-next:latest` |

### Embedding models

*Table: embedding models in the catalog (generated from `models.toml`, verified 2026-12-18).*

| Repository | License (class) | Params | Dim. | Context | Ollama tag |
|---|---|---|---|---|---|
| `BAAI/bge-m3` | mit (permissive) | 567M | 1024 | 8194 | `bge-m3:567m` |
| `google/embeddinggemma-300m` | gemma (restricted) | 303M | — | 2048 | `embeddinggemma:300m` |
| `ibm-granite/granite-embedding-278m-multilingual` | apache-2.0 (permissive) | 278M | 768 | 514 | `granite-embedding:278m` |
| `intfloat/multilingual-e5-large-instruct` | mit (permissive) | 560M | 1024 | 514 | — |
| `jinaai/jina-code-embeddings-1.5b` | cc-by-nc-4.0 (non-commercial) | 1.5B | 1536 | 32768 | — |
| `jinaai/jina-embeddings-v3` | cc-by-nc-4.0 (non-commercial) | 572M | 1024 | 8194 | — |
| `nomic-ai/nomic-embed-code` | apache-2.0 (permissive) | 7.1B | 3584 | 32768 | — |
| `nomic-ai/nomic-embed-text-v1.5` | apache-2.0 (permissive) | 137M | 768 | 2048 | `nomic-embed-text:v1.5` |
| `Qwen/Qwen3-Embedding-0.6B` | apache-2.0 (permissive) | 596M | 1024 | 32768 | `qwen3-embedding:0.6b` |
| `Qwen/Qwen3-Embedding-4B` | apache-2.0 (permissive) | 4.0B | 2560 | 40960 | `qwen3-embedding:4b` |
| `Qwen/Qwen3-Embedding-8B` | apache-2.0 (permissive) | 7.6B | 4096 | 40960 | `qwen3-embedding:8b` |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | apache-2.0 (permissive) | 568M | 1024 | 8194 | `snowflake-arctic-embed2:568m` |

### Rerankers

*Table: rerankers in the catalog (generated from `models.toml`, verified 2026-12-18).*

| Repository | License (class) | Params (active) | Context | Tools | Ollama tag |
|---|---|---|---|---|---|
| `Alibaba-NLP/gte-multilingual-reranker-base` | apache-2.0 (permissive) | 306M | 8192 | — | — |
| `BAAI/bge-reranker-v2-m3` | apache-2.0 (permissive) | 568M | 8194 | — | — |
| `jinaai/jina-reranker-v2-base-multilingual` | cc-by-nc-4.0 (non-commercial) | 278M | 1026 | — | — |
| `mixedbread-ai/mxbai-rerank-base-v2` | apache-2.0 (permissive) | 494M | 32768 | — | — |
| `Qwen/Qwen3-Reranker-0.6B` | apache-2.0 (permissive) | 596M | 40960 | — | — |
| `Qwen/Qwen3-Reranker-4B` | apache-2.0 (permissive) | 4.0B | 40960 | — | — |

### Vision-language and document models

*Table: vision-language and document models in the catalog (generated from `models.toml`, verified 2026-12-18).*

| Repository | License (class) | Params (active) | Context | Tools | Ollama tag |
|---|---|---|---|---|---|
| `allenai/olmOCR-2-7B-1025` | apache-2.0 (permissive) | 8.3B | 128000 | — | — |
| `deepseek-ai/DeepSeek-OCR` | mit (permissive) | 3.3B | 8192 | — | `deepseek-ocr:3b` |
| `ibm-granite/granite-docling-258M` | apache-2.0 (permissive) | 258M | 8192 | — | — |
| `PaddlePaddle/PaddleOCR-VL` | apache-2.0 (permissive) | 959M | 131072 | — | — |
| `Qwen/Qwen2.5-VL-7B-Instruct` | apache-2.0 (permissive) | 8.3B | 128000 | — | `qwen2.5vl:7b` |
| `Qwen/Qwen3-VL-8B-Instruct` | apache-2.0 (permissive) | 8.8B | 262144 | yes | `qwen3-vl:8b` |
| `vidore/colpali-v1.3` | mit (permissive) | 2.9B (base) | — | — | — |
| `vidore/colqwen2.5-v0.2` | mit (permissive) | 3.8B (base) | — | — | — |

### Speech recognition models

*Table: speech recognition (ASR) models in the catalog (generated from `models.toml`, verified 2026-12-18).*

| Repository | License (class) | Params (active) | Context | Tools | Ollama tag |
|---|---|---|---|---|---|
| `kyutai/stt-1b-en_fr` | cc-by-4.0 (permissive) | 989M | — | — | — |
| `mistralai/Voxtral-Mini-3B-2507` | apache-2.0 (permissive) | 4.7B | 131072 | — | — |
| `nvidia/parakeet-tdt-0.6b-v3` | cc-by-4.0 (permissive) | 627M | — | — | — |
| `openai/whisper-large-v3` | apache-2.0 (permissive) | 1.5B | — | — | — |
| `openai/whisper-large-v3-turbo` | mit (permissive) | 809M | — | — | — |
| `Qwen/Qwen3-ASR-1.7B` | apache-2.0 (permissive) | 2.3B | 65536 | — | — |

## Licenses and their implications

"Open weights" does not mean "open source". The catalog classifies every license into three classes, computed from the license identifier declared on Hugging Face:

*Table: license classes used by the catalog.*

| Class | Meaning | Examples in the catalog |
|---|---|---|
| `permissive` | OSI-style license: commercial use, modification and redistribution allowed with attribution | `apache-2.0`, `mit`, `cc-by-4.0` |
| `restricted` | Commercial use allowed, but with an acceptable-use policy, naming obligations or user thresholds | `llama3.1`, `llama3.3`, `gemma`, `deepseek-license` |
| `non-commercial` | Research or personal use only | `cc-by-nc-4.0` (Jina), `mnpl` (Codestral) |

Practical consequences for a sovereign deployment:

1. **Read the license of the exact repository**, not of the family. In the catalog, `google/embeddinggemma-300m` declares the `gemma` license, while the Gemma 4 repositories declare `apache-2.0`. Within Mistral AI, `Codestral-22B-v0.1` uses the non-production license `mnpl`, while Devstral Small 2 and Ministral 3 use `apache-2.0`.
2. **Restricted licenses carry obligations** that legal teams must review: acceptable-use policies, attribution in the product name, or thresholds on monthly active users. The catalog does not interpret these clauses; it only flags the class.
3. **Non-commercial models are excluded from production** in an enterprise setting, even internally, unless a commercial license is obtained from the publisher. `local-rag models recommend --license-class permissive` filters them out.
4. **Gated repositories** (`gated = true`) require accepting the license on Hugging Face before downloading; `local-rag models pull` prints a reminder.
5. An unknown `other` license is classified `restricted` by default, and the reason is written to `notes`.

## Quantization

Quantization stores weights with fewer bits per weight (BPW), which reduces memory and increases generation speed on memory-bound hardware, at the cost of some quality.

*Table: quantization formats considered by the estimator.*

| Format | Engines | Bits per weight used | Source of the value |
|---|---|---|---|
| GGUF `Q4_K_M` | llama.cpp, Ollama | 4.8944 | llama.cpp measurement on Llama-3.1-8B |
| GGUF `Q5_K_M` | llama.cpp, Ollama | 5.7036 | same table |
| GGUF `Q8_0` | llama.cpp, Ollama | 8.5008 | same table |
| `BF16` / `F16` | all | 16 | native weights |
| `FP8` (E4M3) | vLLM, SGLang | 8 | one byte per weight, scales ignored |
| AWQ / GPTQ int4 | vLLM, SGLang | 4.16 | computed: 4 bits + (16-bit scale + 4-bit zero point) per group of 128 |

- **GGUF K-quants** (`Q4_K_M`, `Q5_K_M`, `Q6_K`) are the block-wise formats of llama.cpp. A "K-quant" mixes several block types inside one file: the `_M` (medium) variants keep some sensitive tensors at a higher precision, which is why `Q4_K_M` averages 4.89 bits per weight and not 4. The values above come from the table published in the [llama.cpp quantize README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md), measured on `meta-llama/Llama-3.1-8B`. The effective BPW of another model differs slightly, especially for small models whose embedding matrix is a large share of the weights.
- **GPTQ** ([arXiv:2210.17323](https://arxiv.org/abs/2210.17323)) is a one-shot post-training quantization that uses approximate second-order information to minimize the layer output error.
- **AWQ** ([arXiv:2306.00978](https://arxiv.org/abs/2306.00978)) protects the weight channels that matter most for activations by rescaling them before 4-bit quantization.
- **FP8** ([arXiv:2209.05433](https://arxiv.org/abs/2209.05433)) stores weights (and optionally activations) as 8-bit floating point; it is served by vLLM and SGLang, and several publishers ship official FP8 checkpoints (the catalog records `F8_E4M3` tensors in `safetensors_dtypes`, for example for Ministral 3).

Rule of thumb used by the recommender: `Q4_K_M` for chat and code models with llama.cpp or Ollama, `Q8_0` for embedding models and rerankers (they are small and more sensitive to precision), `BF16` with vLLM when the model fits, AWQ or GPTQ int4 otherwise.

## Memory estimation

`local-rag models` estimates the memory needed to serve a model. The result is always labeled **estimate**: it is a sizing aid, not a measurement.

```text
weights   = parameters × bits_per_weight / 8
KV cache  = Σ over attention layers of 2 × n_kv_heads × head_dim × effective_context × bytes_per_element
overhead  = 0.5 GiB + 10 % of weights       (compute buffers, CUDA context: assumption)
total     = weights + KV cache × concurrent_sequences + overhead
```

- The factor 2 counts keys and values. `bytes_per_element` is 2 for an `f16` cache, 8.5/8 for `q8_0` and 4.5/8 for `q4_0`.
- `head_dim` is read from `config.json`; when it is missing, it is `hidden_size / num_attention_heads`.
- **Sliding-window layers** (Gemma 4, gpt-oss) only keep `sliding_window` tokens: their effective context is `min(context, window)`.
- **Linear-attention or Mamba layers** (Qwen3.5, Qwen3.6, Granite 4.0-H) keep a constant-size state instead of a KV cache; the estimator ignores them and the overhead covers the state.
- **Multi-head latent attention** (MLA, `kv_lora_rank` in DeepSeek-Coder-V2-Lite and Mistral Small 4) caches one compressed latent vector per layer: `(kv_lora_rank + qk_rope_head_dim)` elements per token, without the factor 2.
- Each concurrent sequence needs its own KV cache. Ollama, for example, multiplies the context by its number of parallel slots.

### Verification of the KV formula

The formula was checked against the llama.cpp runtime embedded in Ollama 0.6.2 on the development machine, with `qwen2.5:0.5b` (24 layers, 2 KV heads, head dimension 64, according to the GGUF metadata printed by the loader):

*Table: KV cache size computed by the formula and logged by llama.cpp inside Ollama.*

| Cache cells (`kv_size`) | Formula | llama.cpp log |
|---|---|---|
| 8,192 | 2 × 24 × 2 × 64 × 8,192 × 2 B = 96 MiB | `KV buffer size = 96.00 MiB` |
| 32,768 | 2 × 24 × 2 × 64 × 32,768 × 2 B = 384 MiB | `KV self size = 384.00 MiB` |

The same logs show why the overhead is an assumption: the CUDA compute buffer was 298.5 MiB at 8,192 cells and 967 MiB at 32,768 cells for this 0.5B model. Compute buffers grow with the context and the vocabulary size, not only with the weights.

### Worked example: Qwen3-8B in Q4_K_M with an 8,192-token context

Values from the catalog: `params_total = 8,190,735,360`, `num_layers = 36`, `num_kv_heads = 8`, `head_dim = 128`.

```text
weights  = 8,190,735,360 × 4.8944 / 8          = 5,011,091,893 B ≈ 4.67 GiB
KV cache = 2 × 36 × 8 × 128 × 8,192 × 2 B      = 1,207,959,552 B = 1.125 GiB
overhead = 0.5 GiB + 0.10 × 5,011,091,893 B   = 1,037,980,101 B ≈ 0.97 GiB
total                                          ≈ 6.76 GiB
```

`local-rag models show Qwen/Qwen3-8B` prints the same breakdown for `Q4_K_M`, `Q5_K_M`, `Q8_0` and `BF16`. The weights part is consistent with the llama.cpp table, which reports 4.58 GiB for the slightly smaller Llama-3.1-8B in `Q4_K_M`.

## Hardware profiles and recommendations

`local-rag models recommend` combines the detected hardware (or a synthetic profile) with the catalog. The memory budgets are:

- **VRAM budget**: 90 % of the VRAM of the largest discrete GPU;
- **RAM budget**: 80 % of (total RAM − 4 GiB reserved for the OS and the platform).

A model is placed **on GPU** when the estimate fits in the VRAM budget, in **hybrid** mode (partial CPU/GPU offload) when it fits in VRAM + RAM, and **on CPU** otherwise. Two heuristics, documented in the code, keep the result usable:

1. When most of the weights stay in RAM (CPU-only, or hybrid with less than half the model in VRAM), chat and code models with more than 10B *active* parameters are rejected: generation speed on CPU is bound by the bytes of weights read per token. MoE models with few active parameters (the `-A3B` repositories) remain acceptable.
2. In the same situation, embedding models and rerankers above 1B parameters are rejected, to keep indexing throughput acceptable.

Candidates are then ranked by placement (GPU first), attested tool calling (chat and code), license class (permissive first), and size (the largest model that fits, as a quality heuristic, not a measurement). Every recommendation prints its justification.

*Table: top recommendation per use for the three synthetic profiles (`--profile`), 8,192-token context, one user.*

| Profile | Engine | Chat | Code | Embedding | Rerank |
|---|---|---|---|---|---|
| `cpu16`: CPU, 16 GiB RAM | llama.cpp / Ollama | `Qwen/Qwen3.5-9B` Q4_K_M | `Qwen/Qwen2.5-Coder-7B-Instruct` Q4_K_M | `Qwen/Qwen3-Embedding-0.6B` Q8_0 | `Qwen/Qwen3-Reranker-0.6B` Q8_0 |
| `gpu8`: NVIDIA 8 GiB, 32 GiB RAM | llama.cpp / Ollama | `Qwen/Qwen3.5-9B` Q4_K_M | `Qwen/Qwen2.5-Coder-7B-Instruct` Q4_K_M | `Qwen/Qwen3-Embedding-4B` Q8_0 | `Qwen/Qwen3-Reranker-4B` Q8_0 |
| `gpu24`: NVIDIA 24 GiB, 64 GiB RAM | llama.cpp / Ollama | `ibm-granite/granite-4.0-h-small` Q4_K_M | `Qwen/Qwen3-Coder-30B-A3B-Instruct` Q4_K_M | `Qwen/Qwen3-Embedding-8B` Q8_0 | `Qwen/Qwen3-Reranker-4B` Q8_0 |

With `--users 8` on the `gpu24` profile, the engine switches to vLLM and the top chat recommendation becomes `Qwen/Qwen3.6-35B-A3B` in AWQ/GPTQ int4, because its BF16 weights (about 36B parameters) cannot fit in 24 GiB, while the int4 weights plus eight 8,192-token KV caches can.

These rankings depend on the catalog and on the heuristics above; they are a starting point for an evaluation on your own corpus (see the evaluation chapter), not a quality verdict.

## Inference engines by profile

```mermaid
flowchart TD
    A["Hardware report<br/>(local-rag doctor)"] --> B{"NVIDIA GPU with 16 GiB or more<br/>and 2 or more concurrent users?"}
    B -- "yes" --> C["vLLM<br/>BF16, else AWQ or GPTQ int4<br/>model fully in VRAM"]
    B -- "no" --> D{"Discrete GPU?"}
    D -- "yes" --> E["llama.cpp or Ollama<br/>GGUF Q4_K_M<br/>partial offload allowed"]
    D -- "no" --> F["llama.cpp or Ollama on CPU<br/>GGUF Q4_K_M<br/>MoE with few active parameters"]
```
*Figure: engine selection rule implemented by `choose_engine()` in `src/local_rag/models.py`.*

*Table: inference engines and the profiles they suit.*

| Engine | Best profile | Strengths | Caveats |
|---|---|---|---|
| llama.cpp (`llama-server`) | CPU, small or mixed GPU, single user | GGUF quantization, CPU/GPU offload, `/v1/rerank` with `--reranking` | lower throughput under many concurrent users |
| Ollama | Workstation, single user | one-command model management, OpenAI-compatible API | default context can be small: set `OLLAMA_CONTEXT_LENGTH`; older versions lack `/v1/responses` and `/v1/messages` |
| vLLM | NVIDIA server, several users | PagedAttention and continuous batching [@kwon2023] | model and KV cache must fit in VRAM |
| SGLang | NVIDIA server, structured or multi-call workloads | RadixAttention prefix sharing [@zheng2023] | same VRAM constraint as vLLM |

Rerankers deserve a separate process: the contract of the platform reserves `127.0.0.1:9932` for `llama-server --reranking`, which exposes `/v1/rerank`; Ollama 0.6.2 did not expose `/v1/rerank` when probed (see below).

## The `doctor` command

`local-rag doctor` reports the hardware; `--probe-servers` also probes the local LLM servers on the known ports (Ollama 11434, llama-server 9931 and 8080, vLLM 8000, LM Studio 1234); `--json` produces a machine-readable report that `local-rag models recommend --hardware-json` can reuse. Colors are disabled when the output is not a terminal or when `NO_COLOR` is set.

Detection uses only standard tools and files: `/proc/cpuinfo` (model, cores, AVX2, AVX-512, AMX), `/proc/meminfo`, `nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,compute_cap --format=csv,noheader,nounits`, `rocm-smi --json` or `/sys/class/drm` for AMD and Intel GPUs, `lspci -mm` as a fallback, and the free space of the data directory.

The server probe sends **deliberately invalid** JSON bodies (wrong field types) to `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/embeddings` and `/v1/rerank`. A server that knows the route answers 400 or 422 without loading a model; an unknown route answers 404 or 405. No generation is started. The usable clients follow from the protocols listed in the CLI clients chapter: Claude Code needs `/v1/messages`, Codex CLI needs `/v1/responses`, the other clients need `/v1/chat/completions`.

Output on the development machine (2026-12-18), with Ollama 0.6.2 (home directory anonymized, some client lines elided):

```text
Hardware
  CPU     13th Gen Intel(R) Core(TM) i7-1360P — 12 cores / 16 threads (x86_64); instruction sets: AVX2
  RAM     38.8 GiB total, 20.6 GiB available
  GPU     NVIDIA NVIDIA RTX A500 Laptop GPU — VRAM 4.0 GiB (used 1.5 GiB), driver 580.196.07, compute 8.6  [nvidia-smi]
  GPU     INTEL Intel Corporation Device a7a0 — driver i915  [/sys/class/drm/card1]
  Disk    21.5 GiB free of 464.3 GiB (/home/user/.local/share/local-rag)

Local LLM servers
  Ollama http://127.0.0.1:11434 version 0.6.2
    exposed models: nomic-embed-text:latest, qwen2.5:0.5b
    /v1/chat/completions   ✔ present HTTP 400
    /v1/responses          ✘ absent HTTP 404
    /v1/messages           ✘ absent HTTP 404
    /v1/embeddings         ✔ present HTTP 400
    /v1/rerank             ✘ absent HTTP 404
    usable clients:
      Claude Code            no  (/v1/messages)
      OpenAI Codex CLI       no  (/v1/responses)
      OpenCode               yes (/v1/chat/completions)
      ...
      local-rag reranker     no  (/v1/rerank)
```

This Ollama release predates the `/v1/responses` and `/v1/messages` endpoints, so neither Codex CLI nor Claude Code can use it; upgrading Ollama or switching to `llama-server` fixes it. With a 4 GiB GPU, `local-rag models recommend` keeps embeddings and rerankers on the GPU and places chat models in hybrid mode, favoring MoE models with 3B active parameters.

*Table: `local-rag models` subcommands.*

| Command | Purpose |
|---|---|
| `local-rag models list [--kind K] [--license-class C] [--fits]` | catalog table with a Q4_K_M (or Q8_0) estimate; `--fits` keeps what fits on the detected hardware |
| `local-rag models show <id>` | all catalog fields and the memory breakdown for four quantizations |
| `local-rag models recommend [--use U] [--users N] [--json]` | engine choice and top models with justification |
| `local-rag models pull <id> --engine ollama\|llama.cpp\|vllm` | **prints** the download or serve command; nothing is executed |

## Limits

- **Estimates, not measurements.** The overhead term is an assumption; compute buffers depend on context, batch size and vocabulary. Small models with a large vocabulary are underestimated (their embedding matrix is often kept at a higher precision than the rest of the GGUF file). Always validate with the engine's own logs.
- **Missing dimensions.** Gated repositories hide `config.json`; their KV cache is not estimated and the recommender then underestimates them.
- **Upper bounds.** Shared K/V layers (Gemma 4 `attention_k_eq_v`) are counted twice; the estimate is an upper bound.
- **Size is not quality.** Ranking by parameter count is a heuristic. Quality on French documents, citation faithfulness and tool-calling reliability must be measured on your own corpus.
- **Tool calling.** The catalog asserts tool calling only when the chat template or the Ollama library says so. Engines still need the right parser (for example `--jinja` for llama.cpp or `--tool-call-parser` for vLLM).
- **Freshness.** The catalog reflects the state of public repositories on 2026-12-18. Licenses, tags and engine support change; re-run the survey.
- **Throughput.** The recommender reasons about memory, not tokens per second. CPU instruction sets (AVX2, AVX-512, AMX) and memory bandwidth drive CPU speed but are only reported, not modeled.

## Sources

- Hugging Face Hub API: <https://huggingface.co/docs/hub/api>
- llama.cpp quantization README (bits per weight table): <https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md>
- Ollama model library: <https://ollama.com/library>
- vLLM supported models registry: <https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/registry.py>
- SGLang model implementations: <https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/models>
- GPTQ: <https://arxiv.org/abs/2210.17323>; AWQ: <https://arxiv.org/abs/2306.00978>; FP8 formats: <https://arxiv.org/abs/2209.05433>
