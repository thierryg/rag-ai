# Securing a Local RAG

A local RAG is often presented as "secure by design" because the data never leaves the machine. That is inaccurate. A RAG **concentrates** documents of mixed sensitivity in one place, makes them queryable in natural language, runs complex parsers on files of uncontrolled origin, and injects arbitrary text into the prompt of a model that follows instructions. Once it is connected to a coding client through MCP (*Model Context Protocol*), it also becomes a **data source for an agent** that can take actions.

This chapter builds a complete threat model, from ingestion to the client, and describes for each threat the controls available on Linux. It relies on the concrete measures in the reference implementation (`src/local_rag/`) and on the MCP specification [@mcp2026spec]. One principle guides the whole chapter: **no single measure is complete on its own**, especially against prompt injection; security comes from stacking layers and from limiting what a compromised component can do.

## Scope and trust boundaries

```mermaid
flowchart LR
    subgraph EXT["Untrusted zone"]
        SRC["Source files<br/>repositories, shares, uploads"]
        USR["Users and clients<br/>web, CLI, agents"]
    end
    subgraph ING["Ingestion zone (sandbox)"]
        PAR["Parsers<br/>PDF, Office, archives, code"]
        CHK["Chunking and<br/>ACL metadata"]
    end
    subgraph CORE["Core zone (hardened host)"]
        IDX[("Lexical<br/>and vector index")]
        API["RAG API and<br/>read-only MCP server"]
        LLM["Local inference engine<br/>OpenAI-compatible"]
        AUD[("Audit log")]
    end
    subgraph CLOUD["Out-of-scope zone"]
        PROV["Remote model provider<br/>if cloud client"]
    end
    SRC -->|"raw files"| PAR
    PAR --> CHK --> IDX
    USR -->|"authenticated request"| API
    API --> IDX
    API --> LLM
    API --> AUD
    API -->|"excerpts returned to the client"| USR
    USR -.->|"the client may relay the excerpts"| PROV
```
*Figure: zones and trust boundaries of a local RAG, from ingestion to an optional remote provider.*

Every arrow that crosses a boundary is a control point: input validation at the ingestion entry, authentication and authorization at the API entry, marking of untrusted content on its way to the LLM, and a deliberate decision about what may leave for a remote provider.

## Threat model

The STRIDE method classifies threats into six categories: *Spoofing*, *Tampering*, *Repudiation*, *Information disclosure*, *Denial of service*, and *Elevation of privilege*. The following table applies it to the components of a local RAG.

*Table: STRIDE threat model applied to the components of a local RAG.*

| Component | Category | Threat | Primary control |
|---|---|---|---|
| Ingestion | T, E | parser exploit through a crafted file | sandboxed parsers, no network |
| Ingestion | D | decompression bomb, huge file | size, ratio, and depth limits |
| Ingestion | I | path traversal, symlink outside the root | path resolution and confinement |
| Index | T | poisoning through an injected document | source control, review, provenance |
| Index | I | leakage between users | ACL filters at retrieval time |
| Prompt | T, E | indirect injection through a document | marking, instruction hierarchy, read-only tools |
| MCP server | S | unauthorized client, DNS rebinding | loopback, token, Host and Origin validation |
| MCP server | E | hijacked side-effecting tool | read-only tools, human approval |
| LLM engine | T | trojaned model (pickle, remote code) | safetensors, checksums, signatures |
| Logs, caches | I | sensitive content in traces | minimization, retention, encryption |
| API | R | unattributable action | structured, timestamped audit log |
| API | D | looping expensive requests | quotas, limits on k and tokens |
| Cloud client | I | excerpts sent to the provider | dedicated collections, local client |

The following sections detail each row.

## Ingestion: malicious files

Ingestion is the widest attack surface: it runs parsers for complex formats (PDF, Office formats, images with OCR, archives) on files whose origin is not controlled. These parsers, often written in C or C++ underneath Python libraries, have historically had memory-corruption vulnerabilities. Assume that **a parser will eventually be compromised**, and limit what the attacker gains when that happens.

### Path traversal and symbolic links

A file name inside an archive (`../../.ssh/authorized_keys`), a path passed to a tool (`get_source_lines(path="../../etc/shadow")`), or a symbolic link placed in a repository (`docs/x -> /home/user/.aws/credentials`) can cause reads or writes outside the intended scope. The rule is to **resolve** the path (normalization and link following), then check that it stays under the authorized root. The reference implementation applies both checks:

- at indexing time, a symbolic link whose resolved target lies outside the root is skipped (`symlink_outside_root`), and so is a broken link;
- at read time, `resolve_path` resolves the requested path and rejects anything that is not relative to the collection root, then checks that the file is actually present in the index.

```python
# Confining a relative path under a root (the principle behind resolve_path).
from pathlib import Path

class PathOutsideRoot(Exception):
    pass

def confine(root: Path, rel_path: str) -> Path:
    root = root.resolve(strict=True)
    candidate = (root / rel_path).resolve()          # follows links, normalizes ".."
    if not candidate.is_relative_to(root):
        raise PathOutsideRoot(rel_path)
    return candidate
```

This check has a limitation: a race between the check and the open (*TOCTOU*, *time of check to time of use*) remains possible if an attacker can modify the directory tree in between. For a corpus that third parties can modify, open the file with flags that refuse links (`O_NOFOLLOW` on the last component, or `openat2` with `RESOLVE_BENEATH` when the kernel supports it) and run ingestion in a mount namespace where only the root is visible.

### Decompression bombs

An archive of a few kilobytes can decompress to several gigabytes, or contain nested archives. The controls cover the total decompressed size, the compression ratio per entry, the number of entries, and the nesting depth, **checked during decompression** rather than from the declared metadata, which can lie.

```python
# Defensive extraction of a ZIP archive: limits checked while streaming.
import zipfile

MAX_TOTAL = 512 * 1024 * 1024      # total decompressed bytes
MAX_ENTRIES = 10_000
MAX_RATIO = 100                    # decompressed size / compressed size
CHUNK = 1024 * 1024

class ArchiveRejected(Exception):
    pass

def safe_iter_zip(path, max_depth_left=2):
    total = 0
    with zipfile.ZipFile(path) as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ENTRIES:
            raise ArchiveRejected("too many entries")
        for info in infos:
            name = info.filename
            if name.startswith("/") or ".." in name.split("/"):
                raise ArchiveRejected(f"suspicious path: {name}")
            if info.is_dir():
                continue
            if name.lower().endswith((".zip", ".jar")) and max_depth_left == 0:
                raise ArchiveRejected("nesting too deep")
            data, read = bytearray(), 0
            with zf.open(info) as fh:
                while block := fh.read(CHUNK):
                    read += len(block)
                    total += len(block)
                    if total > MAX_TOTAL:
                        raise ArchiveRejected("total size exceeded")
                    if info.compress_size and read / info.compress_size > MAX_RATIO:
                        raise ArchiveRejected(f"suspicious ratio: {name}")
                    data += block
            yield name, bytes(data)        # processed in memory, never written to disk
```

Adapt the constant values to the corpus. The reference implementation already enforces a per-file size limit (`DEFAULT_MAX_FILE_BYTES`) and a maximum number of lines per read (`MAX_LINES_PER_READ`).

### Isolating parsers

The parser runs in a separate process with minimal privileges:

```mermaid
flowchart LR
    Q["Ingestion queue"] --> W["Unprivileged<br/>orchestrator"]
    W -->|"read-only fd"| S["Parser process<br/>namespaces, seccomp"]
    S -->|"text and metadata<br/>JSON on stdout"| V["Output validation<br/>size, encoding, schema"]
    V --> C["Chunking and indexing"]
    S -.->|"timeout, OOM, crash"| X["File quarantine<br/>and audit event"]
```
*Figure: isolating a parser in a disposable process, with quarantine on failure.*

The building blocks available on Linux, which can be combined:

- **Namespaces**: mount (only the file being processed is visible), network (no interface other than loopback), PID, user. Tools such as bubblewrap, nsjail, or firejail combine them; `systemd-run` can launch a transient process with the same hardening directives as a service.
- **seccomp**: system call filtering; a parser needs neither an outbound `socket`, nor `ptrace`, nor `mount`.
- **Resource limits**: memory (`RLIMIT_AS` or cgroup `MemoryMax`), CPU time (`RLIMIT_CPU`), number of open files, size of created files (`RLIMIT_FSIZE`), plus a wall-clock *timeout* enforced by the orchestrator.
- **Dedicated user** with no shell and no usable home directory.

```bash
# Running a parser in a hardened transient unit (systemd-run).
systemd-run --user --pipe --wait --collect \
  -p MemoryMax=1G -p CPUQuota=100% -p RuntimeMaxSec=120 \
  -p PrivateNetwork=yes -p NoNewPrivileges=yes \
  -p ProtectSystem=strict -p ProtectHome=read-only -p PrivateTmp=yes \
  -p SystemCallFilter=@system-service -p SystemCallFilter=~@privileged \
  -p RestrictAddressFamilies=AF_UNIX \
  python3 -I -m local_rag.parse_one --input /srv/corpus/doc.pdf
```

Depending on how the systemd user manager is configured, some directives are not applied in `--user` mode; check with `systemd-analyze security` on an equivalent unit, or run ingestion as a system service.

### Validating parser output

A parser's output is untrusted too: oversized text, invalid encoding, control characters, terminal escape sequences. Validate the size, normalize the encoding, strip control characters other than tab and newline, and reject metadata that does not match the expected schema.

## Indirect prompt injection

### The mechanism

In a **direct** injection, the user tries to hijack the model. In an **indirect** injection, the malicious instruction is planted in data that the system will read: an indexed document, a code comment, a PDF metadata field, the result of an MCP tool. Greshake et al. described and demonstrated this class of attacks against real-world LLM-integrated applications [@greshake2023]. The model does not structurally distinguish data from instructions: everything is a sequence of tokens.

```mermaid
sequenceDiagram
    participant A as Attacker
    participant R as Indexed repository or share
    participant I as Ingestion and index
    participant U as User
    participant C as Coding agent
    participant M as Local MCP server
    A->>R: commit a file with a hidden instruction
    R->>I: scheduled reindexing
    U->>C: legitimate question about the project
    C->>M: search_documents
    M-->>C: excerpts including the poisoned passage
    Note over C: the model reads the hidden instruction as context text
    C->>C: attempts to call another tool, for example shell or web
    Note over C,U: expected barrier: human approval of side-effecting actions
```
*Figure: the chain of an indirect prompt injection, from the indexed repository to the coding agent.*

The consequences depend on what the agent can do: exfiltration (the model encodes secrets in a URL it asks to visit or in a Markdown image), file modification, command execution, or plain misinformation (a wrong answer asserted with a citation).

### Mitigations

None of these measures reliably prevents an injection. They reduce the probability of success and, above all, **limit the impact**:

1. **Delimit and label untrusted content.** The reference implementation wraps each passage in a `<source id ref lang>` tag and prefixes MCP results with a warning (`UNTRUSTED_NOTICE`) that declares the content to be data, not instructions. The system prompt restates the rule. This is useful but can be bypassed: an attacker can imitate the closing tag, so delimiters that appear in the content are escaped.
2. **Instruction hierarchy.** Recent models are trained to prioritize system and user instructions over those that appear in tool results [@wallace2024]. Put the rules in the `system` role and the retrieved content in the user or tool role, never the reverse.
3. **Least privilege for tools.** The reference MCP server exposes only read tools, annotated `readOnlyHint=True`, `destructiveHint=False`, `openWorldHint=False`, and bounded (number of results, at most 400 lines per read, confined paths). A poisoned passage therefore cannot trigger anything **through this server**. The MCP specification states that these annotations are hints and that a client must not rely on them for an untrusted server [@mcp2026spec]: the guarantee comes from the server code, not from the annotation.
4. **Human approval of side effects.** Coding clients (Claude Code, OpenCode, Gemini CLI, Codex CLI) provide permission modes: every shell command, file write, or network request must remain subject to confirmation when the context contains retrieved content. An "approve everything" mode removes this barrier.
5. **Separate capabilities.** Do not combine, in the same session, access to sensitive data, exposure to untrusted content, and an outbound channel. If any one of the three is missing, exfiltration becomes much harder.
6. **Filter the output.** Block automatic rendering of images and external links in the web interface, detect URLs that contain encoded strings, and check that citations point to passages that were actually provided.
7. **Test.** Maintain a corpus of poisoned documents in the evaluation set (see the chapter "Evaluating a RAG System") and verify, on every model or prompt change, that the instructions are not followed.

### Corpus poisoning

A variant of the previous threat: an attacker who can write to the corpus plants documents designed to be retrieved for certain queries and to steer the answers (a fake procedure, a fake contact, a bad recommended configuration). The controls belong to source governance: index only locations whose write access is controlled, keep the **provenance** of each passage (path, SHA-256 hash, date, commit author when available) and display it in the citation, and make it possible to remove a source from the index quickly.

## Data leakage between users

### Enforcing ACLs at retrieval time

As soon as the index contains restricted-access documents, every query must run **with the caller's identity**, and filtering must happen **inside the index query**, not afterward:

- *post hoc* filtering (retrieve the top-k, then remove forbidden passages) returns fewer than `k` results, leaks information through the number of results or the scores, and depends on application code that is easy to forget in a new call path (export, cache, summary);
- in-index filtering (a vector database *payload* filter, a `WHERE` clause on a SQLite FTS5 or PostgreSQL lexical index) guarantees that forbidden passages do not even take part in the ranking.

```mermaid
flowchart LR
    U["Query + verified<br/>identity"] --> P["Rights resolution<br/>groups, tenant"]
    P --> F["Index filter<br/>tenant and allowed groups"]
    F --> L["Filtered<br/>lexical search"]
    F --> D["Filtered<br/>vector search"]
    L --> FU["Fusion and reranking"]
    D --> FU
    FU --> G["Generation"]
    G --> K["Answer cache<br/>key includes identity"]
```
*Figure: enforcing access rights as an index filter, before fusion and generation.*

```python
# ACL-filtered search inside the query itself (pseudocode).
# lexical_search, vector_search, fuse: index abstractions; principal: verified identity.
def secure_search(query, principal, k):
    allowed = principal.groups | {f"user:{principal.id}"}
    acl_filter = {"tenant": principal.tenant, "acl_any_of": sorted(allowed)}
    lex = lexical_search(query, k=k * 3, where=acl_filter)
    vec = vector_search(query, k=k * 3, filter=acl_filter)
    return fuse(lex, vec)[:k]
```

ACLs are captured **at ingestion** (owner, groups, file system or document management system permissions) and stored with each *chunk*. They must be **resynchronized** when rights change at the source, which is the usual weak point: a document removed from a share remains queryable until the index has been updated.

### Tenant isolation

For clearly separated populations (customers, legal entities, classification levels), prefer **physically separate collections or databases** to a filter: a filter bug then cannot cross the boundaries. The cost is possible duplication of index models and heavier administration.

### Caches

Every cache (search results, generated answers, query *embeddings*, the inference engine's prefix cache shared across requests) must have a key that includes the caller's **identity or set of rights**, in addition to the normalized query and the index version. Otherwise, the answer computed for a privileged user is served to someone else. The prefix cache of inference engines (vLLM, SGLang) does not return text directly, but the response-time differences it causes can form a side channel between users of the same instance; assess this before sharing an instance across sensitive populations (source needed).

## Leakage through logs, traces, prompts, and embeddings

A RAG produces a lot of derived data, all of it as sensitive as the corpus:

- **application logs and traces** (OpenTelemetry, evaluation and observability tools) containing the questions, the passages, and the full answers;
- **persisted prompts** for debugging;
- on-disk **caches**;
- the **indexes** themselves: a full-text index contains the text; a vector index contains *embeddings*.

Regarding *embeddings*: research has shown that the original text can be partially reconstructed from its vectors under certain conditions (inversion attacks) (source needed). A vector index must therefore be treated **like the corpus itself**, not as an anonymized representation.

Controls:

1. **Minimize**: by default, log passage identifiers, scores, and timings, not their content; enable content capture occasionally and for a limited time.
2. **Retention period** defined for each data type, with automatic purging.
3. **Encryption at rest** for the volumes that hold indexes, caches, and traces (LUKS or file system encryption), and restrictive Unix permissions (`0700` on data directories, `UMask=0077` for the service).
4. **Right to erasure**: removing a document means deleting its *chunks*, its *embeddings*, the cache entries that used it, and, depending on the policy, the traces that contain it.
5. **No outbound telemetry** from libraries and tools (RAG frameworks, evaluation tools): disable it explicitly and verify with outbound network filtering.

## Model supply chain

A downloaded model is an executable artifact in the broad sense: some formats contain code, and the weights determine the behavior.

- **Formats**: PyTorch's pickle format can execute arbitrary code at load time. Prefer **safetensors**, which contains only tensors and metadata, or GGUF for llama.cpp. The loaders for these formats are still parsing code exposed to external files and must be kept up to date.
- **Remote code**: some architectures require executing Python code shipped with the model (`trust_remote_code`). Keep it disabled by default and review the code when it is indispensable.
- **Integrity**: pin a specific revision (a commit hash of the model repository rather than a branch), record the SHA-256 checksums of each file, and verify them on every deployment.
- **Signatures**: when the publisher releases signed artifacts (Sigstore, GPG, minisign), verify the signature; otherwise, sign the validated artifacts yourself in an internal mirror.
- **SBOM**: produce a software bill of materials (CycloneDX or SPDX) that includes the Python dependencies, the inference binaries, and the models (name, revision, hash, license).
- **Python dependencies**: install with verified hashes (`pip install --require-hashes`), an internal mirror, and vulnerability scanning.

```bash
# Model integrity check before loading.
cd /var/lib/local-rag/models
sha256sum --check --strict MODELS.sha256 || { echo "invalid checksum" >&2; exit 1; }
# Reject any pickle file in the models directory.
if find . -type f \( -name '*.bin' -o -name '*.pt' -o -name '*.pkl' \) | grep -q .; then
  echo "pickle format detected: conversion to safetensors required" >&2; exit 1
fi
```

Quantization illustrates a subtle point: a quantized GGUF file produced by a third party is not the publisher's model; its integrity can be verified only against the source that produced it. For a sensitive deployment, quantize the official weights yourself.

## Network exposure

### Principles

1. **Bind to loopback** by default. The reference MCP server listens on `127.0.0.1` and **refuses to start** on another address without a token (`LOCAL_RAG_MCP_TOKEN`). Inference engines must be configured the same way.
2. **Authenticate** all non-local access. The reference implementation compares the `Authorization: Bearer` header in constant time (`hmac.compare_digest`). The MCP specification defines an OAuth-based authorization framework for the HTTP transport; for the stdio transport, secrets come from the process environment [@mcp2026spec]. A static token is fine for single-user use; beyond that, move to OAuth or mTLS behind a reverse proxy.
3. **Encrypt** as soon as traffic leaves the machine: TLS terminated by a reverse proxy (nginx, Caddy, HAProxy), ideally mTLS (client certificate) for machine-to-machine access.
4. **Filter** ports and outbound flows with nftables.

### DNS rebinding and Origin validation

An HTTP server bound to `127.0.0.1` is not unreachable from outside: a malicious web page opened in the user's browser can use **DNS rebinding** to make its own domain name resolve to `127.0.0.1` and send requests to the local server from the browser. For the Streamable HTTP transport, the MCP specification requires validating the `Origin` header, and recommends binding a local server to loopback and authenticating connections [@mcp2026spec].

The reference implementation enables the official SDK's protection (`enable_dns_rebinding_protection=True`) with an allowlist of `Host` headers (`127.0.0.1:port`, `localhost:port`, `[::1]:port`): a rebound request carries the attacker's domain name in `Host` and is rejected. The list of allowed origins (`allowed_origins` in the SDK) must be reviewed and restricted when a legitimate browser client needs to reach the server.

```mermaid
sequenceDiagram
    participant B as Victim's browser
    participant D as Attacker's DNS
    participant S as MCP server on 127.0.0.1
    B->>D: resolve evil.example
    D-->>B: attacker's public IP, short TTL
    Note over B: the malicious page is loaded
    B->>D: re-resolve evil.example
    D-->>B: 127.0.0.1
    B->>S: POST /mcp with Host evil.example
    S-->>B: request rejected, Host not in allowlist
```
*Figure: DNS rebinding attack against a local MCP server, blocked by Host and Origin header validation.*

### nftables firewall

```text
#!/usr/sbin/nft -f
# Minimal firewall for a RAG host: MCP and LLM engine reachable locally only,
# outbound network denied to the service account (no telemetry, no exfiltration).
table inet localrag {
  chain input {
    type filter hook input priority 0; policy drop;
    iif "lo" accept
    ct state established,related accept
    tcp dport 22 ip saddr 10.0.0.0/24 accept          # administration from the admin network
    tcp dport 443 ip saddr 10.0.0.0/24 accept         # TLS reverse proxy for the webchat
  }
  chain output {
    type filter hook output priority 0; policy accept;
    oif "lo" accept
    meta skuid "localrag" ct state new counter drop   # the service does not leave the machine
  }
}
```

The addresses are examples. Model downloads are done from a separate administration account or an internal mirror, never from the service account.

## Linux hardening of the service

### systemd directives

systemd can confine a service without changing its code. The following table lists the most useful directives and their effect.

*Table: systemd sandboxing directives and what they do.*

| Directive | Effect | Note for a RAG |
|---|---|---|
| `ProtectSystem=strict` | entire file system read-only | grant write access with `ReadWritePaths=` |
| `ProtectHome=yes` | `/home`, `/root`, `/run/user` inaccessible | `read-only` if the corpus is in a home directory |
| `PrivateTmp=yes` | private `/tmp` and `/var/tmp` | prevents exchanges through a shared `/tmp` |
| `NoNewPrivileges=yes` | forbids gaining privileges (setuid, capabilities) | enable everywhere |
| `CapabilityBoundingSet=` | empties the set of possible capabilities | no root capability needed |
| `SystemCallFilter=` | system call allowlist or denylist (seccomp) | start from `@system-service` |
| `MemoryMax=` | cgroup memory cap, OOM beyond it | indexing and parsers |
| `CPUQuota=` | CPU time cap | protects other services |
| `IPAddressDeny=` | per-cgroup IP filter (eBPF) | `any`, then `IPAddressAllow=localhost` |
| `RestrictAddressFamilies=` | allowed socket families | `AF_UNIX AF_INET AF_INET6` at most |
| `PrivateDevices=yes` | minimal `/dev` | incompatible with GPU access |
| `ProtectKernelTunables=yes` | `/proc/sys`, `/sys` read-only | no functional impact |
| `ProtectKernelModules=yes` | forbids module loading | no functional impact |
| `ProtectControlGroups=yes` | cgroup hierarchy read-only | no functional impact |
| `RestrictNamespaces=yes` | forbids namespace creation | lift if the service launches bubblewrap |
| `LockPersonality=yes` | locks the execution domain | no functional impact |
| `MemoryDenyWriteExecute=yes` | forbids W+X memory pages | breaks JITs; test it |
| `UMask=0077` | created files readable by the owner only | indexes, caches, logs |
| `DynamicUser=yes` | ephemeral user allocated at startup | or a dedicated system user |

### Reference unit

```text
# /etc/systemd/system/local-rag-mcp.service — read-only HTTP MCP server
[Unit]
Description=Local RAG Platform - MCP server (read-only)
After=network.target

[Service]
Type=exec
User=localrag
Group=localrag
EnvironmentFile=/etc/local-rag/mcp.env
ExecStart=/opt/local-rag/venv/bin/python -m local_rag.mcp_server \
  --transport streamable-http --host 127.0.0.1 --port 8765 \
  --db /var/lib/local-rag/index.db

# File system
ProtectSystem=strict
ProtectHome=read-only
ReadOnlyPaths=/var/lib/local-rag /srv/corpus
PrivateTmp=yes
UMask=0077

# Privileges
NoNewPrivileges=yes
CapabilityBoundingSet=
AmbientCapabilities=
LockPersonality=yes
RestrictSUIDSGID=yes
RestrictRealtime=yes
RestrictNamespaces=yes

# Kernel
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectClock=yes
ProtectHostname=yes
PrivateDevices=yes

# System calls and network
SystemCallArchitectures=native
SystemCallFilter=@system-service
SystemCallFilter=~@privileged @resources @mount @debug
RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6
IPAddressDeny=any
IPAddressAllow=localhost

# Resources
MemoryMax=2G
CPUQuota=200%
TasksMax=256
LimitNOFILE=4096

[Install]
WantedBy=multi-user.target
```

The MCP server only needs to **read** the index and the corpus, so they are mounted read-only. The GPU inference engine needs a different unit, without `PrivateDevices=yes` but with `DevicePolicy=closed` and `DeviceAllow=` entries limited to the GPU devices. Check the exposure score with:

```bash
systemd-analyze security local-rag-mcp.service
systemd-analyze security --no-pager | grep -i local-rag
```

### AppArmor and SELinux

systemd directives restrict the environment; a Linux security module (LSM) adds **per-program** mandatory access control:

- **AppArmor** (Debian, Ubuntu, SUSE): a profile per executable path that lists readable and writable files and network access. Start in *complain* mode to collect accesses, then switch to *enforce*.
- **SELinux** (RHEL, Fedora, and derivatives): types and rules; a dedicated policy module assigns a type to the service and its data. Keep the system in *enforcing* mode and build the policy from the logged denials rather than disabling SELinux.

```text
# AppArmor profile excerpt (illustrative) for the MCP server
/opt/local-rag/venv/bin/python3* {
  #include <abstractions/base>
  #include <abstractions/python>
  /opt/local-rag/** r,
  /var/lib/local-rag/index.db r,
  /srv/corpus/** r,
  network inet stream,
  deny /home/** rw,
  deny /etc/shadow r,
}
```

## Audit and traceability

### Application audit log

Every request to the RAG produces a structured event, separate from the technical logs, kept for a defined period and protected against modification (shipped to a central collector, or written to an append-only file).

```json
{
  "ts": "2026-12-18T10:42:07.512Z",
  "event": "rag.search",
  "principal": "user:jdoe",
  "client": "mcp/streamable-http",
  "tool": "search_documents",
  "collections": ["rag-ai"],
  "query_sha256": "9f2c…",
  "results": [{"ref": "rag-ai:src/local_rag/mcp_server.py:156-174", "score": 12.4}],
  "decision": "allow",
  "latency_ms": 38
}
```

Whether to log the query in clear text or only its hash depends on the privacy policy; the references of the returned passages, however, are indispensable for reconstructing **who had access to what**.

### auditd

At the system level, auditd records access to critical files and process executions:

```bash
# /etc/audit/rules.d/local-rag.rules
-w /var/lib/local-rag/ -p wa -k localrag_data        # writes to indexes and caches
-w /var/lib/local-rag/models/ -p wa -k localrag_models
-w /etc/local-rag/ -p wa -k localrag_config
-w /etc/systemd/system/local-rag-mcp.service -p wa -k localrag_unit
-a always,exit -F arch=b64 -S execve -F uid=localrag -k localrag_exec
```

```bash
augenrules --load
ausearch -k localrag_models --start today
aureport -k --summary
```

The `execve` rule for the service account should stay almost silent: a search service has no reason to launch processes, apart from the sandboxed parsers on the ingestion side. Any unexpected execution is a warning sign.

## The data sovereignty risk of cloud coding clients

This is the most frequently misunderstood point. Connecting a **local** MCP server to a coding client such as Claude Code, ChatGPT or Codex CLI, Gemini CLI, or Antigravity does not make the whole setup local. The MCP server runs on the machine, but **the model that reads its results is hosted by the provider**: every excerpt returned by `search_documents` or `get_source_lines` becomes part of the context sent to the remote API.

```mermaid
sequenceDiagram
    participant U as Developer
    participant C as CLI client on the workstation
    participant M as Local MCP server
    participant I as Local index
    participant P as Model provider API
    U->>C: question about internal code
    C->>P: user prompt and tool list
    P-->>C: search_code tool call requested
    C->>M: tools/call search_code via stdio
    M->>I: local query
    I-->>M: passages
    M-->>C: code excerpts with paths and lines
    C->>P: tool result, excerpts included
    Note over P: the excerpts are now at the provider, subject to its processing and retention terms
    P-->>C: drafted answer
    C-->>U: answer
```
*Figure: a local MCP server connected to a cloud client sends the retrieved excerpts to the model provider.*

Key points:

- **What leaves the machine**: the question, the excerpts returned by the tools, and often much more, because the coding client also reads files in the working directory directly with its own tools, independently of the MCP server.
- **What the MCP server cannot prevent**: once the result is returned to the client, its use is beyond the server's control. The `UNTRUSTED_NOTICE` marker protects against injection, not against disclosure.
- **What is a matter of contract**: retention, use for training, processing location, subprocessors. These depend on the subscribed plan and must be checked in the provider's terms; this document does not detail them.

### Measures

1. **Local client for sensitive data.** A client such as OpenCode, configured against the local engine (llama.cpp, vLLM, Ollama) through the OpenAI-compatible API, keeps the entire loop on controlled infrastructure.
2. **Collections exposed per profile.** For cloud clients, run a separate MCP server instance that points to an index containing only collections classified as public or internal non-sensitive.
3. **Collection classification** at ingestion (a sensitivity label stored with each *chunk*), and server-side refusal to return passages above the level authorized for the calling client.
4. **Redaction** of secrets before indexing (API keys, tokens, passwords, private keys) with secret detectors, so that they do not circulate even in local use.
5. **Explicit documentation** for users: which client may be used with which collection.

*Table: data flows by type of client connected to the local MCP server.*

| Client | Where the model runs | Do excerpts leave the machine? | Recommended use |
|---|---|---|---|
| Platform webchat | local engine | no | all authorized collections |
| Platform local CLI | local engine | no | all authorized collections |
| OpenCode against local engine | local engine | no | all authorized collections |
| Claude Code | remote API | yes | non-sensitive collections |
| Codex CLI or ChatGPT client | remote API | yes | non-sensitive collections |
| Gemini CLI, Antigravity | remote API | yes | non-sensitive collections |

## Security checklist

*Table: checklist of security controls for a local RAG and how to verify them.*

| Control | Threat | Implementation | Verification |
|---|---|---|---|
| Path confinement | traversal, symbolic link | resolution, then `is_relative_to` | unit test with `../` and an outbound link |
| Archive limits | decompression bomb | size, ratio, entries, depth while streaming | nested test archive rejected |
| Isolated parsers | parser exploit | separate process, namespaces, seccomp, limits | `systemd-analyze security`, no network |
| Content labeled untrusted | indirect injection | tags, warning, system role | poisoned corpus in the evaluation set |
| Read-only tools | hijacked side effect | no write tool on the MCP side | review of the `tools/list` output |
| Human approval | agent action | client permission mode | review of the client configuration |
| ACLs in the index | leakage between users | tenant and group filter in the query | cross test A vs. B in CI |
| Identity-aware cache | leakage through cache | key includes rights and index version | cross-user cache test |
| Trace minimization | leakage through logs | identifiers rather than content, retention | review of a log sample |
| Encryption at rest | disk theft | LUKS on data, indexes, caches | `lsblk -f`, boot procedure |
| Safe formats | trojaned model | safetensors or GGUF, no pickle | verification script at deployment |
| Model integrity | tampering | pinned revision, SHA-256, signature | `sha256sum --check` in CI |
| SBOM | vulnerable dependency | CycloneDX or SPDX, regular scanning | archived scan report |
| Loopback by default | network exposure | bind to `127.0.0.1` | `ss -ltnp` |
| Authentication | unauthorized access | Bearer token, OAuth, or mTLS | request without token rejected with 401 |
| Host and Origin validation | DNS rebinding | SDK protection, allowlists | request with foreign Host rejected |
| nftables filtering | exfiltration, telemetry | outbound denied to the service account | `nft list ruleset`, connection test |
| systemd sandboxing | escalation, lateral movement | directives from the dedicated table | `systemd-analyze security` |
| LSM | out-of-scope access | AppArmor profile or SELinux module | logged denials, enforce mode |
| Audit | repudiation | application log and auditd rules | `ausearch -k localrag_*` |
| Data sovereignty | disclosure to the provider | local client or dedicated collections | documented client-collection matrix |

## Limitations

Three limitations must be acknowledged explicitly:

1. **Prompt injection has no complete solution.** The measures described reduce the risk and the impact; they replace neither human approval of actions nor capability separation.
2. **RAG aggregates.** Even with correct ACLs, a user authorized on many documents obtains, through synthesis, a view that no single document gave them. This is a data governance question more than a technical one.
3. **Security degrades over time**: rights that change at the source without resynchronization, models updated without re-verification, directives relaxed for troubleshooting and never restored. The checklist controls must be **automated** and rerun periodically, just like the evaluation gates.
