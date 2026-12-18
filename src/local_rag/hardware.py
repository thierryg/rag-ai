"""Hardware diagnostics and local LLM server probe (``local-rag doctor``).

Usage ::

    local-rag doctor                    # CPU, RAM, GPU, disk
    local-rag doctor --probe-servers    # + local LLM servers and usable clients
    local-rag doctor --json             # JSON output (for scripts and ``models``)

Detection (standard library only, no privileges required):

* CPU: ``/proc/cpuinfo`` (model, physical and logical cores, AVX2, AVX-512, AMX);
* RAM: ``/proc/meminfo`` (``MemTotal``, ``MemAvailable``);
* NVIDIA GPU: ``nvidia-smi --query-gpu=…``;
* AMD GPU: ``rocm-smi --json``, otherwise ``/sys/class/drm/card*/device`` (amdgpu);
* Intel GPU: ``/sys/class/drm`` (vendor ID 0x8086);
* fallback: ``lspci -mm`` (VGA, 3D and Display controllers);
* disk: free space of the data directory.

The server probe sends **deliberately invalid** requests to each endpoint: a server
that knows the route answers 400/422 without loading a model, an unknown route answers
404/405. No generation is ever started.

Exit codes: 0 success, 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MIB = 1024 * 1024
GIB = 1024 * MIB

# --------------------------------------------------------------------------- #
# Structures
# --------------------------------------------------------------------------- #


@dataclass
class CPUInfo:
    model: str = "inconnu"
    logical_cpus: int = 0
    physical_cores: int = 0
    sockets: int = 0
    avx2: bool = False
    avx512: bool = False
    avx512_flags: list[str] = field(default_factory=list)
    amx: bool = False
    amx_flags: list[str] = field(default_factory=list)
    arch: str = ""


@dataclass
class MemInfo:
    total_bytes: int = 0
    available_bytes: int = 0
    swap_total_bytes: int = 0


@dataclass
class GPUInfo:
    vendor: str                       # nvidia, amd, intel, other
    name: str
    vram_total_bytes: int | None = None
    vram_used_bytes: int | None = None
    driver: str | None = None
    compute_capability: str | None = None
    source: str = ""


@dataclass
class DiskInfo:
    path: str
    total_bytes: int
    free_bytes: int


@dataclass
class HardwareReport:
    cpu: CPUInfo
    memory: MemInfo
    gpus: list[GPUInfo]
    disk: DiskInfo | None
    warnings: list[str] = field(default_factory=list)

    @property
    def nvidia_vram_bytes(self) -> int:
        return sum(g.vram_total_bytes or 0 for g in self.gpus if g.vendor == "nvidia")

    @property
    def best_gpu_vram_bytes(self) -> int:
        """VRAM of the largest known discrete GPU (NVIDIA or AMD)."""
        vals = [g.vram_total_bytes or 0 for g in self.gpus if g.vendor in ("nvidia", "amd")]
        return max(vals, default=0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HardwareReport":
        return cls(cpu=CPUInfo(**d.get("cpu", {})), memory=MemInfo(**d.get("memory", {})),
                   gpus=[GPUInfo(**g) for g in d.get("gpus", [])],
                   disk=DiskInfo(**d["disk"]) if d.get("disk") else None,
                   warnings=list(d.get("warnings", [])))


# --------------------------------------------------------------------------- #
# Parsers (pure functions, tested against fake outputs)
# --------------------------------------------------------------------------- #


def parse_cpuinfo(text: str) -> CPUInfo:
    info = CPUInfo()
    flags: set[str] = set()
    cores: set[tuple[str, str]] = set()
    sockets: set[str] = set()
    phys = core = None
    for line in text.splitlines() + [""]:
        if not line.strip():
            if phys is not None or core is not None:
                cores.add((phys or "0", core or str(len(cores))))
            phys = core = None
            continue
        key, _, val = line.partition(":")
        key, val = key.strip(), val.strip()
        if key == "processor":
            info.logical_cpus += 1
        elif key in ("model name", "Model", "cpu model") and info.model == "inconnu":
            info.model = re.sub(r"\s+", " ", val)
        elif key in ("flags", "Features") and not flags:
            flags = set(val.split())
        elif key == "physical id":
            phys = val
            sockets.add(val)
        elif key == "core id":
            core = val
    info.sockets = len(sockets) or (1 if info.logical_cpus else 0)
    info.physical_cores = len(cores) or info.logical_cpus
    info.avx2 = "avx2" in flags
    info.avx512_flags = sorted(f for f in flags if f.startswith("avx512"))
    info.avx512 = "avx512f" in flags
    info.amx_flags = sorted(f for f in flags if f.startswith("amx"))
    info.amx = bool(info.amx_flags)
    return info


def parse_meminfo(text: str) -> MemInfo:
    vals: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^(\w+):\s+(\d+)\s*(kB)?", line)
        if m:
            vals[m.group(1)] = int(m.group(2)) * (1024 if m.group(3) else 1)
    return MemInfo(total_bytes=vals.get("MemTotal", 0),
                   available_bytes=vals.get("MemAvailable", vals.get("MemFree", 0)),
                   swap_total_bytes=vals.get("SwapTotal", 0))


def parse_nvidia_smi(text: str) -> list[GPUInfo]:
    """Output of ``nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,compute_cap
    --format=csv,noheader,nounits`` (memory in MiB)."""
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5 or not parts[0]:
            continue

        def mib(v: str) -> int | None:
            try:
                return int(float(v)) * MIB
            except ValueError:
                return None  # "[N/A]" on some unified-memory GPUs
        gpus.append(GPUInfo(vendor="nvidia", name=parts[0], vram_total_bytes=mib(parts[1]),
                            vram_used_bytes=mib(parts[2]), driver=parts[3] or None,
                            compute_capability=parts[4] or None, source="nvidia-smi"))
    return gpus


def parse_rocm_smi(text: str) -> list[GPUInfo]:
    """Output of ``rocm-smi --showproductname --showmeminfo vram --showdriverversion --json``."""
    try:
        data = json.loads(text)
    except ValueError:
        return []
    driver = None
    if isinstance(data.get("system"), dict):
        driver = data["system"].get("Driver version")
    gpus = []
    for key, card in sorted(data.items()):
        if not key.startswith("card") or not isinstance(card, dict):
            continue
        name = card.get("Card Series") or card.get("Card series") or card.get("Card model") or key
        total = card.get("VRAM Total Memory (B)")
        used = card.get("VRAM Total Used Memory (B)")
        gpus.append(GPUInfo(vendor="amd", name=str(name),
                            vram_total_bytes=int(total) if str(total or "").isdigit() else None,
                            vram_used_bytes=int(used) if str(used or "").isdigit() else None,
                            driver=driver, source="rocm-smi"))
    return gpus


def parse_lspci(text: str) -> list[GPUInfo]:
    """Output of ``lspci -mm``: lines ``slot "class" "vendor" "device" …``."""
    gpus = []
    for line in text.splitlines():
        fields = re.findall(r'"([^"]*)"', line)
        if len(fields) < 3:
            continue
        cls, vendor, device = fields[0], fields[1], fields[2]
        if not re.search(r"VGA|3D|Display", cls):
            continue
        v = vendor.lower()
        # Careful: "ati" is a substring of "Corporation"; match whole words.
        kind = ("nvidia" if "nvidia" in v else "intel" if re.search(r"\bintel\b", v) else
                "amd" if re.search(r"\b(amd|ati|advanced micro devices)\b", v) else "other")
        gpus.append(GPUInfo(vendor=kind, name=f"{vendor} {device}".strip(), source="lspci"))
    return gpus


# --------------------------------------------------------------------------- #
# Actual detection
# --------------------------------------------------------------------------- #


def _read(path: str | Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _run(cmd: list[str], timeout: float = 10) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def _pci_name(vendor: str, device: str) -> str | None:
    """Human-readable name via ``lspci -mm -d vendor:device`` (if lspci is installed)."""
    out = _run(["lspci", "-mm", "-d", f"{vendor.removeprefix('0x')}:{device.removeprefix('0x')}"])
    if out:
        g = parse_lspci(out)
        if g:
            return g[0].name
    return None


def _drm_gpus(root: Path = Path("/sys/class/drm")) -> list[GPUInfo]:
    gpus = []
    for card in sorted(root.glob("card[0-9]*")):
        if "-" in card.name:      # connectors (card0-HDMI-A-1)
            continue
        dev = card / "device"
        vendor = _read(dev / "vendor").strip().lower()
        kind = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}.get(vendor)
        if not kind:
            continue
        total = _read(dev / "mem_info_vram_total").strip()
        used = _read(dev / "mem_info_vram_used").strip()
        driver = Path(os.path.realpath(dev / "driver")).name if (dev / "driver").exists() else None
        device = _read(dev / "device").strip()
        gpus.append(GPUInfo(vendor=kind, name=_pci_name(vendor, device) or f"{kind} {device}",
                            vram_total_bytes=int(total) if total.isdigit() else None,
                            vram_used_bytes=int(used) if used.isdigit() else None,
                            driver=driver, source=f"/sys/class/drm/{card.name}"))
    return gpus


def default_data_dir() -> Path:
    try:
        from .config import load_config  # noqa: PLC0415 — lazy import
        cfg = load_config()
        if cfg.get("paths", {}).get("data_dir"):
            return Path(cfg["paths"]["data_dir"]).expanduser()
    except Exception:  # noqa: BLE001 — invalid configuration: fall back to XDG
        pass
    if Path("/var/lib/local-rag").exists():
        return Path("/var/lib/local-rag")
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "local-rag"


def disk_info(path: Path) -> DiskInfo | None:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        du = shutil.disk_usage(p)
    except OSError:
        return None
    return DiskInfo(path=str(path), total_bytes=du.total, free_bytes=du.free)


def detect(data_dir: Path | None = None) -> HardwareReport:
    warnings: list[str] = []
    cpu = parse_cpuinfo(_read("/proc/cpuinfo"))
    cpu.arch = os.uname().machine
    mem = parse_meminfo(_read("/proc/meminfo"))
    gpus: list[GPUInfo] = []
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version,compute_cap",
                "--format=csv,noheader,nounits"])
    if out:
        gpus += parse_nvidia_smi(out)
    elif shutil.which("nvidia-smi"):
        warnings.append("nvidia-smi present but failing (driver not loaded?)")
    out = _run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--showdriverversion", "--json"])
    if out:
        gpus += parse_rocm_smi(out)
    known = {g.vendor for g in gpus}
    for g in _drm_gpus():
        if g.vendor not in known:
            gpus.append(g)
    if not gpus:
        out = _run(["lspci", "-mm"])
        if out:
            gpus += parse_lspci(out)
            if any(g.vendor == "nvidia" for g in gpus):
                warnings.append("NVIDIA GPU visible to lspci but nvidia-smi missing: proprietary driver "
                                "not installed, CUDA acceleration unavailable")
    return HardwareReport(cpu=cpu, memory=mem, gpus=gpus,
                          disk=disk_info(data_dir or default_data_dir()), warnings=warnings)


# --------------------------------------------------------------------------- #
# Local LLM server probe
# --------------------------------------------------------------------------- #

KNOWN_SERVERS = [
    ("Ollama", 11434),
    ("llama-server (llama.cpp)", 9931),
    ("llama-server (llama.cpp, legacy port)", 8080),
    ("vLLM", 8000),
    ("LM Studio", 1234),
]

ENDPOINTS = ["/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/embeddings", "/v1/rerank"]

# Clients and the protocol they require (see the "CLI clients" chapter).
CLIENT_REQUIREMENTS = [
    ("Claude Code", "/v1/messages"),
    ("OpenAI Codex CLI", "/v1/responses"),
    ("OpenCode", "/v1/chat/completions"),
    ("Qwen Code", "/v1/chat/completions"),
    ("Continue", "/v1/chat/completions"),
    ("Cline", "/v1/chat/completions"),
    ("Goose", "/v1/chat/completions"),
    ("Aider", "/v1/chat/completions"),
    ("local-rag ask / API", "/v1/chat/completions"),
    ("local-rag embeddings", "/v1/embeddings"),
    ("local-rag reranker", "/v1/rerank"),
]


def _http(method: str, url: str, body: dict | None = None, timeout: float = 3.0) -> tuple[int, str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json",
                                          "x-api-key": "local", "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(65536).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        with exc:
            try:
                return exc.code, exc.read(65536).decode("utf-8", "replace")
            except OSError:
                return exc.code, ""
    except (OSError, ValueError):
        return 0, ""


def classify_endpoint(status: int, body: str) -> bool | None:
    """True = route present, False = absent, None = undetermined (no answer)."""
    if status == 0:
        return None
    if status in (404, 405, 501):
        # An *application-level* 404 ("model not found") proves the route exists.
        low = body.lower()
        if status == 404 and "model" in low and "page not found" not in low and "not found" in low:
            return True
        return False
    return True


def _invalid_payload(model: str) -> dict[str, Any]:
    # Deliberately wrong types: the server rejects the request at validation time (400/422),
    # before loading any model or generating anything.
    return {"model": model, "messages": "x", "input": 5, "query": 5, "documents": 5, "max_tokens": 1}


def probe_server(host: str, port: int, label: str, timeout: float = 3.0) -> dict[str, Any] | None:
    base = f"http://{host}:{port}"
    status, body = _http("GET", base + "/v1/models", timeout=timeout)
    if status == 0:
        return None
    info: dict[str, Any] = {"label": label, "url": base, "models": [], "endpoints": {}, "version": None}
    try:
        info["models"] = [m.get("id") for m in json.loads(body).get("data", []) if isinstance(m, dict)]
    except (ValueError, AttributeError):
        pass
    for path in ("/api/version", "/version"):
        s, b = _http("GET", base + path, timeout=timeout)
        if s == 200:
            try:
                info["version"] = json.loads(b).get("version")
            except (ValueError, AttributeError):
                pass
            if info["version"]:
                info["engine"] = "ollama" if path == "/api/version" else "vllm"
                break
    model = info["models"][0] if info["models"] else "probe"
    for ep in ENDPOINTS:
        s, b = _http("POST", base + ep, _invalid_payload(model), timeout=timeout)
        info["endpoints"][ep] = {"status": s, "present": classify_endpoint(s, b)}
    return info


def usable_clients(endpoints: dict[str, dict]) -> list[dict[str, Any]]:
    return [{"client": c, "requires": ep, "usable": bool(endpoints.get(ep, {}).get("present"))}
            for c, ep in CLIENT_REQUIREMENTS]


def probe_servers(host: str = "127.0.0.1", timeout: float = 3.0) -> list[dict[str, Any]]:
    out = []
    for label, port in KNOWN_SERVERS:
        info = probe_server(host, port, label, timeout)
        if info:
            info["clients"] = usable_clients(info["endpoints"])
            out.append(info)
    return out


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


class Style:
    """ANSI colors; disabled when stdout is not a terminal or when NO_COLOR is set."""

    enabled = sys.stdout.isatty() and "NO_COLOR" not in os.environ

    @classmethod
    def c(cls, code: str, t: str) -> str:
        return f"\033[{code}m{t}\033[0m" if cls.enabled else t

    @classmethod
    def ok(cls, t: str) -> str: return cls.c("32", t)
    @classmethod
    def warn(cls, t: str) -> str: return cls.c("33", t)
    @classmethod
    def err(cls, t: str) -> str: return cls.c("31", t)
    @classmethod
    def bold(cls, t: str) -> str: return cls.c("1", t)
    @classmethod
    def dim(cls, t: str) -> str: return cls.c("2", t)


def gib(n: int | None) -> str:
    return "?" if n is None else f"{n / GIB:.1f} GiB"


def render_text(rep: HardwareReport, servers: list[dict] | None) -> str:
    L = [Style.bold("Hardware")]
    c = rep.cpu
    isa = [n for n, v in (("AVX2", c.avx2), ("AVX-512", c.avx512), ("AMX", c.amx)) if v]
    L.append(f"  CPU     {c.model} — {c.physical_cores} cores / {c.logical_cpus} threads"
             f" ({c.arch}); instruction sets: {', '.join(isa) or 'none of AVX2/AVX-512/AMX'}")
    if not c.avx2 and c.arch in ("x86_64", "amd64"):
        L.append("          " + Style.warn("AVX2 missing: CPU inference will be very slow"))
    L.append(f"  RAM     {gib(rep.memory.total_bytes)} total, {gib(rep.memory.available_bytes)} available")
    if not rep.gpus:
        L.append("  GPU     " + Style.warn("no GPU detected: CPU-only inference"))
    for g in rep.gpus:
        extra = []
        if g.vram_total_bytes is not None:
            extra.append(f"VRAM {gib(g.vram_total_bytes)}"
                         + (f" (used {gib(g.vram_used_bytes)})" if g.vram_used_bytes is not None else ""))
        if g.driver:
            extra.append(f"driver {g.driver}")
        if g.compute_capability:
            extra.append(f"compute {g.compute_capability}")
        L.append(f"  GPU     {Style.ok(g.vendor.upper())} {g.name}" + (" — " + ", ".join(extra) if extra else "")
                 + Style.dim(f"  [{g.source}]"))
    if rep.disk:
        L.append(f"  Disk    {gib(rep.disk.free_bytes)} free of {gib(rep.disk.total_bytes)} ({rep.disk.path})")
    for w in rep.warnings:
        L.append("  " + Style.warn("⚠ " + w))
    if servers is not None:
        L.append("")
        L.append(Style.bold("Local LLM servers"))
        if not servers:
            L.append("  " + Style.warn("no server listening on the known ports ")
                     + Style.dim("(" + ", ".join(str(p) for _, p in KNOWN_SERVERS) + ")"))
        for s in servers:
            ver = f" version {s['version']}" if s.get("version") else ""
            L.append(f"  {Style.bold(s['label'])} {s['url']}{ver}")
            L.append(f"    exposed models: {', '.join(s['models']) or Style.dim('none')}")
            for ep, r in s["endpoints"].items():
                mark = (Style.ok("✔ present") if r["present"] else Style.err("✘ absent") if r["present"] is False
                        else Style.warn("? undetermined"))
                L.append(f"    {ep:<22} {mark} {Style.dim('HTTP ' + str(r['status']))}")
            L.append("    usable clients:")
            for cl in s["clients"]:
                mark = Style.ok("yes") if cl["usable"] else Style.err("no")
                L.append(f"      {cl['client']:<22} {mark:<3} {Style.dim('(' + cl['requires'] + ')')}")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="local-rag doctor", description="Hardware diagnostics and local LLM servers")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.add_argument("--probe-servers", action="store_true", help="probe LLM servers on the known ports")
    p.add_argument("--host", default="127.0.0.1", help="host of the servers to probe (default: 127.0.0.1)")
    p.add_argument("--data-dir", type=Path, help="data directory whose free space is measured")
    p.add_argument("--timeout", type=float, default=3.0)
    args = p.parse_args(argv)
    rep = detect(args.data_dir)
    servers = probe_servers(args.host, args.timeout) if args.probe_servers else None
    if args.json:
        d = rep.to_dict()
        if servers is not None:
            d["servers"] = servers
        print(json.dumps(d, indent=2, ensure_ascii=False))
    else:
        print(render_text(rep, servers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
