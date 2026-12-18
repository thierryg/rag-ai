#!/usr/bin/env python3
"""Extracts, validates, and renders to SVG the Mermaid diagrams in Markdown sources.

Uses mermaid-cli (``mmdc``) installed locally in ``.tools/`` and the system
Chrome/Chromium browser (no remote service: Kroki and online renderers are
excluded for data sovereignty).

Usage ::

    python3 tools/docs/mermaid.py check docs/chapters/04-*.md     # validates each block
    python3 tools/docs/mermaid.py render docs/chapters/*.md --out build/figures

Installing mermaid-cli (one time) ::

    cd .tools && PUPPETEER_SKIP_DOWNLOAD=1 npm install @mermaid-js/mermaid-cli
    echo '{"executablePath":"/usr/bin/google-chrome","args":["--no-sandbox"]}' > puppeteer.json
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / ".tools"
# htmlLabels=false at the root: labels as native SVG <text>. WeasyPrint does not render
# <foreignObject> (Mermaid's default HTML labels), which would leave the nodes empty.
MERMAID_CONFIG = ('{"theme":"neutral","htmlLabels":false,"flowchart":{"htmlLabels":false},'
                  '"themeVariables":{"fontFamily":"DejaVu Sans, sans-serif"}}')
CONFIG_TAG = hashlib.sha256(MERMAID_CONFIG.encode()).hexdigest()[:8]
BLOCK = re.compile(r"^```mermaid[ \t]*\n(.*?)^```[ \t]*$", re.S | re.M)


@dataclass(frozen=True)
class Diagram:
    source: Path
    line: int
    code: str

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.code.encode()).hexdigest()[:16]


def find_mmdc() -> list[str]:
    local = TOOLS / "node_modules" / ".bin" / "mmdc"
    exe = str(local) if local.exists() else shutil.which("mmdc")
    if not exe:
        raise SystemExit("mermaid-cli not found: see installation notes at the top of tools/docs/mermaid.py")
    cmd = [exe]
    cfg = TOOLS / "puppeteer.json"
    if cfg.exists():
        cmd += ["-p", str(cfg)]
    return cmd


def extract(path: Path) -> list[Diagram]:
    text = path.read_text(encoding="utf-8")
    return [Diagram(path, text.count("\n", 0, m.start()) + 1, m.group(1)) for m in BLOCK.finditer(text)]


def render(diagram: Diagram, out_dir: Path, mmdc: list[str], timeout: int = 90) -> tuple[Path | None, str]:
    """Renders a diagram to SVG; returns (path, error message)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    svg = out_dir / f"mermaid-{diagram.digest}-{CONFIG_TAG}.svg"
    if svg.exists() and svg.stat().st_size > 0:
        return svg, ""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "d.mmd"
        src.write_text(diagram.code, encoding="utf-8")
        cfg = Path(tmp) / "c.json"
        cfg.write_text(MERMAID_CONFIG, encoding="utf-8")
        try:
            r = subprocess.run([*mmdc, "-q", "-i", str(src), "-o", str(svg), "-c", str(cfg), "-b", "white"],
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, "timeout"
    if r.returncode != 0 or not svg.exists():
        msg = (r.stderr or r.stdout).strip().splitlines()
        err = next((m for m in msg if "Error" in m or "Parse" in m), msg[0] if msg else "unknown error")
        svg.unlink(missing_ok=True)
        return None, err[:300]
    if "<foreignObject" in svg.read_text(encoding="utf-8"):
        svg.unlink()
        return None, "HTML labels (foreignObject) are not rendered by WeasyPrint: simplify the diagram"
    return svg, ""


def run(paths: list[Path], out_dir: Path, jobs: int = 4) -> tuple[dict[str, Path], list[str]]:
    mmdc = find_mmdc()
    diagrams = [d for p in paths for d in extract(p)]
    done: dict[str, Path] = {}
    errors: list[str] = []
    with cf.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(render, d, out_dir, mmdc): d for d in diagrams}
        for fut in cf.as_completed(futures):
            d = futures[fut]
            svg, err = fut.result()
            if svg:
                done[d.digest] = svg
            else:
                errors.append(f"{d.source.relative_to(ROOT) if d.source.is_relative_to(ROOT) else d.source}"
                              f":{d.line}: {err}")
    return done, sorted(errors)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Validate / render Mermaid diagrams")
    p.add_argument("action", choices=("check", "render"))
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("-j", "--jobs", type=int, default=4)
    args = p.parse_args(argv)
    out = args.out or Path(tempfile.mkdtemp(prefix="mermaid-check-"))
    done, errors = run([f.resolve() for f in args.files], out, args.jobs)
    for e in errors:
        print(f"ERROR {e}", file=sys.stderr)
    print(f"{len(done)} diagram(s) rendered, {len(errors)} error(s)" + (f" → {out}" if args.out else ""))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
