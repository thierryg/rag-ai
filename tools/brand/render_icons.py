#!/usr/bin/env python3
"""Render the raster icons (PNG, ICO) and the web manifest from the SVG brand sources.

Sources:  src/local_rag/api/static/favicon.svg (16-48 px) and brand/mark.svg (>= 180 px).
Outputs:  src/local_rag/api/static/brand/icon-{16,32,48,180,192,512}.png, favicon.ico,
          site.webmanifest.  Rendering uses the local Chrome/Chromium in headless mode
          (no network); the ICO is assembled with Pillow if available, else ImageMagick.

    python3 tools/brand/render_icons.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "src" / "local_rag" / "api" / "static"
BRAND = STATIC / "brand"
SIZES = {16: "favicon.svg", 32: "favicon.svg", 48: "favicon.svg",
         180: "brand/mark.svg", 192: "brand/mark.svg", 512: "brand/mark.svg"}


def chrome() -> str:
    for name in ("google-chrome", "chromium", "chromium-browser"):
        if shutil.which(name):
            return name
    sys.exit("Chrome/Chromium not found")


def render(svg: Path, size: int, out: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "p.html"
        page.write_text(f'<html><body style="margin:0"><img src="{svg.as_uri()}" '
                        f'width="{size}" height="{size}"></body></html>', encoding="utf-8")
        subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        "--default-background-color=00000000", f"--window-size={size},{size}",
                        f"--screenshot={out}", page.as_uri()],
                       check=True, capture_output=True, timeout=60)


def main() -> int:
    BRAND.mkdir(exist_ok=True)
    pngs = {}
    for size, src in SIZES.items():
        out = BRAND / f"icon-{size}.png"
        render(STATIC / src, size, out)
        pngs[size] = out
        print(f"written: {out.relative_to(ROOT)}")
    ico = STATIC / "favicon.ico"
    try:
        from PIL import Image
        Image.open(pngs[48]).save(ico, sizes=[(16, 16), (32, 32), (48, 48)],
                                  append_images=[Image.open(pngs[16]), Image.open(pngs[32])])
    except ImportError:
        subprocess.run(["convert", str(pngs[16]), str(pngs[32]), str(pngs[48]), str(ico)], check=True)
    print(f"written: {ico.relative_to(ROOT)}")
    manifest = {"name": "local-rag", "short_name": "local-rag",
                "description": "Local, sovereign retrieval-augmented generation",
                "start_url": "/admin", "display": "standalone",
                "background_color": "#0f1216", "theme_color": "#1b3a8f",
                "icons": [{"src": "/static/favicon.svg", "sizes": "any", "type": "image/svg+xml"},
                          {"src": "/static/brand/icon-192.png", "sizes": "192x192", "type": "image/png"},
                          {"src": "/static/brand/icon-512.png", "sizes": "512x512", "type": "image/png"}]}
    (STATIC / "site.webmanifest").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("written: src/local_rag/api/static/site.webmanifest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
