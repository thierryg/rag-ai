#!/usr/bin/env python3
"""Automated verification of the status of open-source projects (phase 1).

For each project listed in ``projects.toml``, the script collects, from
official sources only:

* the GitHub REST API (``/repos/{owner}/{repo}``): description, SPDX license,
  stars, date of the last push, archiving, possible redirection;
* the GitHub release Atom feed (``releases.atom``, falling back to
  ``tags.atom``): latest published release or tag;
* the PyPI JSON API: latest published version and upload date.

No information is invented: a field that could not be obtained is ``null`` and
the cause is recorded in ``errors``. Each record carries its verification date
(``checked_at``).

The unauthenticated GitHub API is limited to 60 requests/hour. Setting
``GITHUB_TOKEN`` (or ``--token-file``) lifts this limit (5000/h). Results are
cached: an interrupted run resumes where it stopped.

Usage::

    python3 tools/research/survey.py                 # collect + render
    python3 tools/research/survey.py --wait          # wait for the rate limit to reset
    python3 tools/research/survey.py --render-only   # regenerate the Markdown from the cache
    python3 tools/research/survey.py --max-age 0     # force re-verification

Dependencies: Python >= 3.11 standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sys
import time
import tomllib
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("projects.toml")
DEFAULT_DATA = ROOT / "docs" / "research" / "data" / "survey.json"
DEFAULT_MARKDOWN = ROOT / "docs" / "research" / "SURVEY_MATRIX.md"

USER_AGENT = "local-rag-platform-survey/1.0"
HTTP_TIMEOUT = 30
ATOM_NS = {"a": "http://www.w3.org/2005/Atom"}

log = logging.getLogger("survey")


class RateLimited(Exception):
    """Raised when the GitHub API rejects the request because the quota is exceeded."""

    def __init__(self, reset_epoch: int) -> None:
        super().__init__(f"GitHub rate limit, reset at {reset_epoch}")
        self.reset_epoch = reset_epoch


@dataclass
class Record:
    category: str
    name: str
    repo: str
    pypi: str | None = None
    note: str | None = None
    resolved_repo: str | None = None
    description: str | None = None
    license_spdx: str | None = None
    stars: int | None = None
    forks: int | None = None
    language: str | None = None
    homepage: str | None = None
    archived: bool | None = None
    created_at: str | None = None
    pushed_at: str | None = None
    latest_release: str | None = None
    latest_release_date: str | None = None
    latest_release_source: str | None = None
    pypi_version: str | None = None
    pypi_date: str | None = None
    checked_at: str | None = None
    errors: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- HTTP


def _request(url: str, token: str | None = None, accept: str | None = None) -> tuple[bytes, Any]:
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    if token and url.startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        return resp.read(), resp.headers


def _get_with_retry(url: str, token: str | None = None, accept: str | None = None,
                    attempts: int = 3) -> tuple[bytes, Any]:
    """GET with exponential retry on transient errors (5xx, network)."""
    delay = 2.0
    for attempt in range(1, attempts + 1):
        try:
            return _request(url, token, accept)
        except urllib.error.HTTPError as exc:
            if exc.code == 403 or exc.code == 429:
                remaining = exc.headers.get("X-RateLimit-Remaining")
                if remaining == "0" or exc.code == 429:
                    reset = int(exc.headers.get("X-RateLimit-Reset", time.time() + 3600))
                    raise RateLimited(reset) from exc
            if exc.code < 500 or attempt == attempts:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == attempts:
                raise
        log.debug("retry %s in %.0fs", url, delay)
        time.sleep(delay)
        delay *= 2
    raise RuntimeError("unreachable")


# ---------------------------------------------------------------------- collectors


def fetch_github(rec: Record, token: str | None) -> None:
    body, _ = _get_with_retry(f"https://api.github.com/repos/{rec.repo}", token,
                              "application/vnd.github+json")
    data = json.loads(body)
    rec.resolved_repo = data.get("full_name")
    rec.description = data.get("description")
    lic = data.get("license") or {}
    rec.license_spdx = lic.get("spdx_id")
    rec.stars = data.get("stargazers_count")
    rec.forks = data.get("forks_count")
    rec.language = data.get("language")
    rec.homepage = data.get("homepage") or None
    rec.archived = data.get("archived")
    rec.created_at = data.get("created_at")
    rec.pushed_at = data.get("pushed_at")


def _parse_atom(body: bytes) -> tuple[str, str] | None:
    root = ET.fromstring(body)
    entry = root.find("a:entry", ATOM_NS)
    if entry is None:
        return None
    title = entry.findtext("a:title", default="", namespaces=ATOM_NS).strip()
    updated = entry.findtext("a:updated", default="", namespaces=ATOM_NS).strip()
    # A release title can be free text; the id contains the tag.
    ident = entry.findtext("a:id", default="", namespaces=ATOM_NS)
    tag = ident.rsplit("/", 1)[-1] if "/" in ident else title
    return (tag or title), updated


def fetch_release(rec: Record) -> None:
    repo = rec.resolved_repo or rec.repo
    for kind in ("releases", "tags"):
        body, _ = _get_with_retry(f"https://github.com/{repo}/{kind}.atom")
        parsed = _parse_atom(body)
        if parsed:
            rec.latest_release, rec.latest_release_date = parsed
            rec.latest_release_source = f"github-{kind}-feed"
            return
    rec.errors.append("no release or tag published")


def fetch_pypi(rec: Record) -> None:
    assert rec.pypi
    body, _ = _get_with_retry(f"https://pypi.org/pypi/{rec.pypi}/json")
    data = json.loads(body)
    version = data["info"]["version"]
    rec.pypi_version = version
    files = data.get("releases", {}).get(version) or data.get("urls") or []
    times = sorted(f["upload_time_iso_8601"] for f in files if f.get("upload_time_iso_8601"))
    rec.pypi_date = times[0] if times else None


# ------------------------------------------------------------------------- engine


def load_config(path: Path) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    with path.open("rb") as fh:
        cfg = tomllib.load(fh)
    return [(cat, cat["projects"]) for cat in cfg["category"]]


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {r["repo"]: r for r in data.get("records", [])}


def save(path: Path, records: list[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": now_iso(),
        "generator": "tools/research/survey.py",
        "records": [asdict(r) for r in records],
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)  # atomic write


def now_iso() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()


def is_fresh(cached: dict[str, Any] | None, max_age_h: float) -> bool:
    if not cached or not cached.get("checked_at") or cached.get("stars") is None:
        return False
    checked = dt.datetime.fromisoformat(cached["checked_at"])
    return (dt.datetime.now(dt.UTC) - checked).total_seconds() < max_age_h * 3600


def collect(args: argparse.Namespace, token: str | None) -> list[Record]:
    cache = load_cache(args.data)
    records: list[Record] = []
    categories = load_config(args.config)
    total = sum(len(p) for _, p in categories)
    done = 0
    for cat, projects in categories:
        for proj in projects:
            done += 1
            cached = cache.get(proj["repo"])
            if is_fresh(cached, args.max_age):
                cached.update(category=cat["id"], name=proj["name"],
                              pypi=proj.get("pypi"), note=proj.get("note"))
                records.append(Record(**cached))
                continue
            rec = Record(category=cat["id"], name=proj["name"], repo=proj["repo"],
                         pypi=proj.get("pypi"), note=proj.get("note"))
            log.info("[%d/%d] %s", done, total, rec.repo)
            while True:
                try:
                    fetch_github(rec, token)
                    break
                except RateLimited as rl:
                    wait = max(0, rl.reset_epoch - int(time.time())) + 5
                    if not args.wait:
                        log.warning("GitHub rate limit reached; rerun after %s or set "
                                    "GITHUB_TOKEN", dt.datetime.fromtimestamp(rl.reset_epoch))
                        save(args.data, records + _remaining_from_cache(cache, categories, done))
                        return records + _remaining_from_cache(cache, categories, done)
                    log.warning("GitHub rate limit: waiting %d s", wait)
                    save(args.data, records + _remaining_from_cache(cache, categories, done - 1))
                    time.sleep(wait)
                except urllib.error.HTTPError as exc:
                    rec.errors.append(f"github api: HTTP {exc.code}")
                    break
                except Exception as exc:  # noqa: BLE001 - error recorded, collection continues
                    rec.errors.append(f"github api: {exc}")
                    break
            for fn, label in ((fetch_release, "release feed"),
                              (fetch_pypi if rec.pypi else None, "pypi")):
                if fn is None:
                    continue
                try:
                    fn(rec)
                except Exception as exc:  # noqa: BLE001
                    rec.errors.append(f"{label}: {exc}")
            rec.checked_at = now_iso()
            records.append(rec)
            save(args.data, records + _remaining_from_cache(cache, categories, done))
    save(args.data, records)
    return records


def _remaining_from_cache(cache, categories, done) -> list[Record]:
    """Keep in the file the cached entries that have not been reprocessed yet."""
    out, i = [], 0
    for cat, projects in categories:
        for proj in projects:
            i += 1
            if i > done and proj["repo"] in cache:
                out.append(Record(**cache[proj["repo"]]))
    return out


# ------------------------------------------------------------------------- render


def activity(rec: Record, ref: dt.datetime) -> str:
    if rec.archived:
        return "ARCHIVED"
    dates = [d for d in (rec.pushed_at, rec.latest_release_date, rec.pypi_date) if d]
    if not dates:
        return "unknown"
    last = max(dt.datetime.fromisoformat(d.replace("Z", "+00:00")) for d in dates)
    days = (ref - last).days
    if days <= 90:
        return "active"
    if days <= 365:
        return "slowing"
    return "dormant"


def _d(value: str | None) -> str:
    return value[:10] if value else "n/a"


def render(records: list[Record], config: Path, out: Path) -> None:
    ref = dt.datetime.now(dt.UTC)
    by_cat: dict[str, list[Record]] = {}
    for r in records:
        by_cat.setdefault(r.category, []).append(r)
    lines = [
        "# Open-source project verification matrix",
        "",
        "> File **generated** by `tools/research/survey.py`; do not edit by hand.",
        f"> Generated: {now_iso()} (UTC). Sources: GitHub API, GitHub Atom feeds, PyPI API.",
        "",
        "*Activity* legend (last observed activity: push, release, or PyPI upload): "
        "**active** ≤ 90 days, **slowing** ≤ 365 days, **dormant** > 365 days, **ARCHIVED** = "
        "read-only repository. `n/a` = information not available or not yet verified. "
        "The GitHub release feed can include pre-releases; the PyPI column "
        "gives the latest stable version published on the index.",
        "",
    ]
    for cat, _ in load_config(config):
        recs = by_cat.get(cat["id"], [])
        if not recs:
            continue
        lines += [f"## {cat['title']}", "",
                  "| Project | Repository | License | ★ | Language | Latest release (date) "
                  "| PyPI (date) | Last push | Activity | Checked on |",
                  "|---|---|---|---:|---|---|---|---|---|---|"]
        for r in recs:
            repo = r.resolved_repo or r.repo
            moved = " ↪" if r.resolved_repo and r.resolved_repo.lower() != r.repo.lower() else ""
            rel = f"`{r.latest_release}` ({_d(r.latest_release_date)})" if r.latest_release else "n/a"
            pypi = f"`{r.pypi_version}` ({_d(r.pypi_date)})" if r.pypi_version else "—" if not r.pypi else "n/a"
            stars = f"{r.stars:,}" if r.stars is not None else "n/a"
            lic = r.license_spdx or "n/a"
            if lic == "NOASSERTION":
                lic = "other (see repository)"
            lines.append(
                f"| {r.name} | [{repo}](https://github.com/{repo}){moved} | {lic} | {stars} "
                f"| {r.language or 'n/a'} | {rel} | {pypi} | {_d(r.pushed_at)} "
                f"| {activity(r, ref)} | {_d(r.checked_at)} |")
        notes = [r for r in recs if r.note or r.errors]
        if notes:
            lines.append("")
            for r in notes:
                parts = [p for p in (r.note, "; ".join(r.errors) if r.errors else None) if p]
                lines.append(f"- **{r.name}**: {' — '.join(parts)}")
        lines.append("")
    lines += ["↪: the repository was renamed or transferred; the current name is shown.", ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    p.add_argument("--max-age", type=float, default=24.0,
                   help="maximum age (hours) of a cached entry before re-verification")
    p.add_argument("--wait", action="store_true", help="wait for the GitHub rate limit to reset")
    p.add_argument("--render-only", action="store_true",
                   help="regenerate the Markdown from the cached JSON, without network access")
    p.add_argument("--token-file", type=Path, help="file containing a GitHub token (read-only)")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if args.token_file:
        token = args.token_file.read_text(encoding="utf-8").strip()

    if args.render_only:
        records = [Record(**r) for r in load_cache(args.data).values()]
    else:
        records = collect(args, token)
    render(records, args.config, args.markdown)
    missing = sum(1 for r in records if r.stars is None)
    log.info("%d projects, %d without GitHub metadata; matrix: %s",
             len(records), missing, args.markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
