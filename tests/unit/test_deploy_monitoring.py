"""Consistency of deploy/monitoring with the metrics contract (CONTRACTS.md §5).

- every local_rag_* metric referenced by the dashboard and the rules exists in §5;
- the Grafana dashboard uses exactly the §5 metrics (all of them, nothing else);
- every alert has a runbook anchor that exists in docs/chapters/22-monitoring.md;
- the systemd units keep their hardening and contract paths.
"""

from __future__ import annotations

import json
import re
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MON = ROOT / "deploy" / "monitoring"
DASHBOARD = MON / "grafana" / "dashboards" / "local-rag.json"
RULES = MON / "rules" / "local-rag.rules.yml"
CHAPTER = ROOT / "docs" / "chapters" / "22-monitoring.md"

PROMQL_WORDS = {
    "sum", "min", "max", "avg", "count", "by", "without", "rate", "increase", "irate", "time",
    "histogram_quantile", "predict_linear", "and", "or", "unless", "on", "ignoring", "bool",
    "group_left", "group_right", "le", "abs", "clamp_min", "vector", "scalar", "offset",
}
HISTOGRAM_SUFFIXES = ("_bucket", "_sum", "_count")


def contract_metrics() -> dict[str, str]:
    """Metric name -> type, read from the §5 table of CONTRACTS.md (source of truth)."""
    text = (ROOT / "docs" / "architecture" / "CONTRACTS.md").read_text(encoding="utf-8")
    return dict(re.findall(r"^\| `(local_rag_[a-z_]+)` \| (\w+) \|", text, re.M))


def base_name(metric: str, types: dict[str, str]) -> str:
    for suffix in HISTOGRAM_SUFFIXES:
        stem = metric[: -len(suffix)]
        if metric.endswith(suffix) and types.get(stem) == "histogram":
            return stem
    return metric


def metric_names(expr: str) -> set[str]:
    """Metric identifiers of a PromQL expression (labels, strings and functions removed)."""
    expr = re.sub(r'"(?:[^"\\]|\\.)*"', "", expr)          # string literals
    expr = re.sub(r"\{[^}]*\}", "", expr)                  # label matchers
    expr = re.sub(r"\b(?:by|without|on|ignoring)\s*\([^)]*\)", "", expr)
    expr = re.sub(r"\[[^\]]*\]", "", expr)                 # range selectors
    words = set(re.findall(r"\b[a-zA-Z_:][a-zA-Z0-9_:]*\b", expr))
    return {w for w in words if w not in PROMQL_WORDS and not re.fullmatch(r"\d+[smhdwy]?", w)}


def pandoc_anchor(title: str) -> str:
    """Identifier pandoc gives a heading (auto_identifiers extension)."""
    s = re.sub(r"[^\w\s.-]", "", title.strip().lower())
    s = re.sub(r"\s+", "-", s)
    return s.lstrip("0123456789.-_") or "section"


class ContractTest(unittest.TestCase):
    def test_contract_parsed(self):
        self.assertEqual(len(contract_metrics()), 18)


class DashboardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dash = json.loads(DASHBOARD.read_text(encoding="utf-8"))
        self.types = contract_metrics()

    def exprs(self) -> list[str]:
        return [t["expr"] for p in self.dash["panels"] for t in p.get("targets", [])]

    def test_structure(self):
        self.assertEqual(self.dash["uid"], "local-rag-overview")
        ids = [p["id"] for p in self.dash["panels"]]
        self.assertEqual(len(ids), len(set(ids)))
        for p in self.dash["panels"]:
            if p["type"] != "row":
                self.assertEqual(p["datasource"]["uid"], "local-rag-prometheus", p["title"])

    def test_uses_exactly_contract_metrics(self):
        used: set[str] = set()
        for expr in self.exprs():
            names = metric_names(expr)
            self.assertTrue(names, expr)
            for name in names:
                base = base_name(name, self.types)
                self.assertIn(base, self.types, f"{name} is not in CONTRACTS.md §5 ({expr})")
                used.add(base)
        self.assertEqual(used, set(self.types), "every §5 metric is shown on the dashboard")

    def test_histograms_use_buckets(self):
        for expr in self.exprs():
            if "histogram_quantile" in expr:
                self.assertIn("_bucket", expr)


class RulesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.text = RULES.read_text(encoding="utf-8")
        self.types = contract_metrics()

    def test_local_rag_metrics_exist(self):
        for name in set(re.findall(r"\blocal_rag_[a-z_]+\b", self.text)):
            self.assertIn(base_name(name, self.types), self.types, name)

    def test_required_alerts(self):
        alerts = set(re.findall(r"^\s+- alert: (\w+)", self.text, re.M))
        for required in ("LocalRagLlmUnreachable", "LocalRagHighErrorRate", "LocalRagSearchLatencyHigh",
                         "LocalRagContextTruncationSuspected", "LocalRagAnswersWithoutSources",
                         "LocalRagIndexStale", "HostDiskAlmostFull", "GpuMemoryAlmostFull",
                         "GpuTemperatureHigh"):
            self.assertIn(required, alerts)
        self.assertIn("26 * 3600", self.text)

    def test_runbook_anchors_exist(self):
        anchors = re.findall(r"runbook: \"docs/chapters/22-monitoring\.md#([^\"]+)\"", self.text)
        self.assertTrue(anchors)
        if not CHAPTER.exists():
            self.skipTest("chapter 22 not written yet")
        headings = re.findall(r"^#{2,4} (.+)$", CHAPTER.read_text(encoding="utf-8"), re.M)
        known = {pandoc_anchor(unicodedata.normalize("NFC", h)) for h in headings}
        for a in set(anchors):
            self.assertIn(a, known, f"runbook anchor #{a} has no heading in chapter 22")


class UnitsTest(unittest.TestCase):
    HARDENING = ("NoNewPrivileges=yes", "ProtectSystem=strict", "PrivateTmp=yes", "ProtectHome=yes",
                 "CapabilityBoundingSet=", "RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6",
                 "SystemCallFilter=@system-service", "RestrictNamespaces=yes", "LockPersonality=yes",
                 "ProtectKernelTunables=yes", "ProtectKernelModules=yes", "ProtectKernelLogs=yes",
                 "ReadWritePaths=/var/lib/local-rag")

    def test_system_units(self):
        for name, ident in (("api", "local-rag-api"), ("mcp", "local-rag-mcp"), ("index", "local-rag-index"),
                            ("watch", "local-rag-watch")):
            text = (ROOT / "deploy" / "systemd" / "system" / f"local-rag-{name}.service").read_text()
            for line in self.HARDENING:
                self.assertIn(f"\n{line}\n", text, f"{name}: {line}")
            self.assertIn("EnvironmentFile=/etc/local-rag/secrets.env", text)
            self.assertIn(f"SyslogIdentifier={ident}", text)
            self.assertIn("User=local-rag", text)

    def test_watch_units(self):
        """local-rag-watch: sd_notify readiness, watchdog, no restart loop on config/ACL errors."""
        for kind, wanted in (("system", "multi-user.target"), ("user", "default.target")):
            text = (ROOT / "deploy" / "systemd" / kind / "local-rag-watch.service").read_text()
            for line in ("Type=notify", "NotifyAccess=main", "WatchdogSec=60", "Restart=on-failure",
                         "RestartPreventExitStatus=2 5", "SyslogIdentifier=local-rag-watch",
                         "MemoryDenyWriteExecute=yes", "SystemCallFilter=@system-service"):
                self.assertIn(f"\n{line}\n", text, f"{kind}: {line}")
            self.assertRegex(text, r"\nExecStart=\S+/\.venv/bin/local-rag watch\n")
            # [Install] must be the last section, after the hardening options.
            self.assertTrue(text.rstrip().endswith(f"[Install]\nWantedBy={wanted}"), kind)
            # /proc/sys must stay visible to read fs.inotify.max_user_watches.
            self.assertNotIn("\nProcSubset=pid", text, kind)

    def test_user_units_match_system_units(self):
        sysdir, userdir = ROOT / "deploy" / "systemd" / "system", ROOT / "deploy" / "systemd" / "user"
        self.assertEqual(sorted(p.name for p in sysdir.iterdir()), sorted(p.name for p in userdir.iterdir()))
        for p in userdir.iterdir():
            self.assertNotIn("User=", p.read_text(), p.name)


if __name__ == "__main__":
    unittest.main()
