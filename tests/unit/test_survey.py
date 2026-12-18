"""Unit tests for tools/research/survey.py (no network access).

Run: ``python3 -m unittest discover -s tests`` (pytest-compatible).
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("survey", ROOT / "tools" / "research" / "survey.py")
survey = importlib.util.module_from_spec(_spec)
sys.modules["survey"] = survey
_spec.loader.exec_module(survey)

ATOM = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>tag:github.com,2008:Repository/1/v1.2.3</id>
    <updated>2026-11-02T10:00:00Z</updated>
    <title>Release 1.2.3 - libre title</title>
  </entry>
  <entry>
    <id>tag:github.com,2008:Repository/1/v1.2.2</id>
    <updated>2026-10-01T10:00:00Z</updated>
    <title>v1.2.2</title>
  </entry>
</feed>"""

EMPTY_ATOM = b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'


def rec(**kw) -> survey.Record:
    base = dict(category="c", name="n", repo="o/r")
    base.update(kw)
    return survey.Record(**base)


class ParseAtomTest(unittest.TestCase):
    def test_first_entry_tag_comes_from_id_not_title(self):
        self.assertEqual(survey._parse_atom(ATOM), ("v1.2.3", "2026-11-02T10:00:00Z"))

    def test_empty_feed(self):
        self.assertIsNone(survey._parse_atom(EMPTY_ATOM))


class ActivityTest(unittest.TestCase):
    REF = dt.datetime(2026, 12, 18, tzinfo=dt.UTC)

    def test_archived_wins(self):
        self.assertEqual(survey.activity(rec(archived=True, pushed_at="2026-12-17T00:00:00Z"), self.REF),
                         "ARCHIVED")

    def test_thresholds(self):
        cases = {"2026-12-01T00:00:00Z": "active", "2026-06-01T00:00:00Z": "slowing",
                 "2024-01-01T00:00:00Z": "dormant"}
        for pushed, expected in cases.items():
            with self.subTest(pushed=pushed):
                self.assertEqual(survey.activity(rec(pushed_at=pushed), self.REF), expected)

    def test_most_recent_of_all_sources(self):
        r = rec(pushed_at="2024-01-01T00:00:00Z", pypi_date="2026-12-10T00:00:00.123Z")
        self.assertEqual(survey.activity(r, self.REF), "active")

    def test_unknown_when_no_data(self):
        self.assertEqual(survey.activity(rec(), self.REF), "unknown")


class FreshnessTest(unittest.TestCase):
    def test_missing_github_data_is_never_fresh(self):
        self.assertFalse(survey.is_fresh({"checked_at": survey.now_iso(), "stars": None}, 24))

    def test_recent_entry_is_fresh(self):
        self.assertTrue(survey.is_fresh({"checked_at": survey.now_iso(), "stars": 1}, 24))

    def test_max_age_zero_forces_refresh(self):
        self.assertFalse(survey.is_fresh({"checked_at": survey.now_iso(), "stars": 1}, 0))


class PersistenceAndRenderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.config = self.tmp / "projects.toml"
        self.config.write_text(
            '[[category]]\nid = "c"\ntitle = "Cat"\n'
            'projects = [{ name = "N", repo = "o/r", pypi = "p", note = "remark" }]\n',
            encoding="utf-8")

    def test_save_load_roundtrip_is_atomic_and_complete(self):
        data = self.tmp / "out" / "survey.json"
        survey.save(data, [rec(stars=5, errors=["x"])])
        self.assertFalse(data.with_suffix(".tmp").exists())
        loaded = survey.load_cache(data)
        self.assertEqual(loaded["o/r"]["stars"], 5)
        self.assertEqual(json.loads(data.read_text())["generator"], "tools/research/survey.py")

    def test_render_marks_missing_data_and_never_invents(self):
        out = self.tmp / "m.md"
        survey.render([rec(name="N", pypi="p", note="remark", errors=["github api: HTTP 404"])],
                      self.config, out)
        text = out.read_text(encoding="utf-8")
        self.assertIn("| N | [o/r](https://github.com/o/r) | n/a | n/a |", text)
        self.assertIn("remark — github api: HTTP 404", text)

    def test_render_flags_renamed_repository(self):
        out = self.tmp / "m.md"
        survey.render([rec(resolved_repo="new/r", stars=1234, license_spdx="NOASSERTION")],
                      self.config, out)
        text = out.read_text(encoding="utf-8")
        self.assertIn("[new/r](https://github.com/new/r) ↪", text)
        self.assertIn("1,234", text)
        self.assertIn("other (see repository)", text)


if __name__ == "__main__":
    unittest.main()
