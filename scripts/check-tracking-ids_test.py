#!/usr/bin/env python3
"""Tests for check-tracking-ids.py: one hit and one allowed case per pattern."""

import importlib.util
import pathlib
import sys
import unittest

sys.dont_write_bytecode = True
SPEC = importlib.util.spec_from_file_location(
    "check_tracking_ids", pathlib.Path(__file__).with_name("check-tracking-ids.py")
)
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)

CASES = [
    ("scenario ID", "# Covers AC-1-16.", "# Covers the spawn zone order."),
    ("test named after a scenario", "def test_ac1_16():", "def test_spawn_zones_follow_the_script():"),
    ("phase number", "# Added in phase 3.", "# Added in the second phase of the rollout."),
    ("design row number", "# See row 247.", "# Row 7 of the table is a header."),
    ("design section number", "# Per §5 of the design.", "# Per the section on routes."),
    ("issue or PR number", "# Fixes #354.", 'COLOUR = "#112233"  # see https://example.com/page#top, &#38;'),
    ("issue or PR reference", "# Interim (issue 3110).", "# The issue tracker is not read here."),
    ("issue or PR URL", "# https://github.com/o/r/issues/3236#issuecomment-1", "# https://example.com/issues/open"),
]


class CheckTrackingIDs(unittest.TestCase):
    def test_hit_and_allowed_case_for_each_pattern(self):
        for label, hit, allowed in CASES:
            with self.subTest(label=label):
                found = check.check_text("src/mapgen/x.py", hit)
                self.assertEqual(1, len(found), found)
                self.assertTrue(found[0].startswith("src/mapgen/x.py:1: " + label), found)
                self.assertEqual([], check.check_text("src/mapgen/x.py", allowed))

    def test_reports_every_hit_with_its_line(self):
        text = "ok\n# AC-1-01\nok\n# phase 2 and #123\n"
        found = check.check_text("a.py", text)
        self.assertEqual(
            ["a.py:2: scenario ID 'AC-1-01'", "a.py:4: phase number 'phase 2'", "a.py:4: issue or PR number '#123'"],
            found,
        )

    def test_exceptions_are_allowed(self):
        for path in [
            "scripts/acceptance-scoreboard.py",
            "docs/acceptance/phase-1.md",
            ".claude/agents/x.md",
            "CHANGELOG.md",
        ]:
            with self.subTest(path=path):
                self.assertEqual([], check.check_text(path, "AC-1-01 phase 2 row 123 §4 #456"))

    def test_other_paths_are_not_excepted(self):
        self.assertEqual(1, len(check.check_text("docs/user/x.md", "AC-1-01")))
        self.assertEqual(1, len(check.check_text("docs/user/README.md", "AC-1-01")))

    def test_every_exception_has_a_reason(self):
        for path, reason in check.EXCEPTIONS.items():
            self.assertTrue(reason.strip(), path)


if __name__ == "__main__":
    unittest.main()
