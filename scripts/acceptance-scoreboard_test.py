#!/usr/bin/env python3
"""Tests scripts/acceptance-scoreboard.py: the scoreboard it prints, against
fixture checklists, JUnit results and sources, and checks the real
checklists against the real test sources."""

import pathlib
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "acceptance-scoreboard.py"

CHECKLIST = """\
# Phase 1 acceptance checklist

**Models**

1. The reader lists every spawn zone.
   Tests: `tests/test_bsp.py::test_spawn_zones`
2. Two tests cover this one.
   Tests: `tests/test_bsp.py::test_spawn_zones`, `tests/test_nav.py::TestReader::test_counts[district]`
3. **(O)** The operator checks this in the game.
4. Nothing covers this yet.
   Tests:
5. A parametrized test without its parameter stands for every case.
   Tests: `tests/test_nav.py::test_round_trip`
"""

SOURCES = {
    "tests/test_bsp.py": "def test_spawn_zones():\n    pass\n",
    "tests/test_nav.py": textwrap.dedent("""\
        import pytest

        class TestReader:
            @pytest.mark.parametrize("name", ["district", "market"])
            def test_counts(self, name):
                pass

        @pytest.mark.parametrize("name", ["a", "b"])
        def test_round_trip(name):
            pass
        """),
}


def junit(*cases):
    """A JUnit XML document with (classname, name, outcome) test cases."""
    body = []
    for classname, name, outcome in cases:
        child = {
            "pass": "",
            "fail": "<failure message='x'/>",
            "skip": "<skipped message='x'/>",
            "live": "<skipped message='live test: set MAPGEN_LIVE_TESTS=1 to run it'/>",
        }[outcome]
        body.append(f'<testcase classname="{classname}" name="{name}">{child}</testcase>')
    return f'<?xml version="1.0"?><testsuites><testsuite name="pytest">{"".join(body)}</testsuite></testsuites>'


class Scoreboard(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(tempfile.mkdtemp())
        self.results = self.root / "results"
        self.results.mkdir()
        for path, text in SOURCES.items():
            self.write(path, text)
        self.write("docs/acceptance/phase-1.md", CHECKLIST)

    def write(self, path, text):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def run_scoreboard(self, *results, checklist="docs/acceptance/phase-1.md"):
        for index, text in enumerate(results):
            self.write(f"results/r{index}.xml", text)
        return subprocess.run(
            [
                sys.executable,
                "-I",
                str(SCRIPT),
                "--checklist",
                str(self.root / checklist),
                "--results",
                str(self.results),
                "--sources",
                str(self.root),
            ],
            capture_output=True,
            text=True,
        )

    def lines(self, completed):
        return dict(line.split("  ", 1) for line in completed.stdout.splitlines() if line.startswith("AC-"))

    def test_lists_every_scenario_with_nothing_run(self):
        completed = self.run_scoreboard()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            self.lines(completed),
            {
                "AC-1-01": "not run",
                "AC-1-02": "not run",
                "AC-1-03": "operator",
                "AC-1-04": "no test",
                "AC-1-05": "not run",
            },
        )
        self.assertIn("passing 0/4 (1 verified by the operator or by hand, not counted)", completed.stdout)

    def test_a_scenario_passes_when_all_its_tests_pass(self):
        completed = self.run_scoreboard(
            junit(
                ("tests.test_bsp", "test_spawn_zones", "pass"),
                ("tests.test_nav.TestReader", "test_counts[district]", "pass"),
                ("tests.test_nav.TestReader", "test_counts[market]", "fail"),
            )
        )
        self.assertEqual(self.lines(completed)["AC-1-01"], "pass")
        self.assertEqual(self.lines(completed)["AC-1-02"], "pass")
        self.assertIn("passing 2/4", completed.stdout)

    def test_one_failing_test_fails_the_scenario(self):
        completed = self.run_scoreboard(
            junit(
                ("tests.test_bsp", "test_spawn_zones", "pass"),
                ("tests.test_nav.TestReader", "test_counts[district]", "fail"),
            )
        )
        self.assertEqual(self.lines(completed)["AC-1-02"], "fail")

    def test_an_unparametrized_entry_needs_every_case(self):
        completed = self.run_scoreboard(
            junit(
                ("tests.test_nav", "test_round_trip[a]", "pass"),
                ("tests.test_nav", "test_round_trip[b]", "fail"),
            )
        )
        self.assertEqual(self.lines(completed)["AC-1-05"], "fail")

    def test_a_skipped_test_is_not_run(self):
        completed = self.run_scoreboard(junit(("tests.test_bsp", "test_spawn_zones", "skip")))
        self.assertEqual(self.lines(completed)["AC-1-01"], "not run")

    def test_live_skips_show_as_live_not_run_with_a_count(self):
        completed = self.run_scoreboard(junit(("tests.test_bsp", "test_spawn_zones", "live")))
        self.assertEqual(self.lines(completed)["AC-1-01"], "live: not run")
        self.assertEqual(self.lines(completed)["AC-1-02"], "live: not run")
        self.assertIn("live: not run 2 ", completed.stdout)

    def test_a_live_skip_next_to_a_pass_is_live_not_run(self):
        completed = self.run_scoreboard(
            junit(
                ("tests.test_bsp", "test_spawn_zones", "pass"),
                ("tests.test_nav.TestReader", "test_counts[district]", "live"),
            )
        )
        self.assertEqual(self.lines(completed)["AC-1-02"], "live: not run")

    def test_a_live_skip_next_to_a_failure_still_fails(self):
        completed = self.run_scoreboard(
            junit(
                ("tests.test_bsp", "test_spawn_zones", "fail"),
                ("tests.test_nav.TestReader", "test_counts[district]", "live"),
            )
        )
        self.assertEqual(self.lines(completed)["AC-1-02"], "fail")

    def test_a_test_with_the_name_in_another_file_does_not_count(self):
        completed = self.run_scoreboard(junit(("tests.test_other", "test_spawn_zones", "pass")))
        self.assertEqual(self.lines(completed)["AC-1-01"], "not run")

    def test_one_test_in_several_result_files_counts_once(self):
        completed = self.run_scoreboard(
            junit(("tests.test_bsp", "test_spawn_zones", "skip")),
            junit(("tests.test_bsp", "test_spawn_zones", "pass")),
        )
        self.assertEqual(self.lines(completed)["AC-1-01"], "pass")

    def test_a_named_test_that_does_not_exist_fails_the_scoreboard(self):
        self.write("docs/acceptance/phase-1.md", CHECKLIST.replace("test_spawn_zones`\n2", "test_gone`\n2"))
        completed = self.run_scoreboard()
        self.assertEqual(completed.returncode, 1)
        self.assertIn("AC-1-01: no test tests/test_bsp.py::test_gone", completed.stderr)

    def test_a_method_named_outside_its_class_does_not_exist(self):
        self.write("docs/acceptance/phase-1.md", CHECKLIST.replace("TestReader::test_counts", "test_counts"))
        completed = self.run_scoreboard()
        self.assertEqual(completed.returncode, 1)
        self.assertIn("AC-1-02: no test tests/test_nav.py::test_counts[district]", completed.stderr)

    def test_an_automated_scenario_needs_a_tests_line(self):
        self.write("docs/acceptance/phase-1.md", CHECKLIST.replace("   Tests:\n5.", "5."))
        completed = self.run_scoreboard()
        self.assertEqual(completed.returncode, 1)
        self.assertIn("AC-1-04: automated and has no Tests line", completed.stderr)

    def test_a_malformed_entry_fails_the_scoreboard(self):
        self.write(
            "docs/acceptance/phase-1.md",
            CHECKLIST.replace("`tests/test_bsp.py::test_spawn_zones`\n2", "`test_spawn_zones`\n2"),
        )
        completed = self.run_scoreboard()
        self.assertEqual(completed.returncode, 1)
        self.assertIn("malformed Tests entry `test_spawn_zones`", completed.stderr)

    def test_pytest_ids_lists_the_existing_named_tests_once(self):
        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                str(SCRIPT),
                "--pytest-ids",
                "--checklist",
                str(self.root / "docs/acceptance/phase-1.md"),
                "--sources",
                str(self.root),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            completed.stdout.splitlines(),
            [
                "tests/test_bsp.py::test_spawn_zones",
                "tests/test_nav.py::TestReader::test_counts[district]",
                "tests/test_nav.py::test_round_trip",
            ],
        )

    def test_every_checklist_matches_the_test_sources(self):
        empty = pathlib.Path(tempfile.mkdtemp())
        for checklist in sorted((ROOT / "docs" / "acceptance").glob("phase-*.md")):
            completed = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(SCRIPT),
                    "--checklist",
                    str(checklist),
                    "--results",
                    str(empty),
                    "--sources",
                    str(ROOT),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, f"{checklist}: {completed.stderr}")


if __name__ == "__main__":
    unittest.main()
