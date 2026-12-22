#!/usr/bin/env python3
"""Tests scripts/ci/test-guard.py, the CI check that fails a pull request
which deletes or skips a checklist scenario test, against throwaway git
repositories holding a base and a head commit."""

import os
import pathlib
import resource
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
SCRIPT = ROOT / "scripts" / "ci" / "test-guard.py"

CHECKLIST = "docs/acceptance/phase-1.md"
NAV_TEST = "tests/model/test_nav.py"

CHECKLIST_TEXT = """# Phase 1

1. The nav reader loads every nav file.
   Tests: `tests/model/test_nav.py::test_loads_every_area`
2. The reader round-trips a fixture.
   Tests: `tests/model/test_nav.py::TestRoundTrip::test_fixture_round_trips`
3. Counts match the file.
   Tests: `tests/model/test_nav.py::test_counts_match`
"""

NAV_SOURCE = """import os

import pytest


def test_loads_every_area():
    assert load()


class TestRoundTrip:
    def test_fixture_round_trips(self):
        assert round_trip()


@pytest.mark.skipif(os.environ.get("SLOW") is None, reason="slow")
def test_counts_match():
    assert counts()


def test_unlisted():
    pass
"""


class TestGuard(unittest.TestCase):
    def setUp(self):
        self.repository = pathlib.Path(tempfile.mkdtemp())
        self.git("init", "-q", "-b", "master")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "test")
        self.git("config", "commit.gpgsign", "false")
        self.write(NAV_TEST, NAV_SOURCE)
        self.write(CHECKLIST, CHECKLIST_TEXT)
        self.commit("base")
        self.base = self.git("rev-parse", "HEAD").strip()

    def git(self, *arguments):
        return subprocess.run(
            ["git", *arguments], cwd=self.repository, capture_output=True, text=True, check=True
        ).stdout

    def write(self, path, content):
        target = self.repository / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def replace(self, path, old, new):
        content = (self.repository / path).read_text(encoding="utf-8")
        self.assertIn(old, content)
        self.write(path, content.replace(old, new, 1))

    def commit(self, message):
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message)

    def guard(self, labels=""):
        self.commit("head")
        environment = dict(os.environ, TEST_GUARD_PR_LABELS=labels)
        return subprocess.run(
            [sys.executable, "-I", str(SCRIPT), "--base", self.base],
            cwd=self.repository,
            env=environment,
            capture_output=True,
            text=True,
        )

    def assert_passes(self, completed):
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def assert_fails_naming(self, completed, *names):
        self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
        for name in names:
            self.assertIn(name, completed.stdout + completed.stderr)

    # Ordinary pull requests.

    def test_an_unchanged_tree_passes(self):
        self.assert_passes(self.guard())

    def test_an_edited_body_and_a_new_test_pass(self):
        self.replace(NAV_TEST, "assert load()", "assert load(strict=True)")
        self.replace(NAV_TEST, "def test_unlisted", "def test_new():\n    pass\n\n\ndef test_unlisted")
        self.assert_passes(self.guard())

    def test_deleting_an_unlisted_test_passes(self):
        self.replace(NAV_TEST, "\n\ndef test_unlisted():\n    pass\n", "\n")
        self.assert_passes(self.guard())

    def test_an_existing_conditional_skip_kept_passes(self):
        self.replace(NAV_TEST, "assert counts()", "assert counts(all=True)")
        self.assert_passes(self.guard())

    def test_a_commented_out_skip_does_not_count(self):
        self.replace(NAV_TEST, "    assert load()", "    # pytest.skip('later')\n    assert load()")
        self.assert_passes(self.guard())

    def test_it_takes_well_under_ten_seconds_on_this_repository(self):
        # The CPU time of the script and of the git commands it runs: a busy machine does not add to it.
        def used():
            usage = resource.getrusage(resource.RUSAGE_CHILDREN)
            return usage.ru_utime + usage.ru_stime

        before = used()
        completed = subprocess.run(
            [sys.executable, "-I", str(SCRIPT), "--base", "HEAD"], cwd=ROOT, capture_output=True, text=True
        )
        self.assert_passes(completed)
        self.assertLess(used() - before, 10)

    # Deleted, renamed and unlisted scenario tests.

    def test_deleting_a_listed_test_fails_naming_it(self):
        self.replace(NAV_TEST, "def test_loads_every_area():\n    assert load()\n", "")
        self.assert_fails_naming(
            self.guard(), "deleted or renamed: AC-1-01 tests/model/test_nav.py::test_loads_every_area"
        )

    def test_renaming_a_listed_method_fails(self):
        self.replace(NAV_TEST, "def test_fixture_round_trips", "def test_round_trips")
        self.assert_fails_naming(self.guard(), "deleted or renamed: AC-1-02")

    def test_moving_a_method_out_of_its_class_fails(self):
        self.replace(
            NAV_TEST,
            "class TestRoundTrip:\n    def test_fixture_round_trips(self):\n        assert round_trip()\n",
            "def test_fixture_round_trips():\n    assert round_trip()\n",
        )
        self.assert_fails_naming(self.guard(), "deleted or renamed: AC-1-02")

    def test_deleting_the_test_file_fails(self):
        (self.repository / NAV_TEST).unlink()
        self.assert_fails_naming(self.guard(), "AC-1-01", "AC-1-02", "AC-1-03")

    def test_unlisting_a_test_fails(self):
        self.replace(CHECKLIST, "   Tests: `tests/model/test_nav.py::test_loads_every_area`\n", "   Tests:\n")
        self.assert_fails_naming(self.guard(), "removed from the Tests line: AC-1-01")

    def test_moving_a_test_to_another_scenario_fails(self):
        self.replace(
            CHECKLIST,
            "test_loads_every_area`\n2. The reader round-trips a fixture.\n   Tests: ",
            "test_loads_every_area`\n2. The reader round-trips a fixture.\n   Tests: `tests/model/test_nav.py::test_loads_every_area`, ",
        )
        self.replace(CHECKLIST, "   Tests: `tests/model/test_nav.py::test_loads_every_area`\n2.", "   Tests:\n2.")
        self.assert_fails_naming(self.guard(), "removed from the Tests line: AC-1-01")

    # New skips.

    def test_a_skip_mark_fails(self):
        self.replace(
            NAV_TEST, "def test_loads_every_area", "@pytest.mark.skip(reason='later')\ndef test_loads_every_area"
        )
        self.assert_fails_naming(self.guard(), "new skip: AC-1-01")

    def test_an_xfail_mark_on_the_class_fails(self):
        self.replace(NAV_TEST, "class TestRoundTrip:", "@pytest.mark.xfail\nclass TestRoundTrip:")
        self.assert_fails_naming(self.guard(), "new skip: AC-1-02")

    def test_a_skip_call_in_the_body_fails(self):
        self.replace(NAV_TEST, "    assert load()", "    pytest.skip('later')\n    assert load()")
        self.assert_fails_naming(self.guard(), "new skip: AC-1-01")

    def test_a_module_level_skip_fails_every_test_of_the_file(self):
        self.replace(NAV_TEST, "import pytest\n", "import pytest\n\npytestmark = pytest.mark.skip\n")
        self.assert_fails_naming(self.guard(), "new skip: AC-1-01", "new skip: AC-1-02", "new skip: AC-1-03")

    def test_a_second_skip_condition_fails(self):
        self.replace(NAV_TEST, "@pytest.mark.skipif(", "@pytest.mark.skipif(True, reason='x')\n@pytest.mark.skipif(")
        self.assert_fails_naming(self.guard(), "new skip: AC-1-03")

    # The owner's approval.

    def test_the_approval_label_turns_the_check_off(self):
        (self.repository / NAV_TEST).unlink()
        completed = self.guard(labels="area:ops, test-removal-approved")
        self.assert_passes(completed)
        self.assertIn("skipped", completed.stdout)


if __name__ == "__main__":
    unittest.main()
