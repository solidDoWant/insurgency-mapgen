#!/usr/bin/env python3
"""Fails a pull request that deletes or skips a checklist scenario test
(`make test-guard`, the `test-guard` CI job).

It compares HEAD with its merge base with `--base` (default `origin/master`).

Scenario tests are the pytest tests named on the `Tests:` lines of the
checklists (docs/acceptance/phase-N.md; the format is in
scripts/acceptance-scoreboard.py): a test file and a test function, possibly
inside a class. Every test named at the base must still be named for the
same scenario at HEAD and still be declared in its file. None may gain skips:
skip, skipif or xfail marks on the function, its classes or the module's
`pytestmark`, or `pytest.skip`, `pytest.xfail` or `pytest.importorskip` calls
in its body. The source is parsed, so comments and strings don't count.

Corpus tests skip by design where the corpus is absent (the `corpus_dir`
fixture in tests/conftest.py); that skip lives in the fixture, so it never
counts as a new skip of the test.

The label `test-removal-approved` (TEST_GUARD_PR_LABELS, comma-separated),
which only the owner applies, turns the check off.

Threat model: it stops a self-merging agent from making the checklist pass
by deleting, renaming, unlisting or skipping a scenario test. It does not
judge whether a test still checks its scenario; weakened assertions are out
of its reach.
"""

import argparse
import collections
import importlib.util
import os
import pathlib
import re
import subprocess
import sys

APPROVAL_LABEL = "test-removal-approved"
CHECKLISTS = "docs/acceptance"

Test = collections.namedtuple("Test", "scenario test")


def load_scoreboard():
    sys.dont_write_bytecode = True  # keep the import from leaving a __pycache__ in the checkout
    path = pathlib.Path(__file__).resolve().parent.parent / "acceptance-scoreboard.py"
    spec = importlib.util.spec_from_file_location("acceptance_scoreboard", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["acceptance_scoreboard"] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


scoreboard = load_scoreboard()


def git(*arguments, check=True):
    completed = subprocess.run(["git", *arguments], capture_output=True, text=True, encoding="utf-8")
    if check and completed.returncode != 0:
        raise SystemExit(f"test-guard: git {' '.join(arguments)} failed: {completed.stderr.strip()}")
    return completed


def listed_tests(ref):
    """The tests the checklists at ref name, as Test tuples."""
    files = git("ls-tree", "--name-only", ref, f"{CHECKLISTS}/", check=False).stdout.split()
    tests = []
    for file in sorted(files):
        if not re.search(r"phase-\d+\.md$", file):
            continue
        for scenario in scoreboard.parse_scenarios(git("show", f"{ref}:{file}").stdout):
            tests.extend(Test(scenario.identifier, test) for test in scenario.tests)
    return tests


SOURCES = {}


def source(ref, file):
    """The text of file at ref, or None when it doesn't exist there."""
    key = (ref, file)
    if key not in SOURCES:
        shown = git("show", f"{ref}:{file}", check=False)
        SOURCES[key] = shown.stdout if shown.returncode == 0 else None
    return SOURCES[key]


def locate(ref, test):
    text = source(ref, test.file)
    return None if text is None else scoreboard.locate(text, test.path)


def test_problems(base, head):
    problems = []
    listed_at_head = set(listed_tests(head))
    for listed in listed_tests(base):
        before = locate(base, listed.test)
        if before is None:
            continue
        label = f"{listed.scenario} {listed.test.written}"
        if listed not in listed_at_head:
            problems.append(f"removed from the Tests line: {label}")
            continue
        after = locate(head, listed.test)
        if after is None:
            problems.append(f"deleted or renamed: {label}")
        elif after.skips > before.skips:
            problems.append(f"new skip: {label}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", default="origin/master", help="the branch the pull request merges into")
    parser.add_argument("--head", default="HEAD")
    arguments = parser.parse_args()

    labels = {label.strip() for label in os.environ.get("TEST_GUARD_PR_LABELS", "").split(",")}
    if APPROVAL_LABEL in labels:
        print(f"test-guard: skipped, the pull request has the {APPROVAL_LABEL} label")
        return 0
    base = git("merge-base", arguments.base, arguments.head).stdout.strip()
    problems = test_problems(base, arguments.head)
    if not problems:
        print(f"test-guard: no scenario test removed or skipped since {base[:12]}")
        return 0
    print(f"test-guard: since the merge base {base[:12]}:")
    for problem in problems:
        print(f"  {problem}")
    print(
        f"Restore them. Removing a scenario test needs the owner's {APPROVAL_LABEL} label, then a re-run of this job."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
