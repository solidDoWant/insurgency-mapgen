#!/usr/bin/env python3
"""Prints the acceptance scoreboard (`make scoreboard`): one line per scenario
of a checklist (docs/acceptance/phase-N.md) with the result of its tests, then
the number passing.

The checklist lists its scenarios as numbered items, `nn. Text ...` at the
start of a line, under a `# Phase N ...` heading; the scoreboard names them
`AC-N-nn`. An item whose text says `(O)` is verified by the operator in the
game or on the cluster, and one that says `(manual)` is a manual check: they
have no tests and are left out of the total. A scenario whose text starts with
`Release` is checked by the release manager and has no tests.

Every other scenario has a continuation line
  `  Tests: `tests/path/test_file.py::test_name`, ...`
that names its pytest tests by node ID: the test file relative to the
repository root, then `::`, an optional class and `::`, and the test function,
optionally with one parametrization (`test_name[case]`). A test named without
`[...]` stands for all its parametrizations. A test is tied to a scenario only
by this line. An empty `Tests:` line means no test covers the scenario yet: it
shows as `no test` and is not passing.

The results directory holds pytest JUnit XML files (`*.xml`). A scenario is
`fail` if any of its tests failed, `pass` if its tests ran and all passed,
`not run` if it has tests of which none failed and not all passed (corpus
tests skip without the corpus, so they show `not run` in CI), and `no test`
when it has none. A test that conftest skipped because `MAPGEN_LIVE_TESTS` is not
`1` (a corpus or service test) counts as live: a scenario whose tests all passed
or were skipped that way and at least one was, shows `live: not run`, and a
`live: not run N` line gives the count. It is neither failing nor passing.

The scoreboard still prints, but the exit status is 1, when a `Tests:` line
names a test that doesn't exist in the sources, or when an automated scenario
has no `Tests:` line at all.

With `--pytest-ids`, it prints instead the node IDs every given checklist
names that exist in the sources, one per line (for running them).

Python standard library only. scripts/ci/test-guard.py imports this file.
"""

import argparse
import ast
import pathlib
import re
import sys
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field

NUMBERED_SCENARIO = re.compile(r"^(\d+)\.\s+(.*)$")
PHASE_HEADING = re.compile(r"^# Phase (\d+)\b")
TESTS_LINE = re.compile(r"^\s+Tests:(.*)$")
TEST_ENTRY = re.compile(r"`([^`]*)`")
NODE_ID = re.compile(r"^(?P<file>[\w./-]+\.py)::(?P<path>[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)(?P<param>\[.*\])?$")
PRECEDENCE = ["live", "skip", "pass", "fail"]
# The skip reason tests/conftest.py gives a corpus or service test when live tests are off.
LIVE_SKIP_MARKER = "MAPGEN_LIVE_TESTS"
# Marks and calls that skip a test, by their last dotted name.
SKIP_MARKS = {"skip", "skipif", "xfail"}
SKIP_CALLS = {"skip", "xfail", "importorskip"}


@dataclass(frozen=True)
class TestId:
    """One entry of a Tests: line: a pytest node ID."""

    file: str
    path: tuple[str, ...]  # (function,) or (class, ..., function)
    param: str  # "" or "[case]"

    @property
    def written(self) -> str:
        return f"{self.file}::{'::'.join(self.path)}{self.param}"


@dataclass
class Scenario:
    identifier: str
    title: str
    tests: list[TestId] = field(default_factory=list)
    has_tests_line: bool = False
    malformed: list[str] = field(default_factory=list)

    @property
    def operator(self) -> bool:
        return "(O)" in self.title

    @property
    def manual(self) -> bool:
        return "(manual)" in self.title

    @property
    def release(self) -> bool:
        return self.title.strip().lstrip("*").startswith("Release")

    @property
    def automated(self) -> bool:
        return not (self.operator or self.manual)


def parse_test_id(text):
    match = NODE_ID.match(text.strip())
    if not match:
        return None
    return TestId(match.group("file"), tuple(match.group("path").split("::")), match.group("param") or "")


def parse_scenarios(text):
    """The checklist's scenarios, in order, with the tests they name."""
    found = []
    phase = "N"
    for line in text.splitlines():
        heading = PHASE_HEADING.match(line)
        if heading and not found:
            phase = heading.group(1)
            continue
        numbered = NUMBERED_SCENARIO.match(line)
        if numbered:
            found.append(Scenario(f"AC-{phase}-{int(numbered.group(1)):02d}", numbered.group(2)))
            continue
        tests = TESTS_LINE.match(line)
        if tests and found:
            found[-1].has_tests_line = True
            for entry in TEST_ENTRY.findall(tests.group(1)):
                test = parse_test_id(entry)
                if test:
                    found[-1].tests.append(test)
                else:
                    found[-1].malformed.append(entry)
    return found


def scenarios(checklist):
    return parse_scenarios(checklist.read_text(encoding="utf-8"))


# Finding a test in its source ------------------------------------------------


@dataclass(frozen=True)
class Found:
    """A test located in its file: how many skip marks and skip calls apply to it."""

    skips: int


def _last_name(node):
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _count_skip_marks(expressions):
    """Skip and xfail marks anywhere in the expressions (decorators, a
    pytestmark value, `pytest.param(..., marks=...)`)."""
    count = 0
    for expression in expressions:
        for node in ast.walk(expression):
            if isinstance(node, ast.Attribute | ast.Name) and _last_name(node) in SKIP_MARKS:
                parent_is_mark = isinstance(node, ast.Name) or _last_name(node.value) == "mark"
                count += parent_is_mark
    return count


def _count_skip_calls(function):
    count = 0
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and _last_name(node.func) in SKIP_CALLS:
            count += 1
    return count


def _module_marks(tree):
    values = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(_last_name(target) == "pytestmark" for target in node.targets):
            values.append(node.value)
        elif isinstance(node, ast.AnnAssign) and _last_name(node.target) == "pytestmark" and node.value:
            values.append(node.value)
    return values


def locate(source, path):
    """Where the test `path` ((function,) or (class, ..., function)) is
    declared in the Python source: the skips that apply to it, or None when
    it is not there (or the source does not parse)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    skips = _count_skip_marks(_module_marks(tree))
    scope = tree.body
    for depth, name in enumerate(path):
        last = depth == len(path) - 1
        kinds = (ast.FunctionDef, ast.AsyncFunctionDef) if last else (ast.ClassDef,)
        node = next((item for item in scope if isinstance(item, kinds) and item.name == name), None)
        if node is None:
            return None
        skips += _count_skip_marks(node.decorator_list)
        if last:
            return Found(skips + _count_skip_calls(node))
        for item in node.body:
            if isinstance(item, ast.Assign) and any(_last_name(target) == "pytestmark" for target in item.targets):
                skips += _count_skip_marks([item.value])
        scope = node.body
    return None


def exists_in_sources(root, test):
    path = root / test.file
    if not path.is_file():
        return False
    return locate(path.read_text(encoding="utf-8"), test.path) is not None


# Results -----------------------------------------------------------------------


def junit_key(test):
    """The (classname, name) pytest's JUnit XML gives the test: the file's
    module path with any classes, dot-separated, and the function name."""
    module = test.file.removesuffix(".py").replace("/", ".")
    return ".".join([module, *test.path[:-1]]), test.path[-1]


def results(directory):
    """{(classname, name): outcome}, outcome one of pass, fail, skip. A test
    in several files counts once: fail if it failed anywhere, else pass if it
    passed anywhere, else skip."""
    merged = {}
    for path in sorted(directory.glob("*.xml")):
        for case in ElementTree.parse(path).getroot().iter("testcase"):
            if case.find("failure") is not None or case.find("error") is not None:
                action = "fail"
            elif (skipped := case.find("skipped")) is not None:
                reason = (skipped.get("message") or "") + (skipped.text or "")
                action = "live" if LIVE_SKIP_MARKER in reason else "skip"
            else:
                action = "pass"
            key = (case.get("classname", ""), case.get("name", ""))
            merged[key] = max(merged.get(key, action), action, key=PRECEDENCE.index)
    return merged


def outcomes_of(test, outcomes):
    classname, function = junit_key(test)
    found = []
    for (case_class, case_name), action in outcomes.items():
        if case_class != classname:
            continue
        if test.param:
            matches = case_name == function + test.param
        else:
            matches = case_name == function or case_name.startswith(function + "[")
        if matches:
            found.append(action)
    return found


def status(outcomes, tagged):
    if "fail" in outcomes:
        return "fail"
    if outcomes and all(outcome == "pass" for outcome in outcomes):
        return "pass"
    if "live" in outcomes and all(outcome in ("pass", "live") for outcome in outcomes):
        return "live: not run"
    if outcomes or tagged:
        return "not run"
    return "no test"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checklist", type=pathlib.Path, action="append", default=[])
    parser.add_argument("--results", type=pathlib.Path)
    parser.add_argument("--sources", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--pytest-ids", action="store_true", help="print the node IDs the checklists name")
    arguments = parser.parse_args()
    if arguments.pytest_ids:
        if not arguments.checklist:
            parser.error("--checklist is required with --pytest-ids")
        seen = {}
        for checklist in arguments.checklist:
            for scenario in scenarios(checklist):
                for test in scenario.tests:
                    if exists_in_sources(arguments.sources, test):
                        seen.setdefault(test.written, None)
        print("\n".join(seen))
        return 0
    if len(arguments.checklist) != 1 or arguments.results is None:
        parser.error("one --checklist and --results are required to print the scoreboard")

    listed = scenarios(arguments.checklist[0])
    outcomes = results(arguments.results) if arguments.results.is_dir() else {}
    problems = []
    passing = 0
    automated = 0
    printed = []
    for scenario in listed:
        found = []
        for test in scenario.tests:
            found.extend(outcomes_of(test, outcomes))
            if not exists_in_sources(arguments.sources, test):
                problems.append(f"{scenario.identifier}: no test {test.written}")
        problems.extend(
            f"{scenario.identifier}: malformed Tests entry `{entry}` (want `tests/path/test_file.py::test_name`)"
            for entry in scenario.malformed
        )
        if scenario.automated and not scenario.has_tests_line and not scenario.release:
            problems.append(f"{scenario.identifier}: automated and has no Tests line")
        if scenario.operator:
            line_status = "operator"
        elif scenario.manual:
            line_status = "manual"
        else:
            line_status = status(found, bool(scenario.tests))
        passing += line_status == "pass"
        automated += scenario.automated
        printed.append(line_status)
        print(f"{scenario.identifier}  {line_status}")
    left_out = len(listed) - automated
    suffix = f" ({left_out} verified by the operator or by hand, not counted)" if left_out else ""
    print(f"passing {passing}/{automated}{suffix}")
    live = sum(1 for line in printed if line == "live: not run")
    if live:
        print(f"live: not run {live} (set MAPGEN_LIVE_TESTS=1 to run them)")
    for problem in problems:
        print(f"acceptance-scoreboard: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
