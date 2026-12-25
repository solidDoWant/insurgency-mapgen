#!/usr/bin/env python3
"""The checks a worker runs before it hands a PR back, one pass or fail line each.

    make precheck [BODY=<file>] [ONLY=<names>] [FRESH=1]

The fast checks come first. When one fails, all of them still report, and the tests do not start:

- `body`: when the branch changes a file under `src/mapgen/sim/`, the open PR's body has a `## Timings` section with a
  measured, labelled time. With no PR yet the body comes from `BODY=<file>` (the body the worker will pass to
  `gh pr create`); with neither, the check fails. It is skipped only when the PR cannot be read. Also, a body that says
  `Refs #N` with no closing keyword, lists nothing under `## Not done` and has no operator step fails: it would leave
  its issue open with no reason;
- `docs`: when the branch changes a human-facing Markdown page (`scripts/docs/human_pages.sh`), the docs style report
  (`scripts/docs/style_report.sh origin/master`, the check CI's `docs` stage runs): no page may gain violations;
- `ruff`: `ruff check` and `ruff format --check` on the changed Python files;
- `ledger`: when the branch changes a file under `src/mapgen/sim/ledger/`, each `not_modelled` row has an owner issue that is open
  on GitHub, or cites a decision (`python -m mapgen.sim.ledger --owners`). CI cannot check this: closing an issue would
  turn `master` red.

Then the tests:

- `models`: `tests/sim/test_model_versions.py` (model versions and source hashes);
- `tests`: the changed and new test files, except those in `tests/paused_model_tests.txt` (CI leaves them out too; each
  is printed as paused and skipped);
- `ci`: the `tests/ci` consistency tests, except `test_select_tests.py` (it takes minutes), when the branch changes
  `ci.yaml`, `Makefile`, `.tekton/` or `scripts/ci/`, or adds a file under `tests/`.

`ONLY=body,ruff` runs the named checks alone, and `ONLY=fast` the fast ones; that is no full precheck.

A test file that already passed with the same inputs counts as passed and does not run again
(`tests/ci/passed_store.py`, which says what the inputs are). `FRESH=1` runs every test file.

A new `tests/sim/test_*.py` file needs no group: `tests/ci/sim_groups.py` shards every simulator file over the `sim` stages.

"Changed" means changed on this branch since `origin/master`, plus uncommitted and untracked files. The exit status is
non-zero when any check fails.
"""

import argparse
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.ci import (  # noqa: E402
    passed_store,
    sim_groups,  # the one reader of tests/paused_model_tests.txt
)

SIM_SOURCE = "src/mapgen/sim/"
LEDGER_DIR = "src/mapgen/sim/ledger/"
TIMINGS_HEADING = re.compile(r"^##[ \t]+Timings[ \t]*$", re.M)
NEXT_HEADING = re.compile(r"^#{1,2}[ \t]+\S", re.M)
MEASURED = re.compile(
    r"^.*[A-Za-z`].*?\d+(?:\.\d+)?[ \t]*(?:ms|µs|us|s|secs?|seconds?|mins?|minutes?|h|hours?)\b", re.I | re.M
)


def has_measured_timings(body: str) -> bool:
    """True when the body has a `## Timings` section holding a number with a time unit."""
    for heading in TIMINGS_HEADING.finditer(body):
        rest = body[heading.end() :]
        following = NEXT_HEADING.search(rest)
        if MEASURED.search(rest[: following.start()] if following else rest):
            return True
    return False


def read_pr_body(returncode: int, stdout: str, stderr: str) -> tuple[str | None, str]:
    """(body, skip reason) from a finished `gh pr view`; the body is None when the check is skipped."""
    if returncode == 0:
        return stdout.replace("\r\n", "\n").replace("\r", "\n"), ""
    message = stderr.strip()
    if "no pull requests found" in message:
        return None, "no open PR yet"
    return None, f"could not read the PR (gh pr view failed): {message[-300:]}"


def pr_body(body_file: str | None = None) -> tuple[str | None, str]:
    """The open PR's body for the current branch (else the `BODY=` file), or None with the reason it is missing."""
    try:
        done = subprocess.run(
            ["gh", "pr", "view", "--json", "body", "--jq", ".body"], cwd=ROOT, capture_output=True, text=True
        )
    except OSError as error:
        return None, f"could not read the PR (cannot run gh): {error}"
    body, reason = read_pr_body(done.returncode, done.stdout, done.stderr)
    if body is None and body_file and reason == "no open PR yet":
        try:
            return Path(body_file).read_text().replace("\r\n", "\n"), ""
        except OSError as error:
            return None, f"cannot read BODY file {body_file}: {error}"
    return body, reason


def timings_result(body: str | None, reason: str) -> tuple[bool, str]:
    """(ok, detail) of the Timings rule for a branch that changes the simulator."""
    if body is None:
        if reason.startswith("cannot read BODY file"):
            return False, reason
        if reason == "no open PR yet":
            return False, (
                "no PR yet and no body file: write the PR body to a file with a measured `## Timings` section "
                "and run `make precheck BODY=<file>`"
            )
        return True, f"skipped: {reason}"
    if has_measured_timings(body):
        return True, ""
    return False, (
        "the branch changes src/mapgen/sim but the PR body has no `## Timings` section with a measured number "
        "and unit (for example `3.98 s`)"
    )


NOT_DONE_RE = re.compile(r"^#{1,6}[ \t]+not done[ \t]*:?[ \t]*$", re.I | re.M)
AFTER_MERGE_RE = re.compile(r"^#{1,6}[ \t]+after merge\b[^\n]*\boperator\b[^\n]*$", re.I | re.M)
HEADING_RE = re.compile(r"^#{1,6}[ \t]", re.M)
NOTHING_RE = re.compile(r"[\s*_`\-.]*(nothing|none|n/a)[\s*_`.]*", re.I)
NOTHING_NOTE_RE = re.compile(r"[\s*_`\-]*(nothing|none|n/a)[*_`]*(?=[ \t]*(?:[.;,(]|\r?\n|$))", re.I)
REFS_RE = re.compile(r"\brefs?[ \t]*:?[ \t]*#(\d+)", re.I)
CLOSING_RE = re.compile(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)[ \t]*:?[ \t]*#(\d+)", re.I)


def _sections(body: str, heading: "re.Pattern[str]") -> list[str]:
    out = []
    for m in heading.finditer(body):
        rest = body[m.end() :]
        nxt = HEADING_RE.search(rest)
        out.append(rest[: nxt.start()] if nxt else rest)
    return out


def orphaning_refs(body: str) -> list[str]:
    """Issue numbers a PR body names with `Refs #N` only (no closing keyword) although it lists nothing undone and has
    no operator step: the issue would stay open after the merge with no recorded reason."""
    refs = {n for n in REFS_RE.findall(body)} - set(CLOSING_RE.findall(body))
    if not refs:
        return []
    not_done = _sections(body, NOT_DONE_RE)
    if not not_done or not all((NOTHING_RE.fullmatch(s) or NOTHING_NOTE_RE.match(s)) for s in not_done):
        return []
    if any(s.strip() and not NOTHING_RE.fullmatch(s) for s in _sections(body, AFTER_MERGE_RE)):
        return []
    return sorted(refs, key=int)


def git(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def changed_files() -> tuple[list[str], list[str]]:
    """(changed, added) paths that still exist."""
    base = git("merge-base", "HEAD", "origin/master")[0]
    changed = set(git("diff", "--name-only", "--diff-filter=AM", base)) | set(
        git("ls-files", "--others", "--exclude-standard")
    )
    added = set(git("diff", "--name-only", "--diff-filter=A", base)) | set(
        git("ls-files", "--others", "--exclude-standard")
    )
    return sorted(c for c in changed if (ROOT / c).exists()), sorted(a for a in added if (ROOT / a).exists())


CI_PATHS = ("ci.yaml", "Makefile", ".tekton/", "scripts/ci/")


def needs_ci_tests(changed: list[str], added: list[str]) -> bool:
    """True when the branch touches CI config or adds a test file."""
    return any(f in ("ci.yaml", "Makefile") or f.startswith(CI_PATHS[2:]) for f in changed) or any(
        f.startswith("tests/") for f in added
    )


def run_code(cmd: list[str]) -> tuple[int, str]:
    """(exit code, output) of `cmd`; exit code -1 when it cannot start."""
    try:
        done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    except OSError as error:
        return -1, f"cannot run {cmd[0]}: {error}"
    return done.returncode, (done.stdout + done.stderr).strip()


def run(cmd: list[str]) -> tuple[bool, str]:
    code, out = run_code(cmd)
    return code == 0, out


# pytest exits 5 when it collects nothing: corpus tests are deselected by default, so a branch that changes only
# corpus tests runs none here.
PYTEST_NO_TESTS_COLLECTED = 5


def pytest_run_ok(code: int) -> bool:
    return code in (0, PYTEST_NO_TESTS_COLLECTED)


def docs_style_check(changed: list[str], root: Path = ROOT) -> tuple[bool, str]:
    """(ok, detail) of the docs style report when the branch changes a human-facing page; ok with a skip reason when
    it changes none."""
    ok, pages_out = run_in(["./scripts/docs/human_pages.sh"], root)
    if not ok:
        return False, f"cannot list the human-facing pages: {pages_out[-300:]}"
    touched = set(pages_out.splitlines()) & set(changed)
    if not touched:
        return True, "skipped: no human-facing page changed"
    ok, report = run_in(["./scripts/docs/style_report.sh", "origin/master"], root)
    return ok, "" if ok else report[-1500:]


def ledger_owners_check(changed: list[str]) -> tuple[bool, str]:
    """(ok, detail) of the ledger's owner check when the branch changes the ledger; ok with a skip reason when not."""
    if not any(path.startswith(LEDGER_DIR) for path in changed):
        return True, "skipped: the ledger did not change"
    ok, out = run(["uv", "run", "--locked", "python", "-m", "mapgen.sim.ledger", "--owners"])
    return ok, "" if ok else out[-1500:]


def run_in(cmd: list[str], cwd: Path) -> tuple[bool, str]:
    try:
        done = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    except OSError as error:
        return False, f"cannot run {cmd[0]}: {error}"
    return done.returncode == 0, (done.stdout + done.stderr).strip()


def is_test(path: str) -> bool:
    return path.startswith("tests/") and Path(path).name.startswith("test_") and path.endswith(".py")


def split_paused(tests: list[str], paused: frozenset[str]) -> tuple[list[str], list[str]]:
    """(tests to run, tests skipped because tests/paused_model_tests.txt pauses them)."""
    return [t for t in tests if t not in paused], [t for t in tests if t in paused]


Result = tuple[str, bool, str]  # (what was checked, whether it passed, detail)
FAST_CHECKS = ("body", "docs", "ruff", "ledger")
TEST_CHECKS = ("models", "tests", "ci")
MODEL_VERSIONS_TEST = "tests/sim/test_model_versions.py"
SLOW_CI_TEST = "tests/ci/test_select_tests.py"


def selected_checks(only: str | None) -> tuple[str, ...]:
    """The checks to run, in order, for the value of `ONLY=`: all of them without one."""
    names = {name.strip() for name in (only or "").split(",")} - {""}
    if not names:
        return FAST_CHECKS + TEST_CHECKS
    unknown = names - {"fast", *FAST_CHECKS, *TEST_CHECKS}
    if unknown:
        raise ValueError(
            f"unknown check {', '.join(sorted(unknown))}: use fast, {', '.join(FAST_CHECKS + TEST_CHECKS)}"
        )
    if "fast" in names:
        names |= set(FAST_CHECKS)
    return tuple(name for name in FAST_CHECKS + TEST_CHECKS if name in names)


def body_results(changed: list[str], body: str | None, reason: str) -> list[Result]:
    title = "PR body has a measured `## Timings` section"
    if any(f.startswith(SIM_SOURCE) for f in changed):
        timings = (title, *timings_result(body, reason))
    else:
        timings = (title, True, "skipped: no src/mapgen/sim file changed")
    orphans = orphaning_refs(body) if body else []
    detail = "" if body else reason
    if orphans:
        detail = (
            f"says `Refs #{', #'.join(orphans)}` but lists nothing under `## Not done` and has no operator "
            "step: use `Fixes #N`, or list the undone step under `## Not done`"
        )
    return [timings, ("PR body closes or explains its issue", not orphans, detail)]


def ruff_result(changed: list[str]) -> Result:
    title = "ruff check and format on changed files"
    py = [f for f in changed if f.endswith(".py")]
    if not py:
        return title, True, "no Python files changed"
    ok1, out1 = run(["uv", "run", "--locked", "ruff", "check", "--force-exclude", *py])
    ok2, out2 = run(["uv", "run", "--locked", "ruff", "format", "--check", "--force-exclude", *py])
    return title, ok1 and ok2, "" if ok1 and ok2 else (out1 + "\n" + out2)[-600:]


def run_tests(title: str, files: list[str], store: passed_store.PassedStore) -> Result:
    """Run the test files with no recorded pass, and record those that pass now."""
    passed = [f for f in files if store.has_passed(f)]
    todo = [f for f in files if f not in passed]
    detail = f"already passed with the same inputs: {', '.join(passed)}" if passed else ""
    if not todo:
        return title, True, detail
    # -v prints a line per test, which tells a file that passed in full from one with skipped tests.
    code, out = run_code(["./scripts/agents/pytest-capped.sh", *todo, "-v"])
    if not pytest_run_ok(code):
        store.forget(todo)
        return title, False, out[-600:]
    if code == 0:
        store.record(sorted(passed_store.files_that_passed(out) & set(todo)))
    return title, True, detail


def ci_test_files() -> list[str]:
    files = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tests" / "ci").rglob("*.py"))
    return [f for f in files if re.search(r"/(test_[^/]*|[^/]*_test)\.py$", f) and f != SLOW_CI_TEST]


def show(results: list[Result]) -> bool:
    """Print the results at once, so that a long test run does not hold back the fast ones; True when all passed."""
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}: {name}" + (f" - {detail}" if detail else ""), flush=True)
    return all(ok for _, ok, _ in results)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--body", help="PR body file to check when the branch has no open PR yet")
    parser.add_argument("--only", help="comma-separated checks to run alone, or `fast`")
    parser.add_argument("--fresh", action="store_true", help="run the test files that already passed as well")
    options = parser.parse_args(argv)
    try:
        checks = selected_checks(options.only)
    except ValueError as error:
        parser.error(str(error))
    changed, added = changed_files()

    fast: dict[str, Callable[[], list[Result]]] = {
        "body": lambda: body_results(changed, *pr_body(options.body or None)),
        "docs": lambda: [
            ("docs style report (`./scripts/docs/style_report.sh origin/master`)", *docs_style_check(changed))
        ],
        "ruff": lambda: [ruff_result(changed)],
        "ledger": lambda: [("owners of the ledger's not_modelled rows", *ledger_owners_check(changed))],
    }
    ok = all([show(fast[name]()) for name in checks if name in fast])
    tests = [name for name in checks if name in TEST_CHECKS]
    if tests and not ok:
        print(f"NOT RUN: {', '.join(tests)} (fix the FAIL lines above first)", flush=True)
    elif tests:
        ok = show_tests(tests, changed, added, fresh=options.fresh)
    if len(checks) < len(FAST_CHECKS + TEST_CHECKS):
        print(f"Only {', '.join(checks)}: this is not the full precheck.", flush=True)
    return 0 if ok else 1


def show_tests(checks: list[str], changed: list[str], added: list[str], *, fresh: bool) -> bool:
    """Run the named test checks and print their results; True when all passed."""
    files, paused_tests = split_paused([f for f in changed if is_test(f)], sim_groups.paused(ROOT))
    models = [MODEL_VERSIONS_TEST] if "models" in checks else []
    if "tests" not in checks:
        files, paused_tests = [], []
    files = [f for f in files if f not in models]
    ci = ci_test_files() if "ci" in checks and needs_ci_tests(changed, added) else []
    ci = [f for f in ci if f not in files]  # a changed one runs with the changed test files
    store = passed_store.PassedStore(passed_store.store_directory(), [*models, *files, *ci], fresh=fresh)
    if store.note:
        print(store.note, flush=True)

    ok = True
    if models:
        ok &= show([run_tests("model versions and hashes (run `make model-hashes`)", models, store)])
    if "tests" in checks:
        title = f"changed test files ({len(files)})"
        ok &= show([run_tests(title, files, store) if files else ("changed test files", True, "none to run")])
        ok &= show(
            [
                (f"changed test file {name}", True, "skipped: paused in tests/paused_model_tests.txt, CI leaves it out")
                for name in paused_tests
            ]
        )
    if "ci" in checks:
        title = "tests/ci consistency tests"
        ok &= show([run_tests(title, ci, store) if ci else (title, True, "no CI config change and no new test file")])
    return ok


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
