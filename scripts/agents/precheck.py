#!/usr/bin/env python3
"""The checks a worker runs before it hands a PR back, one pass or fail line each.

    make precheck

1. every new `tests/sim/test_*.py` file is named in a `SIM_*_TESTS` group of the Makefile, and the catch-all `sim`
   stage stays under its file cap. Only `tests/sim` needs this: the other test directories run whole in the `unit`
   stage, so a new file there needs no group;
2. `tests/sim/test_model_versions.py` (model versions and source hashes);
3. `ruff check` and `ruff format --check` on the changed Python files;
4. the changed and new test files;
5. the `tests/ci` consistency tests, except `test_select_tests.py` (it takes minutes), when the branch changes
   `ci.yaml`, `Makefile`, `.tekton/` or `scripts/ci/`, or adds a file under `tests/`;
6. when the branch changes a file under `src/mapgen/sim/`, the open PR's body has a `## Timings` section with a
   measured, labelled time (skipped when there is no PR yet or the PR cannot be read);
7. the body of the branch's open PR, when there is one: a body that says `Refs #N` with no closing keyword, lists
   nothing under `## Not done` and has no operator step would leave its issue open with no reason.

"Changed" means changed on this branch since `origin/master`, plus uncommitted and untracked files. The exit status is
non-zero when any check fails.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAMED = re.compile(r"^(?:SIM_\w+_TESTS|UNIT_TESTS_IN_SPLIT_DIRS)\s*(?:\+=|:=)\s*(\S+\.py)\s*$", re.M)


def ungrouped(new_test_files: list[str], makefile_text: str) -> list[str]:
    """New simulator test files that no `SIM_*_TESTS` group lists."""
    named = set(NAMED.findall(makefile_text))
    return sorted(f for f in new_test_files if f.startswith("tests/sim/") and f not in named)


SIM_SOURCE = "src/mapgen/sim/"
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


def pr_body() -> tuple[str | None, str]:
    """The open PR's body for the current branch, or None with the reason the check is skipped."""
    try:
        done = subprocess.run(
            ["gh", "pr", "view", "--json", "body", "--jq", ".body"], cwd=ROOT, capture_output=True, text=True
        )
    except OSError as error:
        return None, f"could not read the PR (cannot run gh): {error}"
    return read_pr_body(done.returncode, done.stdout, done.stderr)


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


def run(cmd: list[str]) -> tuple[bool, str]:
    try:
        done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    except OSError as error:
        return False, f"cannot run {cmd[0]}: {error}"
    return done.returncode == 0, (done.stdout + done.stderr).strip()


def is_test(path: str) -> bool:
    return path.startswith("tests/") and Path(path).name.startswith("test_") and path.endswith(".py")


def main() -> int:
    changed, added = changed_files()
    py = [f for f in changed if f.endswith(".py")]
    tests = [f for f in changed if is_test(f)]
    results: list[tuple[str, bool, str]] = []

    missing = ungrouped([f for f in added if is_test(f)], (ROOT / "Makefile").read_text())
    ok, out = run(["./scripts/agents/pytest-capped.sh", "tests/ci/test_sim_catch_all.py", "-q"])
    detail = (f"not in a SIM_*_TESTS group of the Makefile: {', '.join(missing)}" if missing else "") or (
        "" if ok else out[-600:]
    )
    results.append(("new test files are in a named sim group", ok and not missing, detail))

    ok, out = run(["./scripts/agents/pytest-capped.sh", "tests/sim/test_model_versions.py", "-q"])
    results.append(("model versions and hashes (run `make model-hashes`)", ok, "" if ok else out[-600:]))

    if py:
        ok1, out1 = run(["uv", "run", "--locked", "ruff", "check", "--force-exclude", *py])
        ok2, out2 = run(["uv", "run", "--locked", "ruff", "format", "--check", "--force-exclude", *py])
        results.append(
            ("ruff check and format on changed files", ok1 and ok2, "" if ok1 and ok2 else (out1 + "\n" + out2)[-600:])
        )
    else:
        results.append(("ruff check and format on changed files", True, "no Python files changed"))

    if tests:
        ok, out = run(["./scripts/agents/pytest-capped.sh", *tests, "-q"])
        results.append((f"changed test files ({len(tests)})", ok, "" if ok else out[-600:]))
    else:
        results.append(("changed test files", True, "none changed"))

    if needs_ci_tests(changed, added):
        ok, out = run(
            ["./scripts/agents/pytest-capped.sh", "tests/ci", "--ignore", "tests/ci/test_select_tests.py", "-q"]
        )
        results.append(("tests/ci consistency tests", ok, "" if ok else out[-600:]))
    else:
        results.append(("tests/ci consistency tests", True, "no CI config change and no new test file"))

    if any(f.startswith(SIM_SOURCE) for f in changed):
        body, reason = pr_body()
        if body is None:
            results.append(("PR body has a measured `## Timings` section", True, f"skipped: {reason}"))
        else:
            ok = has_measured_timings(body)
            detail = (
                ""
                if ok
                else "the branch changes src/mapgen/sim but the PR body has no `## Timings` section with a measured number and unit (for example `3.98 s`)"
            )
            results.append(("PR body has a measured `## Timings` section", ok, detail))
    else:
        results.append(("PR body has a measured `## Timings` section", True, "skipped: no src/mapgen/sim file changed"))

    refs_body, refs_reason = pr_body()
    orphans = orphaning_refs(refs_body) if refs_body else []
    results.append(
        (
            "PR body closes or explains its issue",
            not orphans,
            (
                f"says `Refs #{', #'.join(orphans)}` but lists nothing under `## Not done` and has no operator "
                "step: use `Fixes #N`, or list the undone step under `## Not done`"
                if orphans
                else ("" if refs_body else refs_reason)
            ),
        )
    )

    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}: {name}" + (f" - {detail}" if detail else ""))
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
