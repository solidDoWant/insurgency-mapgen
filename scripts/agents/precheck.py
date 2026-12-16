#!/usr/bin/env python3
"""The checks a worker runs before it hands a PR back, one pass or fail line each.

    make precheck

1. `tests/sim/test_model_versions.py` (model versions and source hashes);
2. `ruff check` and `ruff format --check` on the changed Python files;
3. the changed and new test files;
4. the `tests/ci` consistency tests, except `test_select_tests.py` (it takes minutes), when the branch changes
   `ci.yaml`, `Makefile`, `.tekton/` or `scripts/ci/`, or adds a file under `tests/`.

A new `tests/sim/test_*.py` file needs no group: `tests/ci/sim_groups.py` shards every simulator file over the `sim` stages.

"Changed" means changed on this branch since `origin/master`, plus uncommitted and untracked files. The exit status is
non-zero when any check fails.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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

    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}: {name}" + (f" - {detail}" if detail else ""))
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
