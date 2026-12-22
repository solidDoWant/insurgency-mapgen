#!/usr/bin/env python3
"""Runs tests on this branch merged with the current origin/master, and prints the changed lines that they never run.

    ./scripts/agents/changed-lines.py [pytest arguments...]

With no arguments it runs the test files that the branch adds or edits. It checks the changed lines of every Python file that
is not a test. Exit status: 0 when the tests pass and run every changed line, 1 when not, 2 when the check could not run, for
example on a merge conflict. The test output goes to stderr, the result to stdout.

What it can't see:
- A line that runs is not a line that a test checks. Only a mutation (mutate.py) shows that.
- Code under `jax.jit` counts as run when JAX traces it. Both sides of `jnp.where`, `lax.cond` and `lax.select` are traced
  whatever the values are, so a case that no test plays still counts.
- A line with a condition, a lambda or a comprehension counts when any part of it ran.
- Lines that run only in another process (a `subprocess` or `multiprocessing` child) are printed as not run.
"""

import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import throwaway

MARK = "changed-lines-data: "
RESULTS = {0: "PASS", throwaway.PYTEST_NO_TESTS: "NO TEST RAN"}
HUNK = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@")


def is_checked(path):
    name = Path(path).name
    return name.endswith(".py") and not (name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py")


def changed_lines(diff):
    """{file: {line}} of the added and edited lines in a `git diff -U0`."""
    changed, name = {}, None
    in_hunks = False
    for line in diff.split("\n"):
        if line.startswith("diff --git "):
            in_hunks, name = False, None
        elif not in_hunks and line.startswith("+++ b/"):
            name = line[len("+++ b/") :].rstrip("\t")
        elif match := HUNK.match(line):
            in_hunks = True
            first, count = int(match[1]), int(match[2] or 1)
            if name and count:
                changed.setdefault(name, set()).update(range(first, first + count))
    return changed


def executable_lines(source):
    """The lines that Python reports when it runs them, without bodies of `if TYPE_CHECKING` and `...`, which are not
    meant to run, and module constants such as `VERSION = 3`, which run on every import."""
    lines, codes = set(), [compile(source, "source", "exec", dont_inherit=True)]
    while codes:
        code = codes.pop()
        lines.update(line for _, _, line in code.co_lines() if line)
        codes += [const for const in code.co_consts if hasattr(const, "co_lines")]
    module = ast.parse(source)
    for node in ast.walk(module):
        skipped = []
        if isinstance(node, ast.If) and ast.unparse(node.test).split(".")[-1] == "TYPE_CHECKING":
            skipped = node.body
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and node.value.value is ...:
            skipped = [node]
        elif (
            node in module.body
            and isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(node.value, ast.Constant)
        ):
            skipped = [node]
        for each in skipped:
            lines.difference_update(range(each.lineno, each.end_lineno + 1))
    return lines


def ranges(lines):
    out = []
    for line in sorted(lines):
        if out and line == out[-1][1] + 1:
            out[-1][1] = line
        else:
            out.append([line, line])
    return out


def recorded(output):
    """The lines that ran, from line_monitor.py's line in the test output; None when the run ended before it."""
    marks = [line[len(MARK) :] for line in output.splitlines() if line.startswith(MARK)]
    return {name: set(lines) for name, lines in json.loads(marks[-1]).items()} if marks else None


def main(args):
    if args in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    throwaway.raise_on_signals()
    try:
        root = throwaway.repo_root()
        merge = throwaway.Merge(root)
        args = args or throwaway.default_tests(root, merge)
        if not args:
            raise throwaway.CheckError("The branch changes no test file; name the tests to run.")
        if args[0].endswith(".sh"):
            raise throwaway.CheckError("A shell test runs no Python lines to record; run it directly.")
        diff = throwaway.git(
            root,
            "-c",
            "core.quotePath=false",
            "diff",
            "-U0",
            "--no-ext-diff",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "-M",
            merge.master,
            merge.commit,
            "--",
            "*.py",
        )
        sources, expected = {}, {}
        for name, lines in changed_lines(diff).items():
            if is_checked(name):
                sources[name] = throwaway.git(root, "show", f"{merge.commit}:{name}")
                expected[name] = lines & executable_lines(sources[name])
        if throwaway.git(root, "ls-tree", merge.commit, "--", "conftest.py"):
            raise throwaway.CheckError("The repository has a top conftest.py now; line_monitor.py needs another place.")
        files = {
            "conftest.py": Path(__file__).with_name("line_monitor.py").read_bytes(),
            "changed-lines.json": json.dumps({name: sorted(lines) for name, lines in expected.items()}).encode(),
        }
        with throwaway.checkout(root, throwaway.with_files(root, merge.commit, files)) as path:
            code, output = throwaway.run_to_end(path, args)
    except throwaway.CheckError as error:
        print(error)
        return 2
    print(f"Tests on {merge.title}: {RESULTS.get(code, f'FAIL (exit {code})')}, {throwaway.summary_line(output)}")
    print(f"  {' '.join(args)}")
    ran = recorded(output)
    if ran is None:
        print("Changed lines: unknown, the test run ended before it could report them.")
        return 1
    missing = {name: lines - ran[name] for name, lines in expected.items()}
    total, left = sum(map(len, expected.values())), sum(map(len, missing.values()))
    print(f"Changed lines that the tests run: {total - left} of {total}{'. Not run:' if left else ''}")
    for name, lines in sorted(missing.items()):
        text = sources[name].split("\n")
        for first, last in ranges(lines):
            more = f" (and {last - first} more)" if last > first else ""
            print(f"  {name}:{first}{f'-{last}' if last > first else ''}: {text[first - 1].strip()[:100]}{more}")
    return 0 if code == 0 and not left else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
