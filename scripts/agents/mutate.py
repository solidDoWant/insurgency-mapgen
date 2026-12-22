#!/usr/bin/env python3
"""Applies mutations one at a time, runs a test on each, and prints the assertion that failed or that the mutation survived.

    ./scripts/agents/mutate.py mutations.toml [--jobs N] [--timeout SECONDS]

The file has one table for each mutation. `old` must occur exactly once in the file (add a neighbouring line if it doesn't);
`test` holds pytest arguments, or a shell test:

    [[mutation]]
    file = "src/mapgen/sim/jaxmotor.py"
    old = '''shooting = wants & ~banned'''
    new = '''shooting = wants'''
    test = "tests/sim/test_motor_stamina.py -k sprint"

It works on this branch merged with the current origin/master, uncommitted changes included. The mutations exist only in
throwaway checkouts, never in this worktree. The tests also run once without a mutation: if they fail then, no verdict counts.
A mutation that stops the tests from starting (a syntax or import error), that runs out of memory or time, or that selects no
test proves nothing and gets NO VERDICT.

As many run at once as fit the shared memory of the capped runs (RUN_CAPPED_SLICE_MAX over PYTEST_MEMORY_MAX, 10G over 4G);
`--jobs` can lower that, not raise it. Exit status: 0 when every mutation is caught, 1 when not, 2 when the check could not run.
"""

import argparse
import contextlib
import itertools
import os
import re
import shlex
import sys
import tempfile
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import throwaway

FAILURE_HEADER = re.compile(r"^_{3,} (.+?) _{3,}$")
FRAME = re.compile(r"^(\S+?):(\d+): (?:in \S+|\w+)")
# The message of run-capped-inner.sh, not a test that quotes it.
KILLED_FOR_MEMORY = re.compile(r"^[\w-]+: the run was killed for memory", re.M)
SIZES = {"K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}
KEYS = {"file", "old", "new", "test"}


def size(text):
    match = re.fullmatch(r"(\d+)([KMGT]?)", text)
    if not match:
        raise throwaway.CheckError(f"cannot read the size '{text}'; use a size such as 2G")
    return int(match[1]) * SIZES.get(match[2], 1)


def most_jobs():
    budget = size(os.environ.get("RUN_CAPPED_SLICE_MAX", "10G"))
    return max(1, budget // max(1, size(os.environ.get("PYTEST_MEMORY_MAX", "4G"))))


def read_mutations(path):
    try:
        mutations = tomllib.loads(Path(path).read_text()).get("mutation", [])
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise throwaway.CheckError(f"cannot read {path}: {error}") from None
    if not isinstance(mutations, list) or not mutations:
        raise throwaway.CheckError(f"{path} has no [[mutation]] table")
    for number, each in enumerate(mutations, 1):
        if set(each) != KEYS or not all(isinstance(value, str) for value in each.values()):
            raise throwaway.CheckError(f"mutation {number} needs exactly these texts: {', '.join(sorted(KEYS))}")
        if not each["test"].strip():
            raise throwaway.CheckError(f"mutation {number} names no test")
    return mutations


def mutated(root, commit, number, mutation):
    """(line, new content) of the mutated file."""
    name, old = mutation["file"], mutation["old"]
    source = throwaway.git(root, "show", f"{commit}:{name}")
    found = source.count(old) if old else 0
    if found != 1:
        raise throwaway.CheckError(f"mutation {number}: the old text occurs {found} times in {name}, not once")
    if old == mutation["new"]:
        raise throwaway.CheckError(f"mutation {number}: the old and the new text are the same")
    content = source.replace(old, mutation["new"])
    if name.endswith(".py"):
        try:
            compile(content, name, "exec", dont_inherit=True)
        except SyntaxError as error:
            raise throwaway.CheckError(f"mutation {number} is not valid Python: {error}") from None
    return source[: source.index(old)].count("\n") + 1, content.encode(errors="surrogateescape")


def first_failure(output):
    """What failed first in the output of `pytest --tb=short`: test, line and message; None when no test ran."""
    lines = output.splitlines()
    start = next((i for i, line in enumerate(lines) if FAILURE_HEADER.match(line)), None)
    if start is None:
        return None
    test = FAILURE_HEADER.match(lines[start])[1]
    if test.startswith("ERROR collecting"):
        return None
    frame, message = None, ""
    for i in range(start + 1, len(lines)):
        if FAILURE_HEADER.match(lines[i]) or lines[i].startswith("==="):
            break
        if match := FRAME.match(lines[i]):
            is_test = Path(match[1]).name.startswith("test_") or match[1].endswith("_test.py")
            # The last line in a test file is the assertion; deeper frames are library code.
            if is_test or frame is None:
                code = lines[i + 1].strip() if i + 1 < len(lines) and lines[i + 1].startswith("    ") else ""
                frame = f"{match[1]}:{match[2]}: {code}"[:200]
        elif lines[i].startswith("E ") and not message:
            message = lines[i][1:].strip()[:200]
    if message.startswith(("assert ", "AssertionError", "Failed: ")):
        kind = "caught"
    else:
        kind = "caught by an exception, not by an assertion"
    return f"{kind}: {test}\n     {frame or 'no line'}\n     {message}"


def verdict(code, output, shell):
    """(caught, text) of a finished run on a mutation."""
    if KILLED_FOR_MEMORY.search(output):
        return False, "NO VERDICT: the run was killed for memory"
    if code == 0:
        return False, f"SURVIVED: {throwaway.summary_line(output)}"
    if shell:
        return True, f"caught: exit {code}, last line: {throwaway.summary_line(output)[:200]}"
    if code == throwaway.PYTEST_NO_TESTS:
        return False, "NO VERDICT: the test arguments select no test"
    # With xdist workers, `-x` ends a run with exit code 2, like an error in the collection.
    failure = first_failure(output) if code in (throwaway.PYTEST_FAILED, throwaway.PYTEST_INTERRUPTED) else None
    if failure is None:
        return (
            False,
            f"NO VERDICT: the tests did not start or did not finish (exit {code}): {throwaway.summary_line(output)[:200]}",
        )
    return True, failure


def pytest_args(test):
    args = shlex.split(test)
    return args if args[0].endswith(".sh") else [*args, "-q", "-x", "--tb=short"]


def baselines(mutations):
    """The runs without a mutation: one for all plain test names, one for each other set of arguments."""
    plain, other = [], []
    for test in dict.fromkeys(mutation["test"] for mutation in mutations):
        args = shlex.split(test)
        if args[0].endswith(".sh") or any(arg.startswith("-") for arg in args):
            other.append(test)
        else:
            plain += [arg for arg in args if arg not in plain]
    return ([shlex.join(plain)] if plain else []) + other


def run_all(root, commit, jobs, limit, work):
    """{key: (exit code or None when out of time, output)} of `work`, a list of (key, commit, test). Stops at a failed
    run without a mutation (a key that is a text)."""
    results, waiting, running = {}, list(work), {}
    with contextlib.ExitStack() as stack, tempfile.TemporaryDirectory() as logs:
        free = [stack.enter_context(throwaway.checkout(root, commit)) for _ in range(min(jobs, len(work)))]
        try:
            while waiting or running:
                while waiting and free:
                    key, at, test = waiting.pop(0)
                    path = free.pop()
                    throwaway.move_to(path, at)
                    running[key] = (
                        path,
                        throwaway.Run(path, pytest_args(test), Path(logs) / str(len(results) + len(running))),
                    )
                for key, (path, run) in list(running.items()):
                    code = run.process.poll()
                    if code is None and run.seconds() < limit:
                        continue
                    run.stop()
                    results[key] = code, run.output()
                    del running[key]
                    free.append(path)
                    print(
                        f"{len(results)} of {len(work)} runs done ({run.seconds():.0f} s)", file=sys.stderr, flush=True
                    )
                    if isinstance(key, str) and code != 0:
                        return results
                time.sleep(0.2)
        finally:
            for _, run in running.values():
                run.stop()
    return results


def edit(old, new):
    """The first line that differs, before and after."""
    pairs = itertools.zip_longest(old.strip().splitlines(), new.strip().splitlines(), fillvalue="")
    before, after = next(((a, b) for a, b in pairs if a != b), (old, new))
    return " -> ".join(f"`{text.strip()[:80]}`" if text.strip() else "(nothing)" for text in (before, after))


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mutations")
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=900, help="seconds for one test run")
    options = parser.parse_args(argv)
    throwaway.raise_on_signals()
    try:
        mutations = read_mutations(options.mutations)
        jobs = min(options.jobs, most_jobs()) if options.jobs > 0 else most_jobs()
        root = throwaway.repo_root()
        merge = throwaway.Merge(root)
        places, work = [], [(test, merge.commit, test) for test in baselines(mutations)]
        for number, mutation in enumerate(mutations, 1):
            line, content = mutated(root, merge.commit, number, mutation)
            places.append(line)
            work.append(
                (number, throwaway.with_files(root, merge.commit, {mutation["file"]: content}), mutation["test"])
            )
        results = run_all(root, merge.commit, jobs, options.timeout, work)
    except throwaway.CheckError as error:
        print(error)
        return 2
    for test in baselines(mutations):
        code, output = results.get(test, (0, ""))
        if code != 0:
            print("\n".join(output.splitlines()[-40:]), file=sys.stderr)
            print(
                f"NO VERDICT on any mutation: without one, `{test}` {'ran out of time' if code is None else f'fails (exit {code})'}: {throwaway.summary_line(output)}"
            )
            return 1
    print(f"Mutations on {merge.title}:")
    caught = 0
    for number, (mutation, line) in enumerate(zip(mutations, places, strict=True), 1):
        code, output = results[number]
        if code is None:
            good, text = False, f"NO VERDICT: the tests ran longer than {options.timeout:.0f} s"
        else:
            good, text = verdict(code, output, shlex.split(mutation["test"])[0].endswith(".sh"))
        caught += good
        if text.startswith("NO VERDICT"):
            print(f"--- end of the output of mutation {number}", *output.splitlines()[-30:], sep="\n", file=sys.stderr)
        print(f"{number}. {mutation['file']}:{line} {edit(mutation['old'], mutation['new'])}")
        print(f"     {mutation['test']}\n     {text}")
    print(f"{caught} of {len(mutations)} caught")
    return 0 if caught == len(mutations) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
