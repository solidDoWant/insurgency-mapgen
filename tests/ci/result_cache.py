"""A cache of passing test files, keyed on everything a test file can depend on.

The key of a test file is a hash of the files in its import closure (the graph of
`tests/ci/stage_closure.py`), the data files whose name that closure's source mentions, and the lock
file. A test file whose key already passed cannot give a different result, so a run skips it.
`master` saves the keys of the files that passed; a pull request run and `master` skip a file whose
key is saved. The saved keys live in a folder of the golden cache.

Usage:
  python3 -m tests.ci.result_cache unit-tests          print every test file the `unit` stage runs
  python3 -m tests.ci.result_cache filter DIR FILE...  print the files DIR holds no passing key for
  python3 -m tests.ci.result_cache record DIR FILE...  save the keys of the files (they passed)
  python3 -m tests.ci.result_cache workers FILE...     print how many pytest workers the files need

`filter` prints the hit rate on stderr.
"""

import functools
import hashlib
import re
import subprocess
import sys
from pathlib import Path

from tests.ci import select_tests as st
from tests.ci import stage_closure as sc

LOCK_FILE = "uv.lock"


@functools.cache
def _forward() -> dict[str, frozenset[str]]:
    return {
        str(p.relative_to(sc.ROOT)): frozenset(str(d.relative_to(sc.ROOT)) for d in sc.dependencies(p))
        for p in st._graph_files()
    }


@functools.cache
def _data_files() -> tuple[str, ...]:
    out = subprocess.run(["git", "ls-files"], cwd=sc.ROOT, check=True, capture_output=True, text=True).stdout
    return tuple(
        f
        for f in sorted(out.splitlines())
        if not f.endswith((".py", ".md")) and f != LOCK_FILE and (sc.ROOT / f).is_file()
    )


@functools.cache
def _named_data(file: str) -> frozenset[str]:
    """The data files a Python file names: by file name, or a fixture folder name in quotes."""
    text = (sc.ROOT / file).read_text()
    found = set()
    for data in _data_files():
        path = Path(data)
        folder = path.parts[2] if path.parts[:2] == ("tests", "fixtures") and len(path.parts) > 3 else ""
        if path.name in text or (folder and re.search(rf"[\"']{re.escape(folder)}[\"']", text)):
            found.add(data)
    return frozenset(found)


@functools.cache
def _digest(file: str) -> str:
    return hashlib.sha256((sc.ROOT / file).read_bytes()).hexdigest()


def key(test_file: str) -> str:
    """The cache key of one test file."""
    forward = _forward()
    seen: set[str] = set()
    todo = [test_file, "tests/conftest.py"]
    while todo:
        file = todo.pop()
        if file not in seen:
            seen.add(file)
            todo.extend(forward.get(file, ()))
    files = set(seen)
    for file in seen:
        files |= _named_data(file)
    files.add(LOCK_FILE)
    digest = hashlib.sha256()
    for file in sorted(files):
        digest.update(f"{file}\0{_digest(file)}\n".encode())
    return digest.hexdigest()


def unit_tests() -> list[str]:
    """Every test file of the `unit` stage: all test files except the ones with their own stage."""
    split = st._split_tests()
    files = sorted(str(p.relative_to(sc.ROOT)) for p in (sc.ROOT / "tests").rglob("*.py"))
    return [f for f in files if st._is_test(f) and not any(f == s or f.startswith(f"{s}/") for s in split)]


def _expand(entries: list[str]) -> list[str]:
    """Test files for the entries: a folder stands for the test files under it."""
    files: list[str] = []
    for entry in entries:
        target = sc.ROOT / entry
        if target.is_dir():
            files += sorted(
                str(p.relative_to(sc.ROOT)) for p in target.rglob("*.py") if st._is_test(str(p.relative_to(sc.ROOT)))
            )
        else:
            files.append(entry)
    return files


def filter_passed(directory: Path, entries: list[str]) -> tuple[list[str], int]:
    """The entries to run, and how many test files were skipped. A folder entry is expanded."""
    run = [f for f in _expand(entries) if not (directory / key(f)).exists()]
    return run, len(_expand(entries)) - len(run)


def record(directory: Path, entries: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for file in _expand(entries):
        (directory / key(file)).write_text(file + "\n")


def main(argv: list[str]) -> int:
    command = argv[0] if argv else ""
    if command == "unit-tests":
        print("\n".join(unit_tests()))
    elif command == "filter" and len(argv) >= 2:
        run, hits = filter_passed(Path(argv[1]), argv[2:])
        total = hits + len(run)
        print(f"result cache: {hits} of {total} test files already passed with the same inputs", file=sys.stderr)
        if run:
            print("\n".join(run))
    elif command == "workers":
        print(st.workers(st.count_tests(argv[1:])))
    elif command == "record" and len(argv) >= 2:
        record(Path(argv[1]), argv[2:])
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
