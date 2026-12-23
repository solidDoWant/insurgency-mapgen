"""The test files that already passed with the same inputs, shared by every `make precheck` on one machine.

A worker's precheck and the scheduler's precheck of the same worktree run the same test files. Each one records a
file that passed under a key, and skips a file whose key is recorded.

A stale key would hide a broken test, so the key covers more than the CI cache's (tests/ci/result_cache.py), which
follows imports and the data files that the source names. It adds every file of the checkout, committed or not,
except the other test files and the Markdown pages, which count only when the test names or imports them. A test that
looks at the repository itself (it lists folders, runs git or scripts, or loads files by path) gets a key over every
file, the commit and `origin/master`. A test that reads files outside the repository gets no key, and always runs.

Files that git ignores and the state of the machine (free memory, installed system tools) are not in the key.
"""

import functools
import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from tests.ci import result_cache as rc
from tests.ci import select_tests as st
from tests.ci import stage_closure as sc

STORE_ENV = "PRECHECK_STORE"
DEFAULT_STORE = "/workspace/.cache/precheck-passed"
MAX_AGE_SECONDS = 3 * 24 * 3600

# Variables with these prefixes can change what a test does. The compile cache only changes how fast it runs, and its
# folder differs between a worker's session and the scheduler. What the dev shell sets (these two, and paths in the Nix
# store) is left out as well: the scheduler may run outside that shell, and the key covers the files that define it.
ENV_PREFIXES = ("HYPOTHESIS_", "JAX_", "MAPGEN_", "OMP_", "PYTHON", "XLA_")
ENV_IGNORED = (
    "JAX_COMPILATION_CACHE_",
    "JAX_PERSISTENT_CACHE_",
    "MAPGEN_JAX_CACHE_LIMIT_BYTES",
    "PYTHONHASHSEED",
    "PYTHONNOUSERSITE",
)

# Every test loads these; what they look up outside their imports does not decide a test's result.
SHARED_TEST_FILES = frozenset(
    {"tests/conftest.py", "tests/compile_budget.py", "tests/crash_recovery.py", "tests/worker_exit.py"}
)
LOOKS_AT_THE_REPOSITORY = re.compile(
    r"\b(?:i?glob|rglob|iterdir|listdir|scandir|walk)\(|\bsubprocess\b|\bPopen\b|\bos\.(?:system|exec|spawn)"
    r"|\bimport_module\b|\bspec_from_file_location\b|\bSourceFileLoader\b|__import__|\brunpy\b|\bpkgutil\b"
    r"|[\"'](?:git|make|bash|sh)[\"']|\bscripts\b"
)
READS_OUTSIDE = re.compile(r"[\"']/workspace\b|\bPath\.home\(|\bexpanduser\(")
# The default pytest run leaves tests with these markers out, and says so only when xdist is off.
LEFT_OUT = re.compile(r"\bmark\.(?:corpus|service|real_run)\b")


@dataclass(frozen=True)
class Snapshot:
    """The checkout at one moment. `stamps` show a file that was changed and changed back."""

    digests: Mapping[str, str]
    stamps: Mapping[str, tuple[int, int, int]]
    refs: str
    environment: str


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=sc.ROOT, check=True, capture_output=True, text=True).stdout


def environment(variables: Mapping[str, str]) -> str:
    """What a test's result depends on besides the checkout: the interpreter, the machine type and the variables."""
    config = (sc.ROOT / ".venv" / "pyvenv.cfg").read_text()
    found = re.search(r"^version(?:_info)? *= *(\S+)", config, re.MULTILINE)
    if not found:
        raise ValueError("no Python version in .venv/pyvenv.cfg")
    chosen = {
        k: v
        for k, v in variables.items()
        if k.startswith(ENV_PREFIXES) and not k.startswith(ENV_IGNORED) and not v.startswith("/nix/store/")
    }
    return json.dumps([found.group(1), platform.system(), platform.machine(), chosen], sort_keys=True)


def snapshot() -> Snapshot:
    digests: dict[str, str] = {}
    stamps: dict[str, tuple[int, int, int]] = {}
    names = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
    for name in sorted({n for n in names if n}):
        path = sc.ROOT / name
        if not path.is_file():
            continue
        stat = path.stat()
        digests[name] = f"{hashlib.sha256(path.read_bytes()).hexdigest()} {stat.st_mode & 0o111}"
        stamps[name] = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
    return Snapshot(digests, stamps, _git("rev-parse", "HEAD", "origin/master"), environment(os.environ))


@functools.cache
def _text(root: Path, file: str) -> str:
    return (root / file).read_text(errors="replace")


def _counts_only_when_used(file: str) -> bool:
    return st._is_test(file) or (file.endswith(".md") and not file.startswith(("src/", "packages/", "tests/")))


def looks_at_the_repository(texts: Iterable[str]) -> bool:
    return any(LOOKS_AT_THE_REPOSITORY.search(text) for text in texts)


def key(test: str, state: Snapshot) -> tuple[str, bool] | None:
    """(key, whether it covers the whole repository) of one test file; None when no key is safe."""
    inputs = rc.inputs(test)
    if not inputs <= set(state.digests):
        return None  # git ignores a file the test reads, so nothing would notice a change to it
    texts = [
        _text(sc.ROOT, f)
        for f in sorted(inputs)
        if f.startswith("tests/") and f.endswith(".py") and f not in SHARED_TEST_FILES
    ]
    if any(READS_OUTSIDE.search(text) or LEFT_OUT.search(text) for text in texts):
        return None
    whole = test.startswith("tests/ci/") or looks_at_the_repository(texts)
    digest = hashlib.sha256()
    digest.update(f"{test}\0{rc.key(test)}\0{state.environment}\0{state.refs if whole else ''}\n".encode())
    for file, content in state.digests.items():
        if whole or file in inputs or not _counts_only_when_used(file) or any(Path(file).name in t for t in texts):
            digest.update(f"{file}\0{content}\n".encode())
    return digest.hexdigest(), whole


OUTCOMES = "PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS"
# `path::test PASSED [ 5%]` in one process, `[gw0] [ 5%] PASSED path::test` with xdist.
PLAIN_LINE = re.compile(rf"^(tests/\S+?\.py)::.* ({OUTCOMES})(?: \(.*\))?(?: +\[ *\d+%\])?$", re.MULTILINE)
XDIST_LINE = re.compile(rf"^\[gw\d+\] \[ *\d+%\] ({OUTCOMES}) (tests/\S+?\.py)::.*$", re.MULTILINE)
SUMMARY_LINE = re.compile(r"^=+ (\d+ \w+(?:, \d+ \w+)*) in [\d.]+s(?: \([\d:]+\))? =+$", re.MULTILINE)
SUMMARY_WORDS = {"PASSED": "passed", "SKIPPED": "skipped", "XFAIL": "xfailed", "XPASS": "xpassed"}


def files_that_passed(output: str) -> set[str]:
    """The test files whose every test ran and passed, from the output of a `pytest -v` run that exited 0.

    Empty when the lines do not add up to pytest's own summary (a run that was cut off and started again, a test left
    out by a marker): the run then does not say which file passed in full.
    """
    outcomes = [(m[1], m[2]) for m in PLAIN_LINE.finditer(output)]
    outcomes += [(m[2], m[1]) for m in XDIST_LINE.finditer(output)]
    summaries = SUMMARY_LINE.findall(output)
    if len(summaries) != 1:
        return set()
    totals = {word: int(count) for count, word in re.findall(r"(\d+) (\w+)", summaries[0])}
    totals.pop("warning", None)
    totals.pop("warnings", None)
    seen = Counter(SUMMARY_WORDS.get(outcome, outcome) for _, outcome in outcomes)
    if totals != dict(seen):
        return set()
    return {f for f, _ in outcomes} - {f for f, outcome in outcomes if outcome != "PASSED"}


class PassedStore:
    """The recorded passes, as one small file per key, for the checkout as it is when this is created."""

    def __init__(self, directory: Path | None, tests: Iterable[str], *, fresh: bool = False) -> None:
        """`fresh`: run every test, whatever is recorded, and record what passes."""
        self.directory = directory
        self.fresh = fresh
        self.note = ""
        self.keys: dict[str, tuple[str, bool]] = {}
        if directory is None or os.environ.get("PYTEST_ADDOPTS"):  # added options can leave tests out
            self.directory = None
            return
        try:
            directory.mkdir(parents=True, exist_ok=True)
            self.state = snapshot()
            for test in dict.fromkeys(tests):
                found = key(test, self.state)
                if found:
                    self.keys[test] = found
        except (OSError, ValueError, SyntaxError, subprocess.SubprocessError) as error:
            self.keys = {}
            self.note = f"no record of passed tests is used: {type(error).__name__}: {error}"[:300]

    def has_passed(self, test: str) -> bool:
        if self.directory is None or self.fresh or test not in self.keys:
            return False
        path = self.directory / self.keys[test][0]
        try:
            return time.time() - path.stat().st_mtime < MAX_AGE_SECONDS and json.loads(path.read_text())["test"] == test
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def record(self, tests: Iterable[str]) -> None:
        """Record test files that passed, unless the checkout changed since the keys were made: the tests may then
        have run on other files than the keys describe."""
        wanted = [t for t in tests if t in self.keys]
        if self.directory is None or not wanted:
            return
        try:
            now = snapshot()
            if (now.digests, now.stamps) != (self.state.digests, self.state.stamps):
                return
            for test in wanted:
                name, whole = self.keys[test]
                if whole and now.refs != self.state.refs:
                    continue
                self._write(name, {"test": test, "commit": now.refs.split()[0]})
            self._prune()
        except (OSError, ValueError, subprocess.SubprocessError):
            return  # an unrecorded pass only costs the next precheck a run

    def forget(self, tests: Iterable[str]) -> None:
        """Drop the records of test files that ran again and did not pass."""
        for test in tests:
            if self.directory is not None and test in self.keys:
                (self.directory / self.keys[test][0]).unlink(missing_ok=True)

    def _write(self, name: str, entry: dict[str, str]) -> None:
        assert self.directory is not None
        handle, temporary = tempfile.mkstemp(dir=self.directory, prefix=".new-")
        with os.fdopen(handle, "w") as out:
            json.dump(entry, out)
        Path(temporary).replace(self.directory / name)

    def _prune(self) -> None:
        assert self.directory is not None
        for path in self.directory.iterdir():
            try:
                if time.time() - path.stat().st_mtime >= MAX_AGE_SECONDS:
                    path.unlink()
            except FileNotFoundError:  # another precheck pruned it
                continue


def store_directory() -> Path | None:
    """The shared folder: `PRECHECK_STORE` (empty turns the store off), else the default on a machine that has its
    persistent volume."""
    value = os.environ.get(STORE_ENV)
    if value is not None:
        return Path(value) if value else None
    default = Path(DEFAULT_STORE)
    return default if default.parents[1].is_dir() else None
