"""The perf gate compares two trees by the rates they play in turns, whatever the load of the machine is."""

from __future__ import annotations

import contextlib
import random
import subprocess
from collections.abc import Generator, Sequence
from pathlib import Path

import pytest

from mapgen.sim import perfcompare
from mapgen.sim.perfbench import Bench, PerfBenchError
from mapgen.sim.perfcompare import CONFIRM_PAIRS, PAIRS, Comparison, Player, compare

ROOT = Path(__file__).parents[2]


def _bench(name: str = "a") -> Bench:
    return Bench(name, "x/s", lambda _bsp: lambda: 1.0)


class Machine:
    """Both trees of a comparison on a machine whose speed changes. `ratios`: how fast this tree is against the
    baseline, one value for each time the processes start; the last one repeats."""

    def __init__(self, ratios: Sequence[float], load: float = 0.0, absent: str = "") -> None:
        self.ratios, self.load, self.absent = list(ratios), load, absent
        self.random = random.Random(1)
        self.speed = 1.0
        self.turns = 0
        self.starts = 0

    @contextlib.contextmanager
    def start(self) -> Generator[tuple[Player, Player]]:
        ratio = self.ratios[min(self.starts, len(self.ratios) - 1)]
        self.starts += 1
        yield _Side(self, 1.0, self.absent), _Side(self, ratio, "")

    def rate(self, factor: float) -> float:
        if self.turns % 2 == 0:  # the load holds for both turns of a pair
            self.speed = 1.0 - self.random.random() * self.load
        self.turns += 1
        return 100.0 * factor * self.speed


class _Side:
    def __init__(self, machine: Machine, factor: float, absent: str) -> None:
        self.machine, self.factor, self.absent = machine, factor, absent

    def prepare(self, name: str, plays: int) -> float | None:
        return None if name == self.absent else 1.0

    def play(self, plays: int) -> float:
        return self.machine.rate(self.factor)


@pytest.mark.parametrize("load", [0.0, 0.8])
def test_the_verdict_is_the_same_on_an_idle_and_on_a_loaded_machine(load: float) -> None:
    (same,) = compare(Machine([1.0], load).start, [_bench()])
    assert (same.failed, same.confirmed, len(same.rates)) == (False, False, PAIRS)
    (slower,) = compare(Machine([0.6], load).start, [_bench()])
    assert (slower.failed, len(slower.rates)) == (True, CONFIRM_PAIRS)


def test_a_loss_that_new_processes_do_not_show_passes() -> None:
    machine = Machine([0.6, 1.0])
    (result,) = compare(machine.start, [_bench()])
    assert (result.failed, result.confirmed, machine.starts) == (False, True, 2)


def test_the_limit_is_a_quarter() -> None:
    assert not compare(Machine([0.76]).start, [_bench()])[0].failed
    assert compare(Machine([0.74]).start, [_bench()])[0].failed


def test_a_benchmark_the_baseline_does_not_have_passes() -> None:
    old, new = compare(Machine([0.5], absent="new").start, [_bench("old"), _bench("new")])
    assert old.failed
    assert (new.failed, new.ratio, len(new.rates)) == (False, None, PAIRS)


def test_a_failure_names_both_rates_and_the_load() -> None:
    result = Comparison("a", "x/s", (100.0, 50.0, 10.0), (60.0, 30.0, 6.0), True, "load average 9.0 on 4 CPUs")
    text = perfcompare.failure(result, "f" * 40)
    for part in ("30 x/s here", "50 at ffffffff", "40% slower", "load average 9.0 on 4 CPUs"):
        assert part in text


def test_the_baseline_in_the_repository_is_a_full_commit() -> None:
    assert len(perfcompare.baseline_commit(ROOT / "perf-baseline.json")) == 40


@pytest.mark.parametrize("text", ["", "{}", "[]", '{"commit": "master"}', '{"commit": 5}'])
def test_a_file_without_a_full_commit_is_an_error(tmp_path: Path, text: str) -> None:
    path = tmp_path / "perf-baseline.json"
    path.write_text(text)
    with pytest.raises(PerfBenchError):
        perfcompare.baseline_commit(path)


# A tree with one benchmark that sleeps for the time in `seconds.txt`.
_BENCHMARKS = """
import time
from pathlib import Path
from types import SimpleNamespace

print("text on standard output is not an answer")
REPETITIONS = 0
FIXTURE_BSP = Path(__file__).with_name("seconds.txt")


def prepare(path):
    left = [None] * (REPETITIONS + 1)

    def play():
        left.pop()
        time.sleep(float(path.read_text()))
        return 1.0

    play()
    return play


BENCHES = [SimpleNamespace(name="nap", prepare=prepare)]
"""


def _tree(folder: Path, seconds: str) -> Path:
    package = folder / "src" / "mapgen" / "sim"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package.parent / "__init__.py").touch()
    (package / "perfbench.py").write_text(_BENCHMARKS)
    (package / "seconds.txt").write_text(seconds)
    return folder


def test_two_real_processes_play_their_own_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(perfcompare, "TURN_SECONDS", 0.05)
    fast, slow = _tree(tmp_path / "fast", "0.02"), _tree(tmp_path / "slow", "0.06")
    nap = [Bench("nap", "naps/s", lambda _bsp: lambda: 1.0, single_use=True)]
    assert compare(lambda: perfcompare.processes(fast, slow), nap)[0].failed
    (faster,) = compare(lambda: perfcompare.processes(slow, fast), nap)
    assert faster.ratio is not None
    assert faster.ratio > 1.5


def test_a_baseline_that_cannot_run_says_what_to_do(tmp_path: Path) -> None:
    good, broken = _tree(tmp_path / "good", "0"), _tree(tmp_path / "broken", "0")
    (broken / "src/mapgen/sim/perfbench.py").write_text("import a_library_that_is_gone\n")
    with pytest.raises(PerfBenchError, match=r"the baseline .*perf-baseline\.json"):
        compare(lambda: perfcompare.processes(broken, good), [_bench("nap")])


def _git(folder: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    run = subprocess.run(["git", *identity, *arguments], cwd=folder, check=True, capture_output=True, text=True)
    return run.stdout.strip()


def test_the_baseline_comes_from_origin_when_a_shallow_clone_lacks_it(tmp_path: Path) -> None:
    origin, clone = tmp_path / "origin", tmp_path / "clone"
    origin.mkdir()
    _git(origin, "init", "-q")
    _git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    script = origin / "scripts" / "ci" / "git-fetch-retry.sh"
    script.parent.mkdir(parents=True)
    script.write_text((ROOT / "scripts/ci/git-fetch-retry.sh").read_text())
    commits = []
    for text in ("one", "two"):
        (origin / "file").write_text(text)
        _git(origin, "add", ".")
        _git(origin, "commit", "-qm", text)
        commits.append(_git(origin, "rev-parse", "HEAD"))
    _git(tmp_path, "clone", "-q", "--depth=1", f"file://{origin}", str(clone))
    for commit, text in zip(commits, ("one", "two"), strict=True):
        with perfcompare.checkout(commit, clone) as files:
            assert (files / "file").read_text() == text
    assert _git(clone, "rev-list", "HEAD") == commits[1]
    assert _git(clone, "status", "--porcelain") == ""
