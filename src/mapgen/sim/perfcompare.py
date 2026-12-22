"""The perf gate: whether this tree plays the sim benchmarks slower than a baseline commit does.

A rate in wall-clock time says as much about the load of the machine as about the code: on the CI node the rate of one
commit differed by a factor of 4. So the gate never judges a rate on its own. It runs both trees at the same time, one
process each, and lets them play in turns of about a second (A B, B A, ...). A load on the machine slows both turns of a
pair, so the ratio of the two rates stays. The verdict is on the median ratio over the pairs.

The baseline is the commit in `perf-baseline.json`. It moves only when somebody moves it, so small losses add up.
"""

from __future__ import annotations

import contextlib
import json
import os
import statistics
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol, Self

from mapgen.sim.perfbench import BENCHES, Bench, PerfBenchError

MAX_DROP: Final = 0.25
# A benchmark at or above this ratio passes at once. Below it, new processes measure it again, for longer.
CLEAR_RATIO: Final = 0.9
PAIRS: Final = 6
CONFIRM_PAIRS: Final = 12
TURN_SECONDS: Final = 1.0
MOST_PLAYS: Final = 60
# A benchmark that needs a new env for each play builds them all in advance, so its turns are shorter.
MOST_SINGLE_USE_PLAYS: Final = 5
ROOT: Final = Path(__file__).resolve().parents[3]
BASELINE_FILE: Final = Path("perf-baseline.json")
MOVE_BASELINE: Final = "set `commit` in perf-baseline.json to a newer master commit, with the reason in `why`"


class Player(Protocol):
    """One tree that plays benchmarks; `prepare` returns the seconds one play takes, or None without the benchmark."""

    def prepare(self, name: str, plays: int) -> float | None: ...

    def play(self, plays: int) -> float: ...


# Starts the baseline and this tree, in this order, and ends both.
Start = Callable[[], contextlib.AbstractContextManager[tuple[Player, Player]]]


@dataclass(frozen=True)
class Comparison:
    """The rates of one benchmark, a pair for each turn; `baseline` is empty when the baseline lacks the benchmark."""

    name: str
    unit: str
    baseline: tuple[float, ...]
    rates: tuple[float, ...]
    confirmed: bool = False  # whether these are the rates of the second, longer measurement
    load: str = ""

    @property
    def ratio(self) -> float | None:
        if not self.baseline:
            return None
        return statistics.median(new / old for old, new in zip(self.baseline, self.rates, strict=True))

    @property
    def failed(self) -> bool:
        return self.confirmed and self.ratio is not None and self.ratio < 1.0 - MAX_DROP

    def text(self) -> str:
        rate = statistics.median(self.rates)
        if self.ratio is None:
            return f"{self.name:<14} {rate:>12.4g} {'-':>12} {'-':>7}  {self.unit:<15} new, not in the baseline"
        status = "FAIL" if self.failed else "ok, measured again" if self.confirmed else "ok"
        old = statistics.median(self.baseline)
        return f"{self.name:<14} {rate:>12.4g} {old:>12.4g} {self.ratio:>7.2f}  {self.unit:<15} {status}"


@dataclass
class Load:
    """How busy the machine is, from its load average and its CPU pressure since the last `text`."""

    _stalled: float | None = field(default=None, init=False)
    _at: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self._read()

    def _read(self) -> None:
        self._at = float(Path("/proc/uptime").read_text().split()[0])
        try:
            first = Path("/proc/pressure/cpu").read_text().split("\n", 1)[0]
            self._stalled = float(first.rsplit("total=", 1)[1]) / 1e6
        except (OSError, IndexError, ValueError):
            self._stalled = None

    def text(self) -> str:
        before, at = self._stalled, self._at
        self._read()
        text = f"load average {os.getloadavg()[0]:.1f} on {os.cpu_count()} CPUs"
        if before is not None and self._stalled is not None and self._at > at:
            text += f", a process waited for a CPU {(self._stalled - before) / (self._at - at):.0%} of the time"
        return text


def _measure(start: Start, benches: Sequence[Bench], pairs: int, confirmed: bool) -> dict[str, Comparison]:
    found = {}
    with start() as sides, ThreadPoolExecutor(2) as both:
        for bench in benches:
            load = Load()
            most = MOST_SINGLE_USE_PLAYS if bench.single_use else MOST_PLAYS
            # Building and compiling take longer than the turns, and nothing is measured meanwhile: both at once.
            seconds = list(both.map(lambda side, name=bench.name, n=pairs * most: side.prepare(name, n), sides))
            took = [s for s in seconds if s is not None]
            if seconds[1] is None:
                raise PerfBenchError(f"this tree has no benchmark {bench.name}")
            plays = max(1, min(most, round(TURN_SECONDS / min(took))))
            rates: tuple[list[float], list[float]] = ([], [])
            for pair in range(pairs):
                for side in (0, 1) if pair % 2 == 0 else (1, 0):
                    if seconds[side] is not None:
                        rates[side].append(sides[side].play(plays))
            result = Comparison(bench.name, bench.unit, tuple(rates[0]), tuple(rates[1]), confirmed, load.text())
            print(f"perf: {result.text()} ({result.load})", file=sys.stderr, flush=True)
            found[bench.name] = result
    return found


def compare(start: Start, benches: Sequence[Bench] = BENCHES) -> list[Comparison]:
    """Compare each benchmark. One that looks slower is measured again, by new processes, and that result decides."""
    found = _measure(start, benches, PAIRS, False)
    doubtful = [b for b in benches if (found[b.name].ratio or CLEAR_RATIO) < CLEAR_RATIO]
    if doubtful:
        found |= _measure(start, doubtful, CONFIRM_PAIRS, True)
    return [found[b.name] for b in benches]


def failure(result: Comparison, commit: str) -> str:
    """What a failed gate prints: both rates, and how busy the machine was while they were measured."""
    old, new = statistics.median(result.baseline), statistics.median(result.rates)
    return (
        f"{result.name}: {new:.4g} {result.unit} here and {old:.4g} at {commit[:8]}, played in turns: "
        f"{1 - (result.ratio or 0):.0%} slower, the limit is {MAX_DROP:.0%} ({result.load}). "
        f"Make it faster, or accept the loss: {MOVE_BASELINE}."
    )


def table(results: Sequence[Comparison], commit: str) -> str:
    head = f"{'benchmark':<14} {'median rate':>12} {commit[:8]:>12} {'ratio':>7}  {'unit':<15} status"
    return "\n".join([head, *(r.text() for r in results)])


def report(results: Sequence[Comparison], commit: str) -> dict[str, Any]:
    return {
        "schema": "sim_perf_compare",
        "schema_version": 1,
        "baseline": commit,
        "benchmarks": [
            {"name": r.name, "unit": r.unit, "baseline_rates": list(r.baseline), "rates": list(r.rates)}
            | {"ratio": r.ratio, "measured_again": r.confirmed, "failed": r.failed, "load": r.load}
            for r in results
        ],
    }


def baseline_commit(path: Path = BASELINE_FILE) -> str:
    try:
        data = json.loads(path.read_text())
        commit = data["commit"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PerfBenchError(f"{path}: no baseline commit ({type(error).__name__})") from error
    if not isinstance(commit, str) or len(commit) != 40 or set(commit) - set("0123456789abcdef"):
        raise PerfBenchError(f"{path}: `commit` must be a full commit ID")
    return commit


class _Process:
    """A `perfworker` process on one tree."""

    def __init__(self, tree: Path, label: str) -> None:
        self._label = label
        worker = Path(__file__).with_name("perfworker.py")
        command = [sys.executable, "-P", str(worker), str(tree)]
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def _ask(self, request: str) -> float | None:
        assert self._process.stdin is not None
        assert self._process.stdout is not None
        with contextlib.suppress(BrokenPipeError):
            self._process.stdin.write(request + "\n")
            self._process.stdin.flush()
        answer = self._process.stdout.readline()
        if not answer:
            raise PerfBenchError(f"{self._label} cannot run the benchmarks (`{request}`); its error is above")
        found: float | None = json.loads(answer)
        return found

    def prepare(self, name: str, plays: int) -> float | None:
        return self._ask(f"prepare {name} {plays}")

    def play(self, plays: int) -> float:
        rate = self._ask(f"play {plays}")
        assert rate is not None
        return rate

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self._process.kill()
        self._process.communicate()


@contextlib.contextmanager
def processes(baseline: Path, tree: Path) -> Generator[tuple[Player, Player]]:
    old = f"the baseline (if it is too old for today's libraries, {MOVE_BASELINE})"
    with _Process(baseline, old) as first, _Process(tree, "this tree") as second:
        yield first, second


def _git(*arguments: str, cwd: Path, **options: Any) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *arguments], cwd=cwd, check=False, **options)


@contextlib.contextmanager
def checkout(commit: str, root: Path = ROOT) -> Generator[Path]:
    """The files of `commit` in a folder of their own; a clone without the commit fetches it, and stays as it is."""
    with tempfile.TemporaryDirectory(prefix="perf-baseline-") as folder:
        source, files = root, Path(folder) / "files"
        files.mkdir()
        if _git("cat-file", "-e", f"{commit}^{{commit}}", cwd=root, stderr=subprocess.DEVNULL).returncode:
            # Not into this clone: a shallow fetch would cut the history that other CI stages read from it.
            source = Path(folder) / "repo"
            url = _git("remote", "get-url", "origin", cwd=root, stdout=subprocess.PIPE).stdout.decode().strip()
            _git("init", "-q", str(source), cwd=root)
            retry = root / "scripts" / "ci" / "git-fetch-retry.sh"
            if subprocess.run(["sh", str(retry), "-q", "--depth=1", url, commit], cwd=source, check=False).returncode:
                raise PerfBenchError(f"cannot fetch the baseline commit {commit}")
        archive = Path(folder) / "files.tar"
        if _git("archive", "-o", str(archive), commit, cwd=source).returncode:
            raise PerfBenchError(f"cannot read the files of the baseline commit {commit}")
        with tarfile.open(archive) as tar:
            tar.extractall(files, filter="data")
        archive.unlink()
        yield files
