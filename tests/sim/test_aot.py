from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from mapgen.sim import aot
from mapgen.sim.aot import COMPILE_FLOOR, Program, compile_all, compile_concurrency

GIB = 1024**3


@pytest.mark.parametrize(
    ("cores", "programs", "budget", "estimate", "expected"),
    [
        (8, 13, 10 * GIB, 2 * GIB, 5),  # the budget limits
        (8, 13, 10 * GIB - 1, 2 * GIB, 4),  # one byte short of five compiles
        (4, 13, 100 * GIB, 2 * GIB, 4),  # the cores limit
        (8, 3, 100 * GIB, 2 * GIB, 3),  # the programs limit
        (8, 13, 2 * GIB - 1, 2 * GIB, 1),  # not even one fits: still one
        (8, 13, 0, 2 * GIB, 1),
    ],
)
def test_the_compile_concurrency_is_the_least_of_cores_programs_and_compiles_the_budget_holds_and_at_least_one(
    cores: int, programs: int, budget: int, estimate: int, expected: int
) -> None:
    assert compile_concurrency(cores=cores, programs=programs, budget=budget, estimate=estimate) == expected


class _Lowered:
    """Stands in for a lowered program: `compile` waits a little and counts how many run at once."""

    running = 0
    most = 0
    lock = threading.Lock()

    def __init__(self, value: int) -> None:
        self.value = value

    def compile(self) -> Any:
        with _Lowered.lock:
            _Lowered.running += 1
            _Lowered.most = max(_Lowered.most, _Lowered.running)
        time.sleep(0.05)
        with _Lowered.lock:
            _Lowered.running -= 1
        return ("compiled", self.value)


@pytest.mark.parametrize(("budget", "most"), [(3 * COMPILE_FLOOR, 3), (COMPILE_FLOOR - 1, 1)])
def test_compiling_all_runs_as_many_at_once_as_the_budget_holds_and_keeps_the_order(
    monkeypatch: pytest.MonkeyPatch, budget: int, most: int
) -> None:
    # The first compile grows the process peak by nothing measurable, so the estimate is the floor.
    monkeypatch.setattr(aot, "peak_bytes", lambda: 0)
    _Lowered.running = _Lowered.most = 0
    lines: list[str] = []
    programs = [Program(f"map{i}", _Lowered(i)) for i in range(7)]
    out = compile_all(programs, budget=lambda: budget, log=lines.append, cores=8)
    assert out == [("compiled", i) for i in range(7)]
    assert _Lowered.most == most
    floor = COMPILE_FLOOR // aot.MIB
    assert f"compile ahead: budget {budget // aot.MIB} MiB, {floor} MiB per compile estimated, {most} at once" in lines
    assert [line for line in lines if line.startswith("compiling ")] == [f"compiling map{i}" for i in range(7)]


def test_compiling_all_reads_the_budget_again_between_compiles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aot, "peak_bytes", lambda: 0)
    _Lowered.running = _Lowered.most = 0
    reads: list[int] = []

    def budget() -> int:
        reads.append(1)
        # Room for four compiles at first, then for one.
        return 4 * COMPILE_FLOOR if len(reads) == 1 else COMPILE_FLOOR

    lines: list[str] = []
    compile_all([Program(f"map{i}", _Lowered(i)) for i in range(7)], budget=budget, log=lines.append, cores=8)
    widths = [line.rsplit(", ", 1)[1] for line in lines if line.startswith("compile ahead: ")]
    assert widths[0] == "4 at once"
    assert set(widths[1:]) == {"1 at once"}
    assert len(reads) > 1


def test_the_per_compile_estimate_counts_the_memory_planned_for_the_first_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(aot, "peak_bytes", lambda: 0)
    _Lowered.running = _Lowered.most = 0
    lines: list[str] = []
    # The plan of the first program is twice the floor, so a budget of four floors holds two compiles, not four.
    compile_all(
        [Program(f"map{i}", _Lowered(i)) for i in range(7)],
        budget=lambda: 4 * COMPILE_FLOOR,
        log=lines.append,
        cores=8,
        planned=lambda compiled: 2 * COMPILE_FLOOR,
    )
    estimate = 2 * COMPILE_FLOOR // aot.MIB
    assert (
        f"compile ahead: budget {4 * COMPILE_FLOOR // aot.MIB} MiB, {estimate} MiB per compile estimated, 2 at once"
        in lines
    )
    assert _Lowered.most == 2
