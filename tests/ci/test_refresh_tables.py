"""`make refresh-stage-tables`: file times, shards and memory plans from the logs of master runs."""

import json
from pathlib import Path

import pytest

from tests.ci import refresh_tables as rt
from tests.ci import sim_groups as sg

A, B, C, GONE = (f"tests/sim/test_{name}.py" for name in ("a", "b", "c", "gone"))


def _stage(name: str, peak: int, seconds: dict[str, float], *, selective: bool = False) -> str:
    lines = [
        f"==================== stage {name}: passed in 900s ====================",
        "3.21s call tests/sim/x.py::test",
    ]
    lines += [f"{value:8.2f}s {path}" for path, value in seconds.items()]
    lines += ["::: fast-lane: selective since 0123"] if selective else []
    return "\n".join([*lines, f"::: stage-table: {name} wall 900 s, cpu 800.5 s, peak {peak} MiB, queued 12 s"])


def test_only_the_simulator_stages_that_ran_in_full_are_read() -> None:
    parts = [_stage("sim", 1700, {A: 10}), _stage("sim-2", 900, {B: 20}, selective=True), _stage("unit", 900, {C: 1})]
    log = "\n".join(parts)
    stages = rt.stages_of(log)
    assert set(stages) == {"sim"}
    assert (stages["sim"].seconds, stages["sim"].peak) == ({A: 10.0}, 1700)


@pytest.mark.parametrize(
    "line",
    [
        "sim-2 stage stopped after its hang guard of 1800 s",
        "ci-stages: stopped after its limit: the run's time limit",
        "ci-stages: docker run ended with status 137 (signal 9): the stage was killed or crashed",
        "::: memory limit of sim-2: a process was killed or crashed, out of memory",
        "make: *** [Makefile:196: test-sim-2-py] Error 137",
        "make: *** [Makefile:196: test-sim-2-py] Error 255",
        "[gw0] node down: Not properly terminated",
    ],
)
def test_a_stage_that_was_cut_short_does_not_count(line: str) -> None:
    failed = _stage("sim-2", 1861, {B: 129}).replace("passed in", "FAILED after")
    whole = _stage("sim-3", 1700, {C: 5}).replace("passed in", "FAILED after")
    whole += "\nmake: *** [Makefile:200: test-sim-3-py] Error 1"
    log = "\n".join([_stage("sim", 1700, {A: 10}), failed, line, whole])
    assert set(rt.stages_of(log)) == {"sim", "sim-3"}


def test_only_missing_and_clearly_wrong_times_change(tmp_path: Path) -> None:
    kept = {f"tests/sim/test_{n}.py": v for n, v in {"near": 100.0, "short": 2.0, "slow": 50.0, "fast": 300.0}.items()}
    measured = dict(zip(kept, [130.0, 15.0, 200.0, 90.0], strict=True)) | {A: 70.0, GONE: 5.0}
    for path in (*kept, A):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("")
    runs = [{"sim": rt.Stage(seconds=measured, peak=1)}]
    table = rt.new_seconds({**kept, GONE: 9.0}, runs, tmp_path)
    near, short, slow, fast = kept
    assert table == {A: 70.0, near: 100.0, short: 2.0, slow: 200.0, fast: 90.0}


def test_a_file_time_is_the_longest_of_the_runs(tmp_path: Path) -> None:
    (tmp_path / A).parent.mkdir(parents=True)
    (tmp_path / A).write_text("")
    runs = [{"sim": rt.Stage(seconds={A: value}, peak=1)} for value in (40.0, 500.0, 60.0)]
    assert rt.new_seconds({}, runs, tmp_path) == {A: 500.0}


def test_a_stopped_stage_only_raises_a_time(tmp_path: Path) -> None:
    for path in (A, B, C):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("")
    whole = _stage("sim", 1700, {A: 100, B: 100})
    cut = _stage("sim-2", 1700, {A: 300, B: 30, C: 70}) + "\nsim-2 stage stopped after its hang guard of 1800 s"
    stopped = rt.stopped_stages(cut)
    assert set(stopped) == {"sim-2"}
    table = rt.new_seconds({C: 200.0}, [rt.stages_of(whole)], tmp_path, [stopped, rt.stopped_stages(whole)])
    assert table == {A: 300.0, B: 100.0, C: 200.0}


def test_a_stage_plans_the_lowest_peak_that_its_heaviest_file_was_seen_in() -> None:
    ci = "  sim:\n    run: PYTEST_WORKERS=1 x\n  sim-2:\n    # why\n    run: PYTEST_WORKERS=2 x\n  sim-3:\n    run: x\n"
    runs = [
        {"sim": rt.Stage({A: 1, B: 1}, 2400), "sim-2": rt.Stage({C: 1}, 2800)},
        {"sim": rt.Stage({A: 1}, 2390), "sim-3": rt.Stage({B: 1}, 1500)},
    ]
    # A is heavy (2,390), B is not (1,500). C ran only beside another worker, so it counts as a usual file (1,945).
    # `sim-2` has two workers: at least its own peak.
    assert rt.plans([[B], [A], [C]], runs, ci) == {"sim": 1536, "sim-2": 2816, "sim-3": 1984}


def test_only_the_master_plans_change() -> None:
    gate = "expected_mib() {\n\tsim) echo 1 ;;\n\tsim-2) echo 2 ;;\n}\npull_request_mib() {\n\tsim) echo 3 ;;\n}\n"
    assert rt.with_plans(gate, {"sim": 64}) == gate.replace("sim) echo 1 ;;", "sim) echo 64 ;;")
    with pytest.raises(ValueError, match="sim-9 has 0 rows"):
        rt.with_plans(gate, {"sim-9": 64})


def test_logs_without_a_full_run_change_nothing(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="nothing changed"):
        rt.refresh([_stage("sim", 1700, {A: 10}, selective=True), _stage("unit", 900, {C: 1})], tmp_path)


def test_the_command_balances_a_checkout(tmp_path: Path) -> None:
    files = [f"tests/sim/test_{i:02}.py" for i in range(2 * sg.GROUPS)]
    for path in files:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("def test_x(): ...\n")
    for folder in ("tests/ci", "scripts/ci"):
        (tmp_path / folder).mkdir(parents=True)
    names = ["sim", *(f"sim-{n}" for n in range(2, sg.GROUPS + 1))]
    (tmp_path / "Makefile").write_text("")
    (tmp_path / "ci.yaml").write_text("")
    (tmp_path / "tests/ci/file_seconds.json").write_text("{}")
    (tmp_path / "tests/ci/stage_seconds.json").write_text('{"unit": 5, "solve": 7}')
    (tmp_path / "scripts/ci/memory-gate.sh").write_text(
        "expected_mib() {\n" + "".join(f"\t{name}) echo 1 ;;\n" for name in names) + "}\n"
    )
    seconds = {path: 100.0 + 10 * i for i, path in enumerate(files)}
    log = "\n".join(_stage(n, 1600, dict(list(seconds.items())[2 * i : 2 * i + 2])) for i, n in enumerate(names))
    rt.refresh([f"{log}\n{_stage('unit', 900, {C: 1})}"], tmp_path)
    assert json.loads((tmp_path / "tests/ci/stage_seconds.json").read_text()) == {"unit": 888, "solve": 7}
    assert json.loads((tmp_path / "tests/ci/file_seconds.json").read_text()) == seconds
    assert {sum(seconds[f] for f in group) for group in sg.shard(tmp_path)} == {190.0 + 20 * sg.GROUPS}
    assert (tmp_path / "scripts/ci/memory-gate.sh").read_text().count("echo 1600 ;;") == sg.GROUPS


@pytest.mark.parametrize(
    ("lines", "text"),
    [
        (
            ["result cache: 0 of 250 test files already passed", "result cache: 0 of 9 test files already passed"],
            "WARN",
        ),
        ([], "WARN"),
        (["result cache: 0 of 0 test files already passed"], "WARN"),
        (
            ["result cache: 0 of 250 test files already passed", "result cache: 9 of 50 test files already passed"],
            "result",
        ),
    ],
)
def test_a_result_cache_without_a_hit_gives_a_warning(lines: list[str], text: str) -> None:
    assert rt.hit_rate(lines).startswith(text)
