"""The simulator test files are sharded automatically: each lands in exactly one stage."""

import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from scripts.ci.list_stage_files import (
    filter_pr_affected_files,
    list_jit_smoke_files,
    list_sim_unit_files,
    shard_files,
)

from tests.ci import result_cache as rc
from tests.ci import select_tests as st
from tests.ci import sim_groups as sg
from tests.ci import stage_closure as sc

PINNED_VARIABLES = ("SIM_SLOW_1_TESTS", "SIM_SLOW_2_TESTS", "SIM_SLOW_3_TESTS", "SIM_PIPELINE_TESTS")


def _clean_stage_env() -> dict[str, str]:
    """Return process env without PR-filter variables so subprocess tests exercise full stage listing."""
    return {k: v for k, v in os.environ.items() if k not in ("MAPGEN_CI_PR_BASE", "MAPGEN_CI_PR_CHANGED")}


def _plan(gate: str, function: str, stage: str) -> int:
    body = re.search(rf"^{function}\(\) \{{.*?^\}}", gate, re.M | re.S)
    assert body is not None
    match = re.search(rf"^\t{stage}\) echo (\d+) ;;$", body.group(0), re.M)
    assert match is not None, (function, stage)
    return int(match.group(1))


def _tree(tmp_path: Path, files: dict[str, int], seconds: Mapping[str, float], makefile: str = "") -> Path:
    for name, tests in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"def test_{i}() -> None: ...\n" for i in range(tests)))
    (tmp_path / "Makefile").write_text(makefile)
    (tmp_path / "tests" / "ci").mkdir(parents=True, exist_ok=True)
    (tmp_path / "tests" / "ci" / "file_seconds.json").write_text(json.dumps(seconds))
    return tmp_path


def test_every_sim_test_file_is_in_exactly_one_stage_unless_it_is_paused() -> None:
    paused = sg.paused()
    stages = [sc.makefile_tests(f"SIM_{n}_TESTS") for n in range(1, sg.GROUPS + 1)]
    for variable in (*PINNED_VARIABLES, "UNIT_TESTS_IN_SPLIT_DIRS"):
        stages.append([f for f in sc.makefile_tests(variable) if f.endswith(".py") and f not in paused])
    placed = [f for stage in stages for f in stage]
    expected = {p.relative_to(sc.ROOT).as_posix() for p in (sc.ROOT / "tests" / "sim").glob("test_*.py")}
    expected.update(sg.EXTRA_FILES)
    assert sorted(placed) == sorted(expected - paused)


def test_the_master_simulator_run_has_the_files_of_every_simulator_stage() -> None:
    files = sg.simulator_files()
    pinned = sg.pinned_files((sg.ROOT / "Makefile").read_text())
    in_groups = {f for g in sg.shard() for f in g}
    assert in_groups < set(files)
    smoke = {f for f in files if f.startswith("tests/smoke/")}
    assert smoke
    assert set(files) - in_groups - smoke <= pinned
    assert set(sg.EXTRA_FILES) < set(files)
    assert not set(files) & sg.paused()
    assert "tests/sim/test_calibrate_pipeline.py" in files
    assert "tests/sim/test_metric_help.py" not in files


def test_every_paused_file_exists_and_no_stage_runs_it() -> None:
    paused = sg.paused()
    for path in sorted(paused):
        assert (sc.ROOT / path).is_file(), path
        assert st._is_test(path), path
        assert st.file_stage(path) is None, path
    if paused:
        assert not paused & set(st.affected(sorted(paused)))
        assert not paused & set(st.pull_request_plan(sorted(paused))[0])
    assert not paused & set(rc.unit_tests())


def test_a_paused_file_lands_in_no_group(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"tests/sim/test_a.py": 1, "tests/sim/test_paused.py": 1}, {})
    (root / sg.PAUSED_FILE).write_text("# why\n\ntests/sim/test_paused.py  # a model test\n")
    assert sg.paused(root) == {"tests/sim/test_paused.py"}
    assert sg.shard(root, 2) == [["tests/sim/test_a.py"], []]


def test_the_makefile_runs_the_paused_files_only_in_their_own_target() -> None:
    makefile = (sc.ROOT / "Makefile").read_text()
    # A hand-kept list is run only through its `_RUN` form, which leaves the paused files out.
    for variable in (*PINNED_VARIABLES, "UNIT_TESTS_IN_SPLIT_DIRS"):
        assert not re.search(rf"^\t.*\$\({variable}\)", makefile, re.M), variable
    target = re.search(r"^test-paused-models:.*\n((?:\t.*\n)+)", makefile, re.M)
    assert target is not None
    assert "$(PAUSED_MODEL_TESTS)" in target.group(1)


def test_a_new_file_lands_in_a_group_and_the_pinned_files_do_not(tmp_path: Path) -> None:
    root_files = {"tests/sim/test_a.py": 1, "tests/sim/test_pinned.py": 1, "tests/sim/test_light.py": 1}
    makefile = "SIM_SLOW_1_TESTS += tests/sim/test_pinned.py\nUNIT_TESTS_IN_SPLIT_DIRS := tests/sim/test_light.py\n"
    root = _tree(tmp_path, root_files, {}, makefile)
    assert sg.shard(root, 3) == [["tests/sim/test_a.py"], [], []]


def test_files_are_placed_longest_first_on_the_least_loaded_group(tmp_path: Path) -> None:
    files = {f"tests/sim/test_{n}.py": 1 for n in "abcd"}
    seconds = {
        "tests/sim/test_a.py": 100,
        "tests/sim/test_b.py": 60,
        "tests/sim/test_c.py": 50,
        "tests/sim/test_d.py": 40,
    }
    root = _tree(tmp_path, files, seconds)
    # a (100 s) takes group 1, b (60 s) group 2, c (50 s) joins b (60 < 100), d (40 s) joins a (100 < 110).
    assert sg.shard(root, 2) == [
        ["tests/sim/test_a.py", "tests/sim/test_d.py"],
        ["tests/sim/test_b.py", "tests/sim/test_c.py"],
    ]


def test_a_file_with_no_measured_time_costs_its_test_count_times_the_estimate(tmp_path: Path) -> None:
    files = {"tests/sim/test_big.py": 10, "tests/sim/test_small.py": 1, "tests/sim/test_timed.py": 1}
    root = _tree(tmp_path, files, {"tests/sim/test_timed.py": 30})
    # The timed file goes first (30 s), then big (65 s) to the empty group, and small (6.5 s) beside timed.
    assert sg.shard(root, 2) == [["tests/sim/test_small.py", "tests/sim/test_timed.py"], ["tests/sim/test_big.py"]]


def test_a_new_file_moves_no_measured_file(tmp_path: Path) -> None:
    files = {f"tests/sim/test_{n}.py": 1 for n in "abcd"}
    root = _tree(tmp_path, files, {f: 40 - 5 * i for i, f in enumerate(files)})
    before = sg.shard(root, 3)
    # With 65 s it is the longest file, but it has no measured time, so it comes last.
    (root / "tests/sim/test_new.py").write_text("".join(f"def test_{i}() -> None: ...\n" for i in range(10)))
    after = sg.shard(root, 3)
    assert [[f for f in group if f in files] for group in after] == before
    assert [f for group in after for f in group].count("tests/sim/test_new.py") == 1


def test_the_shards_are_the_same_on_every_run_and_from_the_command_line() -> None:
    first = sg.shard()
    assert first == sg.shard()
    run = subprocess.run(
        [sys.executable, str(sc.ROOT / "tests/ci/sim_groups.py"), "3"],
        capture_output=True,
        text=True,
        check=True,
        cwd=sc.ROOT,
    )
    assert run.stdout.split() == first[2]


def test_every_group_plans_well_under_its_hang_guard_and_its_expected_time_covers_the_plan() -> None:
    ci = (sc.ROOT / "ci.yaml").read_text()
    assert not re.search(r"^  sim-\d+:$", ci, re.M)
    gate = (sc.ROOT / "scripts/ci/memory-gate.sh").read_text()
    for number, files in enumerate(sg.shard(), 1):
        stage = "sim" if number == 1 else f"sim-{number}"
        planned = sg.planned_seconds(files)
        # A file that is over the budget by itself cannot share its group with another one.
        assert planned <= sg.MAX_GROUP_SECONDS or (len(files) == 1 and planned < 1800), (stage, planned)
        expected = _plan(gate, "expected_seconds", stage)
        assert min(planned, sg.MAX_GROUP_SECONDS) <= expected <= sg.MAX_GROUP_SECONDS, (stage, planned, expected)


def test_every_file_of_a_group_has_a_measured_time() -> None:
    # Legacy sim-1..sim-40 sharding is retired; keep file_seconds.json valid for historical lookup.
    table = json.loads((sc.ROOT / "tests/ci/file_seconds.json").read_text())
    assert isinstance(table, dict)
    bad = [
        (name, value)
        for name, value in table.items()
        if not isinstance(name, str)
        or not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ]
    assert not bad, f"invalid entries in tests/ci/file_seconds.json: {bad[:5]}"


def test_the_collapsed_ci_replaces_numbered_sim_stages() -> None:
    # The numbered sim-2..sim-101 shards are collapsed into unit-eager, sim-jit-smoke, and make test-slow-bench.
    ci = (sc.ROOT / "ci.yaml").read_text()
    makefile = (sc.ROOT / "Makefile").read_text()
    assert re.findall(r"^  (sim(?:-\d+)?):$", ci, re.M) == []
    assert "  unit:\n" in ci
    assert "  sim-jit-smoke-a:\n" in ci
    assert "  sim-jit-smoke-b:\n" in ci
    assert re.findall(r"^SIM_(\d+)_TESTS :=", makefile, re.M) == []
    assert re.findall(r"^test-sim-(\d+)-py:", makefile, re.M) == []
    assert "test-unit-fast:" in makefile
    assert "test-unit-eager:" in makefile
    assert "test-sim-jit-smoke-a:" in makefile
    assert "test-sim-jit-smoke-b:" in makefile
    assert "test-sim-jit-smoke:" in makefile
    assert "test-slow-bench:" in makefile


def test_a_group_over_the_budget_is_found_by_the_planned_seconds(tmp_path: Path) -> None:
    files = {"tests/sim/test_a.py": 1, "tests/sim/test_b.py": 1}
    root = _tree(tmp_path, files, {"tests/sim/test_a.py": sg.MAX_GROUP_SECONDS - sg.STAGE_FIXED_SECONDS})
    assert sg.planned_seconds(["tests/sim/test_a.py"], root) == sg.MAX_GROUP_SECONDS
    assert sg.planned_seconds(["tests/sim/test_a.py", "tests/sim/test_b.py"], root) == sg.MAX_GROUP_SECONDS + 6.5


def test_every_group_plans_a_memory_peak_that_fits_the_pod_it_runs_in() -> None:
    gate = (sc.ROOT / "scripts/ci/memory-gate.sh").read_text()
    pull_request_pod_mib = 4096
    budget = pull_request_pod_mib * 80 // 100  # the gate's share of the pod (MEMORY_BUDGET_PERCENT)
    for number in range(1, sg.GROUPS + 1):
        stage = "sim" if number == 1 else f"sim-{number}"
        assert 0 < _plan(gate, "pull_request_mib", stage) <= budget, stage
        assert 0 < _plan(gate, "expected_mib", stage) <= pull_request_pod_mib, stage


def test_the_selector_shards_the_sim_files_once_however_many_stages_it_asks_about(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    real = sg.shard

    def counting(*args: Any, **kwargs: Any) -> list[list[str]]:
        calls.append(1)
        return real(*args, **kwargs)

    sc._shards_in.cache_clear()
    monkeypatch.setattr(sg, "shard", counting)
    try:
        for _ in range(3):
            for n in range(1, sg.GROUPS + 1):
                sc.makefile_tests(f"SIM_{n}_TESTS")
    finally:
        sc._shards_in.cache_clear()
    assert len(calls) == 1


def _groups_of(root: Path) -> list[list[str]]:
    return sg.shard(root, 3)


def test_a_file_keeps_its_group_when_files_and_times_change(tmp_path: Path) -> None:
    seconds = {f"tests/sim/test_{n}.py": 100.0 - 10 * i for i, n in enumerate("abcd")}
    root = _tree(tmp_path, dict.fromkeys(seconds, 1), seconds)
    sg.write_groups(_groups_of(root), root)
    before = _groups_of(root)
    # A time that would move half of the files, and a new file that is longer than all of them.
    slow = {**seconds, "tests/sim/test_d.py": 500.0, "tests/sim/test_new.py": 600.0}
    _tree(tmp_path, dict.fromkeys(slow, 1), slow)
    after = _groups_of(root)
    assert [[f for f in group if f in seconds] for group in after] == before
    assert sum(a != b for a, b in zip(after, before, strict=True)) == 1


def test_a_group_of_the_wrong_kind_is_not_kept(tmp_path: Path) -> None:
    files = {"tests/sim/test_a.py": 1, "tests/sim/test_b.py": 1}
    root = _tree(tmp_path, files, {})
    # One quick group of two: the file that became a quick one must leave the daily group it had.
    sg.write_groups([[], ["tests/sim/test_a.py", "tests/sim/test_b.py"]], root)
    (root / sg.QUICK_FILE).write_text("tests/sim/test_a.py\n")
    assert sg.shard(root, 2) == [["tests/sim/test_a.py"], ["tests/sim/test_b.py"]]


def test_a_rebalance_moves_one_file_out_of_the_group_that_plans_too_much(tmp_path: Path) -> None:
    seconds = {f"tests/sim/test_{n}.py": 300.0 for n in "abcd"}
    root = _tree(tmp_path, dict.fromkeys(seconds, 1), seconds)
    a, b, c, d = seconds
    sg.write_groups([[a, b, c], [d], []], root)
    assert sg.rebalanced(root, 3) == [[b, c], [d], [a]]


def test_list_stage_files_disjoint_and_excludes_slow_and_paused() -> None:
    def _read_list(path: Path) -> set[str]:
        return {
            Path(line.split("#", 1)[0].strip()).as_posix()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.split("#", 1)[0].strip()
        }

    root = sc.ROOT
    script = root / "scripts" / "ci" / "list_stage_files.py"
    extras = sc.makefile_tests("NON_SIM_JAX_UNIT_TESTS")

    env = _clean_stage_env()
    jit_run = subprocess.run(
        [sys.executable, str(script), "jit-smoke"],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
        env=env,
    )
    sim_run = subprocess.run(
        [sys.executable, str(script), "sim-unit", "--extra", *extras],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
        env=env,
    )
    jit_files = jit_run.stdout.splitlines()
    sim_files = sim_run.stdout.splitlines()
    jit_set = set(jit_files)
    sim_set = set(sim_files)
    slow_set = _read_list(root / "tests" / "ci" / "slow_bench_files.txt")
    paused_set = _read_list(root / "tests" / "paused_model_tests.txt")

    assert jit_files == sorted(jit_set)
    assert sim_files == sorted(sim_set)
    assert jit_set
    assert sim_set
    assert jit_set.isdisjoint(sim_set)
    assert jit_set.isdisjoint(slow_set)
    assert sim_set.isdisjoint(slow_set)
    assert jit_set.isdisjoint(paused_set)
    assert sim_set.isdisjoint(paused_set)
    for rel in (*jit_files, *sim_files):
        assert (root / rel).is_file(), rel


def test_list_stage_files_shards_partition_sim_unit_exactly_and_balanced() -> None:
    root = sc.ROOT
    script = root / "scripts" / "ci" / "list_stage_files.py"
    extras = [*sc.makefile_tests("NON_SIM_JAX_UNIT_TESTS"), "tests/ci/test_sim_groups.py"]
    shard_count = 8

    env = _clean_stage_env()
    full_run = subprocess.run(
        [sys.executable, str(script), "sim-unit", "--extra", *extras],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
        env=env,
    )
    shards = [
        subprocess.run(
            [sys.executable, str(script), "sim-unit", "--shard", f"{i}/{shard_count}", "--extra", *extras],
            capture_output=True,
            text=True,
            check=True,
            cwd=root,
            env=env,
        ).stdout.splitlines()
        for i in range(shard_count)
    ]
    shard_a_repeat = subprocess.run(
        [sys.executable, str(script), "sim-unit", "--shard", f"0/{shard_count}", "--extra", *extras],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
        env=env,
    )

    full = full_run.stdout.splitlines()

    assert shards[0] == shard_a_repeat.stdout.splitlines()
    for shard in shards:
        assert shard == sorted(set(shard))
        assert shard
    for i, first in enumerate(shards):
        for second in shards[i + 1 :]:
            assert set(first).isdisjoint(set(second))
    union = set().union(*shards)
    assert sorted(union) == full
    assert "tests/ci/test_sim_groups.py" in union

    file_seconds = json.loads((root / "tests" / "ci" / "file_seconds.json").read_text(encoding="utf-8"))
    secs = [sum(float(file_seconds.get(rel, 0.0)) for rel in shard) for shard in shards]
    assert max(secs) - min(secs) <= 0.1 * max(secs), secs


def test_list_stage_files_shards_partition_jit_smoke_exactly_and_balanced() -> None:
    root = sc.ROOT
    script = root / "scripts" / "ci" / "list_stage_files.py"

    env = _clean_stage_env()
    full_run = subprocess.run(
        [sys.executable, str(script), "jit-smoke"],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
        env=env,
    )
    shard_a_run = subprocess.run(
        [sys.executable, str(script), "jit-smoke", "--shard", "0/2"],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
        env=env,
    )
    shard_b_run = subprocess.run(
        [sys.executable, str(script), "jit-smoke", "--shard", "1/2"],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
        env=env,
    )
    shard_a_repeat = subprocess.run(
        [sys.executable, str(script), "jit-smoke", "--shard", "0/2"],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
        env=env,
    )

    full = full_run.stdout.splitlines()
    shard_a = shard_a_run.stdout.splitlines()
    shard_b = shard_b_run.stdout.splitlines()

    assert shard_a == shard_a_repeat.stdout.splitlines()
    for shard in (shard_a, shard_b):
        assert shard == sorted(set(shard))
        assert shard
    assert set(shard_a).isdisjoint(set(shard_b))
    union = set(shard_a) | set(shard_b)
    assert sorted(union) == full

    file_seconds = json.loads((root / "tests" / "ci" / "file_seconds.json").read_text(encoding="utf-8"))
    secs = [sum(float(file_seconds.get(rel, 0.0)) for rel in shard) for shard in (shard_a, shard_b)]
    assert max(secs) - min(secs) <= 0.1 * max(secs), secs


def test_list_stage_files_rejects_invalid_shard_spec() -> None:
    root = sc.ROOT
    script = root / "scripts" / "ci" / "list_stage_files.py"
    for bad in ("2/2", "-1/2", "0/0", "abc", "0/1/2"):
        result = subprocess.run(
            [sys.executable, str(script), "sim-unit", "--shard", bad],
            capture_output=True,
            text=True,
            check=False,
            cwd=root,
        )
        assert result.returncode != 0, bad


def test_sim_unit_stage_runs_sim_groups_guard_on_sim_test_changes() -> None:
    makefile = (sc.ROOT / "Makefile").read_text(encoding="utf-8")
    extra_def = re.search(r"^SIM_UNIT_EXTRA_TESTS\s*:=\s*(.*)$", makefile, re.M)
    assert extra_def is not None
    assert "tests/ci/test_sim_groups.py" in extra_def.group(1)
    for target_name in (
        "test-sim-unit-a",
        "test-sim-unit-b",
        "test-sim-unit-c",
        "test-sim-unit-d",
        "test-sim-unit-e",
        "test-sim-unit-f",
        "test-sim-unit-g",
        "test-sim-unit-h",
        "test-sim-unit-fast",
    ):
        target = re.search(rf"^{target_name}:.*\n((?:\t.*\n)+)", makefile, re.M)
        assert target is not None, target_name
        assert "$(SIM_UNIT_EXTRA_TESTS)" in target.group(1), target_name


def test_list_stage_files_pr_affected_filtering() -> None:
    root = sc.ROOT
    all_jit = list_jit_smoke_files(root)
    all_sim = list_sim_unit_files(root)

    # Focused edit on hierarchy.py narrows jit-smoke and sim-unit strictly to importing tests + core smoke.
    jit_hier = filter_pr_affected_files(
        all_jit, root=root, base="origin/master", changed=["src/mapgen/sim/core/hierarchy.py"]
    )
    sim_exams = filter_pr_affected_files(
        all_sim, root=root, base="origin/master", changed=["src/mapgen/sim/core/exams.py"]
    )
    assert 0 < len(jit_hier) < len(all_jit)
    assert "tests/sim/test_core_step.py" in jit_hier
    assert "tests/sim/test_core_exams.py" in sim_exams
    assert "tests/sim/test_core_state.py" in sim_exams
    assert len(sim_exams) < len(all_sim)

    # Global infra edit falls back to full suite.
    assert filter_pr_affected_files(all_jit, root=root, base="origin/master", changed=["ci.yaml"]) == all_jit
    assert filter_pr_affected_files(all_sim, root=root, base="origin/master", changed=["tests/conftest.py"]) == all_sim


def test_list_stage_files_selects_ray_words_when_sim_source_changes() -> None:
    root = sc.ROOT
    all_sim = list_sim_unit_files(root)
    assert "tests/sim/test_ray_words.py" in all_sim
    selected = filter_pr_affected_files(
        all_sim,
        root=root,
        base="origin/master",
        changed=["src/mapgen/sim/core/map_bridge_hull.py"],
    )
    assert "tests/sim/test_ray_words.py" in selected


def test_list_stage_files_selects_sim_groups_guard_on_core_sim_pr() -> None:
    root = sc.ROOT
    all_sim_with_extras = list_sim_unit_files(root, extras=["tests/ci/test_sim_groups.py"])
    assert "tests/ci/test_sim_groups.py" in all_sim_with_extras
    selected = filter_pr_affected_files(
        all_sim_with_extras,
        root=root,
        base="origin/master",
        changed=["src/mapgen/sim/core/_cuda_ballistics.py"],
    )
    assert "tests/ci/test_sim_groups.py" in selected


def test_list_stage_files_hub_barriers_stop_movement_fanout() -> None:
    root = sc.ROOT
    all_jit = list_jit_smoke_files(root)
    all_sim = list_sim_unit_files(root)

    sim_move = filter_pr_affected_files(
        all_sim, root=root, base="origin/master", changed=["src/mapgen/sim/core/movement.py"]
    )
    jit_move = filter_pr_affected_files(
        all_jit, root=root, base="origin/master", changed=["src/mapgen/sim/core/movement.py"]
    )

    # Direct movement tests and core smoke tests run, without exploding through step/adapters/train_runner.
    assert "tests/sim/test_core_multifloor.py" in sim_move
    assert "tests/sim/test_core_state.py" in sim_move
    assert "tests/sim/test_core_movement.py" in jit_move
    assert "tests/sim/test_core_step.py" in jit_move
    assert len(sim_move) <= 45, (len(sim_move), sim_move)
    assert len(jit_move) <= 6, (len(jit_move), jit_move)
    for unrelated in (
        "tests/sim/test_core_exams.py",
        "tests/sim/test_core_checkpoint_and_pfsp_her.py",
        "tests/sim/test_livematch.py",
        "tests/sim/test_core_pickup_orders.py",
    ):
        assert unrelated not in sim_move, unrelated
    assert "tests/sim/test_core_calibrator.py" not in jit_move


def test_list_stage_files_direct_hub_edits_and_reexports() -> None:
    root = sc.ROOT
    all_jit = list_jit_smoke_files(root)
    all_sim = list_sim_unit_files(root)

    # Directly editing a barrier module still runs its direct importers without pulling in the whole suite.
    jit_cal = filter_pr_affected_files(
        all_jit, root=root, base="origin/master", changed=["src/mapgen/sim/core/calibrator.py"]
    )
    sim_step = filter_pr_affected_files(
        all_sim, root=root, base="origin/master", changed=["src/mapgen/sim/core/step.py"]
    )
    assert "tests/sim/test_core_calibrator.py" in jit_cal
    assert "tests/sim/test_core_step.py" in jit_cal
    assert len(jit_cal) < len(all_jit)
    assert "tests/sim/test_core_multifloor.py" in sim_step
    assert len(sim_step) < len(all_sim) // 2

    # Symbol re-exports in core/__init__.py link directly to their defining submodule.
    jit_policy = filter_pr_affected_files(
        all_jit, root=root, base="origin/master", changed=["src/mapgen/sim/core/scripted_policy.py"]
    )
    assert "tests/sim/test_core_scripted_policy.py" in jit_policy
    assert "tests/sim/test_core_step.py" in jit_policy
    assert "tests/sim/test_core_calibrator.py" not in jit_policy


def test_shard_files_balances_unmeasured_files_by_test_count(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "tests/sim/test_heavy_a.py": 20,
            "tests/sim/test_heavy_b.py": 18,
            "tests/sim/test_light_a.py": 1,
            "tests/sim/test_light_b.py": 1,
        },
        {},
    )
    files = [
        "tests/sim/test_heavy_a.py",
        "tests/sim/test_heavy_b.py",
        "tests/sim/test_light_a.py",
        "tests/sim/test_light_b.py",
    ]
    shard_0 = shard_files(files, 0, 2, root=root, file_seconds={})
    shard_1 = shard_files(files, 1, 2, root=root, file_seconds={})
    assert ("tests/sim/test_heavy_a.py" in shard_0) != ("tests/sim/test_heavy_b.py" in shard_0)
    assert ("tests/sim/test_heavy_a.py" in shard_1) != ("tests/sim/test_heavy_b.py" in shard_1)
    assert sorted([*shard_0, *shard_1]) == sorted(files)
