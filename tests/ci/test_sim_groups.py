"""The simulator test files are sharded automatically: each lands in exactly one stage."""

import json
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from tests.ci import derive_file_seconds as dd
from tests.ci import sim_groups as sg
from tests.ci import stage_closure as sc

PINNED_VARIABLES = ("SIM_SLOW_1_TESTS", "SIM_SLOW_2_TESTS", "SIM_SLOW_3_TESTS", "SIM_PIPELINE_TESTS")


def _tree(tmp_path: Path, files: dict[str, int], seconds: Mapping[str, float], makefile: str = "") -> Path:
    for name, tests in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"def test_{i}() -> None: ...\n" for i in range(tests)))
    (tmp_path / "Makefile").write_text(makefile)
    (tmp_path / "tests" / "ci").mkdir(parents=True, exist_ok=True)
    (tmp_path / "tests" / "ci" / "file_seconds.json").write_text(json.dumps(seconds))
    return tmp_path


def test_every_sim_test_file_is_in_exactly_one_stage() -> None:
    stages = [sc.makefile_tests(f"SIM_{n}_TESTS") for n in range(1, sg.GROUPS + 1)]
    for variable in (*PINNED_VARIABLES, "UNIT_TESTS_IN_SPLIT_DIRS"):
        stages.append([f for f in sc.makefile_tests(variable) if f.endswith(".py")])
    placed = [f for stage in stages for f in stage]
    expected = {p.relative_to(sc.ROOT).as_posix() for p in (sc.ROOT / "tests" / "sim").glob("test_*.py")}
    expected.update(sg.EXTRA_FILES)
    assert sorted(placed) == sorted(expected)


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
    # big costs 65 s, timed 30 s, small 6.5 s: big alone, timed and small together.
    assert sg.shard(root, 2) == [["tests/sim/test_big.py"], ["tests/sim/test_small.py", "tests/sim/test_timed.py"]]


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


def test_a_measured_time_replaces_a_derived_one(tmp_path: Path) -> None:
    files = {f"tests/sim/test_{n}.py": 1 for n in "abc"}
    root = _tree(tmp_path, files, {"tests/sim/test_a.py": 10})
    (root / "tests/ci/derived_file_seconds.json").write_text(
        json.dumps({"tests/sim/test_a.py": 500, "tests/sim/test_b.py": 100, "tests/sim/test_c.py": 90})
    )
    # a costs its measured 10 s, not the derived 500 s, so a and c (100 s together) balance against b (100 s).
    assert sg.shard(root, 2) == [["tests/sim/test_b.py"], ["tests/sim/test_a.py", "tests/sim/test_c.py"]]


def test_a_derived_time_spreads_a_stage_time_by_test_count(tmp_path: Path) -> None:
    files = {"tests/sim/test_x.py": 3, "tests/sim/test_y.py": 1, "tests/sim/test_m.py": 1}
    root = _tree(tmp_path, files, {"tests/sim/test_m.py": 100})
    makefile = "SIM_2_TESTS := tests/sim/test_x.py tests/sim/test_y.py tests/sim/test_m.py\n"
    stage = dd.STAGE_SECONDS[2]
    got = dd.derive(makefile, {"tests/sim/test_m.py": 100.0}, root)
    left = stage - dd.STAGE_FIXED_SECONDS - 100
    assert got == {"tests/sim/test_x.py": round(left * 3 / 4, 2), "tests/sim/test_y.py": round(left / 4, 2)}
