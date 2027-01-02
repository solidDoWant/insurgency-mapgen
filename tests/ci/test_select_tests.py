"""The unit tests a pull request runs: those that import a changed file."""

import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.ci import select_tests as st
from tests.ci import sim_groups as sg
from tests.ci import stage_closure as sc


@pytest.fixture
def nothing_paused(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The selector with nothing in tests/paused_model_tests.txt, for rules shown on a file that is paused now."""
    caches = (st._paused_in, st._stage_tests_in, sc._shards_in)
    monkeypatch.setattr(sg, "paused", lambda root=sc.ROOT: frozenset())
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()


@pytest.fixture
def no_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plan without the always-run pinned tests, to show the time budget and the import rule alone."""
    monkeypatch.setattr(st, "SIM_PINNED_TESTS", ())


def test_a_paused_file_is_never_selected_even_when_it_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    paused_report = "tests/report/test_site.py"
    paused_sim = "tests/sim/test_degenerate_aim_gate.py"
    caches = (st._paused_in, st._stage_tests_in, sc._shards_in)
    monkeypatch.setattr(sg, "paused", lambda root=sc.ROOT: frozenset({paused_report, paused_sim}))
    for cache in caches:
        cache.cache_clear()
    try:
        assert st.is_paused(paused_report)
        assert paused_report not in st.affected([paused_report, "tests/fixtures/synthetic_run/curriculum.json"])
        assert paused_sim not in st.pull_request_plan([paused_sim])[0]
        # The stage holds paused files and others that import the module: only the others are chosen.
        chosen = st.master_selection("sim-slow-2", ["src/mapgen/sim/curriculum.py"])
        assert chosen
        assert not [path for path in chosen if st.is_paused(path)]
    finally:
        for cache in caches:
            cache.cache_clear()


def test_a_change_to_a_module_selects_the_tests_that_import_it() -> None:
    selected = st.affected(["src/mapgen/analyze/doors.py"])
    assert selected is not None
    assert "tests/analyze/test_doors.py" in selected


def test_a_change_selects_a_test_that_reaches_the_module_only_through_another() -> None:
    # tests/analyze/test_climbs.py imports the climbs analyzer, which imports the model.
    selected = st.affected(["src/mapgen/model/nav.py"])
    assert selected is not None
    assert "tests/analyze/test_climbs.py" in selected


def test_a_module_no_unit_test_reaches_selects_only_the_guard_tests() -> None:
    assert st.affected(["src/mapgen/sim/motor.py"]) is not None
    assert "tests/sim/test_aim_range.py" not in (st.affected(["src/mapgen/sim/motor.py"]) or [])


def test_the_stage_paths_guard_always_runs() -> None:
    assert "tests/ci" in (st.affected(["README.md"]) or [])


def test_a_documentation_change_selects_nothing_else() -> None:
    assert st.affected(["docs/user/loop.md", "SPEC.md"]) == list(st.ALWAYS)


def test_tests_with_their_own_stage_are_never_selected() -> None:
    selected = st.affected(["src/mapgen/sim/jaxbatch.py"]) or []
    assert not [
        f
        for f in selected
        if (f.startswith("tests/sim/") and f != "tests/sim/test_metric_help.py") or f.endswith("test_solvers.py")
    ]


@pytest.mark.usefixtures("nothing_paused")
def test_the_metric_help_test_runs_in_unit_when_an_exam_module_changes() -> None:
    assert "tests/sim/test_metric_help.py" in (st.affected(["src/mapgen/sim/curriculum.py"]) or [])


def test_a_changed_test_file_is_selected() -> None:
    assert "tests/analyze/test_doors.py" in (st.affected(["tests/analyze/test_doors.py"]) or [])


def test_a_change_to_the_ci_config_selects_only_the_config_checks() -> None:
    for file in (
        "Makefile",
        "uv.lock",
        "pyproject.toml",
        "ci.yaml",
        ".tekton/pull-request.yaml",
    ):
        assert st.affected([file]) == list(st.ALWAYS)


def test_a_change_to_an_image_run_selects_the_build_tests_only() -> None:
    selected = st.affected([".tekton/images/builder-pull-request.yaml"])
    assert "tests/build/test_image_runs.py" in selected
    assert "tests/build/test_builder_image.py" in selected
    assert "tests/ci" in selected
    assert all(f.startswith("tests/build/") or f in st.ALWAYS for f in selected)


def test_a_change_to_an_image_run_does_not_force_a_full_master_run() -> None:
    assert not st.forces_full_run(".tekton/images/generate.py")
    assert st.forces_full_run(".tekton/push.yaml")


def test_config_changes_add_nothing_to_the_tests_of_the_other_changed_files() -> None:
    assert st.affected(["ci.yaml", "src/mapgen/analyze/doors.py"]) == st.affected(["src/mapgen/analyze/doors.py"])


def test_a_changed_data_file_selects_the_tests_that_name_it() -> None:
    # tests/build/test_theater.py-style readers name the file; the JSON itself is not Python.
    selected = st.affected(["src/mapgen/build/bot_speeds.json"])
    assert selected != list(st.ALWAYS)
    assert all(f.startswith("tests/") for f in selected)


@pytest.mark.usefixtures("nothing_paused")
def test_a_changed_fixture_selects_the_tests_that_name_its_folder() -> None:
    selected = st.affected(["tests/fixtures/synthetic_run/curriculum.json"])
    assert "tests/ci" in selected
    assert "tests/report/test_site.py" in selected
    assert "tests/analyze/test_doors.py" not in selected
    assert len(selected) < 100


def test_a_data_file_nobody_names_selects_only_the_config_checks() -> None:
    assert st.affected(["gone-" + "folder/" + "nobody_" + "reads_this.inc"]) == list(st.ALWAYS)


def test_a_deleted_module_selects_only_the_tests_that_name_it() -> None:
    assert st.affected(["src/mapgen/analyze/" + "never_" + "existed.py"]) == list(st.ALWAYS)
    assert "tests/analyze/test_doors.py" in st.affected(
        ["src/mapgen/analyze/doors_gone.py", "src/mapgen/analyze/doors.py"]
    )


def test_workers_follow_the_test_count_from_one_to_six() -> None:
    assert [st.workers(n) for n in (0, 1, 100, 101, 250, 600, 601, 5000)] == [1, 1, 1, 2, 3, 4, 4, 4]


def test_a_worker_limit_caps_the_workers_the_test_count_asks_for() -> None:
    assert [st.workers(n, limit=2) for n in (100, 200, 201, 5000)] == [1, 2, 2, 2]
    assert st.workers(5000, limit=1) == 1


def test_count_tests_counts_test_functions_of_files_and_folders() -> None:
    assert st.count_tests(["tests/ci/test_select_tests.py"]) >= 10
    assert st.count_tests(["tests/ci"]) > st.count_tests(["tests/ci/test_select_tests.py"])
    assert st.count_tests(["src/mapgen/cli.py"]) == 0


def test_a_deleted_module_selects_the_test_that_names_it() -> None:
    # tests/analyze/test_doors.py names the doors module; the file is gone from the tree.
    assert "tests/analyze/test_doors.py" in st.affected(["src/mapgen/doors.py"])


def test_a_docs_change_runs_no_simulator_or_solver_stage_on_master() -> None:
    for stage in st.SPLIT_STAGES:
        assert st.master_selection(stage, ["docs/user/loop.md", "SPEC.md"]) == []


def _stage_of(file: str) -> str:
    """The one split stage that runs the file; the shards decide it, so tests ask instead of naming a stage."""
    stages = [s for s in st.SPLIT_STAGES if st._in_stage(file, s)]
    assert len(stages) == 1, (file, stages)
    return stages[0]


def test_a_change_to_a_module_selects_the_stages_whose_tests_reach_it() -> None:
    # tests/sim/test_play.py reaches the simulator play module.
    assert "tests/sim/test_play.py" in (
        st.master_selection(_stage_of("tests/sim/test_play.py"), ["src/mapgen/sim/play.py"]) or []
    )
    assert st.master_selection("solve", ["src/mapgen/sim/play.py"]) == []


def test_a_sim_file_belongs_to_its_own_stage_only() -> None:
    changed = ["tests/sim/test_core.py"]
    own = _stage_of("tests/sim/test_core.py")
    assert st.master_selection(own, changed) == ["tests/sim/test_core.py"]
    for stage in st.SPLIT_STAGES:
        if stage != own:
            assert st.master_selection(stage, changed) == []


def test_a_file_that_moved_into_a_stage_since_its_last_pass_runs_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def git(*args: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
        return subprocess.run(
            ["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    sim, ci = tmp_path / "tests" / "sim", tmp_path / "tests" / "ci"
    sim.mkdir(parents=True)
    ci.mkdir()
    (tmp_path / "Makefile").write_text("")
    (ci / "file_seconds.json").write_text(
        '{"tests/sim/test_a.py": 9, "tests/sim/test_b.py": 8, "tests/sim/test_c.py": 99}'
    )
    for name in "ab":
        (sim / f"test_{name}.py").write_text("def test_x(): ...\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    base = git("rev-parse", "HEAD")
    # The longest file is new: it takes group 1, and pushes a and b one group on.
    added = "tests/sim/test_c.py"
    (tmp_path / added).write_text("def test_x(): ...\n")
    groups = sg.shard(tmp_path)
    assert groups[:3] == [["tests/sim/test_c.py"], ["tests/sim/test_a.py"], ["tests/sim/test_b.py"]]
    monkeypatch.setattr(sc, "ROOT", tmp_path)
    monkeypatch.setattr(st, "stage_tests", lambda stage: frozenset(groups[int(stage.partition("-")[2] or 1) - 1]))
    monkeypatch.setattr(st, "reached_tests", lambda changed: {added})
    assert st.master_selection("sim", [added], base) == [added]
    assert st.master_selection("sim-2", [added], base) == ["tests/sim/test_a.py"]
    assert st.master_selection("sim-3", [added], base) == ["tests/sim/test_b.py"]
    assert st.master_selection("sim-4", [added], base) == []
    # No test file of the shards changed, so none can have moved.
    assert st.master_selection("sim-2", ["src/mapgen/sim/core.py"], base) == []


@pytest.mark.parametrize(
    "file",
    [
        "ci.yaml",
        "Makefile",
        "uv.lock",
        "pyproject.toml",
        "tests/conftest.py",
        "tests/sim/conftest.py",
        "tests/ci/select_tests.py",
        "scripts/ci/master-lane.sh",
        ".tekton/push.yaml",
    ],
)
def test_a_change_to_the_ci_setup_forces_a_full_master_run(file: str) -> None:
    assert st.master_selection("sim-3", [file, "docs/a.md"]) is None
    assert st.master_selection("unit", [file]) is None


def test_the_unit_stage_of_a_selective_master_run_gets_the_pull_request_selection() -> None:
    assert st.master_selection("unit", ["src/mapgen/analyze/doors.py"]) == st.affected(["src/mapgen/analyze/doors.py"])


def test_a_page_a_test_reads_selects_the_tests_that_name_it() -> None:
    changed = ["docs/design/game-mechanics.md"]
    picked = {f for stage in st.SPLIT_STAGES for f in st.master_selection(stage, changed) or []}
    assert {"tests/sim/test_mechanics_inventory.py", "tests/sim/test_theater_values.py"} <= picked
    for file in ("tests/sim/test_mechanics_inventory.py", "tests/sim/test_theater_values.py"):
        assert file in (st.master_selection(_stage_of(file), changed) or [])
    assert "tests/build/test_puppet_protocol.py" in st.affected(["docs/dev/puppet-protocol.md"])


def test_a_page_in_a_folder_with_a_shared_page_name_selects_only_the_tests_that_read_that_folder() -> None:
    selected = st.affected(["images/builder/sourcemod/README.md"])
    assert "tests/build/test_lean_puppet.py" in selected
    assert "tests/analyze/test_doors.py" not in selected
    assert st.affected(["docs/user/README.md"]) == list(st.ALWAYS)


def test_a_page_no_test_reads_stays_not_code() -> None:
    assert st.affected(["docs/user/loop.md"]) == list(st.ALWAYS)
    assert st.master_selection("unit", ["docs/user/loop.md"]) == list(st.ALWAYS)


def test_a_pull_request_runs_the_split_stage_test_that_imports_a_changed_module() -> None:
    # tests/sim/test_grenadeexam.py imports the grenade exam itself. Few tests import that
    # module, so the pull request time budget keeps the file.
    stage = _stage_of("tests/sim/test_grenadeexam.py")
    picked = st.pull_request_selection(stage, ["src/mapgen/sim/grenadeexam.py"])
    assert "tests/sim/test_grenadeexam.py" in picked
    assert all(st._in_stage(f, stage) for f in picked)


def test_a_pull_request_runs_a_split_stage_test_only_in_its_own_stage() -> None:
    changed = ["src/mapgen/sim/level0env.py"]
    other = next(s for s in st.SPLIT_STAGES if s.startswith("sim") and s != _stage_of("tests/sim/test_grenadeexam.py"))
    assert "tests/sim/test_grenadeexam.py" not in st.pull_request_selection(other, changed)
    assert "tests/sim/test_grenadeexam.py" not in st.affected(changed)


def test_a_pull_request_runs_no_split_stage_test_when_none_reaches_the_change() -> None:
    for stage in st.SPLIT_STAGES:
        assert st.pull_request_selection(stage, ["docs/user/loop.md", "SPEC.md"]) == []
        assert st.pull_request_selection(stage, ["ci.yaml", "Makefile"]) == []


def test_a_pull_request_skips_a_split_stage_test_that_reaches_the_change_only_through_other_modules(
    no_pinned: None,
) -> None:
    changed = ["src/mapgen/sim/rehearsal.py"]
    direct = {f for f in st._test_files() if "src/mapgen/sim/rehearsal.py" in st._direct_imports(sc.ROOT / f)}
    run, skipped = st.pull_request_plan(changed, seconds=10**9)
    assert skipped == []
    assert set(run) == {f for f in direct if any(st._in_stage(f, s) for s in st.SPLIT_STAGES)}
    assert len(st.reached_tests(changed)) > len(direct)


def test_a_small_checkout_leaves_no_import_graph_to_the_next_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    changed = ["src/mapgen/sim/rehearsal.py"]
    st._dependents_in.cache_clear()
    with monkeypatch.context() as small:
        small.setattr(sc, "ROOT", tmp_path)
        assert st.reached_tests(["tests/test_a.py"]) == set()
    assert "tests/sim/test_rehearsal.py" in st.reached_tests(changed)


def test_a_pull_request_runs_a_changed_test_file_first_and_leaves_the_rest_to_master_over_the_time(
    no_pinned: None,
) -> None:
    changed = ["src/mapgen/sim/level0env.py", "tests/sim/test_grenadeexam.py"]
    full, _ = st.pull_request_plan(changed, seconds=10**9)
    assert len(full) > 1
    assert full[0] == "tests/sim/test_grenadeexam.py"
    run, skipped = st.pull_request_plan(changed, seconds=1)
    assert run == ["tests/sim/test_grenadeexam.py"]
    assert sorted(run + skipped) == sorted(full)


@pytest.mark.usefixtures("nothing_paused", "no_pinned")
def test_a_pull_request_that_changes_the_trainer_runs_no_more_than_the_measured_time_allows() -> None:
    changed = ["docs/dev/sim-trainer.md", "src/mapgen/sim/trainer.py", "tests/sim/test_trainer.py"]
    run, skipped = st.pull_request_plan(changed)
    measured_seconds_per_test = 6.5
    assert st.count_tests(run) * measured_seconds_per_test <= st.PR_SECONDS
    assert skipped


def test_a_pull_request_never_runs_the_whole_curriculum_runs_even_when_that_file_changed() -> None:
    whole = "tests/sim/test_curriculum_full_runs.py"
    for changed in (["src/mapgen/report/live.py"], [whole], ["tests/sim/test_curriculum_run.py"]):
        run, skipped = st.pull_request_plan(changed)
        assert whole not in run
        assert whole not in skipped
    assert whole in sc.makefile_tests("MASTER_ONLY_TESTS")
    assert whole in sc.makefile_tests("SIM_PIPELINE_TESTS")


@pytest.mark.usefixtures("nothing_paused")
def test_a_pull_request_that_changes_the_curriculum_run_helpers_runs_only_light_tests() -> None:
    run, _skipped = st.pull_request_plan(["tests/sim/test_curriculum_run.py"])
    assert run[0] == "tests/sim/test_curriculum_run.py"
    assert sum(st.file_cost(f) for f in run) <= st.PR_SECONDS + st.STAGE_SECONDS * 3


def test_the_plan_adds_up_a_measured_file_time_not_the_test_count() -> None:
    assert st.file_cost("tests/sim/test_curriculum_run.py", {"tests/sim/test_curriculum_run.py": 123.0}) == 123.0
    assert (
        st.file_cost("tests/sim/test_curriculum_run.py", {})
        == max(1, st.count_tests(["tests/sim/test_curriculum_run.py"])) * st.SECONDS_PER_TEST
    )


def test_file_times_are_read_from_a_ci_log() -> None:
    log = "===== test file times =====\n  974.10s tests/sim/test_a.py\n    3.00s tests/x/test_b.py\nother line\n"
    assert st.parse_file_times(log) == {"tests/sim/test_a.py": 974.1, "tests/x/test_b.py": 3.0}


def test_the_plan_charges_each_split_stage_its_fixed_cost_once(no_pinned: None) -> None:
    changed = ["src/mapgen/sim/level0env.py"]
    full, _ = st.pull_request_plan(changed, seconds=10**9)
    stages = {st.file_stage(f) for f in full}
    assert len(stages) >= 3
    table = st.measured_seconds()
    total = sum(st.file_cost(f, table) for f in full) + st.STAGE_SECONDS * len(stages)
    # A budget of exactly the total keeps every file; one second less drops at least one.
    assert st.pull_request_plan(changed, seconds=int(total) + 1)[1] == []
    assert st.pull_request_plan(changed, seconds=int(total) - 1)[1] != []
    # Without the stage cost the files alone would fit that smaller budget.
    assert sum(st.file_cost(f, table) for f in full) <= int(total) - 1 - st.STAGE_SECONDS * (len(stages) - 1)


def test_the_plan_leaves_files_to_master_when_only_the_stage_costs_push_it_over_the_time(no_pinned: None) -> None:
    changed = ["src/mapgen/sim/level0env.py"]
    full, _ = st.pull_request_plan(changed, seconds=10**9)
    table = st.measured_seconds()
    files_only = sum(st.file_cost(f, table) for f in full)
    run, skipped = st.pull_request_plan(changed, seconds=int(files_only) + 1)
    assert skipped
    stages = {st.file_stage(f) for f in run}
    assert sum(st.file_cost(f, table) for f in run) + st.STAGE_SECONDS * len(stages) <= int(files_only) + 1


def test_workers_follow_the_measured_seconds_of_the_files() -> None:
    assert [st.workers(10, seconds=s) for s in (0, 90, 90.5, 180, 180.5, 1000)] == [1, 1, 2, 2, 3, 4]
    assert [st.workers(10, limit=2, seconds=s) for s in (90, 91, 1000)] == [1, 2, 2]


def test_the_tests_ci_files_get_more_than_one_worker_under_the_unit_cap() -> None:
    files = sorted(str(p.relative_to(sc.ROOT)) for p in (sc.ROOT / "tests/ci").glob("test_*.py"))
    # 99 test functions are one worker by count alone; their measured seconds ask for the second.
    assert st.workers(99, limit=2, seconds=st.measured_total(files)) == 2


def test_a_file_with_no_measured_time_adds_no_seconds() -> None:
    assert st.measured_total(["tests/ci/test_select_tests.py"], {"tests/ci/test_select_tests.py": 92.0}) == 92.0
    assert st.measured_total(["tests/ci/test_select_tests.py"], {}) == 0.0


def test_the_plan_writes_every_stage_once_from_one_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def plan(changed: list[str], seconds: int = st.PR_SECONDS) -> tuple[list[str], list[str]]:
        calls.append(changed)
        return ["tests/generate/test_solvers.py"], ["tests/generate/test_held_territory.py"]

    monkeypatch.setattr(st, "pull_request_plan", plan)
    monkeypatch.setattr(st, "affected", lambda changed: ["tests/ci", "tests/test_a.py"])
    left = st.write_plan(tmp_path / "plan", ["src/mapgen/x.py"])
    assert calls == [["src/mapgen/x.py"]]
    assert left == ["tests/generate/test_held_territory.py"]
    assert sorted(p.name for p in (tmp_path / "plan").iterdir()) == sorted(["unit", "scripts", *st.SPLIT_STAGES])
    assert (tmp_path / "plan" / "unit").read_text() == "tests/ci\ntests/test_a.py\n"
    assert (tmp_path / "plan" / "solve").read_text() == "tests/generate/test_solvers.py\n"
    assert (tmp_path / "plan" / "sim").read_text() == ""


def test_a_change_under_the_simulator_runs_every_pinned_whole_run_test_even_over_the_time(
    nothing_paused: None,
) -> None:
    run, skipped = st.pull_request_plan(["src/mapgen/sim/rehearsal.py"], seconds=0)
    assert {"tests/sim/test_drops_off_digest.py", "tests/sim/test_parity_guard.py"} <= set(run)
    assert not set(st.SIM_PINNED_TESTS) & set(skipped)


def test_a_change_outside_the_simulator_adds_no_pinned_test() -> None:
    run, _ = st.pull_request_plan(["src/mapgen/analyze/ranges.py"], seconds=0)
    assert not set(st.SIM_PINNED_TESTS) & set(run)


# A tests/sim file that holds a 64-hex literal or a *DIGEST / *SHA256 constant pins some output. These do not pin a run.
NOT_RUN_PINS = {
    "tests/sim/test_theater_values.py",  # the hash of a game library, not of a simulated run
    "tests/sim/test_core_mapspec_build_parity.py",  # sim/core mapspec builder parity, not a level-1/2 run pin
    "tests/sim/test_exam_eval_perf_and_parity.py",  # sim/core exam eval perf/parity, not a level-1/2 run pin
    "tests/sim/test_ppo_gru_and_step_perf_parity.py",  # sim/core PPO/GRU step perf/parity, not a level-1/2 run pin
    "tests/sim/test_rollout_eval_live_parity.py",  # sim/core rollout/eval live parity, not a level-1/2 run pin
}
PIN_IN_SOURCE = re.compile(r'"[0-9a-f]{64}"|\b[A-Z][A-Z0-9_]*(?:DIGEST|SHA256)\b')


def test_every_test_file_that_pins_a_run_is_in_the_pinned_set() -> None:
    named = {
        str(p.relative_to(sc.ROOT))
        for p in (sc.ROOT / "tests/sim").glob("test_*.py")
        if any(word in p.stem for word in ("digest", "fingerprint", "parity")) or PIN_IN_SOURCE.search(p.read_text())
    }
    assert named
    assert named - NOT_RUN_PINS <= set(st.SIM_PINNED_TESTS)
    assert all((sc.ROOT / f).is_file() for f in st.SIM_PINNED_TESTS)
    assert not NOT_RUN_PINS & set(st.SIM_PINNED_TESTS)


@pytest.mark.parametrize("changed", ["scripts/ci/memory-gate_test.py", "tests/ci/sim_groups.py"])
def test_a_pull_request_runs_the_memory_gate_test_when_its_code_changes(changed: str, tmp_path: Path) -> None:
    st.write_plan(tmp_path, [changed])
    assert (tmp_path / "scripts").read_text() == "scripts/ci/memory-gate_test.py\n"


def test_a_pull_request_leaves_the_scripts_stage_out_when_no_script_test_is_reached(tmp_path: Path) -> None:
    st.write_plan(tmp_path, ["src/mapgen/cli.py"])
    assert (tmp_path / "scripts").read_text() == ""


def test_the_memory_gate_test_imports_with_the_standard_library_only() -> None:
    # `-S` leaves out site-packages, as the system Python of the CI `scripts` stage has none of them.
    done = subprocess.run(
        [sys.executable, "-S", str(sc.ROOT / "scripts/ci/memory-gate_test.py"), "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr


def test_a_script_test_is_reached_through_imports_of_imports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chain = {"a_test": "from chain import b\n", "b": "from chain import c\n", "c": "", "other": ""}
    (tmp_path / "chain").mkdir()
    for name, source in chain.items():
        (tmp_path / "chain" / f"{name}.py").write_text(source)
    monkeypatch.setattr(sc, "ROOT", tmp_path)
    (tmp_path / "Makefile").write_text("SCRIPT_TESTS := chain/a_test.py\n")
    assert st.script_tests(["chain/c.py"]) == ["chain/a_test.py"]
    assert st.script_tests(["chain/other.py"]) == []
