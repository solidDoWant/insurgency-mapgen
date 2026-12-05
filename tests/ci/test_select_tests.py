"""The unit tests a pull request runs: those that import a changed file."""

from tests.ci import select_tests as st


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
    assert "tests/sim/test_motor.py" not in (st.affected(["src/mapgen/sim/motor.py"]) or [])


def test_the_stage_paths_guard_always_runs() -> None:
    assert "tests/ci" in (st.affected(["README.md"]) or [])


def test_a_documentation_change_selects_nothing_else() -> None:
    assert st.affected(["docs/dev/README.md", "SPEC.md"]) == ["tests/ci"]


def test_tests_with_their_own_stage_are_never_selected() -> None:
    selected = st.affected(["src/mapgen/sim/core.py"]) or []
    assert not [f for f in selected if f.startswith("tests/sim/") or f.endswith("test_solvers.py")]


def test_a_changed_test_file_is_selected() -> None:
    assert "tests/analyze/test_doors.py" in (st.affected(["tests/analyze/test_doors.py"]) or [])


def test_a_change_that_can_alter_every_test_runs_them_all() -> None:
    for file in ("Makefile", "uv.lock", "ci.yaml", "tests/conftest.py", "src/mapgen/generate/corpus_ranges.json"):
        assert st.affected([file]) is None


def test_a_deleted_file_runs_every_test() -> None:
    assert st.affected(["src/mapgen/no_such_module.py"]) is None


def test_a_change_under_tekton_runs_every_test() -> None:
    assert st.affected([".tekton/pull-request.yaml"]) is None
    assert st.affected([".tekton/images/compile.yaml"]) is None


def test_a_changed_data_file_outside_the_source_roots_runs_every_test() -> None:
    assert st.affected(["images/builder/sourcemod/mapgen_measure.inc"]) is None
