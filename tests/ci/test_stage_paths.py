"""The `paths` of the sim and solve stages in ci.yaml cover everything their tests can reach."""

import pytest

from tests.ci import stage_closure as sc

STAGES = [("sim", "SIM_TESTS"), ("solve", "SOLVE_TESTS")]


@pytest.mark.parametrize(("stage", "variable"), STAGES)
def test_stage_paths_cover_the_import_closure_of_its_tests(stage: str, variable: str) -> None:
    patterns = sc.stage_paths(stage)
    missing = sorted(f for f in sc.required_files(variable) if not sc.covers(patterns, f))
    assert not missing, (
        f"add to the paths of stage {stage} (uv run python -m tests.ci.stage_closure {stage}): {missing}"
    )
    assert sc.FIXTURES in patterns


@pytest.mark.parametrize(("stage", "variable"), STAGES)
def test_stage_paths_list_no_file_outside_the_closure(stage: str, variable: str) -> None:
    wanted = sc.required_files(variable)
    extra = [p for p in sc.stage_paths(stage) if p != sc.FIXTURES and not p.endswith("/**") and p not in wanted]
    assert not extra, f"remove from the paths of stage {stage}: {extra}"


def test_closure_follows_indirect_and_function_level_imports() -> None:
    closure = sc.closure(["tests/sim"])
    assert "src/mapgen/cli.py" in closure
    assert "src/mapgen/sim/__init__.py" in closure
    # Build modules that no sim test reaches stay out.
    assert "src/mapgen/build/measure.py" not in closure
    assert "src/mapgen/build/objective.py" not in closure


def test_closure_of_the_solver_tests_leaves_out_the_cli() -> None:
    assert "src/mapgen/cli.py" not in sc.closure(sc.makefile_tests("SOLVE_TESTS"))


def test_covers_matches_globs_and_exact_files_only() -> None:
    assert sc.covers(["src/a/**"], "src/a/b/c.py")
    assert not sc.covers(["src/a/**"], "src/ab/c.py")
    assert sc.covers(["x.toml"], "x.toml")
    assert not sc.covers(["x.toml"], "y.toml")
