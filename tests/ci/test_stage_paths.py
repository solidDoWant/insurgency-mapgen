"""The `paths` of the split test stages in ci.yaml are directory globs, so a new test file never edits ci.yaml."""

import re

import pytest

from tests.ci import stage_closure as sc

STAGES = ["sim", "sim-2", "sim-3", "sim-4", "sim-5", "sim-slow", "sim-slow-2", "solve"]


def _paths(stage: str) -> list[str]:
    text = (sc.ROOT / "ci.yaml").read_text()
    block = re.search(rf"^  {stage}:\n((?:    .*\n|\n)*)", text, re.MULTILINE)
    assert block, stage
    listing = re.search(r"^    paths:\n((?:      .*\n)*)", block.group(1), re.MULTILINE)
    assert listing, f"stage {stage} has no paths"
    return [line.strip()[2:].strip("\"'") for line in listing.group(1).splitlines() if line.strip().startswith("- ")]


@pytest.mark.parametrize("stage", STAGES)
def test_a_split_stage_lists_directories_not_files(stage: str) -> None:
    paths = _paths(stage)
    assert {"src/**", "tests/**", "packages/**"} <= set(paths)
    assert not [p for p in paths if p.endswith((".py", ".json"))]


@pytest.mark.parametrize("stage", STAGES)
def test_a_split_stage_runs_when_the_dependencies_change(stage: str) -> None:
    assert {"pyproject.toml", "uv.lock", "Makefile", "ci.yaml"} <= set(_paths(stage))


def test_closure_follows_indirect_and_function_level_imports() -> None:
    closure = sc.closure(["tests/sim"])
    assert "src/mapgen/cli.py" in closure
    assert "src/mapgen/sim/__init__.py" in closure
    # Build modules that no sim test reaches stay out.
    assert "src/mapgen/build/measure.py" not in closure
    assert "src/mapgen/build/objective.py" not in closure


def test_closure_of_the_solver_tests_leaves_out_the_cli() -> None:
    assert "src/mapgen/cli.py" not in sc.closure(sc.makefile_tests("SOLVE_TESTS"))
