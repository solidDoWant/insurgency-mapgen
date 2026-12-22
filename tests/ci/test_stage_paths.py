"""The `paths` of the split test stages in ci.yaml are directory globs, so a new test file never edits ci.yaml."""

import re

import pytest

from tests.ci import select_tests as st
from tests.ci import stage_closure as sc

STAGES = [
    "sim",
    "sim-2",
    "sim-3",
    "sim-4",
    "sim-5",
    "sim-6",
    "sim-7",
    "sim-8",
    "sim-9",
    "sim-10",
    "sim-11",
    "sim-12",
    "sim-13",
    "sim-14",
    "sim-15",
    "sim-16",
    "sim-17",
    "sim-18",
    "sim-19",
    "sim-20",
    "sim-21",
    "sim-22",
    "sim-23",
    "sim-24",
    "sim-25",
    "sim-26",
    "sim-27",
    "sim-28",
    "sim-29",
    "sim-30",
    "sim-31",
    "sim-32",
    "sim-33",
    "sim-34",
    "sim-35",
    "sim-36",
    "sim-37",
    "sim-38",
    "sim-39",
    "sim-40",
    "sim-slow",
    "sim-slow-2",
    "sim-slow-3",
    "solve",
]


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


def _pages_named_by(stage: str) -> set[str]:
    tests = [f for f in st._test_files() if st._in_stage(f, stage) and not f.startswith("tests/ci/")]
    texts = [(sc.ROOT / f).read_text() for f in tests]
    return {page for page in st.named_pages() if any(st.names_data_file(text, page) for text in texts)}


@pytest.mark.parametrize("stage", STAGES)
def test_a_split_stage_runs_when_a_page_its_tests_read_changes(stage: str) -> None:
    assert _pages_named_by(stage) <= set(_paths(stage))


def test_a_master_push_starts_for_every_page_a_test_reads() -> None:
    cel = (sc.ROOT / ".tekton" / "push.yaml").read_text()
    listed = set(re.findall(r'"([^"]+\.md)"', cel))
    assert listed == st.named_pages()
