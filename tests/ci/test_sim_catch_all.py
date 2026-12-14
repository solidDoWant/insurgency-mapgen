"""The catch-all `sim` stage takes every simulator test file that no group names, so its size is capped."""

import re

from tests.ci import stage_closure as sc

# Time budget: the files in `sim` summed about 440 s of test time (about 540 s of stage time) when this cap was set.
# A new file under tests/sim goes into a named group chosen for its measured time, not silently into `sim`.
MAX_UNNAMED_SIM_FILES = 45


def _named_files() -> set[str]:
    text = (sc.ROOT / "Makefile").read_text()
    names = set(re.findall(r"^((?:SIM_\w+_TESTS)|UNIT_TESTS_IN_SPLIT_DIRS) (?::=|\+=)", text, re.MULTILINE))
    named: set[str] = set()
    for variable in names:
        if variable == "SIM_TESTS":
            continue
        named.update(entry for entry in sc.makefile_tests(variable) if entry.endswith(".py"))
    return named


def test_the_catch_all_sim_stage_stays_under_its_file_budget() -> None:
    named = _named_files()
    unnamed = sorted(
        path.relative_to(sc.ROOT).as_posix()
        for path in (sc.ROOT / "tests" / "sim").glob("test_*.py")
        if path.relative_to(sc.ROOT).as_posix() not in named
    )
    assert len(unnamed) <= MAX_UNNAMED_SIM_FILES, (
        f"{len(unnamed)} files under tests/sim are in no SIM_*_TESTS group, so they all run in the `sim` stage "
        f"(budget {MAX_UNNAMED_SIM_FILES}). Add the new file to a SIM_*_TESTS group with room: {unnamed}"
    )
