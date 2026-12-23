"""Every test file runs on each push to master, or once a day, or is paused with a written reason: exactly one."""

import subprocess

from tests.ci import result_cache as rc
from tests.ci import select_tests as st
from tests.ci import sim_groups as sg
from tests.ci import stage_closure as sc


def _test_files() -> set[str]:
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "tests"],
        cwd=sc.ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    return {f for f in listed if st._is_test(f) and (sc.ROOT / f).is_file()}


def _files_of(stage: str) -> set[str]:
    entries = st.stage_tests(stage)
    return {f for f in _test_files() if any(f == e or f.startswith(f"{e}/") for e in entries)}


def test_every_test_file_is_quick_or_daily_or_paused() -> None:
    quick, daily = set(rc.unit_tests()), set()
    for stage in st.SPLIT_STAGES:
        if stage == "solve" or sg.is_quick_group(stage):
            quick |= _files_of(stage)
        else:
            daily |= _files_of(stage)
    paused = set(sg.paused())
    assert not quick & daily
    assert not (quick | daily) & paused
    missing = _test_files() - quick - daily - paused
    assert not missing, f"in no run and not paused: {sorted(missing)}"


def test_the_quick_groups_hold_the_files_of_the_quick_list() -> None:
    groups = {f for group in sg.shard()[: sg.QUICK_GROUPS] for f in group}
    assert groups == sg.quick(), "a listed file does not exist, is paused, or has a stage of its own in the Makefile"


def test_every_paused_file_has_a_written_reason() -> None:
    reason = False
    for line in (sc.ROOT / sg.PAUSED_FILE).read_text().splitlines():
        if line.startswith("#"):
            reason = len(line.lstrip("# ")) > 0
        elif not line.strip():
            reason = False
        else:
            assert reason or "#" in line, f"{line} is paused without a reason above its group of lines"
