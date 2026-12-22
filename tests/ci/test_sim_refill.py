"""When a push run runs the simulator stages itself, and when it leaves them to the test runner."""

import os
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from tests.ci import select_tests as st
from tests.ci import sim_groups
from tests.ci import sim_refill as sr

HOUR = 3600.0
NOW = 1_800_000_000.0
NAMES = ["sim", "sim-2"]


def _stamps(tmp_path: Path, **hours: float) -> Path:
    for name, age in hours.items():
        path = tmp_path / name.replace("_", "-")
        path.touch()
        os.utime(path, (NOW - age * HOUR, NOW - age * HOUR))
    return tmp_path


@pytest.mark.parametrize(
    ("sim", "sim_2", "golden", "runs"),
    [
        (5, 5, 2.5, True),
        (1, 5, 2.5, True),  # the oldest stage decides
        (4, 4, 2.5, False),  # the cache is fresh
        (9, 9, 1.5, False),  # too early: the refill would end before the next promotion is allowed
        (9, 9, 3.6, False),  # the run right after a refill, still on the old golden cache
        (9, 9, 6.5, True),  # after quiet hours
        (-1, 1, 2.5, True),  # a stamp in the future says nothing
    ],
)
def test_the_stages_run_when_their_cache_is_old_and_a_refill_would_be_kept(
    tmp_path: Path, sim: float, sim_2: float, golden: float, runs: bool
) -> None:
    assert sr.decide(_stamps(tmp_path, sim=sim, sim_2=sim_2, any=golden), NAMES, NOW)[0] is runs


@pytest.mark.parametrize("missing", ["sim", "sim_2", "any"])
def test_the_stages_run_without_a_stamp(tmp_path: Path, missing: str) -> None:
    ages = {"sim": 1.0, "sim_2": 1.0, "any": 1.0}
    del ages[missing]
    assert sr.decide(_stamps(tmp_path, **ages), NAMES, NOW)[0]


def test_every_file_of_a_skipped_stage_is_one_the_test_runner_runs() -> None:
    files = {f for s in sr.stages() for f in st.stage_tests(s)}
    smoke = {f for f in files if (st.sc.ROOT / f).is_dir()}
    files = files - smoke | {str(p.relative_to(st.sc.ROOT)) for d in smoke for p in (st.sc.ROOT / d).glob("test_*.py")}
    assert files == set(sim_groups.simulator_files())


def test_every_skipped_stage_stamps_its_end_under_its_own_name() -> None:
    stages = yaml.safe_load((st.sc.ROOT / "ci.yaml").read_text())["stages"]
    assert sr.stages()
    for name in sr.stages():
        assert f"./scripts/ci/stage-memory.sh {name} " in stages[name]["run"]


def test_nothing_is_skipped_unless_the_switch_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "sim-refill"
    folder.mkdir()
    for name in [*sr.stages(), "any"]:
        (folder / name).touch()
    monkeypatch.delenv(sr.SWITCH, raising=False)
    sr.main(str(tmp_path))
    assert capsys.readouterr().out == ""
    monkeypatch.setenv(sr.SWITCH, "1")
    sr.main(str(tmp_path))
    lines = capsys.readouterr().out.splitlines()
    assert lines == [f"{name} master-sim on the test runner checks these" for name in sr.stages()]
    # The red-master guard takes a skipped stage with this word for a cancelled run.
    assert "superseded:" not in sr.REASON
