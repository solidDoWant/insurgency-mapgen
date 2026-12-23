import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from mapgen.sim import curriculum_run, habits, level1run, trainer
from mapgen.sim.trainer import TrainerError, write_run_info


def _set(monkeypatch: pytest.MonkeyPatch, on: bool | str) -> None:
    """Switch the parts: True is all, False is off, or `turn` / `aim`."""
    monkeypatch.setattr(trainer, "HUMAN_TURN", on is True or on == "turn")
    monkeypatch.setattr(trainer, "HUMAN_AIM", on is True or on == "aim")


def _write(run_dir: Path, monkeypatch: pytest.MonkeyPatch, on: bool | str) -> None:
    _set(monkeypatch, on)
    write_run_info(run_dir)


def test_a_run_records_the_switch_and_the_values_it_gives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, monkeypatch, False)
    info = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert info["human_limits"]["on"] is False
    assert {"turn_rate", "aim_spread"} <= set(info["human_limits"])


def test_a_run_resumes_with_the_same_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for on in (True, True):
        _write(tmp_path, monkeypatch, on)
    assert json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))["human_limits"]["on"] is True


@pytest.mark.parametrize("started_on", [False, True])
def test_a_run_is_refused_when_the_switch_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started_on: bool
) -> None:
    _write(tmp_path, monkeypatch, started_on)
    with pytest.raises(TrainerError, match="cannot mix"):
        _write(tmp_path, monkeypatch, not started_on)


@pytest.mark.parametrize(
    ("started", "now"),
    [("turn", "aim"), ("aim", "turn"), ("turn", True), (True, "aim"), ("turn", False), (False, "aim")],
)
def test_a_run_is_refused_when_one_part_of_the_switch_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: bool | str, now: bool | str
) -> None:
    _write(tmp_path, monkeypatch, started)
    with pytest.raises(TrainerError, match="cannot mix"):
        _write(tmp_path, monkeypatch, now)


def test_a_run_records_each_part_of_the_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, monkeypatch, "turn")
    recorded = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))["human_limits"]
    assert (recorded["turn"], recorded["aim"], recorded["mode"]) == (True, False, "turn")


def test_the_older_single_record_counts_as_both_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "run.json").write_text(
        json.dumps({"human_limits": {"on": True, "aim_model": trainer.AIM_MODEL}}), encoding="utf-8"
    )
    with pytest.raises(TrainerError, match="cannot mix"):
        _write(tmp_path, monkeypatch, "turn")
    _write(tmp_path, monkeypatch, True)


def test_a_run_without_a_record_counts_as_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "run.json").write_text(json.dumps({"commit": "x"}), encoding="utf-8")
    with pytest.raises(TrainerError, match="records MAPGEN_HUMAN_LIMITS off"):
        _write(tmp_path, monkeypatch, True)
    _write(tmp_path, monkeypatch, False)


_PROBE = """
import json
from mapgen.sim.level1env import KNOB_RANGES
print(json.dumps(KNOB_RANGES))
"""


def _ranges(switch: str | None) -> dict[str, list[float]]:
    env = {k: v for k, v in os.environ.items() if k != "MAPGEN_HUMAN_LIMITS"}
    if switch is not None:
        env["MAPGEN_HUMAN_LIMITS"] = switch
    done = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, check=True)
    return cast(dict[str, list[float]], json.loads(done.stdout))


def test_level_1_ranges_hold_the_measured_values_when_the_switch_is_on() -> None:
    ranges = _ranges("all")
    assert ranges["aim_spread"] == [1.0, 2.0]
    assert ranges["turn_rate"][0] <= 580.0 <= ranges["turn_rate"][1]


def test_level_1_ranges_change_only_the_part_that_is_on() -> None:
    turn, aim = _ranges("turn"), _ranges("aim")
    assert (turn["turn_rate"][1], turn["aim_spread"][1]) == (600.0, 4.0)
    assert (aim["aim_spread"], aim["turn_rate"][1]) == ([1.0, 2.0], 540.0)


def test_level_1_ranges_stay_as_they_were_when_the_switch_is_off() -> None:
    expected: dict[str, Any] = {
        "reaction_time": [0.15, 0.6],
        "aim_spread": [0.5, 4.0],
        "tracking_lag": [0.0, 0.3],
        "turn_rate": [180.0, 540.0],
        # The habits have no measured range, so the switch leaves them alone.
        **{name: list(limits) for name, limits in habits.RANGES.items()},
    }
    assert _ranges("off") == expected
    assert _ranges(None) == _ranges("all")


def _config(path: Path) -> Path:
    path.write_text(json.dumps({"seed": 1}), encoding="utf-8")
    return path


def _start_with(run_dir: Path, monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    _set(monkeypatch, on)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(
        json.dumps({"human_limits": {"on": on, "aim_model": trainer.AIM_MODEL}}), encoding="utf-8"
    )


@pytest.mark.parametrize("curriculum", ["level1", "level2"])
def test_a_curriculum_run_is_refused_when_the_switch_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, curriculum: str
) -> None:
    run_dir = tmp_path / "run"
    _start_with(run_dir, monkeypatch, True)
    _set(monkeypatch, False)
    start = level1run.train_level1 if curriculum == "level1" else curriculum_run.train_curriculum
    with pytest.raises(TrainerError, match="cannot mix"):
        start(run_dir, config=_config(tmp_path / "c.yaml"))


def test_a_new_run_records_the_switch_and_stamps_its_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set(monkeypatch, True)
    run_dir = tmp_path / "run"
    trainer.prepare_run(run_dir, _config(tmp_path / "c.yaml"))
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["human_limits"]["on"] is True
    assert (run_dir / "config.yaml").read_text(encoding="utf-8").endswith("# MAPGEN_HUMAN_LIMITS=all\n")
    trainer.prepare_run(run_dir, tmp_path / "c.yaml")  # the same config resumes


def test_a_run_made_without_a_record_is_refused_when_the_switch_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text('{"commit": "x"}', encoding="utf-8")
    _set(monkeypatch, True)
    with pytest.raises(TrainerError, match="cannot mix"):
        trainer.prepare_run(run_dir, None)


def test_a_refused_resume_leaves_the_config_as_it_was(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set(monkeypatch, False)
    run_dir = tmp_path / "run"
    trainer.prepare_run(run_dir, _config(tmp_path / "c.yaml"))
    before = (run_dir / "config.yaml").read_text(encoding="utf-8")
    _set(monkeypatch, True)
    with pytest.raises(TrainerError, match="cannot mix"):
        trainer.prepare_run(run_dir, tmp_path / "c.yaml")
    assert (run_dir / "config.yaml").read_text(encoding="utf-8") == before


def test_an_older_run_with_checkpoints_and_no_run_file_counts_as_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "checkpoints" / "step-00000010.msgpack").write_bytes(b"")
    _set(monkeypatch, True)
    with pytest.raises(TrainerError, match="cannot mix"):
        trainer.record_human_limits(run_dir)
    _set(monkeypatch, False)
    assert trainer.record_human_limits(run_dir)["human_limits"]["on"] is False


@pytest.mark.parametrize(
    "change", ["aim_spread", "max_error_deg", "tail_df", "offset_units", "vertical_ratio", "vertical_offset_units"]
)
def test_a_run_is_refused_when_the_aim_model_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    _write(tmp_path, monkeypatch, "aim")
    run_file = tmp_path / "run.json"
    info = json.loads(run_file.read_text(encoding="utf-8"))
    info["human_limits"]["aim_model"][change] += 0.5
    run_file.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(TrainerError, match="aim model"):
        _write(tmp_path, monkeypatch, "aim")


def test_a_run_with_the_aim_on_and_no_recorded_model_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "run.json").write_text(
        json.dumps({"human_limits": {"on": True, "turn": False, "aim": True}}), encoding="utf-8"
    )
    with pytest.raises(TrainerError, match="aim model"):
        _write(tmp_path, monkeypatch, "aim")


def test_the_aim_model_does_not_matter_when_the_aim_is_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, monkeypatch, "turn")
    _write(tmp_path, monkeypatch, "turn")
    limits = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))["human_limits"]
    assert (limits["turn"], limits["aim"]) == (True, False)
