import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from mapgen.sim import curriculum_run, level1run, trainer
from mapgen.sim.trainer import TrainerError, write_run_info


def _write(run_dir: Path, monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    monkeypatch.setattr(trainer, "HUMAN_LIMITS", on)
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
    ranges = _ranges("1")
    assert ranges["aim_spread"][0] <= 4.3 <= ranges["aim_spread"][1]
    assert ranges["turn_rate"][0] <= 580.0 <= ranges["turn_rate"][1]


def test_level_1_ranges_stay_as_they_were_when_the_switch_is_off() -> None:
    expected: dict[str, Any] = {
        "reaction_time": [0.15, 0.6],
        "aim_spread": [0.5, 4.0],
        "tracking_lag": [0.0, 0.3],
        "turn_rate": [180.0, 540.0],
    }
    assert _ranges(None) == expected


def _config(path: Path) -> Path:
    path.write_text(json.dumps({"seed": 1}), encoding="utf-8")
    return path


def _start_with(run_dir: Path, monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    monkeypatch.setattr(trainer, "HUMAN_LIMITS", on)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps({"human_limits": {"on": on}}), encoding="utf-8")


@pytest.mark.parametrize("curriculum", ["level1", "level2"])
def test_a_curriculum_run_is_refused_when_the_switch_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, curriculum: str
) -> None:
    run_dir = tmp_path / "run"
    _start_with(run_dir, monkeypatch, True)
    monkeypatch.setattr(trainer, "HUMAN_LIMITS", False)
    start = level1run.train_level1 if curriculum == "level1" else curriculum_run.train_curriculum
    with pytest.raises(TrainerError, match="cannot mix"):
        start(run_dir, config=_config(tmp_path / "c.yaml"))


def test_a_new_run_records_the_switch_and_stamps_its_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trainer, "HUMAN_LIMITS", True)
    run_dir = tmp_path / "run"
    trainer.prepare_run(run_dir, _config(tmp_path / "c.yaml"))
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["human_limits"]["on"] is True
    assert (run_dir / "config.yaml").read_text(encoding="utf-8").endswith("# MAPGEN_HUMAN_LIMITS=1\n")
    trainer.prepare_run(run_dir, tmp_path / "c.yaml")  # the same config resumes


def test_a_run_made_without_a_record_is_refused_when_the_switch_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text('{"commit": "x"}', encoding="utf-8")
    monkeypatch.setattr(trainer, "HUMAN_LIMITS", True)
    with pytest.raises(TrainerError, match="cannot mix"):
        trainer.prepare_run(run_dir, None)


def test_a_refused_resume_leaves_the_config_as_it_was(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trainer, "HUMAN_LIMITS", False)
    run_dir = tmp_path / "run"
    trainer.prepare_run(run_dir, _config(tmp_path / "c.yaml"))
    before = (run_dir / "config.yaml").read_text(encoding="utf-8")
    monkeypatch.setattr(trainer, "HUMAN_LIMITS", True)
    with pytest.raises(TrainerError, match="cannot mix"):
        trainer.prepare_run(run_dir, tmp_path / "c.yaml")
    assert (run_dir / "config.yaml").read_text(encoding="utf-8") == before


def test_an_older_run_with_checkpoints_and_no_run_file_counts_as_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "checkpoints" / "step-00000010.msgpack").write_bytes(b"")
    monkeypatch.setattr(trainer, "HUMAN_LIMITS", True)
    with pytest.raises(TrainerError, match="cannot mix"):
        trainer.record_human_limits(run_dir)
    monkeypatch.setattr(trainer, "HUMAN_LIMITS", False)
    assert trainer.record_human_limits(run_dir)["human_limits"]["on"] is False
