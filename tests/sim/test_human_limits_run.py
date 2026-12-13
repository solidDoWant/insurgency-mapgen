import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from mapgen.sim import trainer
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
