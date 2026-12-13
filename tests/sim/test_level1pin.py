"""The level-0 checkpoint under a level-1 run: pinned by sha256 and checked against the current code."""

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from flax import serialization

from mapgen.sim import fingerprint
from mapgen.sim.level1pin import Level0PinError, Level0Spec, parse_level0, pin_level0, record_level0
from mapgen.sim.level1run import settings_of
from mapgen.sim.trainer import TrainConfig, Trainer

CONFIG = TrainConfig(hidden=8)


def _checkpoint(tmp_path: Path, edit: Any = None) -> Level0Spec:
    """A small level-0 checkpoint in a run folder, with its fingerprint (changed by `edit`), and the spec pinning it."""
    path = tmp_path / "run" / "checkpoints" / "step-00000001.msgpack"
    path.parent.mkdir(parents=True)
    params = Trainer(path.parent, CONFIG)._initial().params
    path.write_bytes(bytes(serialization.to_bytes({"params": params, "step": 1})))
    document = copy.deepcopy(fingerprint.level0_fingerprint(CONFIG, params))
    if edit is not None:
        edit(document)
    fingerprint.write_sidecar(path, document)
    return Level0Spec(path, hashlib.sha256(path.read_bytes()).hexdigest())


def _no_exams(path: Path) -> list[str]:
    raise AssertionError("the exams ran")


def test_a_checkpoint_that_matches_the_code_is_kept_without_exams_and_recorded(tmp_path: Path) -> None:
    spec = _checkpoint(tmp_path)
    pinned = pin_level0(spec, examiner=_no_exams)
    assert pinned.record["check"] == "ok"
    assert pinned.record["sha256"] == spec.sha256
    assert pinned.record["fingerprint"] == fingerprint.read_sidecar(spec.path)  # type: ignore[arg-type]
    record_level0(tmp_path, pinned)
    assert json.loads((tmp_path / "run.json").read_text())["level0"]["sha256"] == spec.sha256


def test_a_layout_difference_refuses_naming_the_field(tmp_path: Path) -> None:
    spec = _checkpoint(tmp_path, lambda d: d["layout"]["action_heads"].update(move=99))
    with pytest.raises(Level0PinError, match=r"action_heads.*retrain"):
        pin_level0(spec, examiner=_no_exams)


def test_a_model_difference_runs_the_exams_and_stops_on_a_failing_rule(tmp_path: Path) -> None:
    spec = _checkpoint(tmp_path, lambda d: d["models"].update(gun=d["models"]["gun"] + 1))
    asked: list[Path] = []

    def fails(path: Path) -> list[str]:
        asked.append(path)
        return ["aim: hit_rate on holdout"]

    with pytest.raises(Level0PinError, match=r"gun.*hit_rate on holdout.*fine-tune"):
        pin_level0(spec, examiner=fails)
    assert asked == [spec.path]
    pinned = pin_level0(spec, examiner=lambda path: [])
    assert pinned.record["check"] == "reexamined"
    assert pinned.record["models_changed"] == ["gun"]


def test_a_changed_file_is_refused_before_anything_else(tmp_path: Path) -> None:
    spec = _checkpoint(tmp_path)
    with pytest.raises(Level0PinError, match="sha256"):
        pin_level0(Level0Spec(spec.path, "0" * 64), examiner=_no_exams)


def test_a_checkpoint_without_a_fingerprint_is_refused(tmp_path: Path) -> None:
    spec = _checkpoint(tmp_path)
    assert spec.path is not None
    fingerprint.sidecar_path(spec.path).unlink()
    with pytest.raises(Level0PinError, match="fingerprint"):
        pin_level0(spec, examiner=_no_exams)


def test_the_level0_key_is_scripted_or_a_path_and_a_hash() -> None:
    assert parse_level0("scripted") == Level0Spec()
    assert parse_level0({"path": "a.msgpack", "sha256": "AB"}) == Level0Spec(Path("a.msgpack"), "ab")
    with pytest.raises(Level0PinError):
        parse_level0({"path": "a.msgpack"})
    settings_of({"level0": "scripted"})
    with pytest.raises(Level0PinError):
        settings_of({"level0": 3})
