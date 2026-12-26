"""The lower-level checkpoints under a level-2 run: pinned by sha256 and checked against the current code."""

import copy
import hashlib
import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from flax import serialization

from mapgen.sim import curriculum_run, fingerprint, level2pin
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1pin import Level0Spec
from mapgen.sim.level2pin import (
    Level2PinError,
    LowerLevels,
    _current_level1,
    intent_limits,
    parse_lower_levels,
    pin_level1,
    pin_lower_levels,
    previous_observations,
    record_lower_levels,
)
from mapgen.sim.settings import PositionNoise
from mapgen.sim.trainer import TrainConfig, initial_params, level0_net

LEVEL0_CONFIG = TrainConfig(hidden=8, orders=True)


def _kernel(rows: int, columns: int = 4) -> dict[str, Any]:
    return {"kernel": np.zeros((rows, columns))}


def _level1_params() -> dict[str, Any]:
    return {"params": {"Dense_0": _kernel(9), "Dense_1": _kernel(4), "Dense_2": _kernel(70)}}


def _level1(tmp_path: Path, edit: Any = None, *, level0: dict[str, Any] | None = None) -> Level0Spec:
    """A level-1 checkpoint with its fingerprint (changed by `edit`), and the spec that pins it."""
    path = tmp_path / "run1" / "checkpoints" / "level1-00001.msgpack"
    path.parent.mkdir(parents=True)
    params = _level1_params()
    path.write_bytes(bytes(serialization.to_bytes(params)))
    document = copy.deepcopy(fingerprint.level1_fingerprint(Level1Config(), level0, params))
    if edit is not None:
        edit(document)
    fingerprint.write_sidecar(path, document)
    return Level0Spec(path, hashlib.sha256(path.read_bytes()).hexdigest())


def _level0(tmp_path: Path, edit: Any = None) -> tuple[Level0Spec, dict[str, Any]]:
    path = tmp_path / "run0" / "checkpoints" / "step-00000001.msgpack"
    path.parent.mkdir(parents=True)
    params: Any = initial_params(level0_net(LEVEL0_CONFIG), LEVEL0_CONFIG)
    path.write_bytes(bytes(serialization.to_bytes({"params": params, "step": 1})))
    document = copy.deepcopy(fingerprint.level0_fingerprint(LEVEL0_CONFIG, params))
    if edit is not None:
        edit(document)
    fingerprint.write_sidecar(path, document)
    return Level0Spec(path, hashlib.sha256(path.read_bytes()).hexdigest()), document


def _no_exams(path: Path) -> list[str]:
    raise AssertionError("the exams ran")


def test_a_level1_checkpoint_that_matches_the_code_is_kept_without_exams_and_recorded(tmp_path: Path) -> None:
    spec = _level1(tmp_path)
    records = pin_lower_levels(LowerLevels(level1=spec), level1_examiner=_no_exams)
    assert records["level1"]["check"] == "ok"
    assert records["level1"]["sha256"] == spec.sha256
    assert spec.path is not None
    assert records["level1"]["fingerprint"] == fingerprint.read_sidecar(spec.path)
    assert records["level0"] == {"source": "scripted"}
    record_lower_levels(tmp_path, records)
    stored = json.loads((tmp_path / "run.json").read_text())
    assert stored["level1"]["sha256"] == spec.sha256
    assert stored["level0"] == {"source": "scripted"}


def test_a_level1_layout_difference_refuses_naming_the_field(tmp_path: Path) -> None:
    spec = _level1(tmp_path, lambda d: d["layout"]["action_heads"].update(slots=99))
    with pytest.raises(Level2PinError, match=r"action_heads.*retrain level 1"):
        pin_level1(spec, examiner=_no_exams)


def test_a_level1_model_difference_runs_the_exam_and_stops_on_a_failing_rule(tmp_path: Path) -> None:
    spec = _level1(tmp_path, lambda d: d["models"].update(exam=d["models"]["exam"] + 1))
    asked: list[Path] = []

    def fails(path: Path) -> list[str]:
        asked.append(path)
        return ["win_rate"]

    with pytest.raises(Level2PinError, match=r"exam.*win_rate.*fine-tune"):
        pin_level1(spec, examiner=fails)
    assert asked == [spec.path]
    record = pin_level1(spec, examiner=lambda path: [])
    assert record["check"] == "reexamined"
    assert record["models_changed"] == ["exam"]


def test_a_changed_level0_under_the_level1_checkpoint_is_a_model_difference(tmp_path: Path) -> None:
    _, below = _level0(tmp_path)
    changed = copy.deepcopy(below)
    changed["models"]["gun"] += 1
    spec = _level1(tmp_path / "other", level0=changed)
    record = pin_level1(spec, examiner=lambda path: [])
    assert record["check"] == "reexamined"
    assert record["models_changed"] == ["level0"]
    matching = _level1(tmp_path / "same", level0=below)
    assert pin_level1(matching, examiner=_no_exams)["check"] == "ok"


def test_a_changed_level1_file_is_refused_before_anything_else(tmp_path: Path) -> None:
    spec = _level1(tmp_path)
    with pytest.raises(Level2PinError, match="sha256"):
        pin_level1(Level0Spec(spec.path, "0" * 64), examiner=_no_exams)


def test_a_level1_checkpoint_without_a_fingerprint_is_refused(tmp_path: Path) -> None:
    spec = _level1(tmp_path)
    assert spec.path is not None
    fingerprint.sidecar_path(spec.path).unlink()
    with pytest.raises(Level2PinError, match=r"no level1-00001\.fingerprint\.json"):
        pin_level1(spec, examiner=_no_exams)


def test_the_level0_checkpoint_under_level2_follows_the_same_tiers(tmp_path: Path) -> None:
    spec, _ = _level0(tmp_path / "a")
    records = pin_lower_levels(LowerLevels(level0=spec), level0_examiner=_no_exams)
    assert records["level0"]["check"] == "ok"
    assert records["level1"] == {"source": "scripted"}
    heads, _ = _level0(tmp_path / "b", lambda d: d["layout"]["action_heads"].update(move=99))
    with pytest.raises(Level2PinError, match=r"action_heads"):
        pin_lower_levels(LowerLevels(level0=heads), level0_examiner=_no_exams)
    stale, _ = _level0(tmp_path / "c", lambda d: d["models"].update(gun=d["models"]["gun"] + 1))
    with pytest.raises(Level2PinError, match=r"gun.*hit_rate.*fine-tune"):
        pin_lower_levels(LowerLevels(level0=stale), level0_examiner=lambda path: ["aim: hit_rate on holdout"])
    done = pin_lower_levels(LowerLevels(level0=stale), level0_examiner=lambda path: [])
    assert done["level0"]["check"] == "reexamined"


def test_the_level2_keys_are_scripted_or_a_path_and_a_hash() -> None:
    assert parse_lower_levels({}) == LowerLevels()
    assert parse_lower_levels({"level1": "scripted", "level0": "scripted"}) == LowerLevels()
    parsed = parse_lower_levels({"level1": {"path": "a.msgpack", "sha256": "AB"}})
    assert parsed.level1 == Level0Spec(Path("a.msgpack"), "ab")
    for bad in ({"level1": {"path": "a"}}, {"level0": 3}, {"level2": "scripted"}):
        with pytest.raises(Level2PinError):
            parse_lower_levels(bad)
    with pytest.raises(Level2PinError, match="must be `scripted`"):
        TrainConfig(curriculum="level2", level2={"level1": 3})
    with pytest.raises(ValueError, match="curriculum: level2"):
        TrainConfig(level2={"level1": "scripted"})


def test_a_level2_run_refuses_a_wrong_hash_before_it_plays(tmp_path: Path) -> None:
    spec = _level1(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(
        f"curriculum: level2\nlevel2:\n  level1:\n    path: {spec.path}\n    sha256: '{'f' * 64}'\n", encoding="utf-8"
    )
    run = tmp_path / "run"
    with pytest.raises(Level2PinError, match=r"has sha256 \w+, but the config pins"):
        curriculum_run.train_curriculum(run, config=config)
    assert not (run / "train.pid").exists()
    refused = json.loads((run / "run.json").read_text())
    assert refused["level1"]["check"] == "retrain"
    assert refused["level1"]["reason"] == "the file differs from the pinned sha256"


def test_a_level2_run_records_a_checked_checkpoint_and_gives_it_to_every_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _level1(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(
        "curriculum: level2\nlevel2_train_maps: [a.json]\nlevel2_holdout_maps: [b.json]\n"
        f"level2:\n  choose_kits: false\n  level1:\n    path: {spec.path}\n    sha256: {spec.sha256}\n",
        encoding="utf-8",
    )
    run = tmp_path / "run"

    class StartedError(Exception):
        """The run has its stages and would play now."""

    def start(run_dir: Path, environments: dict[str, Any], **_: Any) -> None:
        # The record is there before anything plays.
        record = json.loads((run_dir / "run.json").read_text())["level1"]
        assert (record["check"], record["sha256"]) == ("ok", spec.sha256)
        assert environments
        assert {stage.env.lower for stage in environments.values()} == {LowerLevels(level1=spec)}
        raise StartedError

    monkeypatch.setattr(curriculum_run, "CurriculumTrainer", start)
    with pytest.raises(StartedError):
        curriculum_run.train_curriculum(run, config=config)


def test_each_refusal_carries_its_record_for_run_json(tmp_path: Path) -> None:
    layout = _level1(tmp_path / "a", lambda d: d["layout"]["action_heads"].update(slots=99))
    with pytest.raises(Level2PinError) as refused:
        pin_lower_levels(LowerLevels(level1=layout), level1_examiner=_no_exams)
    assert refused.value.records["level1"]["check"] == "retrain"
    assert refused.value.records["level1"]["fields"] == ["action_heads"]
    assert refused.value.records["level0"] == {"source": "scripted"}
    missing = _level1(tmp_path / "b")
    assert missing.path is not None
    fingerprint.sidecar_path(missing.path).unlink()
    with pytest.raises(Level2PinError) as refused:
        pin_lower_levels(LowerLevels(level1=missing), level1_examiner=_no_exams)
    assert refused.value.records["level1"]["reason"] == "no fingerprint file"
    stale = _level1(tmp_path / "c", lambda d: d["models"].update(exam=d["models"]["exam"] + 1))
    with pytest.raises(Level2PinError) as refused:
        pin_lower_levels(LowerLevels(level1=stale), level1_examiner=lambda path: ["win_rate"])
    assert refused.value.records["level1"]["check"] == "reexamine-failed"
    assert refused.value.records["level1"]["failing"] == ["win_rate"]
    no_orders = TrainConfig(hidden=8)
    path = tmp_path / "d" / "step-00000001.msgpack"
    path.parent.mkdir()
    params: Any = initial_params(level0_net(no_orders), no_orders)
    path.write_bytes(bytes(serialization.to_bytes({"params": params, "step": 1})))
    fingerprint.write_sidecar(path, fingerprint.level0_fingerprint(no_orders, params))
    spec = Level0Spec(path, hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(Level2PinError) as refused:
        pin_lower_levels(LowerLevels(level0=spec), level0_examiner=_no_exams)
    assert refused.value.records["level0"]["check"] == "retrain"
    assert "order" in refused.value.records["level0"]["reason"]


def test_a_level1_checkpoint_trained_over_another_level0_is_refused(tmp_path: Path) -> None:
    pinned, below = _level0(tmp_path / "a")
    over_scripted = _level1(tmp_path / "b")
    with pytest.raises(Level2PinError, match="different level 0") as refused:
        pin_lower_levels(
            LowerLevels(level1=over_scripted, level0=pinned), level1_examiner=_no_exams, level0_examiner=_no_exams
        )
    assert refused.value.records["level1"]["reason"] == "trained over another level 0"
    over_pinned = _level1(tmp_path / "c", level0=below)
    records = pin_lower_levels(
        LowerLevels(level1=over_pinned, level0=pinned), level1_examiner=_no_exams, level0_examiner=_no_exams
    )
    assert records["level1"]["check"] == "ok"
    with pytest.raises(Level2PinError, match="different level 0"):
        pin_lower_levels(LowerLevels(level1=over_pinned), level1_examiner=_no_exams)


def test_a_level0_with_a_throw_head_under_the_level1_checkpoint_is_rebuilt() -> None:
    config = TrainConfig(hidden=8, orders=True)
    params: Any = initial_params(level0_net(config), config)
    below = fingerprint.level0_fingerprint(
        config,
        {"level0": params, "throw": {"params": {"Dense_0": _kernel(17), "Dense_1": _kernel(4)}}},
        throw_head=True,
    )
    stored = fingerprint.level1_fingerprint(Level1Config(), below, _level1_params())
    current = _current_level1(stored)
    assert fingerprint.compare(stored, current).action == "ok"


def _other(config: Level1Config, name: str) -> Any:
    """Another value of the setting `name` than the one of `config`."""
    value = getattr(config, name)
    if isinstance(value, bool):
        return not value
    if name == "stage":
        explosives = replace(value.features.explosives, launcher=True)
        return replace(value, features=replace(value.features, explosives=explosives))
    return {"position_noise": PositionNoise(), "area_rows": 6}[name]


@pytest.mark.parametrize(
    "name",
    [
        f.name
        for f in fields(Level1Config)
        if isinstance(f.default, bool) or f.name in ("stage", "position_noise", "area_rows")
    ],
)
def test_a_level1_setting_that_changes_the_layout_is_restored_from_the_checkpoint(name: str) -> None:
    """The setting is turned over with every other input on. The restored config must give the same layout, else a
    level-2 run would build a network of another shape, or refuse a checkpoint that fits."""
    base = Level1Config(
        heads=True, team_counts=True, live_grenades=True, fire_rows=True, kit_stats=True, armour_classes=True
    )
    if name == "urgency":
        base = replace(base, contract=False)
    if name == "heads":
        base = replace(base, level0_state=False)
    if name == "combat":
        base = replace(base, kit_stats=False, armour_classes=False)
    stored = fingerprint.level1_fingerprint(replace(base, **{name: _other(base, name)}))
    assert _current_level1(stored)["layout"] == stored["layout"]


@pytest.mark.parametrize("name", ["live_grenades", "fire_rows", "secondary_gun"])
def test_a_level1_checkpoint_names_the_rows_that_its_input_has(name: str) -> None:
    off = fingerprint.level1_fingerprint(Level1Config(heads=True))
    on = fingerprint.level1_fingerprint(replace(Level1Config(heads=True), **{name: True}))
    assert fingerprint.compare(off, on).action == "retrain"
    assert getattr(level2pin._level1_config(on), name) is True
    assert getattr(level2pin._level1_config(off), name) is False


def _level0_exam(tmp_path: Path, scripted: list[dict[str, Any]]) -> Path:
    """A level-1 run folder whose pinned level-0 checkpoint is in a run with `exams.json` of the given hold-out
    scripted scores (one exam each, at steps 1, 2, ...)."""
    run0 = tmp_path / "run0"
    (run0 / "checkpoints").mkdir(parents=True)
    exams = [
        {"stage": "movement", "step": i + 1, "holdout": {"policy": {"path_error": 99.0}, "scripted": s}}
        for i, s in enumerate(scripted)
    ]
    (run0 / "exams.json").write_text(json.dumps({"exams": exams}), encoding="utf-8")
    run1 = tmp_path / "run1"
    run1.mkdir()
    (run1 / "run.json").write_text(json.dumps({"level0": {"path": str(run0 / "checkpoints" / "step-3.msgpack")}}))
    return run1


def test_the_intent_limit_is_the_scripted_path_error_of_the_last_level0_exam(tmp_path: Path) -> None:
    run = _level0_exam(tmp_path, [{"path_error": 41.5}, {"path_error": 30.25, "hit_rate": 0.1}])
    assert intent_limits(run) == {s: {"path_error": 30.25} for s in ("low", "mid", "high", "mixed")}


def test_a_run_with_no_level0_exam_results_has_no_intent_limit(tmp_path: Path) -> None:
    assert intent_limits(tmp_path) == {}
    run = _level0_exam(tmp_path, [{"hit_rate": 0.1}])
    assert intent_limits(run) == {}


def test_the_earlier_observations_are_those_of_the_runs_last_level1_exam(tmp_path: Path) -> None:
    assert previous_observations(tmp_path) is None
    (tmp_path / "exams").mkdir()
    (tmp_path / "exams" / "level1_exam.json").write_text(json.dumps({"observations": {"mid": {"x": 1}}}))
    assert previous_observations(tmp_path) == {"mid": {"x": 1}}


def test_a_level1_checkpoint_trained_with_the_contract_columns_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "run1" / "checkpoints" / "level1-00001.msgpack"
    path.parent.mkdir(parents=True)
    params = _level1_params()
    path.write_bytes(bytes(serialization.to_bytes(params)))
    fingerprint.write_sidecar(path, fingerprint.level1_fingerprint(Level1Config(contract=True), None, params))
    spec = Level0Spec(path, hashlib.sha256(path.read_bytes()).hexdigest())
    assert pin_level1(spec, examiner=_no_exams)["check"] == "ok"


def _heads_level1(tmp_path: Path, edit: Any = None) -> Level0Spec:
    path = tmp_path / "run1" / "checkpoints" / "level1-00001.msgpack"
    path.parent.mkdir(parents=True)
    params = _level1_params()
    path.write_bytes(bytes(serialization.to_bytes(params)))
    document = copy.deepcopy(fingerprint.level1_fingerprint(Level1Config(heads=True), None, params))
    if edit is not None:
        edit(document)
    fingerprint.write_sidecar(path, document)
    return Level0Spec(path, hashlib.sha256(path.read_bytes()).hexdigest())


def _before_the_launcher_choice(document: dict[str, Any]) -> None:
    heads = document["layout"]["action_heads"]
    heads["heads"]["throw"] = 1 + 3 * 12
    heads["throw_kinds"] = [0, 1, 3]


def test_a_level1_checkpoint_with_the_throw_head_before_the_launcher_choice_is_refused(tmp_path: Path) -> None:
    current = fingerprint.level1_fingerprint(Level1Config(heads=True), None, _level1_params())
    assert current["layout"]["action_heads"]["throw_kinds"] == [0, 1, 3, 2, 4, 5, 6, 7]
    assert current["layout"]["action_heads"]["heads"]["throw"] == 1 + 8 * 13
    old = copy.deepcopy(current)
    _before_the_launcher_choice(old)
    assert old["layout"]["action_heads"] != current["layout"]["action_heads"]
    assert fingerprint.compare(old, current).action != "ok"
    # The kinds alone differ from the code: the fingerprint must hold them, not only the head size.
    kinds_only = copy.deepcopy(current)
    kinds_only["layout"]["action_heads"]["throw_kinds"] = [0, 1, 3]
    assert fingerprint.compare(kinds_only, current).action != "ok"
    spec = _heads_level1(tmp_path, _before_the_launcher_choice)
    with pytest.raises(Level2PinError, match=r"action_heads.*retrain level 1"):
        pin_level1(spec, examiner=_no_exams)
