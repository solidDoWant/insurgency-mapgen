"""The level-0 checkpoint under a level-1 run: pinned by sha256 and checked against the current code."""

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from flax import serialization

from mapgen.sim import curriculum_run, fingerprint
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVEMENT, LEVEL1_FIRE
from mapgen.sim.grenadestage import THROW_FEATURES
from mapgen.sim.level0hook import Level0Switches
from mapgen.sim.level1pin import (
    Level0PinError,
    Level0Spec,
    examine_checkpoint,
    parse_level0,
    pin_level0,
    record_level0,
    refuse_untrained_launcher,
)
from mapgen.sim.level1run import settings_of
from mapgen.sim.trainer import TrainConfig, initial_params, level0_net, read_config

# Every input switch a run with orders may have that level 1 fills is on, so the layout is read from the fingerprint.
CONFIG = TrainConfig(
    hidden=8,
    rays=8,
    ring_encoder="conv",
    ray_crouch=False,
    weapon_lowering=True,
    orders=True,
)


def _checkpoint(
    tmp_path: Path, edit: Any = None, *, throw: bool = False, step: int = 1, config: TrainConfig = CONFIG
) -> Level0Spec:
    """A small level-0 checkpoint in a run folder, with its fingerprint (changed by `edit`), and the spec pinning it.
    With `throw` it is a grenade-stage checkpoint, whose parameters hold the throw head beside the network."""
    path = tmp_path / "run" / "checkpoints" / f"step-{step:08d}.msgpack"
    path.parent.mkdir(parents=True)
    params: Any = initial_params(level0_net(config), config)
    if throw:
        params = {"level0": params, "throw": {"params": {"Dense_0": {"kernel": np.zeros((THROW_FEATURES, 4))}}}}
    path.write_bytes(bytes(serialization.to_bytes({"params": params, "step": step})))
    document = copy.deepcopy(fingerprint.level0_fingerprint(config, params, throw_head=throw))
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
    assert spec.path is not None
    assert pinned.record["fingerprint"] == fingerprint.read_sidecar(spec.path)
    record_level0(tmp_path, pinned)
    assert json.loads((tmp_path / "run.json").read_text())["level0"]["sha256"] == spec.sha256


def test_a_checkpoint_that_reads_its_own_armour_and_weight_matches_the_code(tmp_path: Path) -> None:
    config = CONFIG.model_copy(update={"target_fires": True, "own_armour": True, "own_weight": True})
    pinned = pin_level0(_checkpoint(tmp_path, config=config), examiner=_no_exams)
    assert pinned.record["check"] == "ok"
    assert (pinned.switches.own_armour, pinned.switches.own_weight) == (True, True)
    plain = fingerprint.level0_fingerprint(CONFIG)["layout"]["observation"]["features"]
    assert pinned.record["fingerprint"]["layout"]["observation"]["features"] == plain + 4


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
    settings_of({"kit_stats": True, "level0": "scripted"})
    with pytest.raises(Level0PinError):
        settings_of({"kit_stats": True, "level0": 3})


def test_a_grenade_stage_checkpoint_with_a_throw_head_matches_the_code(tmp_path: Path) -> None:
    pinned = pin_level0(_checkpoint(tmp_path, throw=True), examiner=_no_exams)
    assert pinned.record["check"] == "ok"
    assert pinned.record["fingerprint"]["layout"]["action_heads"]["throw"]["features"] == THROW_FEATURES


def test_a_missing_fingerprint_file_is_named_not_called_a_layout_difference(tmp_path: Path) -> None:
    spec = _checkpoint(tmp_path)
    assert spec.path is not None
    fingerprint.sidecar_path(spec.path).unlink()
    with pytest.raises(Level0PinError, match=r"no step-00000001\.fingerprint\.json"):
        pin_level0(spec, examiner=_no_exams)


# The real examiner, on a small run folder whose stage environments are replaced by ones that give a chosen exam.


def _exam(step: int, *, reach: float, time: float, fall: float, ret: float) -> dict[str, Any]:
    policy: dict[str, float] = {"return": ret}
    scripted: dict[str, float] = {"return": -4.0}
    for kind in ("flat", "slope", "stairs", "drop"):
        policy |= {f"reach_rate_{kind}": reach, f"time_{kind}": time}
        policy |= {f"fall_health_{kind}": fall, f"episodes_{kind}": 64}
        scripted |= {f"reach_rate_{kind}": 0.9, f"time_{kind}": 4.0}
        scripted |= {f"fall_health_{kind}": 0.05, f"episodes_{kind}": 64}
    split = {"policy": policy, "scripted": scripted, "spread": dict.fromkeys(policy, 0.0)}
    return {"training": split, "holdout": split, "step": step}


GOOD = {"reach": 0.95, "time": 3.9, "fall": 0.02, "ret": -2.0}


class _Env:
    def __init__(self, exam: dict[str, Any] | None) -> None:
        self.exam = exam

    def examine(self, checkpoint: bytes) -> dict[str, Any]:
        assert self.exam is not None, "a stage with no exam by the checkpoint's step was examined"
        return self.exam


def _run_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, now: dict[str, Any], extra: list[dict[str, Any]] | None = None
) -> Path:
    """A level-0 run folder with the movement stage's warm start and best exams, and a checkpoint at step 10."""
    spec = _checkpoint(tmp_path, step=10)
    assert spec.path is not None
    run = spec.path.parent.parent
    (run / "config.yaml").write_text("curriculum: level0\nfixed_weapon: true\nhidden: 8\n", encoding="utf-8")
    warm = _exam(0, reach=0.2, time=9.0, fall=0.3, ret=-9.0)
    best = _exam(10, reach=0.95, time=3.9, fall=0.02, ret=-2.0)
    exams = [{**e, "stage": LEVEL0_MOVEMENT.name} for e in (warm, best)] + (extra or [])
    (run / "exams.json").write_text(json.dumps({"exams": exams}), encoding="utf-8")
    envs = {LEVEL0_MOVEMENT.name: _Env(_exam(10, **now)), LEVEL0_AIM.name: _Env(None)}
    monkeypatch.setattr(curriculum_run, "environments", lambda config, run_dir: envs)
    return spec.path


def test_the_exams_on_a_checkpoint_name_the_stage_and_rule_that_no_longer_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = _run_folder(tmp_path / "kept", monkeypatch, now=GOOD)
    assert examine_checkpoint(kept) == []
    lost = _run_folder(tmp_path / "lost", monkeypatch, now={**GOOD, "reach": 0.2})
    failing = examine_checkpoint(lost)
    assert len(failing) == 1
    assert failing[0].startswith(f"{LEVEL0_MOVEMENT.name}: ")
    assert "reach_rate" in failing[0]


def test_a_stage_whose_exam_comes_after_the_checkpoint_is_not_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    later = {**_exam(20, reach=0.5, time=5.0, fall=0.1, ret=-3.0), "stage": LEVEL0_AIM.name}
    path = _run_folder(tmp_path, monkeypatch, now=GOOD, extra=[later])
    assert examine_checkpoint(path) == []  # the aim env raises when it is asked


def test_exams_that_examine_no_stage_refuse_instead_of_passing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _run_folder(tmp_path, monkeypatch, now=GOOD)
    monkeypatch.setattr(curriculum_run, "environments", lambda config, run_dir: {})
    with pytest.raises(Level0PinError, match=rf"no level-0 stage could be examined.*{LEVEL0_MOVEMENT.name}"):
        examine_checkpoint(path)


@pytest.mark.parametrize("guns", ["aim", "full"])
def test_a_gun_stage_checkpoint_matches_the_code(tmp_path: Path, guns: str) -> None:
    config = CONFIG.model_copy(update={"guns": guns})
    pinned = pin_level0(_checkpoint(tmp_path, config=config), examiner=_no_exams)
    assert pinned.record["check"] == "ok"


def test_a_checkpoint_trained_with_senses_and_falling_is_kept(tmp_path: Path) -> None:
    config = CONFIG.model_copy(update={"senses": True, "falling": True})
    pinned = pin_level0(_checkpoint(tmp_path, config=config), examiner=_no_exams)
    assert pinned.record["check"] == "ok"


def test_the_default_trainer_config_loads_and_its_checkpoint_is_kept_under_level1(tmp_path: Path) -> None:
    config = read_config(Path(__file__).resolve().parents[2] / "trainer" / "config.yaml")
    assert (config.orders, config.senses, config.falling) == (True, True, True)
    pinned = pin_level0(_checkpoint(tmp_path, config=config.model_copy(update={"hidden": 8})), examiner=_no_exams)
    assert pinned.record["check"] == "ok"
    # Launchers are in the mix that the owner chose, and level 1 fills their inputs.
    assert (len(config.launcher_mix), config.launcher_share) == (2, 0.25)
    assert pinned.switches.launcher


def test_a_checkpoint_without_the_order_input_is_refused(tmp_path: Path) -> None:
    spec = _checkpoint(tmp_path, config=CONFIG.model_copy(update={"orders": False}))
    with pytest.raises(Level0PinError, match=r"without orders.*retrain|retrain.*without orders|train the level-0"):
        pin_level0(spec, examiner=_no_exams)


MIX = {"launcher_mix": ("weapon_rpg7", "weapon_at4"), "launcher_share": 0.25}


def test_a_checkpoint_of_a_launcher_mix_is_kept_and_its_plug_fills_the_launcher_inputs(tmp_path: Path) -> None:
    pinned = pin_level0(_checkpoint(tmp_path, config=CONFIG.model_copy(update=MIX)), examiner=_no_exams)
    assert pinned.record["check"] == "ok"
    assert pinned.switches.launcher


@pytest.mark.parametrize(
    ("mix", "launcher_stage", "cache_share", "refused"),
    [
        (MIX, True, 0.25, False),
        ({}, True, 0.0, True),
        ({**MIX, "launcher_share": 0.0}, True, 0.0, True),
        ({}, False, 0.25, True),
        ({}, False, 0.0, False),
    ],
)
def test_a_run_that_may_order_a_launcher_shot_refuses_a_level0_without_launcher_episodes(
    tmp_path: Path, mix: dict[str, Any], launcher_stage: bool, cache_share: float, refused: bool
) -> None:
    config = CONFIG.model_copy(update=mix)
    pinned = pin_level0(_checkpoint(tmp_path, config=config), examiner=_no_exams)
    (tmp_path / "run" / "config.yaml").write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")
    level1, _ = settings_of({"stage": LEVEL1_FIRE.name, "heads": True, "kit_stats": True})
    features = level1.stage.features
    explosives = replace(features.explosives, launcher=launcher_stage)
    level1 = replace(level1, stage=replace(level1.stage, features=replace(features, explosives=explosives)))
    if refused:
        with pytest.raises(Level0PinError, match="not trained with launchers"):
            refuse_untrained_launcher(pinned, level1, cache_share)
    else:
        refuse_untrained_launcher(pinned, level1, cache_share)


@pytest.mark.parametrize("update", [{"ray_crouch": True}, {"ray_step": 48.0}, {"ray_refresh": 4}])
def test_a_checkpoint_with_a_ray_ring_of_other_settings_than_level1_casts_is_refused(
    tmp_path: Path, update: dict[str, Any]
) -> None:
    spec = _checkpoint(tmp_path, config=CONFIG.model_copy(update=update))
    with pytest.raises(Level0PinError, match=r"ray ring.*level 1 casts.*retrain"):
        pin_level0(spec, examiner=_no_exams)


def test_a_checkpoint_of_the_order_interface_before_the_ray_ring_fix_is_refused(tmp_path: Path) -> None:
    def old(document: dict[str, Any]) -> None:
        document["layout"]["order_interface"] = 4

    with pytest.raises(Level0PinError, match=r"order interface 4.*retrain|train the level-0"):
        pin_level0(_checkpoint(tmp_path, old), examiner=_no_exams)


def test_a_checkpoint_with_a_ray_ring_cast_before_the_hull_fix_is_refused_whatever_its_orders(tmp_path: Path) -> None:
    def old(document: dict[str, Any]) -> None:
        del document["layout"]["rays"]["cast"]

    with pytest.raises(Level0PinError, match=r"layout field `rays` differs"):
        pin_level0(_checkpoint(tmp_path, old), examiner=_no_exams)
    plain = fingerprint.level0_fingerprint(TrainConfig(orders=False))
    assert "cast" not in plain["layout"]["rays"]


def test_a_checkpoint_with_a_ray_ring_kept_by_view_is_refused(tmp_path: Path) -> None:
    def old(document: dict[str, Any]) -> None:
        document["layout"]["rays"]["cast"] = 2

    with pytest.raises(Level0PinError, match=r"layout field `rays` differs"):
        pin_level0(_checkpoint(tmp_path, old), examiner=_no_exams)


def test_the_pinned_switches_are_those_the_checkpoint_was_trained_with(tmp_path: Path) -> None:
    plain = pin_level0(_checkpoint(tmp_path / "a"), examiner=_no_exams)
    assert plain.switches == Level0Switches(weapon_lowering=True)
    wide = CONFIG.model_copy(update={"ladder_training": True, "weapon_lowering": False})
    pinned = pin_level0(_checkpoint(tmp_path / "b", config=wide), examiner=_no_exams)
    assert pinned.switches == Level0Switches(ladders=True)
    assert pin_level0(Level0Spec(), examiner=_no_exams).switches == Level0Switches()


def test_a_refused_run_records_the_refusal_in_run_json_and_still_raises(tmp_path: Path) -> None:
    from mapgen.sim.level1run import _check_level0  # noqa: PLC0415

    spec = _checkpoint(tmp_path / "ckpt", lambda d: d["layout"]["action_heads"].update(move=99))
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(Level0PinError, match="action_heads"):
        _check_level0(
            run, {"level0": {"path": str(spec.path), "sha256": spec.sha256}}, settings_of({"kit_stats": True})[0], 0.0
        )
    recorded = json.loads((run / "run.json").read_text())["level0"]
    assert (recorded["check"], recorded["fields"]) == ("retrain", ["action_heads"])
