"""A level-1 config file turns on what the bots perceive, and a level-2 pin of its checkpoint plays the same."""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.cli import main
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import fingerprint, level1run, level2pin
from mapgen.sim.jaxbatch import device_tree
from mapgen.sim.level1env import (
    LEARNER_TEAM,
    OPPONENT_TEAM,
    Level1Config,
    Level1Env,
)
from mapgen.sim.level1pin import Level0Spec
from mapgen.sim.perceptionsettings import read_perception
from mapgen.sim.regions import RegionSource
from mapgen.sim.settings import Concealment, Darkness, Glare, HealthNoise, PositionNoise
from mapgen.sim.skillknobs import TeamSkills
from mapgen.sim.trainer import TrainerError, read_config
from tests.sim.test_level1_combat import _forget, _look
from tests.sim.test_level1env import _region_map, _source, _tables
from tests.sim.test_level2pin import _level1_params
from tests.sim.test_live_grenades import _offset, _set_state, _stand

pytestmark = pytest.mark.xdist_group("heavy-sim-files")

BASE: dict[str, Any] = {
    "stage": "level1-2-many-v-many",
    "learners": 2,
    "opponents_count": 2,
    "rounds": 3,
    "episode_seconds": 20.0,
    "kit_stats": True,
}
# Away from every wall and every other bot; the area index decides what is in sight, not the place.
SPOT = np.asarray([10000.0, 0.0, 0.0])
EXACT = {"near": 0.0, "per_range": 0.0, "fire_time": 0.0, "per_second_unseen": 0.0}


def _written(folder: Path, level1: dict[str, Any], **extra: Any) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.yaml"
    document = {"curriculum": "level1", "region_files": str(folder), "level1": level1, **extra}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _loaded(folder: Path, settings: dict[str, Any]) -> Level1Config:
    """The environment settings of a config file, read as `mapgen sim train` reads them."""
    config, _ = level1run.settings_of(read_config(_written(folder, {**BASE, **settings})).level1)
    return config


def _pinned(folder: Path, config: Level1Config) -> Level1Config:
    """`config` as a level-2 pin restores it from the fingerprint file of a level-1 checkpoint. The pin keeps the
    stage and the team sizes of no run, so those are the ones of `config`."""
    checkpoint = folder / "level1-00001.msgpack"
    fingerprint.write_sidecar(checkpoint, fingerprint.level1_fingerprint(config))
    stored = fingerprint.read_sidecar(checkpoint)
    assert stored is not None
    assert fingerprint.compare(stored, level2pin._current_level1(stored)).action == "ok"
    restored = level2pin._level1_config(stored)
    return _in_play(restored, live_grenades=config.live_grenades)


def _in_play(config: Level1Config, **switches: Any) -> Level1Config:
    base, _ = level1run.settings_of(BASE)
    names = ("stage", "learners", "opponents_count", "rounds", "episode_seconds")
    return replace(config, **{n: getattr(base, n) for n in names}, **switches)


def _env(config: Level1Config) -> Level1Env:
    """The env on a map in full light, by the default of `Darkness`."""
    base = _region_map()
    lit = replace(base, areas=tuple(replace(a, light=1000.0) for a in base.areas))
    return Level1Env(lit, config, 5, explosive_tables=_tables())


def _shot_from_behind(config: Level1Config) -> tuple[Level1Env, np.ndarray[Any, Any]]:
    """The env after an enemy's rounds hit learner 0 in the back, and the rounds where they did."""
    env = _env(replace(config, opponents="shooting", rounds=24))
    shooter, bystander = (int(a) for a in np.flatnonzero(env.batch.team == OPPONENT_TEAM))
    # Two areas that see each other: the learner in the first looks along +x, away from the second.
    learner_at, shooter_at = (np.asarray(env.sim_map.areas[k].center) for k in (0, 4))
    assert shooter_at[0] < learner_at[0] - 10 * abs(shooter_at[1] - learner_at[1])
    _set_state(env, "alive", {1: False, bystander: False})
    _set_state(env, "health", {0: 1e6})  # it outlives the hit: a dead bot reads no mark
    health = np.asarray(env.batch.state["health"])[:, 0].copy()
    for _ in range(100):
        _stand(env, 0, learner_at, 0.0, 0)
        _stand(env, shooter, shooter_at, 0.0, 4)
        _set_state(env, "health", {shooter: 1e6})  # it outlives the learner's own fire
        env.batch.step()
        hit = np.asarray(env.batch.state["health"])[:, 0] < health
        if hit.any():
            _stand(env, 0, learner_at, 0.0, 0)
            env.observation()
            env.batch.step()
            return env, hit
    raise AssertionError("no round hit the learner")


def _feels_the_flash(config: Level1Config) -> bool:
    """Whether learner 0 reads how long ago it was hit."""
    env, hit = _shot_from_behind(config)
    return bool((np.asarray(env.observation().health_age)[hit, 0] > 0.0).any())


def test_a_gunfire_hit_shows_its_mark_with_the_default_settings() -> None:
    env, hit = _shot_from_behind(level1run.settings_of(BASE)[0])
    # The mark is the middle of the quarter of the view that the shooter is in, so it points at most half a quarter
    # past the shooter, however the learner has turned since the first hit.
    mark = np.asarray(env.observation().hit_direction)[hit, 0]
    state = np.asarray(env.batch.state["positions"])
    shooter = int(np.flatnonzero(env.batch.team == OPPONENT_TEAM)[0])
    way = (state[:, shooter] - state[:, 0])[hit, :2]
    way = way / np.linalg.norm(way, axis=-1, keepdims=True)
    assert np.allclose(np.linalg.norm(mark, axis=-1), 1.0)
    assert ((mark * way).sum(axis=-1) >= np.cos(np.radians(45.0)) - 1e-6).all()


def _enemy_error(config: Level1Config) -> float:
    """How far from its true place learner 0 reads an enemy that it sees now, at most over the rounds."""
    env = _env(config)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    _forget(env)
    _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=env.batch.tick)
    obs = env.observation()
    assert np.asarray(obs.enemy_known)[:, 0, 0].all()
    exact = np.array([10.0, 20.0, 30.0]) - np.asarray(obs.position)[:, 0]
    return float(np.abs(np.asarray(obs.enemy_position)[:, 0, 0] - exact).max())


def _sees_beside(config: Level1Config, *, smoke: bool = False) -> bool:
    """Whether learner 0 sees an enemy 60 units ahead in any round, beside another enemy that looks at the learner. It
    asks the batch's own sight, which the memory, the gun and the observation read. With `smoke` a cloud covers the
    enemy."""
    env = _env(config)
    seen, bearer = (int(a) for a in np.flatnonzero(env.batch.team != LEARNER_TEAM))
    _stand(env, 0, SPOT, 0.0, 0)
    for enemy in (seen, bearer):
        _stand(env, enemy, _offset(SPOT, 60.0), 180.0, 0)
    _set_state(env, "alive", {bearer: True, seen: True, 0: True})
    _set_state(env, "look_yaw", {0: 0.0, seen: 180.0, bearer: 180.0})
    env.batch.state["low_light_strength"] = np.ones(len(env.batch.keys), np.float32)
    if smoke:
        center, until = np.asarray(env.batch.state["smoke_center"]).copy(), env.batch.state["smoke_until"]
        center[:, 0] = _offset(SPOT, 60.0)
        until = np.asarray(until).copy()
        until[:, 0] = env.batch.tick + 100
        env.batch.state["smoke_center"], env.batch.state["smoke_until"] = center, until
    see = jax.vmap(env.batch.pair_sight, in_axes=(0, None))
    return bool(np.asarray(see(device_tree(dict(env.batch.state)), jnp.int32(env.batch.tick)))[:, 0, seen].any())


def _hears_a_reload(config: Level1Config) -> bool:
    """Whether learner 0 hears an enemy 400 units behind it that starts a reload."""
    env = _env(config)
    speaker = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    _stand(env, speaker, SPOT, 0.0, 0)
    _stand(env, 0, _offset(SPOT, 400.0), 0.0, 0)
    _set_state(env, "reloading", {speaker: True})
    env._record()
    return bool(np.asarray(env.observation().grenade_heard_known)[:, 0].any())


def _hears_of_a_sighting(config: Level1Config) -> bool:
    """Whether learner 0 is ever told that learner 1 sees an enemy, which it does on every other tick. Each of those
    short sightings may be called out or not, so many of them are played."""
    env = _env(config)

    def sighted(last_seen: np.ndarray[Any, Any], team: np.ndarray[Any, Any], tick: int) -> np.ndarray[Any, Any]:
        sees = np.zeros(last_seen.shape[:2], bool)
        sees[:, 1] = tick % 2 == 0
        return sees

    env._sighted = sighted  # type: ignore[method-assign]
    for _ in range(60):
        env.step(None)
        if np.asarray(env.observation().ally_sees_enemy)[:, 0, 1].any():
            return True
    return False


# No area of the map is as bright as this full light, so everything is in the dark.
DARK = {"position_noise": EXACT, "low_light": {"per_dark": 0.0, "miss_dark": 1.0, "full_light": 1e9}}
SMOKED = {"position_noise": {**EXACT, "concealment": {"per_depth": 0.0, "miss_per_depth": 1.0}}}
DAZZLED = {"position_noise": {**EXACT, "glare": {"range": 1e9, "lit": [3]}}}

# The settings of the file, what to read in play, the reading without them and the reading with them.
EFFECTS: dict[str, tuple[dict[str, Any], Callable[[Level1Config], Any], Any, Any]] = {
    "health_noise": ({"health_noise": None}, _feels_the_flash, True, False),
    "position_noise": ({"position_noise": {"near": 50.0}}, lambda c: _enemy_error(c) > 5.0, False, True),
    "concealment": (SMOKED, functools.partial(_sees_beside, smoke=True), True, False),
    "darkness": (DARK, _sees_beside, True, False),
    "glare": (DAZZLED, _sees_beside, True, False),
    "voice_lines": ({"voice_lines": True}, _hears_a_reload, False, True),
    "team_skills": ({"team_skills": {"callout_chance": 0.0}}, _hears_of_a_sighting, True, False),
}


@pytest.mark.parametrize("name", sorted(EFFECTS))
def test_a_setting_of_the_config_file_plays_and_plays_the_same_from_a_level2_pin(name: str, tmp_path: Path) -> None:
    settings, reading, without, with_it = EFFECTS[name]
    switches: dict[str, Any] = {"live_grenades": True} if name == "voice_lines" else {}
    assert reading(_loaded(tmp_path / "off", switches)) == without
    config = _loaded(tmp_path / "on", {**switches, **settings})
    assert reading(config) == with_it
    assert reading(_pinned(tmp_path, config)) == with_it


FULL: dict[str, Any] = {
    "health_noise": {"flash": 0.25, "mark": 2.0},
    "position_noise": {
        "near": 7.0,
        "concealment": {"per_depth": 0.75, "foliage": [[1.0, 2.0, 3.0, 40.0, 0.5]]},
        "glare": {"range": 250.0, "lit": [0, 1]},
    },
    "low_light": {"full_light": 150.0},
    "team_skills": {"mark_noise": 33.0, "callout_chance": 0.25, "callout_delay": 2.0, "callout_jitter": 1.0},
    "voice_lines": True,
}


def test_a_training_run_saves_the_settings_and_its_checkpoint_is_pinned_with_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    sources = {"fixture_checkpoint": RegionSource(_source(), mesh)}
    monkeypatch.setattr(level1run, "shared_sources", lambda *_a, **_k: sources)
    small = {"rounds": 2, "episode_seconds": 1.0, "area_rows": 6, "kit_stats": True, "live_grenades": True}
    trainer = {"seed": 5, "iterations": 1, "episodes_per_iteration": 2, "checkpoint_every": 1}
    config = _written(tmp_path, {**small, **trainer, **FULL}, region_count=1)
    assert main(["sim", "train", "--config", str(config)]) == 0

    checkpoint = tmp_path / "checkpoints" / "level1-00001.msgpack"
    stored = fingerprint.read_sidecar(checkpoint)
    assert stored is not None
    restored = level2pin._level1_config(stored)
    assert restored.health_noise == HealthNoise(flash=0.25, mark=2.0)
    assert restored.position_noise == PositionNoise(
        near=7.0,
        concealment=Concealment(per_depth=0.75, foliage=((1.0, 2.0, 3.0, 40.0, 0.5),)),
        glare=Glare(range=250.0, lit=(0, 1)),
    )
    assert restored.low_light == Darkness(full_light=150.0)
    assert restored.team_skills == TeamSkills(33.0, 0.25, 2.0, 1.0)
    assert restored.voice_lines is True


def test_darkness_in_its_old_place_is_read_as_low_light() -> None:
    dark = Darkness(full_light=150.0)
    old = read_perception({"position_noise": {"near": 7.0, "darkness": {"full_light": 150.0}}})
    assert old == {"position_noise": PositionNoise(near=7.0), "low_light": dark}
    # Null there was the default: it does not turn low light off. Null in the new place does.
    assert "low_light" not in read_perception({"position_noise": {"darkness": None}})
    assert read_perception({"low_light": None}) == {"low_light": None}


def test_two_runs_that_differ_in_one_value_have_different_fingerprints() -> None:
    def written(**changed: Any) -> fingerprint.Fingerprint:
        settings = json.loads(json.dumps(FULL))
        for path, value in changed.items():
            *parents, last = path.split("__")
            functools.reduce(lambda at, k: at[k], parents, settings)[last] = value
        config, _ = level1run.settings_of({**BASE, **settings})
        return fingerprint.level1_fingerprint(config)

    assert fingerprint.compare(written(), written()).action == "ok"
    for changed in (
        {"health_noise__mark": 3.0},
        {"position_noise__near": 8.0},
        {"position_noise__concealment__per_depth": 0.5},
        {"low_light__full_light": 200.0},
        {"position_noise__glare__lit": [2]},
        {"team_skills__mark_noise": 34.0},
        {"voice_lines": False},
    ):
        assert fingerprint.compare(written(), written(**changed)) == fingerprint.Verdict("reexamine", ("perception",))


def test_a_checkpoint_without_the_recorded_settings_runs_its_exams_before_a_level2_run(tmp_path: Path) -> None:
    document = fingerprint.level1_fingerprint(Level1Config(position_noise=PositionNoise()), None, _level1_params())
    del document["models"]["perception"]
    checkpoint = tmp_path / "level1-00001.msgpack"
    checkpoint.write_bytes(b"\x80")
    fingerprint.write_sidecar(checkpoint, document)
    spec = Level0Spec(checkpoint, hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    record = level2pin.pin_level1(spec, examiner=lambda _path: [])
    assert (record["check"], record["models_changed"]) == ("reexamined", ["perception"])


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"position_noise": {"nera": 1.0}}, r"unknown keys for position_noise: nera"),
        ({"position_noise": {"glare": {"cone": 1.0}}}, r"unknown keys for position_noise\.glare: cone"),
        ({"low_light": True}, r"low_light must be a mapping"),
        ({"position_noise": {"glare": {"lit": [4]}}}, r"glare\.lit must hold bot numbers from 0 to 3, not \[4\]"),
        ({"position_noise": {"glare": {"lit": 5}}}, r"position_noise\.glare\.lit must be a list, not 5"),
        ({"position_noise": {"glare": {"lit": None}}}, r"position_noise\.glare\.lit must be a list, not None"),
        ({"position_noise": {"glare": {"lit": {0: 1}}}}, r"position_noise\.glare\.lit must be a list, not \{0: 1\}"),
        ({"position_noise": {"concealment": {"foliage": {}}}}, r"position_noise\.concealment\.foliage must be a list"),
        ({"position_noise": {"near": "far"}}, r"position_noise: a value has the wrong type"),
        ({"health_noise": {"mark": 0.0}}, r"health_noise: mark must be a finite number above 0"),
        ({"health_noise": True}, r"health_noise must be a mapping"),
        ({"team_skills": None}, r"team_skills must be a mapping"),
        ({"voice_lines": {}}, r"voice_lines must be true or false"),
    ],
)
def test_a_wrong_setting_is_refused_with_its_name(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(TrainerError, match=message):
        level1run.settings_of({**BASE, **settings})


def test_the_last_bot_may_carry_the_lit_flashlight() -> None:
    config, _ = level1run.settings_of({**BASE, "position_noise": {"glare": {"lit": [3]}}})
    assert config.position_noise == PositionNoise(glare=Glare(lit=(3,)))


def test_a_lit_flashlight_of_a_bot_that_an_exam_does_not_seat_hides_nobody() -> None:
    config, _ = level1run.settings_of({**BASE, **DAZZLED})
    assert config.position_noise is not None
    beyond = replace(config, position_noise=replace(config.position_noise, glare=Glare(range=1e9, lit=(4,))))
    assert _sees_beside(beyond)


def test_a_noise_set_to_null_stays_off() -> None:
    config, _ = level1run.settings_of({**BASE, "position_noise": None, "health_noise": None})
    assert config.position_noise is None
    assert config.health_noise is None
