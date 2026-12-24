"""The level-1 environment: goals on a region of a map, played by skills and level 0."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.jaxmotor import IntentArrays, idle_intents
from mapgen.sim.jaxskills import MOVE_TO
from mapgen.sim.level0env import MIN_START_SEPARATION
from mapgen.sim.level0hook import Level0Input, frozen_level0, scripted_level0
from mapgen.sim.level0order import Order, order_from_intents
from mapgen.sim.level1env import (
    LEARNER_TEAM,
    OPPONENT_TEAM,
    Action,
    Level1Config,
    Level1Env,
    Level1EnvError,
    Level1Episode,
    Observation,
    no_action,
    sample_episode,
)
from mapgen.sim.map import SimMap
from mapgen.sim.regionmap import region_sim_map
from mapgen.sim.regions import Region
from mapgen.sim.screen import load_sim_map
from mapgen.sim.settings import HABITS
from tests.sim.support import load_world

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"


@functools.cache
def _source() -> SimMap:
    return load_sim_map(BSP)


@functools.cache
def _tables() -> ExplosiveTables:
    return explosives.build_tables(_source(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _region_map() -> SimMap:
    ids = tuple(a.id for a in _source().areas)
    n = len(ids)
    region = Region("fixture", ids[0], ids, np.zeros((n, 3), np.float32), ((),) * n, np.eye(n, dtype=np.bool_))
    return region_sim_map(_source(), region)


@functools.cache
def _region_world() -> SimMap:
    """`_region_map` with its hull field, for training and the exams, which refuse a map without."""
    return replace(_region_map(), hull_field=load_world(BSP).hull_field)


def _config(index: int, **kw: Any) -> Level1Config:
    # The tests of the stages' own behaviour play without orders; the contract tests ask for it.
    kw.setdefault("contract", False)
    return Level1Config(stage=LEVEL1[index].stage, learners=2, opponents_count=2, rounds=2, episode_seconds=3.0, **kw)


def _no_habits(config: Level1Config, seed: int) -> Level1Episode:
    """The episode of `seed` with every habit (`mapgen.sim.habits`) at 1: each rule plays as the settings say."""
    episode = sample_episode(config, seed, config.learners + config.opponents_count)
    return replace(episode, knobs=tuple(replace(k, **dict.fromkeys(HABITS, 1.0)) for k in episode.knobs))


def _env(index: int = 0, seed: int = 3, **kw: Any) -> Level1Env:
    return Level1Env(_region_map(), _config(index, **kw), seed, explosive_tables=_tables())


def _goto(env: Level1Env, area: int) -> Action:
    base = no_action(env.learners)
    rounds = env.config.rounds
    kind = jnp.full((rounds, env.learners), MOVE_TO, jnp.int32)
    return Action(
        kind,
        jnp.full((rounds, env.learners), area, jnp.int32),
        jnp.broadcast_to(base.point, (rounds, *base.point.shape)),
        jnp.broadcast_to(base.waypoints, (rounds, *base.waypoints.shape)),
    )


def _run(index: int, seed: int = 3) -> bytes:
    env = _env(index, seed)
    target = max(a.id for a in env.sim_map.areas)
    env.play(lambda obs: _goto(env, target), seconds=1.0)
    obs = env.observation()
    return b"".join(np.asarray(leaf).tobytes() for leaf in (*obs, env.batch.positions))


# The stages whose goals are areas. The one with a weapon cache plays only a map that has one
# (`mapgen.sim.level1cache.cache_round`).
AREA_STAGES = [i for i, s in enumerate(LEVEL1) if s.stage.features.objectives == "none"]


@pytest.mark.parametrize("index", AREA_STAGES)
def test_a_short_run_of_each_stage_gives_the_same_bytes_twice(index: int) -> None:
    assert _run(index) == _run(index)


def test_another_seed_gives_other_spawns() -> None:
    assert _run(0, 3) != _run(0, 4)


def test_a_stage_without_teammates_has_one_bot_each() -> None:
    env = _env(0)
    assert env.learners == 1
    assert list(env.batch.team) == [LEARNER_TEAM, OPPONENT_TEAM]
    assert _env(1).learners == 2


def test_the_learners_walk_to_a_goal_area_and_the_opponents_stand() -> None:
    env = _env(1)
    standing = np.asarray(env.batch.positions)[:, 2:].copy()
    target = max(a.id for a in env.sim_map.areas)
    start = np.asarray(env.batch.positions)[:, :2].copy()
    env.play(lambda obs: _goto(env, target), seconds=2.0)
    moved = np.linalg.norm(np.asarray(env.batch.positions)[:, :2] - start, axis=-1)
    assert (moved > 1.0).any()
    assert np.allclose(np.asarray(env.batch.positions)[:, 2:], standing)
    assert env.time == pytest.approx(2.0, abs=0.11)


def test_one_step_is_one_decision_step() -> None:
    env = _env(1)
    env.step(no_action_batch(env))
    assert env.time == pytest.approx(0.1, abs=0.02)


def no_action_batch(env: Level1Env) -> Action:
    base = no_action(env.learners)
    return Action(*(jnp.broadcast_to(x, (env.config.rounds, *x.shape)) for x in base if x is not None))


def test_a_bad_action_shape_is_refused() -> None:
    env = _env(1)
    with pytest.raises(Level1EnvError, match=r"action\.kind"):
        env.step(no_action(env.learners))


def test_the_observation_names_the_standing_goal() -> None:
    env = _env(1)
    area = env.sim_map.areas[0].id
    env.step(_goto(env, area))
    obs: Observation = env.observation()
    assert (np.asarray(obs.goal_kind) == MOVE_TO).all()
    assert (np.asarray(obs.goal_area) == area).all()
    assert np.asarray(obs.alive).all()
    assert np.asarray(obs.position).shape == (2, 2, 3)


def test_a_stage_with_explosives_needs_the_tables() -> None:
    with pytest.raises(Level1EnvError, match="explosive tables"):
        Level1Env(_region_map(), _config(0), 1)


def test_an_empty_team_is_refused() -> None:
    with pytest.raises(Level1EnvError):
        replace(_config(0), learners=0)


def _toy_level0(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    out, carry = scripted_level0(None, carry, own, order)
    return out._replace(aim_at=out.aim_at * params["scale"]), carry


def test_the_gradient_through_a_frozen_level0_is_zero() -> None:
    params = {"scale": jnp.float32(2.0)}
    intents = idle_intents(3)._replace(aim_at=jnp.asarray([1, 2, 3], jnp.int32))
    orders = jax.vmap(
        lambda i: order_from_intents(
            i, primitive_hold=0.0, has_pickup=False, pickup_point=jnp.zeros(3), pickup_status=0
        )
    )(intents)
    own = jax.vmap(
        lambda p: Level0Input(
            p, jnp.zeros(2), jnp.zeros(3), False, 0.0, False, True, jnp.zeros((0, 3)), 0.0, 0.0, False, jnp.zeros(3)
        )
    )(jnp.zeros((3, 3)))

    def loss(p: Any, freeze: bool) -> jax.Array:
        fn = frozen_level0(_toy_level0, p) if freeze else functools.partial(_toy_level0, p)
        out, _ = jax.vmap(fn, in_axes=(None, 0, 0))((), own, orders)
        return jnp.sum(out.aim_at)

    assert float(jax.grad(loss)(params, False)["scale"]) == 6.0
    assert float(jax.grad(loss)(params, True)["scale"]) == 0.0


def test_opponents_of_the_goals_kind_walk_to_the_goals_they_are_given() -> None:
    env = _env(0, opponents="goals")
    target = max(a.id for a in env.sim_map.areas)
    for _ in range(25):
        env.step(None, _goto(env, target))
    assert (np.asarray(env.observation(OPPONENT_TEAM).goal_area) == target).all()
    with pytest.raises(Level1EnvError, match="goals"):
        _env(0).set_action(_goto(env, target), OPPONENT_TEAM)


@pytest.mark.parametrize("seed", range(12))
def test_bots_start_apart_from_each_other(seed: int) -> None:
    env = _env(0, seed)
    start = np.asarray(env.batch.state["positions"])
    for episode in start:
        apart = np.linalg.norm(episode[:, None] - episode[None], axis=-1) + np.eye(len(episode)) * 1e9
        assert apart.min() >= MIN_START_SEPARATION


# A second gun with theater damage and penetration rows. The class-kit pistols have no penetration power in the theater
# values, so a level-1 second gun of theirs is refused; the switch tests play this gun as every bot's secondary instead.
STAND_IN_SECONDARY = "weapon_mp5"


def stand_in_secondary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every class kit names `STAND_IN_SECONDARY` as its secondary."""
    for where in ("mapgen.sim.kits.secondary_of", "mapgen.sim.level1env.secondary_of"):
        monkeypatch.setattr(where, lambda weapon, doc=None: STAND_IN_SECONDARY)


def _gun_state(env: Level1Env) -> dict[str, np.ndarray[Any, Any]]:
    own = next(s for s in env.batch.hook_state if "gun_kit" in s)
    return {k.removeprefix("gun_"): np.asarray(v) for k, v in own.items() if k.startswith("gun_")}


def test_a_bot_with_a_class_kit_secondary_can_switch_to_it_in_the_level_one_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stand_in_secondary(monkeypatch)
    env = _env(1, secondary_gun=True, heads=True)
    target = max(a.id for a in env.sim_map.areas)
    before = _gun_state(env)
    # Every learner and opponent carries a second gun.
    assert ((before["list_kit"] >= 0).sum(axis=-1) == 2).all()
    rounds = env.config.rounds
    orders = jax.tree.map(lambda x: jnp.broadcast_to(x, (rounds, *x.shape)), no_action(env.learners, heads=True).orders)
    asked = np.full((rounds, env.learners), -1, np.int32)
    asked[:, 0] = 1
    env.step(
        _goto(env, target)._replace(
            orders=orders._replace(active=jnp.ones(asked.shape, bool), switch_to=jnp.asarray(asked))
        )
    )
    after = _gun_state(env)
    first = np.flatnonzero(env.batch.team == LEARNER_TEAM)[0]
    assert (after["kit"][:, first] == before["list_kit"][:, first, 1]).all()
    assert (after["list_kit"][:, first, 0] == before["kit"][:, first]).all()


@pytest.mark.parametrize("stage", [1, 2], ids=["no_bot_team", "bot_team"])
def test_both_sides_of_a_region_round_can_fire_from_the_first_tick(stage: int) -> None:
    """A region round starts in the middle of a life: nobody has just spawned, the bot team neither. The stage with
    respawns names the team that attacks, so the other one is the bot team there."""
    env = _env(stage, combat=True)
    assert (env.batch.sim_map.attacking_team is None) == (stage == 1)
    env.batch.step()
    own = next(own for own in env.batch.hook_state if "gun_racked" in own)
    assert np.asarray(own["gun_racked"]).all()
    assert not np.asarray(env.batch.state["racking"]).any()
    # No gun is still being drawn.
    assert not np.asarray(own["gun_wait"]).any()


def test_the_second_gun_is_off_by_default_and_needs_combat() -> None:
    assert all("gun_list_kit" not in s for s in _env(1).batch.hook_state)
    with pytest.raises(Level1EnvError, match="second gun"):
        _config(1, secondary_gun=True, combat=False)


def test_a_second_gun_without_theater_damage_rows_is_refused_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mapgen.sim.level1env.secondary_of", lambda weapon, doc=None: "weapon_none_such")
    with pytest.raises(Level1EnvError, match="penetration rows of weapon_none_such"):
        _env(1, secondary_gun=True)
    stand_in_secondary(monkeypatch)
    assert any("gun_list_kit" in s for s in _env(1, secondary_gun=True).batch.hook_state)
