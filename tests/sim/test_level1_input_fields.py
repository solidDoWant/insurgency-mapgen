"""What reaches level 1's network: every field that its bot knows, each on a scale of about -1 to 1."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.enemyevents import DEATH
from mapgen.sim.jaxdrops import GRENADE, ITEM
from mapgen.sim.level1env import LEARNER_TEAM, Level1Config, Level1Env, Observation
from mapgen.sim.level1heads import BUNDLE_KIND_INDEX, CHARGE_KIND_INDEX, THROW_KINDS, head_masks
from mapgen.sim.level1learned import UNITS, network_input
from mapgen.sim.settings import HealthNoise, PositionNoise
from mapgen.sim.skillknobs import TeamSkills
from mapgen.sim.teamchannels import CHANNELS
from tests.sim.items_by_hand import grenade_tables
from tests.sim.level1_mind import put, record
from tests.sim.test_level1_combat import _forget, _look
from tests.sim.test_level1env import _region_map, _tables
from tests.sim.test_live_grenades import _set_state, _stand

RESPAWN = next(s.stage for s in LEVEL1 if s.stage.features.respawns)
# Fields that only the host reads: clocks and area ids it decodes with, the place that turns the area columns into
# world points, the scripted skills' labels and what only the critic reads. A grenade row's kind is among them: the
# network reads the values of the explosive, not its name.
HOST_ONLY = {
    "time",
    "area",
    "goal_area",
    "area_ids",
    "area_offset",
    "cache_area",
    "gun_place",
    "skill_intent",
    "skill_aim_slot",
    "grenade_kind",
    "team_truth",
    "round_left",
}


def _env(**kw: Any) -> Level1Env:
    base = Level1Config(
        stage=RESPAWN, learners=2, opponents_count=2, rounds=2, episode_seconds=30.0, area_rows=6, heads=True
    )
    return Level1Env(_region_map(), replace(base, **kw), 3, explosive_tables=_tables())


@functools.cache
def _full() -> Level1Env:
    """Every input switch that one stage can have on."""
    fire = replace(RESPAWN.features.explosives, fire=True, c4=True)
    return _env(
        stage=replace(RESPAWN, features=replace(RESPAWN.features, explosives=fire)),
        level0_state=True,
        kit_stats=True,
        armour_classes=True,
        live_grenades=True,
        fire_rows=True,
        footsteps=True,
        team_counts=True,
        respawn_lives=True,
        team_critic=True,
        health_noise=HealthNoise(),
        position_noise=PositionNoise(),
    )


def _read(obs: Observation) -> list[np.ndarray[Any, Any]]:
    """All that the policy reads of `obs`: the flat input, the area rows and the masks of the heads."""
    return [np.asarray(x) for x in (network_input(obs), obs.area_features, obs.area_mask, *head_masks(obs).values())]


def _others(value: Any) -> list[Any]:
    """Other values of a field: a little more, and none (an age past its cap reads the same with a little more)."""
    x = jnp.asarray(value)
    if x.dtype == jnp.bool_:
        return [~x]
    return [x + jnp.asarray(1 if jnp.issubdtype(x.dtype, jnp.integer) else 0.25, x.dtype), jnp.zeros_like(x)]


def test_every_field_that_the_bot_knows_reaches_the_network_or_a_mask() -> None:
    obs = _full().observation()
    # A bot reads the place of a weapon cache only while one stands.
    obs = obs._replace(cache_stands=jnp.ones_like(obs.cache_stands))
    # And how far a charge or a bundle goes only while it has one, which no kit of this set-up holds.
    thrown = jnp.asarray([THROW_KINDS[CHARGE_KIND_INDEX], THROW_KINDS[BUNDLE_KIND_INDEX]])
    obs = obs._replace(explosives_held=jnp.asarray(obs.explosives_held).at[..., thrown].set(1))
    before = _read(obs)
    unread = set()
    for name in Observation._fields:
        value = getattr(obs, name)
        if value is None or name in HOST_ONLY:
            continue
        changed = [_read(obs._replace(**{name: other})) for other in _others(value)]
        if all(np.array_equal(a, b) for after in changed for a, b in zip(before, after, strict=True)):
            unread.add(name)
    assert unread == set()
    # Only what no stage of this set-up has is left out, so a new field cannot slip past this test.
    assert {n for n in Observation._fields if getattr(obs, n) is None} == {"player_slots", "stamina"}


def test_no_input_is_far_from_its_scale_over_random_rounds() -> None:
    env = _full()
    size = max(float(np.ptp(np.asarray([a.center for a in env.sim_map.areas]), axis=0).max()) / UNITS, 1.0)
    rng = np.random.default_rng(0)
    large: dict[str, float] = {}
    for k in range(120):
        if k % 15 == 10:
            _set_state(env, "health", {int(rng.integers(4)): 0.0})
            _set_state(env, "alive", {int(rng.integers(4)): False})
        env.step(None)
        obs = env.observation()
        inputs = np.asarray(network_input(obs))
        if np.abs(inputs).max() > 4.0 * size:
            column = int(np.abs(inputs).max(axis=(0, 1)).argmax())
            for name in Observation._fields:
                if getattr(obs, name) is not None and name not in HOST_ONLY:
                    none = np.asarray(network_input(obs._replace(**{name: jnp.zeros_like(getattr(obs, name))})))
                    if not np.array_equal(none[..., column], inputs[..., column]):
                        large[name] = float(np.abs(inputs[..., column]).max())
    assert np.asarray(env.batch.state["respawns"]).any()  # someone came back to life during the play
    assert large == {}


def test_a_teammate_that_came_back_to_life_at_a_callout_has_no_velocity() -> None:
    step = 400.0

    def velocity(*, back: bool) -> np.ndarray[Any, Any]:
        """What learner 0 reads of learner 1, which moved `step` units in the tick before the callout."""
        env = _env(team_skills=TeamSkills(map_period=0.0))
        places, lives = (np.asarray(env.batch.state[k]).copy() for k in ("positions", "respawns"))
        moved = places.copy()
        moved[:, 1, 0] += step
        call = round(CHANNELS.position_period / TICK)
        put(env, "past.tick", -1)
        put(env, "mates.last_call", 0)
        record(env, call - 1)
        record(env, call, positions=moved, respawns=lives + back)
        env.batch.tick = call + round(CHANNELS.position_delay / TICK)
        record(env, env.batch.tick, positions=moved, respawns=lives + back)
        return np.asarray(env.observation().ally_velocity)[:, 0, 1]

    assert np.allclose(velocity(back=False), (step / TICK, 0.0, 0.0), rtol=1e-3)
    assert (velocity(back=True) == 0.0).all()


def test_a_bot_that_came_back_to_life_does_not_read_the_way_to_its_spawn_as_speed() -> None:
    env = _env(level0_state=True)
    centers = np.asarray([a.center for a in env.sim_map.areas], np.float32)
    env.step(None)
    start = env.start_step(None, None)
    far = np.asarray(env.batch.state["positions"]).copy()
    far[:, 0] = centers[-1] + 2000.0
    env.batch.state["positions"] = far
    env.batch.state["respawns"] = np.asarray(env.batch.state["respawns"]) + np.eye(4, dtype=np.int32)[0]
    env.end_step(start, LEARNER_TEAM, np.zeros((2, 4, 4), bool))
    assert (np.asarray(env.observation().own_speed)[:, 0] == 0.0).all()


def test_an_enemy_seen_to_die_reads_unlike_one_that_left_sight() -> None:
    env = _env()
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    _forget(env)
    _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=int(env.batch.tick))
    left = np.asarray(network_input(env.observation()))[:, 0]
    put(env, f"event.{LEARNER_TEAM}.at", int(env.batch.tick), (slice(None), 0, 0, DEATH))
    died = np.asarray(network_input(env.observation()))[:, 0]
    assert not np.array_equal(left, died)


@pytest.mark.parametrize("item_area_seen", [True, False])
def test_an_item_is_in_sight_only_while_the_bot_sees_it(item_area_seen: bool) -> None:
    env = _env()
    # Walls between all areas: a bot sees only what lies in its own.
    assert env._explosives is not None
    tables = grenade_tables(env._explosives)
    tables["sight"] = np.zeros_like(tables["sight"])
    viewer, hidden = 0, 1
    own = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    centers = np.asarray([a.center for a in env.sim_map.areas], np.float32)

    def lie(area: int) -> None:
        for field, value in (("kind", GRENADE), ("area", area), ("pos", centers[area])):
            leaf = np.asarray(own[ITEM + field]).copy()
            leaf[:, 0] = value
            own[ITEM + field] = leaf

    _stand(env, 0, centers[viewer], 0.0, viewer)
    lie(viewer)
    env._feed_items(env._world_items())
    obs = env.observation()
    assert (np.asarray(obs.item_known)[:, 0, 0] == 1.0).all()
    assert (np.asarray(obs.item_in_sight)[:, 0, 0] == 1.0).all()
    # One tick later the item lies where it was, or behind a wall.
    env.batch.tick += 1
    lie(viewer if item_area_seen else hidden)
    env._feed_items(env._world_items())
    obs = env.observation()
    assert (np.asarray(obs.item_known)[:, 0, 0] == 1.0).all()
    assert (np.asarray(obs.item_in_sight)[:, 0, 0] == float(item_area_seen)).all()
