"""The memory of level 1 on the device against the NumPy one of `Level1Env`, on random worlds."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import level1memory as memory
from mapgen.sim.level1env import Level1Env
from mapgen.sim.settings import PositionNoise
from mapgen.sim.skillknobs import TeamSkills
from tests.sim.test_level1_mates import _env

ROUNDS = 2  # as `_env` plays
SKILLS = TeamSkills(
    callout_chance=0.7,
    callout_delay=0.5,
    callout_jitter=0.3,
    mark_noise=80.0,
    mark_chance=0.8,
    map_period=2.0,
    map_look=0.4,
)


def _shake(env: Level1Env, rng: np.random.Generator) -> dict[str, Any]:
    """The next tick of `env`, with a random world: many live, most sightings go on for some ticks."""
    batch, state = env.batch, env.batch.state
    batch.tick += 1
    flat = np.asarray(state["alive"]).shape
    own = batch.hook_state[batch.hooks.index(env._memory)]
    before = np.asarray(own["last_tick"]) == batch.tick - 1
    sees = np.where(rng.random(before.shape) < 0.8, before, rng.random(before.shape) < 0.1)
    own["last_tick"] = np.where(sees, batch.tick, own["last_tick"]).astype(np.asarray(own["last_tick"]).dtype)
    state["alive"] = rng.random(flat) < 0.9
    state["positions"] = np.asarray(state["positions"] + rng.normal(0.0, 30.0, (*flat, 3)), np.float32)
    state["respawns"] = state["respawns"] + (rng.random(flat) < 0.03)
    env.death_counts += rng.random(flat) < 0.03
    return {
        "alive": state["alive"].copy(),
        "positions": state["positions"].copy(),
        "respawns": state["respawns"].copy(),
        "deaths": env.death_counts.copy(),
        "sees": np.asarray(own["last_tick"]) == batch.tick,
        "sees_mate": rng.random(before.shape) < 0.3,
        "held": np.asarray(env._guns_in_hand()),
        "sees_grenade": np.zeros(flat, bool),
    }


def _kept(env: Level1Env) -> dict[str, Any]:
    """What `env` remembers, by the names of the device memory; the ring of looks as it is."""
    mates, glances, last = env._mates, env._glances, env._history[-1]
    return {
        "call.due": np.moveaxis(env._callouts, 0, 1),
        "call.look": np.moveaxis(env._called_look, 0, 1),
        "call.error": np.moveaxis(env._called_error, 0, 1),
        "told.tick": env._told_tick,
        "told.position": env._told_position,
        "mark.tick": env._marked_tick,
        "mark.position": env._marked_position,
        "mark.due": env._mark_due,
        "mark.last": env._last_mark,
        "mark.of": env._last_marked,
        "mates.place": mates.place,
        "mates.velocity": mates.velocity,
        "mates.error": mates.error,
        "mates.tick": mates.tick,
        "mates.in_sight": mates.in_sight,
        "mates.next_look": mates._next_look,
        "mates.looking": mates._looking,
        "glance.in_sight": glances.in_sight,
        "glance.held": glances.held,
        "glance.armour": glances.armour_shift,
        "glance.weapon": glances.weapon_shift,
        "last.sees": last.sees,
        "last.call": np.moveaxis(last.call, 0, 1),
    }


@pytest.mark.parametrize("noise", [None, PositionNoise()])
def test_the_memory_on_the_device_is_the_one_of_the_host(noise: PositionNoise | None) -> None:
    env = _env(1, team_skills=SKILLS, position_noise=noise)
    env.batch.one_program = False
    rng = np.random.default_rng(5)
    team, agents = np.asarray(env.batch.team), len(env.batch.team)
    rules = memory.Rules(team, env._mates.on_map, SKILLS, noise, env.config.armour_misread, env.config.weapon_misread)
    record = jax.jit(
        jax.vmap(
            lambda m, w, d, *at: memory.record(rules, m, w, d, tick=at[0], arrives=at[1], arrives_of=at[2]),
            (0, 0, 0, None, None, None),
        )
    )
    # The host has seen the first world when it was built: the device begins with the same.
    mine = memory.setup(ROUNDS, agents, skills=SKILLS, seed=env.seed, step=1)
    first = env._history[0]
    for name in ("tick", "alive", "positions", "sees", "deaths", "respawns"):
        mine[f"past.{name}"][:, 0] = getattr(first, name)
    mine["past.call"][:, 0] = np.moveaxis(first.call, 0, 1)
    changed: set[str] = set()
    for name, value in _kept(env).items():
        if name in mine:
            mine[name] = np.asarray(value, mine[name].dtype)
    types = {k: (v.shape, v.dtype) for k, v in mine.items()}
    for _ in range(90):
        world = _shake(env, rng)
        env._record(world["sees_mate"])
        tick, before = int(env.batch.tick), mine
        call = memory.arriving_call(tick)
        draws = memory.host_draws(env.seed, tick, ROUNDS, agents)
        mine = record(mine, memory.World(**world), draws, tick, call, memory.call_tick(call))
        assert {k: (v.shape, v.dtype) for k, v in mine.items()} == types
        newest = memory.snapshot(jax.tree.map(lambda x: x[0], mine), tick)
        got = {**mine, "last.sees": newest["sees"][None], "last.call": newest["call"][None]}
        for name, value in _kept(env).items():
            have, want = np.asarray(got[name]), value[:1] if name.startswith("last.") else value
            if have.dtype.kind == "f":
                assert np.allclose(have, want, atol=0.02, rtol=1e-5), (tick, name)
            else:
                assert np.array_equal(have, want), (tick, name)
        changed |= {k for k in mine if not np.array_equal(np.asarray(mine[k]), np.asarray(before[k]))}
    # Every part was played.
    assert set(mine) - changed <= {"past.sees_grenade", "glance.held"}
