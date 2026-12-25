"""The explosives of a tick are worked out only for the command slots with something to do. Every other slot must leave
everything as it is, so a tick over all slots gives the same bits."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.explosive_use import C4, FIRE, FLASH, GONE_OFF, INCENDIARY, NOTHING, PENDING, WAITING, ExplosiveFeatures
from mapgen.sim.jaxexplosives import HIT, LYING, NO_CHARGE, SET_OFF, JaxExplosives
from mapgen.sim.level1env import Level1Env
from tests.sim.test_level1env import _config, _region_map, _tables

# Of 512 rounds about four have a charge in a dead hand after the round is over; another order of the draws gave none.
ROUNDS, NOW = 2048, 200
KINDS = 7


@functools.cache
def world() -> tuple[Level1Env, JaxExplosives, dict[str, Any], dict[str, Any], Any]:
    """Rounds with every kind of explosive on, their hook, and random states of the core and of the hook."""
    config = _config(1, live_grenades=True, voice_lines=False)
    on = ExplosiveFeatures(frag=True, smoke=True, launcher=True, flash=True, c4=True, fire=True, fuse_timing=True)
    features = replace(config.stage.features, explosives=on, flash=True)
    config = replace(config, stage=replace(config.stage, features=features), rounds=ROUNDS)
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables(), record_blast_damage=True)
    at = next(i for i, h in enumerate(env.batch.hooks) if isinstance(h, JaxExplosives))
    hook = env.batch.hooks[at]
    assert isinstance(hook, JaxExplosives)
    core = {k: np.array(v) for k, v in env.batch.state.items()}
    own = {k: np.array(v) for k, v in env.batch.hook_state[at].items()}
    rng = np.random.default_rng(11)
    slots, agents = own["command_state"].shape[1], core["alive"].shape[1]
    centers = np.asarray(env.batch.geometry.centers, np.float32)
    areas = len(centers)

    def pick(values: Any, shape: tuple[int, ...], weights: Any = None) -> Any:
        return rng.choice(np.asarray(values), shape, p=weights)

    def places(*shape: int) -> Any:
        return centers[rng.integers(0, areas, shape)] + rng.normal(0.0, 60.0, (*shape, 3)) * (1.0, 1.0, 0.0)

    many, each, laid = (ROUNDS, slots), (ROUNDS, agents), own["charge_state"].shape
    where = rng.integers(0, areas, each)
    core |= {
        "area_index": where,
        "positions": centers[where] + rng.normal(0.0, 30.0, (*each, 3)) * (1.0, 1.0, 0.0),
        "alive": rng.random(each) < 0.85,
        "health": pick([3.0, 30.0, 60.0, 100.0], each),
        "round_over": rng.random(ROUNDS) < 0.15,
        "respawned": rng.random(each) < 0.05,
        "fire_center": places(*core["fire_center"].shape[:-1]),
        "fire_area": rng.integers(0, areas, core["fire_area"].shape),
        "fire_kind": pick([FIRE, INCENDIARY], core["fire_kind"].shape),
        "fire_start": pick([-1, NOW - 5, NOW - 10, NOW - 23], core["fire_start"].shape, [0.94, 0.02, 0.02, 0.02]),
        "fire_next": rng.integers(0, 9, core["fire_next"].shape),
        "smoke_until": pick([-1, NOW - 3, NOW + 40], core["smoke_until"].shape),
    }
    core["health"] = np.where(core["alive"], core["health"], 0.0)
    own |= {
        "count": rng.integers(0, 3, own["count"].shape),
        "command_state": pick([WAITING, NOTHING, PENDING, GONE_OFF], many, [0.2, 0.2, 0.4, 0.2]),
        "command_kind": rng.integers(0, KINDS, many),
        "command_agent": rng.integers(0, agents, many),
        "command_tick": pick([NOW - 1, NOW, NOW + 1], many),
        "command_target": rng.integers(-1, areas, many),
        "command_cook": rng.integers(0, 30, many),
        "command_under": rng.integers(0, 2, many),
        "command_cancel": pick([0, 1], many, [0.8, 0.2]),
        "blast_tick": pick([NOW - 1, NOW, NOW + 1, NOW + 9], many, [0.1, 0.3, 0.1, 0.5]),
        "local": rng.random(many) < 0.3,
        "release": pick([NOW - 9, NOW, NOW + 1, NOW + 9], many),
        "drop_tick": pick([-1, NOW - 4], many, [0.8, 0.2]),
        "drop_at": places(*many),
        "drop_area": rng.integers(0, areas, many),
        "land_point": places(*many),
        "land_release": pick([-1, NOW - 4, NOW, NOW + 5], many),
        "land_air": rng.random(many) * 1.5,
        "land_late": pick([0, 3], many, [0.8, 0.2]),
        "press_at": places(*many)[..., :2],
        "launch_point": places(*many),
        "launch_armed": rng.random(many) < 0.7,
        "launch_body": rng.integers(-1, agents, many),
        "stood_at": core["positions"] + rng.normal(0.0, 8.0, (*each, 3)) * (1.0, 1.0, 0.0),
        "stood_in": where,
        "charge_state": pick([NO_CHARGE, LYING, SET_OFF, HIT], laid),
        "charge_tick": pick([NOW - 5, NOW, NOW + 5], laid),
        "charge_at": places(*laid),
        "charge_area": rng.integers(0, areas, laid),
    }
    # The slot of the charges holds nothing but charges that go off.
    own["command_kind"][:, hook.charge_slot] = C4
    first = {k: jnp.asarray(v, env.batch.state[k].dtype if k in env.batch.state else None) for k, v in core.items()}
    second = {k: jnp.asarray(v, env.batch.hook_state[at][k].dtype) for k, v in own.items()}
    return env, hook, first, second, jnp.asarray(rng.random((*each, agents)) < 0.5)


def played(tick: Any = JaxExplosives.tick) -> tuple[dict[str, Any], dict[str, Any]]:
    """The core and the hook's state of every round after one `tick`."""
    env, hook, core, own, sight = world()

    def one(core: Any, own: Any, sight: Any, key: Any) -> Any:
        return tick(hook, env.batch, core, own, sight=sight, key=key, tick=jnp.int32(NOW))

    keys = jax.random.split(jax.random.key(5), ROUNDS)
    after = jax.device_get(jax.jit(jax.vmap(one))(core, own, sight, keys))
    return after[0], after[1]


def same(one: Any, two: Any) -> None:
    """`one` and `two` hold the same bits."""
    for a, b in zip(one, two, strict=True):
        assert a.keys() == b.keys()
        for name in a:
            assert (a[name].dtype, a[name].shape) == (b[name].dtype, b[name].shape), name
            assert a[name].tobytes() == b[name].tobytes(), name


def test_a_slot_with_nothing_to_do_changes_nothing() -> None:
    env, hook, core, own, _ = world()
    after = played()
    with mock.patch.object(JaxExplosives, "_busy", lambda _self, own, *_: jnp.ones_like(own["command_state"], bool)):
        same(after, played())

    # The premises: the states hold the cases in which one slot decides what a later one does.
    was, had = jax.device_get(core), jax.device_get(own)
    _, has = after
    holder, rounds = had["command_agent"], np.arange(ROUNDS)[:, None]
    lost = ~was["alive"] | was["respawned"]
    falls = (has["drop_tick"] == NOW) & ~lost[rounds, holder]
    assert falls.sum() >= 5, "a grenade fell because an earlier slot killed its holder"
    assert ((has["command_damage"] > 0.0).sum(axis=1) >= 2).any(), "two blasts hurt one player"
    burns = jax.device_get(hook._fire_due(core["fire_start"], core["fire_kind"], jnp.int32(NOW)))
    assert ((burns > 0.0).any(axis=(1, 2)) & ~was["round_over"]).sum() >= 5, "a fire of the ring hits"
    slot = np.arange(holder.shape[1]) != hook.charge_slot
    gone = slot & (had["command_kind"] == C4) & (had["command_state"] == PENDING) & lost[rounds, holder]
    for over in (False, True):
        those = gone & (was["round_over"] == over)[:, None]
        assert those.sum() >= 5, "a player died with a charge in the hand"
        assert (has["command_state"][those] == NOTHING).all()
    assert ((had["command_kind"] == FLASH) & (has["command_state"] == GONE_OFF)).any()
    assert env.config.rounds == ROUNDS
