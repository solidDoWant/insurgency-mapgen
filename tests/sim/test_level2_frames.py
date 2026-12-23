"""Level 2 plays the ticks between two orders in one call to the device, and every byte is that of playing them one by
one."""

from __future__ import annotations

import functools
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jaxbatch
from mapgen.sim.jaxbatch import JaxBatch, clear_loop_cache, peek
from mapgen.sim.level0tables import map_world
from mapgen.sim.level2env import KNOB_RANGES, LEVEL2_STAGES, Level2Config, Level2Env, scripted_commander
from mapgen.sim.level2stage import scripted_defend_commander
from mapgen.sim.map import SimMap
from tests.sim.test_level2_cache import CACHE_STAGE, _sim, _tables
from tests.sim.test_world_sight import SIDE, _level2_map, _source

CONFIG = Level2Config(
    stage=CACHE_STAGE,
    attackers=3,
    defenders=3,
    rounds=3,
    time_limit=6.5,
    kit_stats=True,
    drawn_kits=True,
    sights=True,
    # An order comes into force in the middle of a second, so a second is more than one call.
    knob_ranges={
        **KNOB_RANGES,
        "latency": (0.35, 0.35),
        "replan_interval": (1.0, 1.0),
        "report_delay": (0.4, 0.4),
        "report_drop": (0.3, 0.3),
    },
)
STRIP = Level2Config(stage=LEVEL2_STAGES[0], attackers=2, defenders=2, rounds=2)
SEED = 4


def _one_by_one(batch: JaxBatch, count: int) -> Iterator[int]:
    assert count == 1
    if not batch.finished:
        batch.step()
        yield batch.tick


@functools.cache
def _walled() -> SimMap:
    """The map with its hull field, as training loads it: bots walk, see and shoot against its walls."""
    return map_world(_sim(), _sim().collision_mesh(player_clip=True))


def _played(config: Level2Config, sim: SimMap) -> tuple[list[Any], dict[str, Any], list[int]]:
    """What each second paid, the whole state after the rounds, and the ticks of each call to the device."""
    env = Level2Env(sim, config, SEED, explosive_tables=_tables())
    assert (env.batch._sight_grid is not None) == (sim.hull_field is not None)
    attack = scripted_commander(env.sim_map, tables=env.tables)
    defend = scripted_defend_commander(env.sim_map) if config.opponent_commanded else None
    calls, frames = [], env.batch.frames

    def counted(count: int) -> Iterator[int]:
        calls.append(count)
        return frames(count)

    env.batch.frames = counted
    paid = []
    while not env.done:
        reward = env.step(attack, defend)
        paid.append((*reward, *env.member_credit(), env.group_credit()))
    saved = env.save()
    return paid, {**saved.arrays, "meta": saved.meta}, calls


@pytest.mark.parametrize(("foe", "walls"), [("commanded", False), ("commanded", True), ("stock", True)])
def test_a_second_in_one_call_gives_the_bytes_of_its_ticks_one_by_one(
    foe: str, walls: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = replace(CONFIG, opponent_commanded=foe == "commanded", stock_defenders=foe == "stock")
    sim = _walled() if walls else _sim()
    paid, state, calls = _played(config, sim)
    # The orders of each decision come into force after four ticks.
    assert calls[:3] == [4, 6, 4]
    # Without walls the rounds end at their time limit, inside a call; with walls every bot of a side dies before it.
    assert walls or sum(calls) > 65
    monkeypatch.setattr(JaxBatch, "frames", _one_by_one)
    monkeypatch.setattr(Level2Env, "_ticks_to_orders", lambda *_: 1)
    want_paid, want, _ = _played(config, sim)
    assert state.keys() == want.keys()
    assert state.pop("meta") == want.pop("meta")
    differ = [k for k in want if state[k].dtype != want[k].dtype or state[k].tobytes() != want[k].tobytes()]
    assert not differ
    for one, other in zip(paid, want_paid, strict=True):
        assert all(np.array_equal(a, b) for a, b in zip(one, other, strict=True))


def _loop_of_one_pass(fn: Any, start: Any, tick: Any) -> Any:
    return jax.lax.while_loop(lambda c: c[0], lambda c: (tick < 0, fn(c[1])), (tick >= 0, start))[1]


@pytest.mark.parametrize(("apart", "same"), [(jaxbatch._apart, True), (_loop_of_one_pass, False)])
def test_a_timer_set_inside_the_loop_rounds_as_it_does_alone(apart: Any, same: bool) -> None:
    """The time is a product of the tick, and a timer adds a wait to it: that is rounded once or twice."""

    def step(state: Any, tick: Any) -> Any:
        now = jnp.broadcast_to(jnp.asarray(tick, jnp.float32) * jnp.float32(0.1), (64,))
        until, _, drawn = state
        return jnp.where(until > now, until, now + jnp.float32(0.5)), now, jnp.sort(drawn + now)

    each = functools.partial(jax.vmap, in_axes=(0, None))

    @jax.jit
    def loop(state: Any, before: Any) -> Any:
        def play(c: Any) -> Any:
            tick = c[0] + 1
            return tick, each(lambda s, tick: apart(lambda value: step(value, tick), s, tick))(c[1], tick)

        return jax.lax.while_loop(lambda c: c[0] <= before, play, (before, state))[1]

    alone = jax.jit(each(step))
    waits = jnp.asarray(np.random.default_rng(3).uniform(0.0, 9.0, (2, 64)), jnp.float32)
    state: Any = (jnp.zeros_like(waits), waits, waits)
    differ = 0
    for tick in range(1, 60):
        found, state = loop(state, jnp.int32(tick - 1)), alone(state, tick)
        differ += sum(np.asarray(a).tobytes() != np.asarray(b).tobytes() for a, b in zip(found, state, strict=True))
    assert (differ == 0) == same


def test_a_tick_before_the_last_one_holds_what_the_host_named_and_nothing_else() -> None:
    env = Level2Env(_sim(), CONFIG, SEED, explosive_tables=_tables())
    batch, seen = env.batch, []
    for tick in batch.frames(3):
        seen.append(tick)
        assert peek(batch.state, "alive").shape == (CONFIG.rounds, 6)
        assert not peek(batch.state, "alive").flags.writeable
        if tick < 3:
            with pytest.raises(KeyError):
                _ = batch.state["health"]
    assert seen == [1, 2, 3]
    assert batch.state["health"].flags.writeable
    with pytest.raises(ValueError, match="from 1 to 10"):
        next(batch.frames(11))


def _strip(*walls: tuple[float, ...]) -> dict[str, Any]:
    """The state after three seconds on a strip of floor with `walls`."""
    source = _source(*walls)
    assert source.mesh is not None
    env = Level2Env(map_world(_level2_map(source), source.mesh), STRIP, SEED)
    attack = scripted_commander(env.sim_map, tables=env.tables)
    for _ in range(3):
        env.step(attack, None)
    return dict(env.save().arrays)


def test_maps_of_one_shape_share_their_programs_and_each_plays_on_its_own_walls() -> None:
    wall, other_wall = (-SIDE, -8.0, 0.0, SIDE, 8.0, 200.0), (-SIDE, 24.0, 0.0, SIDE, 40.0, 200.0)
    clear_loop_cache()
    alone = _strip(wall)
    clear_loop_cache()
    other = _strip(other_wall)
    traced = jaxbatch._traces["step"]
    shared = _strip(wall)
    assert jaxbatch._traces["step"] == traced
    assert all(shared[name].tobytes() == alone[name].tobytes() for name in alone)
    assert any(shared[name].tobytes() != other[name].tobytes() for name in alone)
