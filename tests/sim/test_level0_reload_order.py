"""Level 0 reloads only on its order, as a player reloads only when they press reload: a dry gun stays dry and fires
nothing, the order's reload on a dry gun takes the empty reload time, level 0's practice orders ask for a reload when
the gun is dry, and the scripted reference reloads only on its order. The ``aim`` mode and the shared gun step of
levels 1 and 2 are unchanged."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0guns
from mapgen.sim.constants import TICK
from mapgen.sim.guns import Gun
from mapgen.sim.jaxguns import EMPTY, NONE
from mapgen.sim.level0env import (
    TACTICAL_RELOAD_BELOW,
    Level0Config,
    map_episodes,
    practice_reload,
    reset,
    resolved_order,
    scripted_policy,
    step,
)

# One round a step, five to a magazine and one spare; the empty reload is twice the tactical one.
FIVE = Gun(cycle=0.1, magazine=5, spares=1, chamber=False, tactical=1.0, empty=2.0)
NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}


def _gun(clip: int) -> tuple[Any, dict[str, Any]]:
    """The tables and one episode's gun state (an agent axis of 1) with `clip` rounds in the gun."""
    tables, batch = level0guns.initial(FIVE, 1)
    g = {k: v[0] for k, v in batch.items()}
    return tables, {**g, "clip": jnp.full_like(g["clip"], clip), "estimate": jnp.full_like(g["estimate"], clip)}


def _tick(tables: Any, g: dict[str, Any], k: int, *, fire: bool, reload: bool, unlimited: bool = False) -> Any:
    return level0guns.tick(
        tables,
        g,
        unlimited=jnp.bool_(unlimited),
        firing=jnp.bool_(fire),
        reload=jnp.bool_(reload),
        key=jax.random.key(k),
    )


def test_a_dry_gun_without_a_reload_order_never_reloads_and_never_fires() -> None:
    tables, g = _gun(0)
    for k in range(40):
        g, shots = _tick(tables, g, k, fire=True, reload=False)
        assert int(shots) == 0
        assert int(g["kind"][0]) == NONE
        assert int(g["clip"][0]) == 0


def test_a_reload_order_on_a_dry_gun_takes_the_empty_reload_time() -> None:
    assert FIVE.empty is not None
    tables, g = _gun(0)
    g, _ = _tick(tables, g, 0, fire=False, reload=True)
    assert int(g["kind"][0]) == EMPTY
    assert float(g["reload"][0]) == pytest.approx(FIVE.empty)
    steps = 0
    while int(g["kind"][0]) != NONE and steps < 100:
        g, _ = _tick(tables, g, steps + 1, fire=False, reload=False)
        steps += 1
    assert steps * TICK == pytest.approx(FIVE.empty, abs=TICK + 1e-6)
    assert int(g["clip"][0]) == FIVE.magazine


def test_a_reload_order_starts_on_a_dry_gun_whatever_the_bot_believes_it_holds() -> None:
    tables, g = _gun(0)
    g = {**g, "estimate": jnp.full_like(g["estimate"], 3.0)}
    g, _ = _tick(tables, g, 0, fire=False, reload=True)
    assert int(g["kind"][0]) == EMPTY


def _config(**extra: Any) -> Level0Config:
    return Level0Config(batch=4, episode_seconds=1.0, knob_ranges=NO_ERROR, guns="full", gun=FIVE, map_seeds=1, **extra)


def _with_clip(state: Any, clip: int) -> Any:
    gun = state.gun
    return state._replace(
        gun={**gun, "clip": jnp.full_like(gun["clip"], clip), "estimate": jnp.full_like(gun["estimate"], clip)}
    )


def test_the_practice_orders_ask_for_a_reload_when_the_gun_is_dry() -> None:
    state, _ = reset(jax.random.key(0), _config(orders=True, order_stage="aim"))
    assert not bool(map_episodes(lambda ep: resolved_order(ep)[0].reload, state).any())
    dry = _with_clip(state, 0)
    assert bool(map_episodes(practice_reload, dry).all())
    assert bool(map_episodes(lambda ep: resolved_order(ep)[0].reload, dry).all())


def test_a_tactical_reload_is_ordered_only_in_the_episodes_that_ask_for_them_and_out_of_sight() -> None:
    state, _ = reset(jax.random.key(0), _config(orders=True, order_stage="aim"))
    low = _with_clip(state, 1)._replace(has_target=jnp.zeros(4, jnp.bool_))
    asking = low._replace(tactical_reload_below=jnp.full(4, TACTICAL_RELOAD_BELOW, jnp.float32))
    assert bool(map_episodes(practice_reload, asking).all())
    assert not bool(map_episodes(practice_reload, low._replace(tactical_reload_below=jnp.zeros(4))).any())
    assert not bool(map_episodes(practice_reload, _with_clip(asking, 2)).any())


def test_the_scripted_reference_reloads_only_on_its_order() -> None:
    state, obs = reset(jax.random.key(1), _config())
    state = _with_clip(state, 0)
    for k in range(10):
        result = step(state, scripted_policy(obs, jax.random.key(k)))
        state, obs = result.state, result.observation
        assert not bool(np.asarray(obs.reloading).any())
        assert not bool(np.asarray(scripted_policy(obs, jax.random.key(k)).reload).any())
    ordered, obs = reset(jax.random.key(1), _config(orders=True, order_stage="aim"))
    ordered = _with_clip(ordered, 0)
    result = step(ordered, scripted_policy(obs, jax.random.key(0)))
    assert bool(np.asarray(result.observation.reloading).all())
    assert np.array_equal(
        np.asarray(scripted_policy(result.observation, jax.random.key(1)).reload),
        np.asarray(result.observation.order.reload),
    )
