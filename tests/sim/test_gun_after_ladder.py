"""A bot that leaves a ladder draws its gun again before it fires, with each gun's own draw time."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import guns, level0env, weapon_stats
from mapgen.sim.constants import TICK
from mapgen.sim.jaxguns import NONE, gun_state, gun_tables, gun_tick
from mapgen.sim.ladders import MOUNT_UP_SECONDS

# Two guns whose draws differ clearly.
WEAPONS = ("weapon_m4a1", "weapon_m9")
ON, AFTER = 30, 120


def _guns() -> list[guns.Gun]:
    doc = weapon_stats.load()
    return [weapon_stats.gun(doc, weapon_stats.configure(doc, weapon)) for weapon in WEAPONS]


def _play(*, trigger_on_ladder: bool = True) -> dict[str, np.ndarray[Any, Any]]:
    """Both guns, ready and short of rounds, with a reload under way as their bots mount a ladder. They stay `ON` ticks
    on it, then hold the trigger and ask for a reload in every tick of `AFTER` more."""
    held = _guns()
    tables = gun_tables(held)
    state = {name: jnp.asarray(value[0]) for name, value in gun_state(held, tables, 1).items()}
    count = len(held)
    yes, no = jnp.ones(count, bool), jnp.zeros(count, bool)

    def one(g: Any, tick: Any) -> Any:
        on = tick < ON
        g = gun_tick(
            tables, g, alive=yes, aiming=jnp.where(on, no | trigger_on_ladder, yes), live=yes, tick=jnp.int32(1),
            target=jnp.zeros(count, jnp.int32), key=jax.random.key(0), on_ladder=yes & on,
            reload_request=jnp.where(on, no, tick < ON + 5),
        )  # fmt: skip
        return g, {name: g[name] for name in ("shots", "kind", "clip", "mags")}

    start = {**state, "wait": jnp.zeros(count), "clip": state["clip"] - 5, "kind": jnp.ones(count, jnp.int32)}
    start["reload"] = jnp.full(count, 1.0, jnp.float32)
    _, out = jax.jit(lambda g: jax.lax.scan(one, g, jnp.arange(ON + AFTER)))(start)
    return {name: np.asarray(value) for name, value in out.items()}


def test_each_gun_fires_its_own_draw_time_after_the_ladder() -> None:
    draws = [float(g.draw or 0.0) for g in _guns()]
    assert abs(draws[0] - draws[1]) > 3 * TICK
    out = _play()
    assert not out["shots"][:ON].any()
    for bot, draw in enumerate(draws):
        first = int(np.argmax(out["shots"][ON:, bot] > 0))
        assert out["shots"][ON:, bot].any()
        assert first * TICK == pytest.approx(draw, abs=TICK)


def test_a_reload_under_way_stops_at_the_ladder_and_none_starts_in_the_draw() -> None:
    out = _play()
    start = _play()["clip"][0]
    # The reload that ran at the mount loads nothing, and the key pressed in the draw does nothing.
    assert (out["kind"][:ON] == NONE).all()
    assert (out["clip"][ON - 1] == start).all()
    assert (out["kind"][ON : ON + 5] == NONE).all()
    assert (out["mags"][ON + 5] == out["mags"][0]).all()


def test_the_move_type_is_the_ladders_from_the_end_of_the_mount_to_the_end_of_the_climb() -> None:
    ends = jnp.asarray([[(0.0, 0.0, 0.0), (0.0, 0.0, 120.0)]])
    dt = 0.1
    steps = jnp.arange(20)
    on = np.asarray(level0env.on_the_ladder(ends, jnp.zeros(20, jnp.int32), steps, dt))
    # 120 units take a second at the climb speed.
    seconds = np.arange(20) * dt
    assert (on == ((seconds >= MOUNT_UP_SECONDS) & (seconds < MOUNT_UP_SECONDS + 1.0))).all()
    assert not np.asarray(level0env.on_the_ladder(ends, jnp.full(20, -1), steps, dt)).any()
