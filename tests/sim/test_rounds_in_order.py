"""At levels 1 and 2 the rounds of a tick play in the order of their server ticks, as at level 0: who dies first fires
no more, and the round that takes the last health gets the kill."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_damage
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbullets import BulletHits, Hits

CHEST = bullet_damage.HIT_GROUPS.index("chest")
STOMACH = bullet_damage.HIT_GROUPS.index("stomach")
# One round of it kills a player with full health at 300 units.
WEAPON = "weapon_m14"
CYCLE = 0.1
LATE = TICK / 2


def _tick(
    first_at: list[float],
    target: list[int],
    *,
    shots: list[int],
    health: float = 100.0,
    key: Any = None,
    at: list[int] | None = None,
) -> Hits:
    """One tick of agents that each fire at the chest (or the hit groups `at`) of `target`, 300 units away, without any
    error."""
    count = len(target)
    bullets = BulletHits([WEAPON] * count, [CYCLE] * count, aim_spread=[0.0] * count)
    return bullets.tick(
        key=jax.random.key(0) if key is None else key,
        shots=jnp.asarray(shots),
        target=jnp.asarray(target),
        distance=jnp.full(count, 300.0),
        stance=jnp.zeros(count, jnp.int32),
        aim_group=jnp.asarray([CHEST] * count if at is None else at),
        spread_tan=jnp.zeros(count),
        view_error=jnp.zeros((count, 2)),
        health=jnp.full(count, health),
        first_at=jnp.asarray(first_at),
        cycle=jnp.full(count, CYCLE),
    )


@pytest.mark.parametrize("first", [0, 1])
def test_who_is_shot_dead_first_fires_no_round(first: int) -> None:
    other = 1 - first
    hits = _tick([0.0, LATE] if first == 0 else [LATE, 0.0], [1, 0], shots=[1, 1])
    assert float(hits.lost[other]) >= 100.0
    assert float(hits.lost[first]) == 0.0
    assert int(hits.fired[first]) == 1
    assert int(hits.fired[other]) == 0
    assert int(hits.landed[other]) == 0
    assert np.asarray(hits.killer).tolist() == ([-1, 0] if first == 0 else [1, -1])
    # The view of the one that lives gets no punch from a round that never left.
    assert np.isnan(np.asarray(hits.punch)[first])


def test_two_rounds_of_one_server_tick_never_kill_both_and_each_wins_half() -> None:
    def killers(key: Any) -> Any:
        return _tick([0.0, 0.0], [1, 0], shots=[1, 1], key=key).killer

    who = np.asarray(jax.jit(jax.vmap(killers))(jax.random.split(jax.random.key(1), 1000)))
    assert ((who >= 0).sum(axis=1) == 1).all()
    assert (who[:, 1] == 0).mean() == pytest.approx(0.5, abs=0.06)


def test_both_fire_when_no_round_kills() -> None:
    hits = _tick([0.0, LATE], [1, 0], shots=[1, 1], health=1000.0)
    assert np.asarray(hits.fired).tolist() == [1, 1]
    assert np.asarray(hits.killer).tolist() == [-1, -1]
    assert float(jnp.min(hits.lost)) > 0.0


@pytest.mark.parametrize(("first_at", "killer"), [([0.0, LATE, 0.0], 0), ([LATE, 0.0, 0.0], 1)])
def test_the_round_that_takes_the_last_health_gets_the_kill(first_at: list[float], killer: int) -> None:
    assert int(_tick(first_at, [2, 2, 0], shots=[1, 1, 0]).killer[2]) == killer


@pytest.mark.parametrize(("first_at", "last"), [([0.0, LATE, 0.0], STOMACH), ([LATE, 0.0, 0.0], CHEST)])
def test_the_group_of_the_last_round_in_time_is_the_one_that_slows(first_at: list[float], last: int) -> None:
    hits = _tick(first_at, [2, 2, 0], shots=[1, 1, 0], health=1000.0, at=[CHEST, STOMACH, CHEST])
    assert np.asarray(hits.group).tolist() == [-1, -1, last]


def test_a_round_that_never_left_slows_nobody() -> None:
    late = _tick([0.0, LATE], [1, 0], shots=[0, 1], at=[CHEST, STOMACH])
    assert np.asarray(late.group).tolist() == [STOMACH, -1]
    # The same round with its shooter shot dead before it.
    dead = _tick([0.0, LATE], [1, 0], shots=[1, 1], at=[CHEST, STOMACH])
    assert np.asarray(dead.group).tolist() == [-1, CHEST]


def test_the_engagement_orders_the_rounds_by_the_times_of_its_guns() -> None:
    from mapgen.sim.jaxguns import agent_tables  # noqa: PLC0415
    from tests.sim import parity_world as world  # noqa: PLC0415

    env = world.level1_env(world.yard(), world.FLOOR_START)
    engagement: Any = world.level1_engagement(env)
    tables = agent_tables(engagement._guns, jnp.arange(2))._replace(spread_tan=jnp.zeros(2))
    core = {name: leaf[0] for name, leaf in env.batch.state.items()}
    places = jnp.asarray([world.FLOOR_START, (world.FLOOR_START[0] + 300.0, *world.FLOOR_START[1:])], jnp.float32)
    core |= {
        "positions": places,
        "shot_from": places,
        "view": jnp.asarray([[0.0, 0.0], [180.0, 0.0]], jnp.float32),
        # Little enough for one round of any gun.
        "health": jnp.full(2, 5.0, jnp.float32),
        "alive": jnp.ones(2, jnp.bool_),
        "round_over": jnp.zeros((), jnp.bool_),
        "fired_at": jnp.asarray([1, 0], jnp.int32),
        "shot_tracer": jnp.ones(2, jnp.bool_),
    }
    after, died, reached, hits = engagement._bullet_hits(
        core,
        {},
        key=jax.random.key(0),
        guns={"shots": jnp.asarray([1, 1], jnp.int32), "shot_at": jnp.asarray([LATE, 0.0]), "kit": jnp.arange(2)},
        tables=tables,
        has=jnp.ones(2, jnp.bool_),
        target=jnp.asarray([1, 0], jnp.int32),
        distance=jnp.full(2, 300.0),
        walls=jnp.where(jnp.eye(2, dtype=jnp.bool_), jnp.inf, 0.0),
    )
    assert np.asarray(died).tolist() == [True, False]
    assert np.asarray(after["shots_fired"]).tolist() == [0, 1]
    # Nobody hears the shot that never left, or sees its tracer.
    assert np.asarray(after["fired_at"]).tolist() == [-1, 0]
    assert np.asarray(after["shot_tracer"]).tolist() == [False, True]
    assert np.asarray(reached).tolist() == [[False, False], [True, False]]
    assert np.asarray(hits.killer).tolist() == [1, -1]
