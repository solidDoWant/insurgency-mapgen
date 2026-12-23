"""`level1senses` against the same readings by hand in NumPy (`senses_by_hand`)."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1senses
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import FIRE, INCENDIARY
from mapgen.sim.jaxbatch import peek, round_keys
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Env
from tests.sim.senses_by_hand import SensesByHand
from tests.sim.test_fire_rows import _env as fire_env
from tests.sim.test_floor_sight import _env as floor_env
from tests.sim.test_floor_sight import _origin, _world


def _on_the_areas() -> Level1Env:
    return fire_env(lifetime=2.0, mates=True)


def _behind_a_wall() -> Level1Env:
    env = floor_env(fog=False)
    _world(env, _origin(env), 150.0)
    return env


def _disturb(env: Level1Env, rng: np.random.Generator, near: Any) -> None:
    """Another moment of the round: bots elsewhere and turned, some dead, hit, deaf or blind; fires that start and go
    out; clouds."""
    state, tick = env.batch.state, int(env.batch.tick)
    shape = peek(state, "alive").shape
    spread = rng.uniform(-250.0, 250.0, (*shape, 3)) * (1.0, 1.0, 0.0)
    state["positions"] = (near + spread).astype(np.float32)
    state["alive"] = rng.random(shape) < 0.85
    state["health"] = rng.choice([20.0, 99.5, 100.0], shape).astype(np.float32)
    own = env.batch.hook_state[0]
    own["perceived.view_yaw"] = rng.uniform(-np.pi, np.pi, shape).astype(np.float32)
    hit = rng.random(shape) < 0.3
    state["blast_hit_tick"] = np.where(hit, tick, peek(state, "blast_hit_tick")).astype(np.int32)
    source = near + rng.uniform(-400.0, 400.0, (*shape, 3))
    state["blast_from"] = np.where(hit[..., None], source, peek(state, "blast_from")).astype(np.float32)
    deaf = rng.random(shape) < 0.3
    state["deaf_start"] = np.where(deaf, tick - 5, peek(state, "deaf_start")).astype(np.int32)
    state["deaf_end"] = np.where(deaf, tick + 40, peek(state, "deaf_end")).astype(np.int32)
    state["deaf_share"] = np.where(deaf, rng.random(shape), peek(state, "deaf_share")).astype(np.float32)
    start = np.array(peek(state, "fire_start"))
    lit = rng.random(start.shape) < 0.15
    state["fire_start"] = np.where(lit, tick - rng.integers(0, 40, start.shape), start).astype(np.int32)
    centre = near + rng.uniform(-300.0, 300.0, (*start.shape, 3)) * (1.0, 1.0, 0.0)
    state["fire_center"] = np.where(lit[..., None], centre, peek(state, "fire_center")).astype(np.float32)
    state["fire_kind"] = np.where(lit, rng.choice([FIRE, INCENDIARY], start.shape), FIRE).astype(np.int32)
    state["sight_key"] = jnp.asarray(round_keys(int(rng.integers(1 << 30)), 0, shape[0]))


@pytest.mark.parametrize("make", [_on_the_areas, _behind_a_wall])
def test_the_senses_on_the_device_are_those_of_the_host(make: Any) -> None:
    """Ids, flags and ticks are equal; numbers differ by the rounding of 32 bits alone."""
    env = make()
    rng = np.random.default_rng(5)
    near = np.array(peek(env.batch.state, "positions")[:1, :1])
    hand = SensesByHand(env)
    worst: dict[str, float] = {}
    seen: set[str] = set()
    for _ in range(40):
        env.batch.tick += int(rng.integers(1, round(1.0 / TICK)))
        _disturb(env, rng, near)
        for team in (LEARNER_TEAM, OPPONENT_TEAM):
            players = env._team_players(team)
            alive, position = (peek(env.batch.state, k)[:, players] for k in ("alive", "positions"))
            want = {
                **hand._health_reading(players, alive),
                **hand._own_deaf(players),
                **hand._hit_reading(players, alive),
                **hand._fire_reading(team, players, alive, position),
            }
            got = {**env._body_reading(team), **env._fire_reading(team)}
            assert want.keys() == got.keys()
            for name, by_hand in want.items():
                have, value = np.asarray(got[name]), np.asarray(by_hand)
                assert have.shape == value.shape, name
                assert have.dtype == value.dtype, name
                if have.dtype.kind == "f":
                    gap = float(np.abs(have - value).max(initial=0.0))
                    worst[name] = max(worst.get(name, 0.0), gap)
                    assert gap <= 1e-3 + 1e-5 * float(np.abs(value).max(initial=0.0)), (int(env.batch.tick), name)
                else:
                    assert np.array_equal(have, value), (int(env.batch.tick), team, name)
                if value.any():
                    seen.add(name)
    print("largest differences:", {k: f"{v:.2g}" for k, v in sorted(worst.items())})
    assert seen >= set(want) - {"health_age", "own_flames"}, set(want) - seen


def test_the_noise_of_a_fire_is_standard_normal_and_its_own_while_it_burns() -> None:
    keys = level1senses.setup(50, 4, teams={2: 2}, fires=20, seed=3)["fire.key"]
    start = np.random.default_rng(0).integers(0, 5000, (50, 20)).astype(np.int32)
    noise = np.asarray(level1senses.fire_noise(keys, 2, jnp.asarray(start), 10))
    assert noise.shape == (50, 10, 20, 2)
    assert abs(noise.mean()) < 0.03
    assert abs(noise.std() - 1.0) < 0.03
    # Each round, listener, fire and number has a draw of its own; 32 bits repeat about 24 of 20,000 by chance.
    assert np.unique(noise).size > 0.998 * noise.size
    other = np.asarray(level1senses.fire_noise(keys, 3, jnp.asarray(start), 10))
    assert (other != noise).mean() > 0.998, "each team has its own"
    # A new fire in one place gets new draws and leaves those of the others as they are.
    start[:, 0] += 1
    later = np.asarray(level1senses.fire_noise(keys, 2, jnp.asarray(start), 10))
    assert np.array_equal(later[:, :, 1:], noise[:, :, 1:])
    assert (later[:, :, 0] != noise[:, :, 0]).mean() > 0.99
