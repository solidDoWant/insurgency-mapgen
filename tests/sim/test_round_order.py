"""The first round wins: a player that an earlier round of the step killed fires no more in it."""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.round_order import rounds_that_count


def _by_hand(tick: np.ndarray, shooter: np.ndarray, takes: np.ndarray, health: np.ndarray) -> list[bool]:
    """The rounds in the order of their ticks, one after another (no two share a tick)."""
    left, out = health.astype(float).copy(), [False] * len(tick)
    for s in np.argsort(tick):
        if left[shooter[s]] > 0.0:
            out[s] = True
            left -= takes[s]
    return out


def test_a_chain_of_kills_is_played_round_by_round() -> None:
    draw = np.random.default_rng(4)
    play = jax.jit(rounds_that_count)
    dropped = 0
    for _ in range(200):
        agents, rounds = 5, 12
        tick = draw.permutation(rounds)
        shooter = draw.integers(agents, size=rounds)
        takes = np.zeros((rounds, agents))
        takes[np.arange(rounds), draw.integers(agents, size=rounds)] = draw.choice([40.0, 100.0], rounds)
        takes[np.arange(rounds), shooter] = 0.0
        health = draw.choice([30.0, 100.0], agents)
        got = play(
            fired=np.ones(rounds, bool), tick=tick, shooter=shooter, takes=takes, health=health, key=jax.random.key(0)
        )
        want = _by_hand(tick, shooter, takes, health)
        assert np.asarray(got).tolist() == want
        dropped += want.count(False)
    assert dropped > 100


@pytest.mark.parametrize(("ticks", "first"), [((3, 4), (True, False)), ((4, 3), (False, True))])
def test_of_two_that_kill_with_one_round_the_later_one_dies(ticks: tuple[int, int], first: tuple[bool, bool]) -> None:
    for seed in range(5):
        got = rounds_that_count(
            fired=jnp.ones(2, bool),
            tick=jnp.asarray(ticks),
            shooter=jnp.arange(2),
            takes=jnp.asarray([[0.0, 100.0], [100.0, 0.0]]),
            health=jnp.full(2, 100.0),
            key=jax.random.key(seed),
        )
        assert tuple(np.asarray(got).tolist()) == first


def test_in_one_server_tick_exactly_one_of_two_leaves_and_each_about_half_the_time() -> None:
    def one(key: jax.Array) -> jax.Array:
        return rounds_that_count(
            fired=jnp.ones(2, bool),
            tick=jnp.zeros(2, jnp.int32),
            shooter=jnp.arange(2),
            takes=jnp.asarray([[0.0, 100.0], [100.0, 0.0]]),
            health=jnp.full(2, 100.0),
            key=key,
        )

    left = np.asarray(jax.vmap(one)(jax.random.split(jax.random.key(1), 2000)))
    assert (left.sum(axis=1) == 1).all()
    assert left[:, 0].mean() == pytest.approx(0.5, abs=0.04)


def test_a_round_that_was_not_fired_kills_nobody() -> None:
    for fired in itertools.product([False, True], repeat=2):
        got = rounds_that_count(
            fired=jnp.asarray(fired),
            tick=jnp.asarray([0, 1]),
            shooter=jnp.arange(2),
            takes=jnp.asarray([[0.0, 100.0], [100.0, 0.0]]),
            health=jnp.full(2, 100.0),
            key=jax.random.key(0),
        )
        assert np.asarray(got).tolist() == [fired[0], fired[1] and not fired[0]]
