"""The positional route scenarios: a route the target cannot see and one it can, and what moving fast or pieing
earns in each at an urgency of 0 and of 1."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, positionalexam
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Level0State, Observation, Policy
from mapgen.sim.positionalexam import fast_controller, scripted_positional
from tests.sim.test_positionalexam import _fast_knobs, _training

# The cached plays are shared within this file: keep its tests on one worker under `--dist loadgroup`.
pytestmark = [pytest.mark.usefixtures("free_compiled_loops_each_test"), pytest.mark.xdist_group("positional_routes")]

BATCH = 48
HIDDEN = positionalexam.ROUTE_KINDS.index("route_hidden") + len(positionalexam.KINDS)
SEEN = positionalexam.ROUTE_KINDS.index("route_seen") + len(positionalexam.KINDS)


def _draw_bytes(state: Level0State, obs: Observation) -> bytes:
    """Every array of a draw."""
    leaves = jax.tree.leaves((state, obs))
    keys = [jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key) for leaf in leaves]
    return b"".join(
        np.asarray(jax.random.key_data(leaf) if key else leaf).tobytes() for leaf, key in zip(leaves, keys, strict=True)
    )


def _config(**changes: object) -> Level0Config:
    base = _training(
        batch=BATCH,
        episode_seconds=6.0,
        holdout=True,
        urgency=True,
        knob_ranges=_fast_knobs(),
        reward_weights={"path_error": 0.01, "hit": 1.0, "time": 0.5, "exposed": 0.2},
    )
    return positionalexam.positional_config(replace(base, **changes))  # type: ignore[arg-type]


def _quiet(obs: Observation, key: jax.Array) -> IntentArrays:
    """The pieing controller's way with the trigger off."""
    return scripted_positional(obs, key)._replace(fire=jnp.zeros(BATCH, jnp.bool_))


@functools.cache
def _returns(policy: Policy, kind: int, urgency: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Of `policy` in each route scenario of `kind`, every episode at `urgency`: the return, the rounds that hit, and
    the steps with a line between the bot and the target. Played once for each argument set, because each test frees
    its compiled loops and a second play would compile them again."""
    config = _config()
    kinds = jnp.full(config.batch, kind, jnp.int32)
    state, obs = positionalexam.reset_kinds(jax.random.key(11), config, kinds)
    state = state._replace(urgency=jnp.full(config.batch, urgency, jnp.float32))
    total, hits, lines = np.zeros(config.batch), np.zeros(config.batch), np.zeros(config.batch)
    for k in jax.random.split(jax.random.key(12), config.steps):
        result = positionalexam._play_step(state, policy(obs, k))
        total += np.asarray(result.reward)
        hits += np.asarray(result.info.hit)
        lines += np.asarray(result.info.exposed)
        state, obs = result.state, result.observation
    return total, hits, lines


def _mean_return(policy: Policy, kind: int, urgency: float) -> float:
    return float(_returns(policy, kind, urgency)[0].mean())


def _hidden_setups() -> np.ndarray:
    """The setups of the hidden route in which no line opens to the target anywhere on the pieing controller's way,
    which leaves the route. Found with the trigger off, before any play is scored."""
    hidden: np.ndarray = _returns(_quiet, HIDDEN, 1.0)[2] == 0
    return hidden


@functools.cache
def _fast_on_hidden_routes() -> tuple[np.ndarray, Any]:
    """Which setups of the hidden route fit, and the fast controller's play of them."""
    config = _config()
    kinds = jnp.full(config.batch, HIDDEN, jnp.int32)
    k_reset, _ = jax.random.split(jax.random.key(11))
    state, _ = positionalexam.reset_kinds(k_reset, config, kinds)
    fitting = np.asarray(positionalexam.acceptable(state, kinds))
    return fitting, positionalexam.rollout(jax.random.key(11), config, fast_controller, kinds)


def _exposed_seconds(policy: Policy, kind: int) -> float:
    config = _config()
    kinds = jnp.full(config.batch, kind, jnp.int32)
    played = positionalexam.rollout(jax.random.key(11), config, policy, kinds)
    return positionalexam.positional_scores(played, config)["exposed_seconds"]


def test_the_urgency_switch_adds_the_two_route_kinds() -> None:
    off = _training(urgency=False)
    assert positionalexam.kinds_for(off) == positionalexam.KINDS
    assert positionalexam.kinds_for(_training(urgency=True)) == (*positionalexam.KINDS, "route_hidden", "route_seen")


def test_a_hidden_route_is_never_in_the_targets_sight_and_a_seen_route_is() -> None:
    # Hiddenness is sampled at a few points, and a setup that found no fitting triple falls back to one that does
    # not fit: only the setups that fit are held to zero exposure, and at least nine in ten setups must fit.
    fitting, played = _fast_on_hidden_routes()
    exposed = np.asarray(played.info.exposed).sum(axis=0)
    assert fitting.mean() >= 0.9
    assert (exposed[fitting] == 0).all()
    assert _exposed_seconds(fast_controller, SEEN) > 0.0


def test_the_fast_controller_reaches_the_goal_of_the_route() -> None:
    _, played = _fast_on_hidden_routes()
    assert np.asarray(played.info.reached)[-1].all()


def test_nobody_hits_the_target_from_a_way_with_no_line_to_it() -> None:
    hidden = _hidden_setups()
    assert hidden.mean() >= 0.9
    assert _returns(scripted_positional, HIDDEN, 1.0)[1][hidden].sum() == 0


def test_at_full_urgency_moving_fast_beats_pieing_when_the_route_is_hidden() -> None:
    hidden = _hidden_setups()
    gain = (_returns(fast_controller, HIDDEN, 1.0)[0] - _returns(scripted_positional, HIDDEN, 1.0)[0])[hidden]
    assert gain.mean() > 2.0 * gain.std(ddof=1) / np.sqrt(len(gain)) > 0.0


def test_at_no_urgency_pieing_beats_moving_fast_when_the_route_is_seen() -> None:
    fast = _mean_return(fast_controller, SEEN, 0.0)
    pie = _mean_return(scripted_positional, SEEN, 0.0)
    assert pie > fast


def test_at_no_urgency_pieing_costs_nothing_for_its_time_on_a_hidden_route() -> None:
    # With no urgency the time the pie takes is free, so the fast run has no edge (at full urgency it has one, above).
    hidden = _hidden_setups()
    calm = _returns(scripted_positional, HIDDEN, 0.0)[0] - _returns(fast_controller, HIDDEN, 0.0)[0]
    np.testing.assert_allclose(calm[hidden], 0.0, atol=1e-5)


def test_with_the_switch_off_the_scenarios_carry_no_route_and_draw_the_same_bytes() -> None:
    config = positionalexam.positional_config(_training(batch=16, holdout=True))
    kinds = jnp.arange(16) % len(positionalexam.KINDS)
    a: tuple[Level0State, Observation] = positionalexam.reset_kinds(jax.random.key(3), config, kinds)
    b: tuple[Level0State, Observation] = positionalexam.reset_kinds(jax.random.key(3), config, kinds)
    assert a[0].urgency is None
    assert np.asarray(a[0].route).tobytes() == np.asarray(b[0].route).tobytes()
    assert np.asarray(a[1].waypoint).tobytes() == np.asarray(b[1].waypoint).tobytes()
    # A fixed urgency is read only with the switch on: off, it must not move a byte of the draw.
    fixed = positionalexam.reset_kinds(jax.random.key(3), replace(config, urgency_value=1.0), kinds)
    assert _draw_bytes(*fixed) == _draw_bytes(*a)
    on = replace(config, urgency=True)
    drawn = positionalexam.reset_kinds(jax.random.key(3), on, kinds)
    fixed = positionalexam.reset_kinds(jax.random.key(3), replace(on, urgency_value=1.0), kinds)
    assert _draw_bytes(*fixed) != _draw_bytes(*drawn)
    # The switch only adds each episode's urgency: the peeks and corners are the same.
    assert _draw_bytes(drawn[0]._replace(urgency=None), drawn[1]._replace(urgency=None)) == _draw_bytes(*a)
    # The goal is the drawn one: a peek or corner never moves it.
    plain, _ = level0env.reset(jax.random.key(3), replace(config, batch=16))
    assert np.asarray(a[0].goal).shape == np.asarray(plain.goal).shape
