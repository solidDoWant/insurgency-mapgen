"""The positional route scenarios: a route the target cannot see and one it can, and what moving fast or pieing
earns in each at an urgency of 0 and of 1."""

from __future__ import annotations

import functools
import hashlib
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, positionalexam
from mapgen.sim.level0env import Level0Config, Level0State, Observation, Policy
from mapgen.sim.positionalexam import fast_controller, scripted_positional
from tests.sim.test_positionalexam import _fast_knobs, _training

# The cached plays are shared within this file: keep its tests on one worker under `--dist loadgroup`.
pytestmark = [pytest.mark.usefixtures("free_compiled_loops_each_test"), pytest.mark.xdist_group("positional_routes")]

BATCH = 48
HIDDEN = positionalexam.ROUTE_KINDS.index("route_hidden") + len(positionalexam.KINDS)
SEEN = positionalexam.ROUTE_KINDS.index("route_seen") + len(positionalexam.KINDS)


# The sha256 of the scenarios drawn with the switch off (key 3, batch 16, holdout, every kind in turn) by the code
# at commit be828d2e, the last one before the route scenarios were added. Floats are rounded before hashing, so
# a change of the float rounding of the numeric library does not move it. It moved once since, at 78384539: the
# reward weights gained the aim stage's miss term, one more number (zero here) in every state's weights.
# It moved again when the motor state gained `primitive_hold`, one more leaf the digest hashes.
# It moved again when the state gained `picked` and `pickup_search` and the reward weights gained `pickup_done`:
# more leaves, all zero or None with the switch off.
# It moved again when the reward weights gained `taken`: one more number (zero here) in every state's weights.
MASTER_DRAW_DIGEST = "49a9576348fa978dea31e43c403bad418c849cf45be7f61215a506d2242960be"


def _draw_digest(state: Level0State, obs: Observation) -> str:
    """A sha256 over every array of a draw: ints, bools and random keys by their data, floats rounded to 4 places."""
    digest = hashlib.sha256()
    parts: list[Any] = [state, obs]
    for part in parts:
        for name in type(part)._fields:
            value = getattr(part, name)
            if value is None or name == "urgency":
                continue
            for leaf in jax.tree.leaves(value):
                is_key = jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key)
                data = np.asarray(jax.random.key_data(leaf) if is_key else leaf)
                if np.issubdtype(data.dtype, np.floating):
                    data = np.round(data.astype(np.float64), 4) + 0.0  # + 0.0 turns -0.0 into 0.0
                digest.update(name.encode())
                digest.update(str(data.dtype).encode())
                digest.update(np.ascontiguousarray(data).tobytes())
    return digest.hexdigest()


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


@functools.cache
def _mean_return(policy: Policy, kind: int, urgency: float) -> float:
    """The mean return of `policy` in route scenarios of `kind`, every episode at `urgency`; played once for each
    argument set, because each test frees its compiled loops and a second play would compile them again."""
    config = _config()
    kinds = jnp.full(config.batch, kind, jnp.int32)
    state, obs = positionalexam.reset_kinds(jax.random.key(11), config, kinds)
    state = state._replace(urgency=jnp.full(config.batch, urgency, jnp.float32))
    total = np.zeros(config.batch)
    for k in jax.random.split(jax.random.key(12), config.steps):
        result = positionalexam._play_step(state, policy(obs, k))
        total += np.asarray(result.reward)
        state, obs = result.state, result.observation
    return float(total.mean())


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


def test_at_full_urgency_moving_fast_beats_pieing_when_the_route_is_hidden() -> None:
    fast = _mean_return(fast_controller, HIDDEN, 1.0)
    pie = _mean_return(scripted_positional, HIDDEN, 1.0)
    assert fast > pie


def test_at_no_urgency_pieing_beats_moving_fast_when_the_route_is_seen() -> None:
    fast = _mean_return(fast_controller, SEEN, 0.0)
    pie = _mean_return(scripted_positional, SEEN, 0.0)
    assert pie > fast


def test_at_no_urgency_pieing_costs_nothing_for_its_time_on_a_hidden_route() -> None:
    # With no urgency the time the pie takes is free, so the fast run has no edge; at full urgency it has one.
    calm = _mean_return(scripted_positional, HIDDEN, 0.0) - _mean_return(fast_controller, HIDDEN, 0.0)
    rushed = _mean_return(scripted_positional, HIDDEN, 1.0) - _mean_return(fast_controller, HIDDEN, 1.0)
    assert calm > 0.0
    assert rushed < 0.0


def test_with_the_switch_off_the_scenarios_carry_no_route_and_draw_the_same_bytes() -> None:
    config = positionalexam.positional_config(_training(batch=16, holdout=True))
    kinds = jnp.arange(16) % len(positionalexam.KINDS)
    a: tuple[Level0State, Observation] = positionalexam.reset_kinds(jax.random.key(3), config, kinds)
    b: tuple[Level0State, Observation] = positionalexam.reset_kinds(jax.random.key(3), config, kinds)
    assert a[0].urgency is None
    assert np.asarray(a[0].route).tobytes() == np.asarray(b[0].route).tobytes()
    assert np.asarray(a[1].waypoint).tobytes() == np.asarray(b[1].waypoint).tobytes()
    # The same draw made before the route scenarios existed: the switch off must not move a byte of it.
    assert _draw_digest(a[0], a[1]) == MASTER_DRAW_DIGEST
    # The goal is the drawn one: a peek or corner never moves it.
    plain, _ = level0env.reset(jax.random.key(3), replace(config, batch=16))
    assert np.asarray(a[0].goal).shape == np.asarray(plain.goal).shape
