"""The fall term charges the health a fall costs, and nothing else."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env
from mapgen.sim.hullfield import FALL_FULL_HEALTH, GRAVITY, SAFE_DROP
from mapgen.sim.jaxmotor import idle_intents
from tests.sim.test_hullfall import SPACING, _ledge_yard

FALL = 20.0
# A drop that costs 20 of the 100 health: it lands at a fifth of the way from the safe speed to the fatal one.
COSTS_20 = (560.0 + 0.2 * (720.0 - 560.0)) ** 2 / (2.0 * GRAVITY)


def _walked_off(top: float, falling: bool) -> level0env.StepResult:
    """Every step of two bots that walk off a ledge `top` high, one with its feet already on the ground below."""
    config = replace(
        level0env.Level0Config(
            batch=2,
            episode_seconds=6.0,
            falling=falling,
            with_target=False,
            reward_weights={"path_error": 0.0, "hit": 0.0, "fall": FALL},
        ),
        region_sources={"ledge_coop": _ledge_yard(top=top)},
        region_count=1,
        held_out=(),
    )
    state, _ = level0env.reset(jax.random.key(3), config)
    starts = jnp.array([[SPACING, 0.0, top], [2 * SPACING, 0.0, 0.0]], jnp.float32)
    state = state._replace(motors=state.motors._replace(position=state.motors.position.at[:, 0].set(starts)))
    action = idle_intents(2)._replace(
        has_move_point=jnp.ones(2, jnp.bool_), move_point=jnp.tile(jnp.array([400.0, 0.0, 0.0], jnp.float32), (2, 1))
    )

    def step(carry: level0env.Level0State, _: None) -> tuple[level0env.Level0State, level0env.StepResult]:
        result = level0env.step(carry, action)
        return result.state, result._replace(state=result.state.motors.position[:, 0])

    results: level0env.StepResult = jax.jit(lambda s: jax.lax.scan(step, s, None, length=config.steps)[1])(state)
    return results


@pytest.mark.parametrize("falling", [True, False])
def test_a_drop_that_costs_20_health_charges_20_and_a_safe_one_nothing(falling: bool) -> None:
    played = _walked_off(COSTS_20, falling)
    assert np.asarray(played.state)[-1, 0, 2] == pytest.approx(0.0, abs=1e-3)
    lost = np.asarray(played.info.fall_health).sum(axis=0)
    # The bot stands a few hundredths of a unit into the ledge, so its drop is that much shorter.
    assert lost == pytest.approx([20.0, 0.0], abs=0.05)
    assert np.asarray(played.reward).sum(axis=0) == pytest.approx(-FALL * lost / FALL_FULL_HEALTH, abs=1e-3)
    # The charge comes once, on the step the bot lands.
    assert np.asarray(played.info.fell).sum(axis=0).tolist() == [1, 0]
    # A drop well below the route's own height that costs no health: the bot stays below for the rest of the episode.
    assert SAFE_DROP - 10.0 > 96.0
    safe = _walked_off(SAFE_DROP - 10.0, falling)
    assert np.asarray(safe.state)[-1, 0, 2] == pytest.approx(0.0, abs=1e-3)
    assert not np.asarray(safe.reward).any()
