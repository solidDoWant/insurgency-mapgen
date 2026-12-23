"""`trace_only` ends a play that would not end by itself."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from tests.sim.trace_only import CALLS, LARGE, trace_only


def _large(x: jax.Array) -> jax.Array:
    for _ in range(LARGE + 1):
        x = x + 1
    return x


def test_a_play_that_waits_on_a_value_that_is_never_computed_fails() -> None:
    step, x = jax.jit(_large), jnp.zeros(())
    made = 0

    def play() -> None:
        nonlocal x, made
        # The zeros never reach the bound that this play waits for.
        while x < 1 and made <= 2 * CALLS:
            x, made = step(x), made + 1

    with trace_only(), pytest.raises(pytest.fail.Exception, match="The play does not end"):
        play()
    assert made == CALLS
