"""The scripted attackers' route pick draws each route with chance in proportion to its weight."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxscripted import pick_weighted


def test_a_weighted_pick_follows_the_weights_and_never_picks_a_zero_weight() -> None:
    weights = jnp.asarray([0.5, 0.0, 0.3, 0.2], jnp.float32)
    picks = np.asarray(pick_weighted(jax.random.key(3), weights, 40_000))
    shares = np.bincount(picks, minlength=4) / picks.size
    assert shares[1] == 0.0
    # 40,000 picks: the standard error of a share is at most 0.0025, so 0.015 is six of them.
    np.testing.assert_allclose(shares, [0.5, 0.0, 0.3, 0.2], atol=0.015)


def test_weights_that_do_not_sum_to_one_are_scaled() -> None:
    picks = np.asarray(pick_weighted(jax.random.key(4), jnp.asarray([2.0, 6.0], jnp.float32), 40_000))
    np.testing.assert_allclose(np.bincount(picks, minlength=2) / picks.size, [0.25, 0.75], atol=0.015)
