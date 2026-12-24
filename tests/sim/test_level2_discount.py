"""Level 2 discounts a decision by the time to the next one, worked out by hand from known rewards."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from mapgen.sim import level2stage
from mapgen.sim.constants import TICK
from mapgen.sim.level2env import RewardWeights
from mapgen.sim.level2memory import MEMBER_SCORES, ROUND_SCORES

D = level2stage.DISCOUNT_PER_SECOND
EVERY = level2stage.SECOND_TICKS
SECOND = EVERY * TICK


def test_the_rows_of_a_play_in_one_call_are_discounted_by_the_time_between_decisions() -> None:
    """Five seconds, the last one cut in half. Decisions at seconds 0, 2 and 4; the first bot kills at seconds 1, 3
    and 4, each worth 1. The values are 0 and lambda is 1, so the targets are the discounted returns."""
    brought = {name: jnp.zeros((1, 5), jnp.int32) for name in ROUND_SCORES}
    brought |= {name: jnp.zeros((1, 5, 2), jnp.int32) for name in MEMBER_SCORES}
    brought["member_kills"] = brought["member_kills"].at[0, jnp.asarray([1, 3, 4]), 0].set(1)
    _, target, _ = level2stage._learned_rows(
        brought,
        jnp.zeros((1, 5, 2), jnp.int32),
        jnp.asarray([[True, False, True, False, True]]),
        jnp.zeros((1, 5, 2), jnp.float32),
        (jnp.int32(0), jnp.int32(4 * EVERY + EVERY // 2)),
        jnp.zeros(1),
        (jnp.float32(0.0), jnp.float32(1.0)),
        players=(0, 1),
        defends=False,
        weights=RewardWeights(life=1.0),
        every=EVERY,
        objectives=1,
    )
    last = 1.0
    middle = 1.0 + D ** (2 * SECOND) * last
    first = 1.0 + D ** (2 * SECOND) * middle
    np.testing.assert_allclose(np.asarray(target)[0, [0, 2, 4], 0], [first, middle, last], rtol=1e-6)
