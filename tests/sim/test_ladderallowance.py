"""The time allowance of a route over a ladder link."""

import jax.numpy as jnp
import numpy as np

from mapgen.model.navgraph import LADDER_SPEED
from mapgen.sim import ladders
from mapgen.sim.level0env import LADDER_APPROACH_SECONDS, _timed_arc
from mapgen.sim.limits import MAX_SPEED


def test_ladder_link_allowance_counts_walk_approach_climb_and_dismount() -> None:
    centers = jnp.array([[0.0, 0.0, 0.0], [100.0, 0.0, 240.0]])
    links = jnp.array([[1], [0]], jnp.int32)
    ends = jnp.full((2, 1, 2, 3), jnp.nan).at[0, 0].set(jnp.array([[90.0, 0.0, 0.0], [90.0, 0.0, 240.0]]))
    arc = np.asarray(_timed_arc(centers, centers, links, ends))
    seconds = ladders.MOUNT_UP_SECONDS + 240.0 / LADDER_SPEED + ladders.DISMOUNT_UP_SECONDS
    assert LADDER_APPROACH_SECONDS == 0.5
    assert abs(arc[1] - (100.0 + MAX_SPEED * (0.5 + seconds))) < 1e-2
