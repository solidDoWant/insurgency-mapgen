"""Which areas a throw reaches, as level 1 reads it."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.sim.level1areas import throw_reaches
from mapgen.sim.level1env import Level1Env


def reached_areas(env: Level1Env, area: int) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """R x A: whether a throw from `area` reaches each area in each round (areas as the batch numbers them)."""
    throws = env._throws_reach()
    assert throws is not None
    every = np.arange(len(env.sim_map.areas))
    rounds = env.config.rounds
    source, target = np.full((rounds, 1, 1), area), np.broadcast_to(every, (rounds, 1, len(every)))
    return np.asarray(throw_reaches(throws, source, target))[:, 0]
