from __future__ import annotations

import jax
import numpy as np

from mapgen.sim import level0env, movementexam
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.level0env import Level0Config
from mapgen.sim.micromaps import micro_map

BATCH = 256
SHARE = 0.35


def _ladder_starts(config: Level0Config, seed: int) -> int:
    state, _ = level0env.reset(jax.random.key(seed), config)
    maps = config.maps()
    route = np.asarray(state.route)
    count = 0
    for i, m in enumerate(int(x) for x in np.asarray(state.map_id)):
        areas = movementexam._area_walk(maps[m], route[i, :2])
        count += movementexam.route_terrain(maps[m], areas) == "ladder"
    return count


def test_a_rejected_ladder_setup_is_drawn_again_as_a_ladder_setup() -> None:
    # On this short map a route that climbs the ladder and comes back leaves the goal beside the start, and such a
    # setup is drawn again.
    config = Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=BATCH,
        episode_seconds=9.0,
        ladder_training=True,
        fixed_maps=(micro_map("ladder", 2, 0), micro_map("corridor", 8, 0)),
        goal_ranges=True,
        with_target=False,
        terrain_shares={"ladder": SHARE},
    )
    _, _, setups = level0env.reset_counted(jax.random.key(0), config)
    assert int(np.asarray(setups.rejected)[0]) >= 50
    counts = [_ladder_starts(config, seed) for seed in range(3)]
    # Binomial(256, 0.35): mean 89.6, sd 7.6. Redraws that forget the kind leave about 35 (32 to 39 measured).
    assert min(counts) >= 70, counts
