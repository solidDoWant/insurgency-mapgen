from __future__ import annotations

import jax
import numpy as np

from mapgen.sim import level0env, movementexam
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.hullfield import SAFE_DROP
from mapgen.sim.jaxmotor import IntentArrays, idle_intents
from mapgen.sim.level0env import Level0Config
from mapgen.sim.micromaps import micro_map


def _stand_still(obs: level0env.Observation, key: jax.Array) -> IntentArrays:
    return idle_intents(obs.time.shape[0])


def _config() -> Level0Config:
    return Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=32,
        episode_seconds=9.0,
        ladder_training=True,
        fixed_maps=(micro_map("ladder", 2, 0),),
        goal_ranges=True,
        with_target=False,
        terrain_shares={"ladder": 1.0},
    )


def test_a_bot_waiting_at_the_foot_while_the_route_climbs_has_not_fallen() -> None:
    episodes = movementexam.play(_stand_still, _config(), 0)
    ladders = [e for e in episodes if e["kind"] == "ladder"]
    waiting = [e for e in ladders if not e["reached"]]
    assert len(waiting) >= 8
    assert not any(e["fell"] for e in waiting)


def test_the_fall_floor_counts_only_the_ladders_the_route_takes() -> None:
    state, _ = level0env.reset(jax.random.key(0), _config())
    ends = np.asarray(state.ladder_ends[int(state.map_id[0])])
    area, slot = map(int, np.argwhere(~np.isnan(ends[:, :, 0, 0]))[0])
    far = int(np.asarray(state.links[int(state.map_id[0])])[area, slot])
    starts = np.full((int(state.map_id.shape[0]), 3), 500.0)
    lowest = float(np.nanmin(ends[area, slot, :, 2]))
    batch = starts.shape[0]
    crosses = movementexam.ladder_floors(state, [[area]] * batch, starts)
    takes = movementexam.ladder_floors(state, [[area, far]] * batch, starts)
    assert (crosses == 500.0).all()
    assert (takes == lowest).all()


def test_a_drop_counts_as_a_fall_only_above_the_safe_height() -> None:
    before = np.array([[0.0, 0.0, 400.0]] * 3)
    after = np.array([[0.0, 0.0, 400.0 - SAFE_DROP], [0.0, 0.0, 400.0 - SAFE_DROP - 1.0], [0.0, 0.0, 8.0]])
    assert movementexam.dropped_past_safe_height(before, after).tolist() == [False, True, True]
