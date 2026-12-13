"""The time allowance of a route over a ladder link, through the real environment."""

from __future__ import annotations

import numpy as np

from mapgen.sim import level0env, movementexam
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.level0env import GOAL_FRACTION, Level0Config
from mapgen.sim.micromaps import micro_map


def test_scripted_mover_reaches_a_ladder_goal_within_the_share_of_the_episode_the_goal_is_set_for() -> None:
    config = Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=64,
        episode_seconds=9.0,
        ladder_training=True,
        fixed_maps=(micro_map("ladder", 2, 0),),
        goal_ranges=True,
        with_target=False,
        terrain_shares={"ladder": 1.0},
    )
    lengths: list[np.ndarray] = []

    def note(state: level0env.Level0State) -> level0env.Level0State:
        lengths.append(np.asarray(state.steps))
        return state

    episodes = movementexam.play(level0env.walking_policy, config, 0, arrange=note)
    assert {e["kind"] for e in episodes} == {"ladder"}
    assert all(e["reached"] for e in episodes)
    # The goal is the route point the mover reaches after this share of the episode, so a mover that is slower
    # than the allowance on a ladder reaches it later, as the learner does on flat ground when it is slower.
    late = [
        (e["time"], GOAL_FRACTION * n * config.dt)
        for e, n in zip(episodes, lengths[0], strict=True)
        if e["time"] > GOAL_FRACTION * n * config.dt
    ]
    assert late == []
