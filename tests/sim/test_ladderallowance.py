"""The time allowance of a route over a ladder link, through the real environment."""

from __future__ import annotations

import jax
import numpy as np

from mapgen.sim import level0env, movementexam
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.jaxmotor import idle_intents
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
    # The goal is the route point the mover reaches after this share of the episode. The allowance is exact when the
    # mover's tightest ladder episode reaches its goal as the share ends: later means too small an allowance, and
    # more than a step to spare means one that is too large (each extra step of allowance is one `dt` of slack). The
    # mover is timed when it comes within the reach radius (64 units, the use key's range) of the goal, which is one
    # step before it stands on the goal, so the tightest episode has that step in hand besides.
    slack = [GOAL_FRACTION * n * config.dt - e["time"] for e, n in zip(episodes, lengths[0], strict=True)]
    assert min(slack) >= -0.005
    assert min(slack) <= config.dt * 1.5


def test_a_bot_waiting_at_a_ladder_foot_while_the_pace_point_climbs_is_not_charged_as_fallen() -> None:
    config = Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=32,
        episode_seconds=9.0,
        ladder_training=True,
        fixed_maps=(micro_map("ladder", 2, 0),),
        goal_ranges=True,
        with_target=False,
        terrain_shares={"ladder": 1.0},
        reward_weights={"path_error": 0.0, "hit": 0.0, "goal": 5.0, "time": 0.5, "fall": 20.0},
    )
    state, _ = level0env.reset(jax.random.key(0), config)
    # A bot that never moves stands at the foot while the pace point climbs the ladder.
    idle = idle_intents(config.batch)
    fallen = np.zeros(config.batch, bool)
    for _ in range(config.steps):
        result = level0env.step(state, idle)
        state = result.state
        fallen |= np.asarray(result.info.fell)
    assert not fallen.any()
