"""Every bot of level 1 moves through the motor, whether or not a learned level 0 plays the learners."""

from __future__ import annotations

import numpy as np
import pytest

from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.level1env import Action, Level1Config, Level1Env, no_action
from tests.sim.test_level1env import _region_map, _tables

pytestmark = pytest.mark.xdist_group("heavy-sim-files")


def test_without_a_learned_level_0_every_bot_of_both_teams_is_moved_by_the_motor() -> None:
    config = Level1Config(stage=LEVEL1[0].stage, learners=2, opponents_count=2, rounds=1, episode_seconds=30.0)
    env = Level1Env(_region_map(), config, 5, explosive_tables=_tables())
    assert np.asarray(env.batch.state["motor_driven"]).all()
    base = no_action(env.learners)
    idle = Action(*(np.broadcast_to(np.asarray(v), (1, *np.shape(v))) for v in base[:4]))
    for _ in range(3):
        env.step(idle)
    # The motor wrote each bot's view: a bot on the nav-edge walk has none.
    assert not np.isnan(np.asarray(env.batch.state["view"])[0]).any()
