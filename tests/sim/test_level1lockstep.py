"""The level-1 exam plays a cell's games in lockstep and gets the bytes of playing each game alone."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import jax
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim import level1exam
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.level0hook import scripted_level0
from mapgen.sim.level1areanet import AreaNet
from mapgen.sim.level1blast import BlastTally
from mapgen.sim.level1concentration import Concentration
from mapgen.sim.level1env import Level0Plug, Level1Config, Level1Env
from mapgen.sim.level1exam import LiveLevel0, Task
from mapgen.sim.level1learned import LearnedLevel1Policy, flat_input
from mapgen.sim.level1observations import Counts, observations
from mapgen.sim.level1policy import Level1Policy
from mapgen.sim.settings import GameSettings
from tests.sim.test_level0hook import _fixture_field
from tests.sim.test_level1env import _region_map, _tables

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")

CONFIG = Level1Config(
    stage=LEVEL1[1].stage,
    learners=2,
    opponents_count=2,
    rounds=2,
    episode_seconds=3.0,
    bullet_damage=True,
    live_grenades=True,
    area_rows=6,
)
GAMES = 12  # three groups of two seatings, two rounds each


def _learned(env: Level1Env, task: Task) -> Level1Policy:
    obs = env.observation()
    net = AreaNet()
    params = net.init(jax.random.PRNGKey(3), obs.area_features, obs.area_mask, flat_input(obs))
    return LearnedLevel1Policy(params, net)


def _live() -> LiveLevel0:
    return LiveLevel0(Level0Plug(scripted_level0), lambda _m: _fixture_field())


def _play(learner: Any, live: bool, lockstep: bool, **kw: Any) -> bytes:
    counts, concentrated, blasts = Counts(), Concentration(), BlastTally()
    cell = level1exam.play_cell(
        [_region_map()],
        CONFIG,
        learner,
        level1exam.scripted_benchmark,
        skill="mid",
        settings=GameSettings(),
        games=GAMES,
        seed=level1exam.EXAM_SEED,
        tables_for=lambda _m: _tables(),
        observed=counts,
        concentrated=concentrated,
        blasts=blasts,
        level0=_live() if live else None,
        lockstep=lockstep,
        **kw,
    )
    document = {
        "cell": cell,
        "observations": observations(counts),
        "concentration": concentrated.report(),
        "blasts": blasts.report(),
    }
    return dumps(document)


@pytest.mark.parametrize("live", [False, True], ids=["no_level0", "live_level0"])
@pytest.mark.parametrize("learner", [level1exam.scripted_benchmark, _learned], ids=["scripted", "learned"])
def test_lockstep_play_cell_matches_each_game_played_alone(learner: Callable[..., Any], live: bool) -> None:
    alone = _play(learner, live, lockstep=False)
    together = _play(learner, live, lockstep=True)
    assert json.loads(alone)["cell"]["games"] == GAMES
    assert together == alone
