"""The level-1 exam plays a cell's games in lockstep and gets the bytes of playing each game alone."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import jax
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim import level1exam, startup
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


_NET = AreaNet()
_PARAMS: list[Any] = []


def _learned(env: Level1Env, task: Task) -> Level1Policy:
    """One parameter set for every game, as a checkpoint under test has."""
    if not _PARAMS:
        obs = env.observation()
        _PARAMS.append(_NET.init(jax.random.PRNGKey(3), obs.area_features, obs.area_mask, flat_input(obs)))
    return LearnedLevel1Policy(_PARAMS[0], _NET)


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


def test_a_learned_policy_decides_for_all_running_games_in_one_call(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes: list[int] = []
    real = LearnedLevel1Policy.act_many

    def spy(self: LearnedLevel1Policy, observations: Any) -> Any:
        sizes.append(len(observations))
        return real(self, observations)

    monkeypatch.setattr(LearnedLevel1Policy, "act_many", spy)
    _play(_learned, False, lockstep=True)
    # Three groups of two seatings: the learner sits in all six games, and the first step has all six running.
    assert max(sizes) == 6


def test_the_ticker_advances_once_per_finished_game(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[int, int]] = []

    class Spy:
        def __init__(self, _what: str) -> None:
            pass

        def __call__(self, done: int, total: int) -> None:
            seen.append((done, total))

    monkeypatch.setattr(startup, "Ticker", Spy)
    _play(level1exam.scripted_benchmark, False, lockstep=True)
    assert [d for d, _ in seen] == [2 * i for i in range(1, 7)]
    assert {t for _, t in seen} == {12}
