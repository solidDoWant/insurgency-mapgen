"""What the simulator plays, as one value for each level and for `play`.

A value that differs says only that what is played has changed. It does not say that anything is wrong: a changed rule
changes it, and it cannot tell a right change from a wrong one. So this file is no gate: it is skipped unless
PLAYED_VALUES=1 is set. One agent runs it on master from time to time, finds the change that moved a value, checks that
its pull request names the rule, and pins the new value."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim import level0env, play
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.level1env import Level1Config, Level1Env
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env, scripted_commander
from mapgen.sim.screen import load_sim_map
from mapgen.sim.workload import objective_scenario
from tests.sim import level0_shared
from tests.sim.jax_support import corridor_map
from tests.sim.test_level1env import _goto, _region_map, _tables

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"

pytestmark = pytest.mark.skipif(
    os.environ.get("PLAYED_VALUES") != "1",
    reason="says only that the play changed, not that it is wrong: whoever tracks the played values on master runs it "
    "with PLAYED_VALUES=1",
)

PLAYED = {
    "level 0": "a318498424d01d0e",
    "level 1": "48169263fdf6bb5d",
    "level 2": "398797d67de9c255",
    "play": "5bed71de64504cad",
}


def _value(arrays: Iterable[Any]) -> str:
    """A short digest of `arrays`. Floats count to 3 decimals, so the last bits of a compile do not."""
    digest = hashlib.sha256()
    for array in map(np.asarray, arrays):
        # `+ 0.0` makes the -0.0 that rounding gives a 0.0.
        digest.update((np.round(array.astype(np.float64), 3) + 0.0 if array.dtype.kind == "f" else array).tobytes())
    return digest.hexdigest()[:16]


def _level0() -> str:
    """64 episodes with a gun, orders and a target that takes damage and fires back."""
    config = level0env.Level0Config(
        batch=64,
        episode_seconds=3.0,
        map_seeds=2,
        guns="full",
        orders=True,
        falling=True,
        target_health=True,
        target_fires=True,
    )
    played = level0_shared.play(5, config, level0env.scripted_policy)
    seen, info = played.observations, played.info
    return _value([seen.position, seen.yaw, seen.pitch, info.shots, info.hit, info.damage, info.taken, info.reached])


def _of_batch(env: Level1Env | Level2Env) -> str:
    """Where everyone stands and looks, their health, who lives and how many rounds each has loaded."""
    state = env.batch.state
    return _value([env.batch.positions, *(state[name] for name in ("view", "health", "alive", "ammo_estimate"))])


def _level1() -> str:
    """Fifteen seconds of two against two with drops: the opponents shoot, the learners go to the farthest area."""
    config = Level1Config(
        stage=LEVEL1[2].stage,
        learners=2,
        opponents_count=2,
        rounds=8,
        episode_seconds=15.0,
        contract=True,
        area_rows=6,
        opponents="shooting",
    )
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    target = max(area.id for area in env.sim_map.areas)
    env.play(lambda _: _goto(env, target), seconds=15.0)
    return _of_batch(env)


def _level2() -> str:
    """Twenty seconds of three against three on the fixture map, led by the scripted commander."""
    env = Level2Env(load_sim_map(BSP), Level2Config(stage=LEVEL2_STAGES[1], attackers=3, defenders=3, rounds=4), 5)
    env.play(scripted_commander(env.sim_map), seconds=20.0)
    return _of_batch(env)


def _play() -> str:
    """Four whole rounds of two against two in the corridor, one of them tick by tick."""
    scenario = objective_scenario(corridor_map(), 2, 2, time_limit=60.0)
    _, arrays, records = play.play(scenario, seed=5, rounds=4, record=[0])
    ends = [arrays[name] for name in ("outcome", "ended_at", "stage_done", "alive_at_end", "positions_at_end")]
    return _value([*ends, *(records[0][name] for name in ("positions", "aim", "alive"))])


@pytest.mark.parametrize(
    ("name", "played"), [("level 0", _level0), ("level 1", _level1), ("level 2", _level2), ("play", _play)]
)
def test_what_is_played_is_what_was_played_before(name: str, played: Callable[[], str]) -> None:
    value = played()
    assert value == PLAYED[name], (
        f"What {name} plays has changed. This is no fault by itself. Find the change that did it and the rule it "
        f'names, then pin the new value in PLAYED: "{name}": "{value}",'
    )
