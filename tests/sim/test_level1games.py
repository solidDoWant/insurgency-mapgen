"""Level-1 games stepped together give the bytes each gives stepped alone."""

from __future__ import annotations

import functools
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.jaxskills import MOVE_TO
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Action, Level1Config, Level1Env, no_action
from mapgen.sim.level1games import step_games
from mapgen.sim.map import SimMap
from mapgen.sim.regionmap import region_sim_map
from mapgen.sim.regions import Region
from tests.sim.test_level1env import _source

# Two regions of the fixture whose areas (5 and 6) and edges fall in the same buckets, with the same largest area
# id, the learners of each sent to its last area; the smaller one plays a shorter episode, so it finishes first.
SMALL, LARGE = (1, 2, 5, 9, 10), (1, 2, 3, 5, 9, 10)
SHORT, LONG = 0.8, 1.4


def _region(ids: tuple[int, ...]) -> SimMap:
    n = len(ids)
    region = Region("fixture", ids[0], ids, np.zeros((n, 3), np.float32), ((),) * n, np.eye(n, dtype=np.bool_))
    return region_sim_map(_source(), region)


@functools.cache
def _tables(ids: tuple[int, ...]) -> ExplosiveTables:
    return explosives.build_tables(_region(ids), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _env(stage: int, ids: tuple[int, ...], seconds: float, seed: int) -> Level1Env:
    config = Level1Config(
        stage=LEVEL1[stage].stage, learners=2, opponents_count=2, rounds=2, episode_seconds=seconds, combat=True
    )
    return Level1Env(_region(ids), config, seed, explosive_tables=_tables(ids))


def _goto(env: Level1Env, area: int) -> Action:
    base = no_action(env.learners)
    shape = (env.config.rounds, env.learners)
    return Action(
        jnp.full(shape, MOVE_TO, jnp.int32),
        jnp.full(shape, area, jnp.int32),
        jnp.broadcast_to(base.point, (*shape, *base.point.shape[1:])),
        jnp.broadcast_to(base.waypoints, (*shape, *base.waypoints.shape[1:])),
    )


def _bytes(value: Any) -> list[bytes]:
    return [np.asarray(leaf).tobytes() for leaf in value if leaf is not None]


@pytest.mark.parametrize("stage", [1, 3])
def test_games_stepped_together_match_each_game_stepped_alone(stage: int) -> None:
    def games() -> list[Level1Env]:
        return [_env(stage, SMALL, SHORT, 5), _env(stage, LARGE, LONG, 6)]

    alone, together = games(), games()
    actions = [_goto(env, max(a.id for a in env.sim_map.areas)) for env in together]
    reports = [LEARNER_TEAM, OPPONENT_TEAM]
    steps = 0
    while not all(env.done for env in together):
        expected = [
            env.step(action, None, report) if not env.done else None
            for env, action, report in zip(alone, actions, reports, strict=True)
        ]
        got = step_games(together, actions, [None, None], reports)
        steps += 1
        for a, t, want, info in zip(alone, together, expected, got, strict=True):
            if want is None:
                continue
            assert _bytes(info) == _bytes(want)
            for team in (LEARNER_TEAM, OPPONENT_TEAM):
                assert _bytes(t.observation(team)) == _bytes(a.observation(team))
    # The short game finished first and stayed as it was while the long one played on.
    assert together[0].batch.tick < together[1].batch.tick
    assert steps == round(LONG / 0.1)
    # The steps played something: the learners moved.
    first = together[1].batch.state["positions"]
    assert not np.array_equal(np.asarray(first), np.asarray(_env(stage, LARGE, LONG, 6).batch.state["positions"]))
