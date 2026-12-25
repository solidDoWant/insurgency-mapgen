"""Level-1 games stepped together give the bytes each gives stepped alone."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.jaxbatch import DeviceState
from mapgen.sim.jaxskills import MOVE_TO
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Action, Level1Config, Level1Env, no_action
from mapgen.sim.level1games import step_games
from mapgen.sim.map import SimMap
from mapgen.sim.regionmap import region_sim_map
from mapgen.sim.regions import Region
from tests.sim.jax_support import count_host_copies, state_bytes
from tests.sim.test_level1env import _source

# Two regions of the fixture whose areas (5 and 6) and edges fall in the same buckets, with the same largest area
# id, the learners of each sent to its last area; the smaller one plays a shorter episode, so it finishes first.
SMALL, LARGE = (1, 2, 5, 9, 10), (1, 2, 3, 5, 9, 10)
# Two regions of four areas whose largest area ids differ (9 and 10), so the tables looked up by area id differ in
# length before they are padded to their bucket.
ENDS_AT_9, ENDS_AT_10 = (1, 3, 5, 9), (1, 3, 5, 10)
SHORT, LONG = 0.8, 1.4


# Environments of different servers play side by side.
pytestmark = pytest.mark.drawn_server


def _region(ids: tuple[int, ...]) -> SimMap:
    n = len(ids)
    region = Region("fixture", ids[0], ids, np.zeros((n, 3), np.float32), ((),) * n, np.eye(n, dtype=np.bool_))
    # Without the links the export infers: with them, the larger region's edges fall in the next bucket.
    source = _source()
    return region_sim_map(replace(source, edges=tuple(e for e in source.edges if not e.inferred)), region)


@functools.cache
def _tables(ids: tuple[int, ...]) -> ExplosiveTables:
    return explosives.build_tables(_region(ids), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _env(stage: int, ids: tuple[int, ...], seconds: float, seed: int, **kw: Any) -> Level1Env:
    config = Level1Config(
        stage=LEVEL1[stage].stage, learners=2, opponents_count=2, rounds=2, episode_seconds=seconds, combat=True, **kw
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


def _play_alone_and_together(
    games: Any, actions: list[Action], opponent_actions: list[Action | None], reports: list[int]
) -> tuple[list[Level1Env], int]:
    """Step two sets of the same `games` until all are done, one env at a time and with `step_games`, and compare
    every step's info and both teams' observations as bytes. Returns the envs stepped together and the steps."""
    alone, together = games(), games()
    steps = 0
    while not all(env.done for env in together):
        expected = [
            env.step(action, opponent, report) if not env.done else None
            for env, action, opponent, report in zip(alone, actions, opponent_actions, reports, strict=True)
        ]
        got = step_games(together, actions, opponent_actions, reports)
        steps += 1
        for a, t, want, info in zip(alone, together, expected, got, strict=True):
            if want is None:
                continue
            assert _bytes(info) == _bytes(want)
            for team in (LEARNER_TEAM, OPPONENT_TEAM):
                assert _bytes(t.observation(team)) == _bytes(a.observation(team))
    return together, steps


@pytest.mark.parametrize("stage", [1, 3])
def test_games_stepped_together_match_each_game_stepped_alone(stage: int) -> None:
    def games() -> list[Level1Env]:
        return [_env(stage, SMALL, SHORT, 5), _env(stage, LARGE, LONG, 6)]

    actions = [_goto(env, max(a.id for a in env.sim_map.areas)) for env in games()]
    together, steps = _play_alone_and_together(games, actions, [None, None], [LEARNER_TEAM, OPPONENT_TEAM])
    # The short game finished first and stayed as it was while the long one played on.
    assert together[0].batch.tick < together[1].batch.tick
    assert steps == round(LONG / 0.1)
    # The steps played something: the learners moved.
    first = together[1].batch.state["positions"]
    assert not np.array_equal(np.asarray(first), np.asarray(_env(stage, LARGE, LONG, 6).batch.state["positions"]))


def test_games_with_goal_opponents_stepped_together_match_each_game_stepped_alone() -> None:
    def games() -> list[Level1Env]:
        return [_env(1, ENDS_AT_9, SHORT, 5, opponents="goals"), _env(1, ENDS_AT_10, LONG, 6, opponents="goals")]

    # The learners go to the last area and the opponents to the first, so both teams move on their orders.
    actions = [_goto(env, max(a.id for a in env.sim_map.areas)) for env in games()]
    opponents: list[Action | None] = [_goto(env, min(a.id for a in env.sim_map.areas)) for env in games()]
    start = [np.asarray(env.batch.state["positions"]).copy() for env in games()]
    together, _ = _play_alone_and_together(games, actions, opponents, [LEARNER_TEAM, OPPONENT_TEAM])
    for env, before in zip(together, start, strict=True):
        opponent = np.flatnonzero(env.batch.team == OPPONENT_TEAM)
        moved = np.linalg.norm(np.asarray(env.batch.state["positions"])[:, opponent] - before[:, opponent], axis=-1)
        assert (moved > 1.0).any()


def _all_state_bytes(envs: list[Level1Env]) -> int:
    return state_bytes(*(s for env in envs for s in (env.batch.state, *env.batch.hook_state)))


@pytest.mark.parametrize("together", [True, False])
def test_a_decision_step_copies_far_less_than_the_game_state_to_the_host(
    together: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    envs = [_env(1, SMALL, LONG, 5), _env(1, LARGE, LONG, 6)]
    actions: list[Action | None] = [_goto(env, max(a.id for a in env.sim_map.areas)) for env in envs]
    reports = [LEARNER_TEAM, OPPONENT_TEAM]

    def decision_step() -> None:
        if together:
            step_games(envs, actions, [None, None], reports)
        else:
            for env, action, report in zip(envs, actions, reports, strict=True):
                env.step(action, None, report)

    decision_step()
    full = _all_state_bytes(envs)
    copied = count_host_copies(monkeypatch)
    decision_step()
    # The step reads a few small entries (who is alive, health, positions): far less than the core and hook states,
    # and most entries of the core state never leave the device.
    assert sum(copied) < full // 4
    for env in envs:
        assert isinstance(env.batch.state, DeviceState)
        assert len(env.batch.state.on_device()) > len(env.batch.state) // 2
