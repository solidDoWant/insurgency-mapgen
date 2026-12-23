"""The random draws of a round of level 1 do not depend on the size of the batch, and the two teams share none."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from mapgen.sim.jaxsightmemory import NEVER
from mapgen.sim.level1env import Level1Env, _call_draws
from mapgen.sim.settings import PositionNoise
from mapgen.sim.skillknobs import TeamSkills

BOTS = 4  # two on each team
NOW = 7


def _remembered(rounds: int, team: int, noise: PositionNoise, now: int = NOW) -> dict[str, Any]:
    """What `team`'s two players know of the two enemies, all seen at the tick `now`."""
    shape = (rounds, BOTS, BOTS)
    memory = {
        "last_tick": np.full(shape, now),
        "last_position": np.zeros((*shape, 3)),
    }
    hook = object()
    env: Any = SimpleNamespace(
        seed=3,
        config=SimpleNamespace(position_noise=noise, team_skills=TeamSkills()),
        batch=SimpleNamespace(
            hooks=(hook,),
            low_light=None,
            hook_state=[memory],
            tick=now,
            team=np.asarray([0, 0, 1, 1]),
            state={"positions": np.zeros((rounds, BOTS, 3))},
        ),
        _memory=hook,
        _habit=lambda name: np.ones(BOTS),
        # No teammate has called an enemy out.
        _told_tick=np.full(shape, NEVER),
        _told_position=np.zeros((*shape, 3)),
        _marked_tick=np.full(shape, NEVER),
        _marked_position=np.zeros((*shape, 3)),
    )
    players = np.flatnonzero(env.batch.team == team)
    return Level1Env._remembered(env, players, env.batch.team != team)


def test_a_round_draws_the_same_errors_and_callouts_in_a_batch_of_any_size() -> None:
    few, many = (np.asarray(_remembered(rounds, 0, PositionNoise())["enemy_position"]) for rounds in (3, 60))
    assert np.array_equal(few, many[:3])
    assert np.array_equal(_call_draws(3, NOW, (3, 4, 5)), _call_draws(3, NOW, (6, 4, 5))[:, :3])


def test_ten_looks_at_a_still_enemy_place_it_not_much_better_than_one() -> None:
    readings = np.stack([np.asarray(_remembered(400, 0, PositionNoise(), t)["enemy_position"]) for t in range(40, 50)])
    one, ten = readings[0].std(), readings.mean(axis=0).std()
    assert one == pytest.approx(PositionNoise().near, rel=0.1)
    assert ten > 0.75 * one  # ten errors of their own would leave 0.32
    # The error does change: later looks are of another draw.
    later = np.asarray(_remembered(400, 0, PositionNoise(), 90)["enemy_position"])
    assert abs(np.corrcoef(readings[0].ravel(), later.ravel())[0, 1]) < 0.1


def test_the_same_slot_of_the_two_teams_has_errors_of_its_own() -> None:
    ours, theirs = (np.asarray(_remembered(400, team, PositionNoise())["enemy_position"]).ravel() for team in (0, 1))
    assert abs(np.corrcoef(ours, theirs)[0, 1]) < 0.1
