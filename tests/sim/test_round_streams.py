"""The random draws of a round of level 1 do not depend on the size of the batch, and the two teams share none."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.sim import level1memory, level1recall
from mapgen.sim.level1env import _call_draws, _slow_errors
from mapgen.sim.settings import HABITS, PositionNoise
from mapgen.sim.skillknobs import TeamSkills

BOTS = 4  # two on each team
NOW = 7


def _remembered(rounds: int, team: int, noise: PositionNoise, now: int = NOW) -> dict[str, Any]:
    """What `team`'s two players know of the two enemies, all seen at the tick `now`."""
    shape, teams = (rounds, BOTS, BOTS), np.asarray([0, 0, 1, 1])
    players, enemies = np.flatnonzero(teams == team), np.flatnonzero(teams != team)
    skills, habits = TeamSkills(), np.ones((BOTS, len(HABITS)), np.float32)
    # No teammate has called an enemy out.
    memory = level1memory.setup(rounds, BOTS, skills=skills, seed=3, step=1, habits=habits)
    memory |= level1memory.events_setup(rounds, team, len(players), len(enemies))
    return level1recall.recall(
        level1recall.Rules(noise, None, None, 0, skills.mark_noise, grenades=False),
        team,
        level1recall.Tables(None, None, None, None, None),
        level1recall.Seats(players, enemies, teams != team, habits),
        level1recall.Moment(now, -1, -1),
        memory=memory,
        core={"alive": np.ones((rounds, BOTS), bool), "positions": np.zeros((rounds, BOTS, 3), np.float32)},
        sight={"last_tick": np.full(shape, now), "last_position": np.zeros((*shape, 3), np.float32)},
        errors=_slow_errors(3, now, team, (rounds, len(players), len(enemies), 3)).astype(np.float32),
        worn=None,
    )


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
