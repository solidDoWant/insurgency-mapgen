"""The random draws of a round of level 1 do not depend on the size of the batch, and the two teams share none."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from mapgen.sim.jaxsightmemory import NEVER
from mapgen.sim.level1env import Level1Env, _call_draws
from mapgen.sim.settings import Concealment, Darkness, Glare, PositionNoise
from mapgen.sim.skillknobs import TeamSkills

BOTS = 4  # two on each team
NOW = 7


def _remembered(rounds: int, team: int, noise: PositionNoise) -> dict[str, Any]:
    """What `team`'s two players know of the two enemies, all seen now, when a miss of each kind has an even chance."""
    shape = (rounds, BOTS, BOTS)
    memory = {
        "last_tick": np.full(shape, NOW),
        "last_position": np.zeros((*shape, 3)),
    }
    hook = object()
    half = np.full((rounds, 2, 2), 0.5)
    env: Any = SimpleNamespace(
        seed=3,
        config=SimpleNamespace(position_noise=noise, team_skills=TeamSkills()),
        batch=SimpleNamespace(
            hooks=(hook,),
            hook_state=[memory],
            tick=NOW,
            team=np.asarray([0, 0, 1, 1]),
            state={"positions": np.zeros((rounds, BOTS, 3))},
        ),
        _memory=hook,
        _told_tick=np.full(shape, NEVER),
        _told_position=np.zeros((*shape, 3)),
        _remembered_cover=lambda *_: half,
        _glare_miss=lambda *_: half,
        _dark_share=lambda *_: half,
    )
    players = np.flatnonzero(env.batch.team == team)
    return Level1Env._remembered(env, players, env.batch.team != team)


def test_a_round_draws_the_same_errors_and_misses_in_a_batch_of_any_size() -> None:
    noise = PositionNoise(concealment=Concealment(miss_per_depth=1.0), darkness=Darkness(), glare=Glare())
    few, many = (_remembered(rounds, 0, noise) for rounds in (3, 60))
    for name in ("enemy_position", "enemy_in_sight"):
        assert np.array_equal(np.asarray(few[name]), np.asarray(many[name])[:3]), name
    seen = np.asarray(many["enemy_in_sight"])
    assert seen.any()
    assert not seen.all()
    assert np.array_equal(_call_draws(3, NOW, (3, 4, 5)), _call_draws(3, NOW, (6, 4, 5))[:, :3])


def test_the_same_slot_of_the_two_teams_has_errors_of_its_own() -> None:
    ours, theirs = (np.asarray(_remembered(400, team, PositionNoise())["enemy_position"]).ravel() for team in (0, 1))
    assert abs(np.corrcoef(ours, theirs)[0, 1]) < 0.1
