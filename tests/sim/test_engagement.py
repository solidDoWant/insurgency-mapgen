"""The engagement model on maps built in code."""

from __future__ import annotations

import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.settings import EngagementParams
from tests.sim.support import with_rays_like_nav

DEFAULTS = EngagementParams()


def _map(gap: int) -> SimMap:
    """Two areas that see each other, `gap` units between their centres."""
    areas = tuple(
        SimArea(
            i,
            (i * gap, 50.0, 0.0),
            0,
            ((i * gap - 50, 0, 0), (i * gap + 50, 0, 0), (i * gap + 50, 100, 0), (i * gap - 50, 100, 0)),
            None,
        )
        for i in (0, 1)
    )
    edges = (SimEdge(0, 1, float(gap), gap / 220, "walk"), SimEdge(1, 0, float(gap), gap / 220, "walk"))
    return with_rays_like_nav(SimMap("code_map", 2, areas, edges, visibility_matrix([0, 1], {0: [1], 1: [0]}), ()))


def _alive(
    *,
    gap: int = 200,
    rounds: int = 300,
    limit: float = 5.0,
    gait: str = "run",
    params: EngagementParams = DEFAULTS,
    weapons: tuple[str, str] = ("rifle", "rifle"),
    seed: int = 1,
) -> np.ndarray:
    """The alive flags (rounds x 2) at the end of the rounds."""
    agents = [AgentSpec(2, ((0,),)), AgentSpec(3, ((1,),), gait=gait)]
    batch = JaxBatch(
        _map(gap),
        agents,
        seed=seed,
        rounds=rounds,
        time_limit=limit,
        hooks=(JaxEngagement(weapons, params),),
        ends_on_arrival=False,
    )
    batch.run()
    return np.asarray(batch.state["alive"])


def _count(alive: np.ndarray, victim: int) -> int:
    return int((~alive[:, victim]).sum())


def test_nobody_is_killed_before_the_reaction_time() -> None:
    alive = _alive(params=EngagementParams(reaction_time=1.0), limit=0.9)
    assert _count(alive, 0) + _count(alive, 1) == 0
    assert _count(_alive(params=EngagementParams(reaction_time=1.0), limit=5.0), 1) > 0


def test_a_close_enemy_is_killed_more_often_than_a_far_one() -> None:
    near = _count(_alive(gap=100, limit=1.0), 1)
    far = _count(_alive(gap=4000, limit=1.0), 1)
    assert near > far * 1.5


def test_a_crouching_target_is_hit_less_often() -> None:
    standing = _count(_alive(gait="run"), 1)
    crouching = _count(_alive(gait="crouch"), 1)
    assert crouching < standing


def test_weapon_class_changes_the_kill_rate() -> None:
    sniper = _count(_alive(gap=3000, weapons=("sniper", "rifle")), 1)
    shotgun = _count(_alive(gap=3000, weapons=("shotgun", "rifle")), 1)
    assert sniper > shotgun


def test_a_round_does_not_depend_on_the_batch_size() -> None:
    assert (_alive(rounds=1)[0] == _alive(rounds=40)[0]).all()


def test_an_unknown_weapon_class_is_refused() -> None:
    with pytest.raises(ValueError, match="weapon class"):
        JaxEngagement(("laser", "rifle"))
