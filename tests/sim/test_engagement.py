"""The engagement model on maps built in code."""

from __future__ import annotations

import numpy as np
import pytest

from mapgen.sim import bullet_hits
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.areageometry import Bools, Floats
from mapgen.sim.constants import TICK
from mapgen.sim.core import Batch
from mapgen.sim.engagement import Engagement
from mapgen.sim.guns import GUNS
from mapgen.sim.limits import AIM_MAX_ERROR_DEG
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.settings import EngagementParams
from tests.sim.support import OPEN_AIR, with_rays_like_nav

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


def _kills(
    *,
    gap: int = 200,
    rounds: int = 300,
    limit: float = 5.0,
    gait: str = "run",
    params: EngagementParams = DEFAULTS,
    weapons: tuple[str, str] = ("rifle", "rifle"),
    exposure: object = None,
    seed: int = 1,
) -> tuple[Batch, Engagement]:
    agents = [AgentSpec(2, ((0,),)), AgentSpec(3, ((1,),), gait=gait)]
    engagement = Engagement(weapons, params, exposure) if exposure else Engagement(weapons, params)  # type: ignore[arg-type]
    batch = Batch(
        _map(gap),
        agents,
        seed=seed,
        rounds=rounds,
        time_limit=limit,
        hooks=(engagement,),
        ends_on_arrival=False,
        mesh=OPEN_AIR,
    )
    batch.run()
    return batch, engagement


def _count(engagement: Engagement, killer: int) -> int:
    return sum(1 for r in engagement.kills for k in r if k.killer == killer)


def test_nobody_is_killed_before_the_reaction_time() -> None:
    _, engagement = _kills(params=EngagementParams(reaction_time=1.0), limit=0.9)
    assert _count(engagement, 0) + _count(engagement, 1) == 0
    _, engagement = _kills(params=EngagementParams(reaction_time=1.0), limit=5.0)
    assert min(k.time for r in engagement.kills for k in r) >= 1.0 - TICK


def test_a_close_enemy_is_killed_more_often_than_a_far_one() -> None:
    near = _count(_kills(gap=100, limit=1.0)[1], 0)
    far = _count(_kills(gap=4000, limit=1.0)[1], 0)
    assert near > far * 1.5


def test_a_crouching_target_is_hit_less_often() -> None:
    standing = _count(_kills(gait="run")[1], 0)
    crouching = _count(_kills(gait="crouch")[1], 0)
    assert crouching < standing


def test_a_target_with_no_exposure_is_never_hit() -> None:
    def none(batch: Batch, sight: Bools) -> Floats:
        return np.zeros(sight.shape)

    _, engagement = _kills(exposure=none)
    assert sum(len(r) for r in engagement.kills) == 0


def test_weapon_class_changes_the_kill_rate() -> None:
    sniper = _count(_kills(gap=3000, weapons=("sniper", "rifle"))[1], 0)
    shotgun = _count(_kills(gap=3000, weapons=("shotgun", "rifle"))[1], 0)
    assert sniper > shotgun


def test_a_dead_agent_stays_dead_and_stops_shooting() -> None:
    batch, engagement = _kills(rounds=50)
    for r, kills in enumerate(engagement.kills):
        victims = [k.victim for k in kills]
        assert len(set(victims)) == len(victims)
        assert not batch.alive[r].all() or not kills


def test_kills_of_a_round_do_not_depend_on_the_batch_size() -> None:
    _, one = _kills(rounds=1)
    _, many = _kills(rounds=40)
    assert one.kills[0] == many.kills[0]


def test_an_unknown_weapon_class_is_refused() -> None:
    with pytest.raises(ValueError, match="weapon class"):
        Engagement(("laser", "rifle"))


def test_the_measured_aim_never_misses_by_more_than_the_cap_even_point_blank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mapgen.sim.settings.HUMAN_AIM", True)
    seen: list[np.ndarray] = []
    real = bullet_hits.round_damage

    def spy(*args: object, **kwargs: np.ndarray) -> object:
        seen.extend([np.asarray(kwargs["yaw_error"]), np.asarray(kwargs["pitch_error"])])
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(bullet_hits, "round_damage", spy)
    cycle = GUNS["weapon_m4a1"].cycle
    assert cycle is not None
    engagement = Engagement(("rifle", "rifle"), bullet_weapons=["weapon_m4a1"] * 2, cycles=[cycle, cycle])
    agents = [AgentSpec(2, ((0,),)), AgentSpec(3, ((1,),))]
    Batch(
        _map(20),
        agents,
        seed=1,
        rounds=40,
        time_limit=5.0,
        hooks=(engagement,),
        ends_on_arrival=False,
        mesh=OPEN_AIR,
    ).run()
    errors = np.abs(np.concatenate(seen))
    cap = np.radians(AIM_MAX_ERROR_DEG)
    assert errors.size > 100
    assert errors.max() == pytest.approx(cap)
