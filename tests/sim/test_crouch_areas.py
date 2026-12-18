"""A player in a crouch-only nav area is crouched: lower eyes for sight, a crouched target for hits."""

from __future__ import annotations

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.model.exposure import CROUCH_EYE_HEIGHT
from mapgen.model.nav import AreaAttribute
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.core import Batch
from mapgen.sim.engagement import Engagement
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.settings import EngagementParams
from tests.sim.support import OPEN_AIR

# A wall between the crouched eye and the standing one: it hides only the crouched eye.
WALL_HEIGHT = 50.0


def _map(attributes: int, *, rays: bool = True) -> SimMap:
    """Area 0 at x = 0 (with `attributes`) and an open area 1 at x = 800, linked both ways."""
    areas = tuple(
        SimArea(
            i,
            (i * 800.0, 50.0, 0.0),
            attributes if i == 0 else 0,
            ((i * 800.0 - 50, 0, 0), (i * 800.0 + 50, 0, 0), (i * 800.0 + 50, 100, 0), (i * 800.0 - 50, 100, 0)),
            None,
        )
        for i in (0, 1)
    )
    linked = visibility_matrix([0, 1], {0: [1], 1: [0]})
    edges = (SimEdge(0, 1, 800.0, 2.0, "walk"), SimEdge(1, 0, 800.0, 2.0, "walk"))
    return SimMap("crouch", 2, areas, edges, linked, (), ray_visibility=linked if rays else None)


def _wall() -> CollisionMesh:
    """A wall just outside area 0, `WALL_HEIGHT` high."""
    vertices = [(60, -1000, -10), (60, 1000, -10), (60, 1000, WALL_HEIGHT), (60, -1000, WALL_HEIGHT)]
    return CollisionMesh(vertices, [(0, 1, 2), (0, 2, 3)])


def test_the_wall_is_between_the_crouched_and_the_standing_eye() -> None:
    assert CROUCH_EYE_HEIGHT < WALL_HEIGHT < 64.0


def test_rays_from_and_to_a_crouch_area_start_at_the_crouched_eye() -> None:
    crouch = _map(AreaAttribute.CROUCH, rays=False)
    standing = _map(0, rays=False)
    assert not crouch.ray_sees(_wall(), 0, 1)
    assert not crouch.ray_sees(_wall(), 1, 0)
    assert standing.ray_sees(_wall(), 0, 1)
    assert standing.ray_sees(_wall(), 1, 0)


def test_the_ray_matrix_uses_the_crouched_eye_in_a_crouch_area() -> None:
    crouch = _map(AreaAttribute.CROUCH, rays=False).with_ray_visibility(_wall())
    standing = _map(0, rays=False).with_ray_visibility(_wall())
    assert not crouch.ray_visible(0, 1)
    assert not crouch.ray_visible(1, 0)
    assert standing.ray_visible(0, 1)


def _first_seen(sim: SimMap, mesh: CollisionMesh) -> np.ndarray:
    agents = [AgentSpec(2, ((0,),)), AgentSpec(3, ((1,),))]
    batch = Batch(sim, agents, seed=1, rounds=1, time_limit=1.0, mesh=mesh, ends_on_arrival=False)
    batch.run()
    return batch.first_seen_time


def test_an_agent_in_a_crouch_area_is_seen_from_its_crouched_eye() -> None:
    # The ray matrix links the two areas, so only the per-agent ray decides.
    assert np.isnan(_first_seen(_map(AreaAttribute.CROUCH), _wall())).all()
    assert not np.isnan(_first_seen(_map(0), _wall())).any()


def _kills_of_agent_in_area_zero(attributes: int) -> int:
    # A crouched target is never hit and a standing one always can be, so the area alone decides.
    params = EngagementParams(target_stance=(("stand", 1.0), ("crouch", 0.0)))
    engagement = Engagement(("rifle", "rifle"), params)
    agents = [AgentSpec(2, ((0,),)), AgentSpec(3, ((1,),))]
    batch = Batch(
        _map(attributes),
        agents,
        seed=1,
        rounds=200,
        time_limit=5.0,
        hooks=(engagement,),
        ends_on_arrival=False,
        mesh=OPEN_AIR,
    )
    batch.run()
    return sum(1 for r in engagement.kills for k in r if k.victim == 0)


def test_an_agent_in_a_crouch_area_is_a_crouched_target_whatever_its_gait() -> None:
    assert _kills_of_agent_in_area_zero(AreaAttribute.CROUCH) == 0
    assert _kills_of_agent_in_area_zero(0) > 0


def test_rounds_with_a_crouch_area_give_identical_bytes_for_the_same_seed() -> None:
    def play() -> bytes:
        agents = [AgentSpec(2, ((0, 1),)), AgentSpec(3, ((1, 0),))]
        batch = Batch(
            _map(AreaAttribute.CROUCH),
            agents,
            seed=7,
            rounds=20,
            time_limit=5.0,
            hooks=(Engagement(("rifle", "rifle"), EngagementParams()),),
            ends_on_arrival=False,
            mesh=_wall(),
        )
        batch.run()
        return dumps(batch.document())

    assert play() == play()


def _jax_deaths_in_area_zero(attributes: int) -> int:
    params = EngagementParams(target_stance=(("stand", 1.0), ("crouch", 0.0)))
    agents = [AgentSpec(2, ((0,),)), AgentSpec(3, ((1,),))]
    batch = JaxBatch(
        _map(attributes),
        agents,
        seed=1,
        rounds=50,
        time_limit=5.0,
        hooks=(JaxEngagement(("rifle", "rifle"), params),),
        ends_on_arrival=False,
    )
    batch.run()
    return int((~np.asarray(batch.state["alive"])[:, 0]).sum())


def test_the_jax_engagement_takes_an_agent_in_a_crouch_area_as_a_crouched_target() -> None:
    assert _jax_deaths_in_area_zero(AreaAttribute.CROUCH) == 0
    assert _jax_deaths_in_area_zero(0) > 0
