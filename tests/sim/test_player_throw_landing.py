"""A player's throw in the batch lands where level 0's throw lands: same flight, cook and fuse."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import grenadeenv
from mapgen.sim.constants import TICK
from mapgen.sim.explosives import LAND_HEIGHT
from tests.sim.jax_support import corridor_map
from tests.sim.test_batch_reload_throw import _alive_after, _batch, _team

FRAG, THROWER, TARGET = 0, 0, 5
OPEN_FIELD = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


def _level0_throw() -> tuple[Any, float]:
    """The point and the seconds from the press to the blast of level 0's scripted throw between the two areas."""
    centers = np.array([a.center for a in corridor_map().areas], np.float64)
    origin = centers[THROWER] + np.array([0.0, 0.0, EYE_HEIGHT])
    goal = centers[TARGET] + np.array([0.0, 0.0, LAND_HEIGHT])
    flat = goal[:2] - origin[:2]
    ep = grenadeenv.Episode(
        grenade=np.array([FRAG]),
        geometry=np.array([grenadeenv.OPEN]),
        map_id=np.array([0]),
        origin=origin[None],
        target=goal[None],
        bearing=np.array([np.arctan2(flat[1], flat[0])]),
        distance=np.array([np.linalg.norm(flat)]),
        rise=np.array([goal[2] - origin[2]]),
    )
    action = grenadeenv.scripted_policy(ep, 0)
    flown = grenadeenv.fly(ep, action, {0: OPEN_FIELD})
    seconds = float(
        np.maximum(grenadeenv.RELEASE[0], action.cook[0])
        + grenadeenv.flight_seconds(ep.grenade, action.underhand, action.cook)[0]
    )
    return flown.blast[0], seconds


def test_a_players_throw_goes_off_at_level_zeros_landing_point_and_time() -> None:
    point, seconds = _level0_throw()
    batch = _batch(_team(kind=FRAG, area=TARGET + 1), counts=[{"frag": 1}, {}])
    alive = _alive_after(batch, 80)
    died = next(i for i, row in enumerate(alive) if not row[1])
    assert died == round(seconds / TICK)
    np.testing.assert_allclose(np.asarray(batch.state["blast_from"])[0, 1], point, rtol=1e-6, atol=1e-3)


def test_a_throw_the_scripted_thrower_cannot_make_uses_nothing() -> None:
    # The next area is closer than the shortest throw level 0 makes.
    batch = _batch(_team(kind=FRAG, area=2), counts=[{"frag": 1}, {}])
    alive = _alive_after(batch, 80)
    assert all(row == [True, True] for row in alive)
    assert int(np.asarray(batch.hook_state[1]["count"])[0, 0, FRAG]) == 1
