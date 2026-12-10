"""The target's remembered position follows only what the learner's eye line reaches through the walls."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.level0env import EPISODE_AXES, Level0Config, _in_sight, _remember, reset, seen_from, area_of
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.regions import RegionSource
from tests.sim.test_hull_clip import _box_mesh

SPACING = 96.0
# A short wall inside the first area, off the line between area centres, so area-level rays pass beside it.
WALL = (-30.0, -48.0, 0.0, -20.0, -10.0, 200.0)


def _yard() -> RegionSource:
    h = SPACING / 2
    areas = []
    for i, x in enumerate(range(3)):
        cx = x * SPACING
        corners = ((cx - h, -h, 0.0), (cx + h, -h, 0.0), (cx + h, h, 0.0), (cx - h, h, 0.0))
        areas.append(SimArea(i, (cx, 0.0, 0.0), 0, corners, None))
    edges = []
    for a in (0, 1):
        edges += [SimEdge(a, a + 1, SPACING, 1.0, "walk"), SimEdge(a + 1, a, SPACING, 1.0, "walk")]
    everyone = {a.id: [b.id for b in areas] for a in areas}
    nav = SimMap("wall_coop", None, tuple(areas), tuple(edges), visibility_matrix([a.id for a in areas], everyone), ())
    ground = (-200.0, -200.0, -20.0, 400.0, 200.0, 0.0)
    return RegionSource(nav, _box_mesh([ground, WALL]))


def _placed(learner: list[float], target: list[float]):  # type: ignore[no-untyped-def]
    config = replace(
        Level0Config(batch=1, episode_seconds=3.0), region_sources={"wall_coop": _yard()}, region_count=1, held_out=()
    )
    state, _ = reset(jax.random.key(0), config)
    position = jnp.asarray([[learner, target]], jnp.float32)
    return state._replace(
        motors=state.motors._replace(position=position),
        seen_times=jnp.full_like(state.seen_times, jnp.nan),
    )


def _vm(fn):  # type: ignore[no-untyped-def]
    return jax.vmap(fn, in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES)


def test_a_target_behind_a_wall_is_not_in_sight_though_its_area_is() -> None:
    state = _placed([-40.0, -30.0, 0.0], [90.0, -30.0, 0.0])
    areas = jax.vmap(lambda s: seen_from(s, area_of(s, s.motors.position[0]), s.motors.position[1]), in_axes=(EPISODE_AXES,))(state)
    assert bool(areas[0])
    assert not bool(_vm(_in_sight)(state)[0])


def test_a_target_in_the_open_is_remembered_and_one_behind_a_wall_is_not() -> None:
    open_state = _vm(_remember)(_placed([-40.0, 30.0, 0.0], [90.0, 30.0, 0.0]))
    assert np.isfinite(np.asarray(open_state.seen_times)[0, 0])
    hidden = _vm(_remember)(_placed([-40.0, -30.0, 0.0], [90.0, -30.0, 0.0]))
    assert not np.isfinite(np.asarray(hidden.seen_times)[0, 0])
