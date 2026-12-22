"""Levels 1 and 2 decide who sees whom with level 0's sight test (`mapgen.sim.sight`): the coarse table, then each
pair's eye line in the hull field, from each bot's own eye. Each case is built in code: a strip of nav areas on a
collision mesh with a wall, low cover or a roof between two bots."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import level0env
from mapgen.sim import sight as sightrule
from mapgen.sim.agentspec import AgentSpec, SimCoreError
from mapgen.sim.hullfield import PAD, HullField, build_field
from mapgen.sim.jaxbatch import JaxBatch, device_tree
from mapgen.sim.jaxmotor import CROUCH_EYE_HEIGHT, STAND_EYE_HEIGHT
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.settings import Concealment
from mapgen.sim.sightfield import grid_of
from tests.sim.test_hull_clip import _box_mesh

SPACING = 96.0
AREAS = 6
VIEWER_X, TARGET_X = 0.0, (AREAS - 1) * SPACING
FLOOR = (-100.0, -100.0, -20.0, AREAS * SPACING, 100.0, 0.0)


def _strip(sees: bool = True) -> SimMap:
    """`AREAS` ground areas in a row along x. `sees`: whether the ray matrix lets every area see every other."""
    half = SPACING / 2
    areas = []
    for i in range(AREAS):
        cx = i * SPACING
        corners = ((cx - half, -half, 0.0), (cx + half, -half, 0.0), (cx + half, half, 0.0), (cx - half, half, 0.0))
        areas.append(SimArea(i, (cx, 0.0, 0.0), 0, corners, None))
    edges = [SimEdge(a, a + 1, SPACING, 1.0, "walk") for a in range(AREAS - 1)]
    edges += [SimEdge(a + 1, a, SPACING, 1.0, "walk") for a in range(AREAS - 1)]
    ids = [a.id for a in areas]
    seen = {a: ids if sees else [a] for a in ids}
    matrix = visibility_matrix(ids, seen)
    return SimMap("sight_strip", None, tuple(areas), tuple(edges), matrix, (), ray_visibility=matrix)


def _field(boxes: list[tuple[float, ...]], *, glass: bool = False, grate: bool = False) -> HullField:
    """The strip's floor with `boxes` on it, of glass with `glass` and of a fence with `grate`."""
    box = np.array([-100.0 - PAD, -100.0 - PAD, AREAS * SPACING + PAD, 100.0 + PAD])
    solid = _box_mesh([FLOOR, *boxes])
    marked = np.arange(len(solid.faces)) >= 12
    mesh = CollisionMesh(solid.vertices, solid.faces, glass_faces=glass & marked, grate_faces=grate & marked)
    return build_field(mesh, box, (-4 * PAD, 300.0 + 4 * PAD))


def _grid(field: HullField) -> tuple[Any, ...]:
    return grid_of(field)


def _batch(sim: SimMap, field: HullField | None, **options: Any) -> JaxBatch:
    agents = [AgentSpec(2, ((0,),)), AgentSpec(3, ((AREAS - 1,),))]
    return JaxBatch(sim, agents, seed=1, rounds=1, time_limit=60.0, hull_field=field, **options)


def _seen(
    batch: JaxBatch,
    *,
    crouched: tuple[bool, bool] = (False, False),
    target_z: float = 0.0,
    viewer_x: float = VIEWER_X,
    extra: dict[str, Any] | None = None,
) -> bool:
    """Whether the viewer (agent 0, at the strip's start unless `viewer_x` moves it) sees the target (agent 1, at
    the strip's end, `target_z` high) in the batch's sight, with the stances given."""
    state = dict(batch.state)
    positions = np.zeros((1, 2, 3), np.float32)
    positions[0, 0] = (viewer_x, 0.0, 0.0)
    positions[0, 1] = (TARGET_X, 0.0, target_z)
    state["positions"] = positions
    state["eye_z"] = positions[..., 2].copy()
    state["area_index"] = np.array([[0, AREAS - 1]], np.int32)
    state["crouched"] = np.array([crouched], bool)
    state.update(extra or {})
    sight = jax.vmap(batch.pair_sight, in_axes=(0, None))(device_tree(state), jnp.int32(1))
    return bool(np.asarray(sight)[0, 0, 1])


def _level0_seen(field: HullField, *, crouched: tuple[bool, bool] = (False, False), target_z: float = 0.0) -> bool:
    """Level 0's eye line for the same two bots."""
    up = np.array([0.0, 0.0, 1.0], np.float32)

    def eye(x: float, z: float, low: bool) -> Any:
        return jnp.asarray(np.array([x, 0.0, z], np.float32) + up * (CROUCH_EYE_HEIGHT if low else STAND_EYE_HEIGHT))

    return bool(
        level0env.sight_clear(_grid(field), eye(VIEWER_X, 0.0, crouched[0]), eye(TARGET_X, target_z, crouched[1]))
    )


WALL = (2.5 * SPACING - 8.0, -100.0, 0.0, 2.5 * SPACING + 8.0, 100.0, 200.0)
# Waist-high cover just in front of the target: it hides a crouched eye from a standing one, not a standing eye.
COVER = (TARGET_X - 40.0, -100.0, 0.0, TARGET_X - 24.0, 100.0, 50.0)
# A roof over the target's end of the strip, with a bot standing on top of it.
ROOF_Z = 100.0
ROOF = (TARGET_X - 60.0, -100.0, ROOF_Z - 8.0, TARGET_X + 60.0, 100.0, ROOF_Z)


def test_a_wall_between_two_bots_hides_them_from_each_other_in_the_match_world_as_in_level_0() -> None:
    walled, open_ground = _field([WALL]), _field([])
    assert not _seen(_batch(_strip(), walled))
    assert _seen(_batch(_strip(), open_ground))
    assert _seen(_batch(_strip(), walled)) == _level0_seen(walled)
    assert _seen(_batch(_strip(), open_ground)) == _level0_seen(open_ground)


@pytest.mark.parametrize(("crouched", "seen"), [(False, True), (True, False)])
def test_a_bot_crouched_behind_low_cover_is_hidden_and_seen_standing_as_in_level_0(crouched: bool, seen: bool) -> None:
    field = _field([COVER])
    stances = (False, crouched)
    assert _seen(_batch(_strip(), field), crouched=stances) is seen
    assert _level0_seen(field, crouched=stances) is seen


def test_a_floor_between_two_storeys_hides_a_bot_on_the_roof_from_one_crouched_under_it() -> None:
    field = _field([ROOF])
    batch = _batch(_strip(), field)
    # The viewer stands in the open; the target crouches under the roof, in the room only a crouch fits.
    assert _seen(batch, crouched=(False, True)) == _level0_seen(field, crouched=(False, True))
    # A bot on the roof and one crouched under it at the same x: the roof's slab is between their eyes.
    up = jnp.asarray([0.0, 0.0, 1.0])
    below = jnp.asarray([TARGET_X - 20.0, 0.0, 0.0]) + up * CROUCH_EYE_HEIGHT
    above = jnp.asarray([TARGET_X, 0.0, ROOF_Z]) + up * STAND_EYE_HEIGHT
    assert not bool(level0env.sight_clear(_grid(field), above, below))
    assert not _seen(batch, crouched=(True, False), target_z=ROOF_Z, viewer_x=TARGET_X - 20.0)
    # From the open ground the bot on the roof is in plain view.
    assert _seen(batch, target_z=ROOF_Z)


def test_without_the_coarse_step_the_eye_line_alone_decides() -> None:
    blind_matrix = _strip(sees=False)
    # The ray matrix sees nothing, so a world that reads it as the coarse table sees nothing either. A world with a
    # field reads no table, also when it has one.
    assert not _seen(_batch(blind_matrix, None))
    assert _seen(_batch(blind_matrix, _field([])))
    assert _seen(_batch(blind_matrix, _field([]), coarse_sight=False))
    assert not _seen(_batch(blind_matrix, _field([WALL]), coarse_sight=False))


def test_sight_without_the_coarse_step_needs_a_hull_field() -> None:
    with pytest.raises(SimCoreError, match="hull field"):
        _batch(_strip(), None, coarse_sight=False)


def test_the_cast_grid_hides_a_target_at_the_grid_point_it_marks() -> None:
    grid = 5
    table = np.ones((AREAS, AREAS, grid, grid), bool)
    bounds = np.array([[i * SPACING - 48.0, -48.0, i * SPACING + 48.0, 48.0] for i in range(AREAS)], np.float32)
    assert _seen(_batch(_strip(), None, sight_table=(table, bounds)))
    # The target stands at its area's centre: the middle point of the grid.
    table[0, AREAS - 1, grid // 2, grid // 2] = False
    assert not _seen(_batch(_strip(), None, sight_table=(table, bounds)))


# Two bots 400 units apart in the open, as (viewer, target) feet; their standing eyes are 64 units up.
PAIR = np.array([[0.0, 0.0, 0.0], [400.0, 0.0, 0.0]], np.float32)
TICK = 5


STOCK = sightrule.Viewers(stock=True)


def _clear(obscurants: sightrule.Obscurants, feet: np.ndarray = PAIR) -> bool:
    """Whether the obscurants let the viewer (row 0) see the target (row 1)."""
    return bool(np.asarray(sightrule.clear_of(jnp.asarray(feet), jnp.asarray(feet), TICK, obscurants))[0, 1])


def _smoke(x: float, y: float = 0.0) -> sightrule.Smoke:
    """One cloud of radius 60 at its full size at `TICK`, centred at eye height over (`x`, `y`)."""
    life = 200
    return sightrule.Smoke(jnp.asarray([[x, y, 64.0]], jnp.float32), jnp.asarray([TICK + life // 2]), 60.0, life)


def _fire(x: float) -> sightrule.Fire:
    """One live fire of radius 50 on the floor at (`x`, 0); nobody burns."""
    return sightrule.Fire(
        jnp.asarray([[x, 0.0, 0.0]], jnp.float32), jnp.asarray([50.0]), jnp.asarray([True]), jnp.zeros(2, bool)
    )


def _flash(peak: float) -> sightrule.Flash:
    """Each bot blinded with `peak` strength at `TICK`, fading over 100 ticks."""
    return sightrule.Flash(jnp.full(2, peak, jnp.float32), jnp.full(2, TICK, jnp.int32), jnp.full(2, 100, jnp.int32))


def test_no_obscurants_let_every_pair_through() -> None:
    assert _clear(sightrule.Obscurants())


def test_a_smoke_cloud_on_the_line_hides_the_pair_and_one_beside_it_does_not() -> None:
    # A stock bot's cloud is solid. Our bots miss by the depth of the line in it, here at a rate that makes it certain.
    for viewers in (STOCK, sightrule.Viewers(cover=Concealment(miss_per_depth=10.0))):
        assert not _clear(sightrule.Obscurants(smoke=_smoke(200.0), viewers=viewers))
        assert _clear(sightrule.Obscurants(smoke=_smoke(200.0, y=200.0), viewers=viewers))


def test_smoke_hides_works_the_same_on_numpy_points() -> None:
    eyes = PAIR + np.array([0.0, 0.0, 64.0], np.float32)
    on_line = sightrule.Smoke(np.array([[200.0, 0.0, 64.0]], np.float32), np.array([TICK + 100]), 60.0, 200)
    beside = on_line._replace(centers=np.array([[200.0, 200.0, 64.0]], np.float32))
    assert bool(sightrule.smoke_hides(np, eyes, on_line, TICK)[0, 1])
    assert not bool(sightrule.smoke_hides(np, eyes, beside, TICK)[0, 1])


def test_flames_between_the_pair_hide_it() -> None:
    assert not _clear(sightrule.Obscurants(fire=_fire(200.0)))
    assert _clear(sightrule.Obscurants(fire=_fire(-300.0)))


def test_a_fully_blinded_viewer_detects_nothing_and_an_unblinded_one_sees() -> None:
    # Strength 1 at the blast tick: the detect chance `1 - strength` is 0.
    assert not bool(np.asarray(sightrule.flash_passes(_flash(1.0), TICK, None)).any())
    assert bool(np.asarray(sightrule.flash_passes(_flash(0.0), TICK, None)).all())
    assert not _clear(sightrule.Obscurants(flash=_flash(1.0)))
    assert _clear(sightrule.Obscurants(flash=_flash(0.0)))


# Fog that hides everything from 200 units (density 2 over 0 to 400 units) and nothing past its end of 400.
THICK_FOG = sightrule.Fog(0.0, 400.0, 2.0)
FOGGY_PAIR = np.array([[0.0, 0.0, 0.0], [300.0, 0.0, 0.0]], np.float32)


def test_fog_hides_a_far_target_but_not_one_backlit_by_a_fire_behind_it() -> None:
    near = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], np.float32)
    assert _clear(sightrule.Obscurants(fog=THICK_FOG), near)
    assert not _clear(sightrule.Obscurants(fog=THICK_FOG), FOGGY_PAIR)
    # A fire past the target, on the viewer's line, makes it a silhouette: seen at any range inside the view distance.
    assert _clear(sightrule.Obscurants(fog=THICK_FOG, fire=_fire(380.0)), FOGGY_PAIR)
    # Not past the view distance (the fog's end).
    beyond = np.array([[0.0, 0.0, 0.0], [420.0, 0.0, 0.0]], np.float32)
    assert not _clear(sightrule.Obscurants(fog=THICK_FOG, fire=_fire(500.0)), beyond)


def test_sees_applies_the_obscurants_to_its_one_pair() -> None:
    eyes = jnp.asarray(PAIR + np.array([0.0, 0.0, 64.0], np.float32))
    feet = jnp.asarray(PAIR)
    assert bool(sightrule.sees(True, None, eyes[0], eyes[1]))
    assert bool(sightrule.sees(True, None, eyes[0], eyes[1], obscurants=sightrule.Obscurants(), feet=feet, tick=TICK))
    smoked = sightrule.Obscurants(smoke=_smoke(200.0), viewers=STOCK)
    assert not bool(sightrule.sees(True, None, eyes[0], eyes[1], obscurants=smoked, feet=feet, tick=TICK))


def test_the_match_world_hides_a_pair_from_a_blinded_viewer() -> None:
    batch = _batch(_strip(), _field([]))
    blind = {"blind_peak": np.array([[1.0, 0.0]], np.float32), "blind_from": np.array([[1, 1]], np.int32)}
    blind["blind_ticks"] = np.array([[100, 100]], np.int32)
    assert _seen(batch)
    assert not _seen(batch, extra=blind)
