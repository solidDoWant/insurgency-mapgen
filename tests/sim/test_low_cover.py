"""Low cover on the exam maps: behind it a crouched bot is hidden and a standing one is exposed, and with the
switch off the tables are the maps' own."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.model.nav import AreaAttribute
from mapgen.sim import lowcover, trainer
from mapgen.sim.hullfield import HULL_HALF_WIDTH, MeshTriangles
from mapgen.sim.jaxmotor import CROUCH_EYE_HEIGHT, STAND_EYE_HEIGHT
from mapgen.sim.level0env import Level0Config, sight_clear
from mapgen.sim.level0tables import map_tables
from mapgen.sim.regions import SIGHT_GRID, Region, RegionSource
from tests.sim.test_hull_clip import SIDE, SPACING, _box_mesh, _yard


def _flat_yard() -> RegionSource:
    """The yard of the hull-clip tests without its crates: flat ground under every area."""
    nav = _yard("yard_coop").sim
    ground = (-200.0, -200.0, -20.0, SIDE * SPACING + 100.0, SIDE * SPACING + 100.0, 0.0)
    return RegionSource(nav, _box_mesh([ground]))


def _config(low_cover: bool) -> Level0Config:
    return replace(
        Level0Config(batch=4, episode_seconds=2.0),
        region_sources={"yard_coop": _flat_yard()},
        region_count=1,
        held_out=(),
        low_cover=low_cover,
    )


def test_the_low_cover_switch_is_off_by_default() -> None:
    assert Level0Config().low_cover is False


def test_the_cover_is_between_a_crouched_and_a_standing_eye() -> None:
    assert CROUCH_EYE_HEIGHT < lowcover.COVER_HEIGHT < STAND_EYE_HEIGHT


def test_with_the_switch_off_the_hull_field_is_the_flat_yard() -> None:
    tables = map_tables(_config(False))
    assert bool(tables.has_hull[0])
    codes = np.asarray(tables.hull_heights)[0, ..., 0]
    floors = codes[codes > np.iinfo(np.int16).min]
    assert floors.max() == floors.min()


def test_with_the_switch_on_the_field_has_a_wall_of_the_cover_height() -> None:
    off, on = map_tables(_config(False)), map_tables(_config(True))
    rise = (np.asarray(on.hull_heights)[0, ..., 0].max() - np.asarray(off.hull_heights)[0, ..., 0].max()) * 0.25
    assert rise == pytest.approx(lowcover.COVER_HEIGHT, abs=2.0)
    # The walls stand beside the links: every route link of the yard stays.
    assert np.array_equal(np.asarray(on.routes), np.asarray(off.routes))


def _across(box: np.ndarray, height: float) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """A point on each side of the wall (across its thin side) at eye `height`, and one standing eye behind it."""
    x0, y0, z0, x1, y1, _ = box
    if (x1 - x0) >= (y1 - y0):
        mid = (x0 + x1) / 2
        a, b = [mid, y0 - 20.0], [mid, y1 + 20.0]
    else:
        mid = (y0 + y1) / 2
        a, b = [x0 - 20.0, mid], [x1 + 20.0, mid]
    low = jnp.asarray([*a, z0 + height], jnp.float32)
    other = jnp.asarray([*b, z0 + STAND_EYE_HEIGHT], jnp.float32)
    return low, other, other


@pytest.mark.parametrize(("height", "seen"), [(STAND_EYE_HEIGHT, True), (CROUCH_EYE_HEIGHT, False)])
def test_behind_the_cover_a_crouched_bot_is_hidden_from_a_standing_eye_and_a_standing_bot_is_seen(
    height: float, seen: bool
) -> None:
    config = _config(True)
    tables = map_tables(config)
    grid = (tables.sight_solid, tables.sight_origin[0], jnp.int32(0))
    region = cast(Region, config.maps()[0])
    box = lowcover.cover_boxes(region)[12]
    hidden, watcher, _ = _across(box, height)
    assert bool(sight_clear(grid, watcher, hidden)) is seen


def test_without_the_cover_a_crouched_bot_in_the_same_place_is_seen() -> None:
    config = _config(False)
    tables = map_tables(config)
    grid = (tables.sight_solid, tables.sight_origin[0], jnp.int32(0))
    box = lowcover.cover_boxes(cast(Region, config.maps()[0]))[12]
    hidden, watcher, _ = _across(box, CROUCH_EYE_HEIGHT)
    assert bool(sight_clear(grid, watcher, hidden))


def test_the_train_config_switch_reaches_the_level0_config_and_is_off_by_default(tmp_path: Path) -> None:
    assert trainer.TrainConfig().low_cover is False
    assert trainer.Trainer(tmp_path, trainer.TrainConfig(low_cover=True))._env(4).low_cover is True


def _region(centers: list[list[float]], bounds: list[list[float]], floors: np.ndarray | None = None) -> Region:
    """A region built in code: a chain of areas, each linked to the next, with the given rectangles."""
    n = len(centers)
    near = tuple(tuple(b for b in (a - 1, a + 1) if 0 <= b < n) for a in range(n))
    grid = np.zeros((n, SIGHT_GRID, SIGHT_GRID), np.float32) if floors is None else floors
    return Region(
        "built",
        0,
        tuple(range(n)),
        np.asarray(centers, np.float32),
        near,
        np.ones((n, n), np.bool_),
        bounds=np.asarray(bounds, np.float32),
        floors=grid,
    )


def _slope() -> np.ndarray:
    """One area's floor grid: rising 0.5 unit per unit along x over a 200-unit-wide area (x outer, y inner)."""
    xs = np.linspace(0.0, 100.0, SIGHT_GRID)
    return np.repeat(xs[:, None], SIGHT_GRID, axis=1)[None].astype(np.float32)


def _clear_of_links(region: Region, box: np.ndarray) -> bool:
    lo, hi = box[:2] - HULL_HALF_WIDTH, box[3:5] + HULL_HALF_WIDTH
    for a, near in enumerate(region.neighbors):
        for b in near:
            p, q = region.centers[a][:2].astype(float), region.centers[b][:2].astype(float)
            # Sample the link finely: the wall is a rectangle, so a dense walk along the segment finds a touch.
            walk = p + (q - p) * np.linspace(0.0, 1.0, 2001)[:, None]
            if np.all((walk >= lo) & (walk <= hi), axis=1).any():
                return False
    return True


def test_a_narrow_area_gets_a_wall_inside_its_own_rectangle_and_the_links_stay_clear() -> None:
    # Three areas 50 units wide in a row along x, 100 deep: the old wall middle, 40 units from the centre, is
    # in the next area.
    centers = [[25.0, 50.0, 0.0], [75.0, 50.0, 0.0], [125.0, 50.0, 0.0]]
    bounds = [[0.0, 0.0, 50.0, 100.0], [50.0, 0.0, 100.0, 100.0], [100.0, 0.0, 150.0, 100.0]]
    region = _region(centers, bounds)
    boxes = lowcover.cover_boxes(region)
    assert len(boxes) == 3
    assert np.isfinite(boxes).all()
    for area, box in enumerate(map(np.asarray, boxes)):
        x0, y0, x1, y1 = bounds[area]
        assert x0 <= box[0] < box[3] <= x1
        assert y0 <= box[1] < box[4] <= y1
        assert _clear_of_links(region, box)


def test_an_area_too_small_for_a_wall_beside_its_links_gets_none() -> None:
    region = _region([[10.0, 10.0, 0.0], [30.0, 10.0, 0.0]], [[0.0, 0.0, 20.0, 20.0], [20.0, 0.0, 40.0, 20.0]])
    assert np.isnan(lowcover.cover_boxes(region)).all()


def test_a_region_with_no_walls_leaves_the_mesh_as_it_was() -> None:
    tri = np.zeros((1, 3, 3))
    triangles = MeshTriangles(tri, tri.min(axis=1), tri.max(axis=1), np.zeros(1, np.bool_))
    covered = lowcover.with_cover(triangles, np.full((2, 6), np.nan))
    assert covered.tri.shape == (1, 3, 3)
    assert not covered.sheet.any()


def test_on_a_slope_the_wall_stands_on_the_ground_under_it() -> None:
    region = _region([[50.0, 50.0, 50.0]], [[0.0, 0.0, 100.0, 100.0]], _slope())
    box = lowcover.cover_boxes(region)[0]
    foot = [lowcover._ground(region, 0, np.array([x, y])) for x in (box[0], box[3]) for y in (box[1], box[4])]
    assert box[2] == pytest.approx(min(foot), abs=0.01)
    assert box[5] >= max(foot) + lowcover.COVER_HEIGHT - 0.01
    assert max(foot) > min(foot) + 1.0
    assert box[5] - min(foot) >= lowcover.COVER_HEIGHT


def test_a_wall_on_a_slope_is_not_at_the_centre_height() -> None:
    # The centre is 20 units below the ground at the wall: a wall at the centre's height would sink.
    region = _region([[50.0, 50.0, 30.0]], [[0.0, 0.0, 100.0, 100.0]], _slope())
    box = lowcover.cover_boxes(region)[0]
    assert box[2] > 30.0 + 10.0


def _crouch_yard() -> tuple[RegionSource, Region]:
    """The flat yard with the middle area crouch-only, and the region of it."""
    source = _flat_yard()
    areas = tuple(replace(a, attributes=int(AreaAttribute.CROUCH)) if a.id == 12 else a for a in source.sim.areas)
    # Another map name, so regions drawn earlier from the standing yard (which has the same digest) are not reused.
    sim = replace(source.sim, areas=areas, map_name="crouch_coop")
    source = RegionSource(sim, source.mesh)
    return source, cast(Region, _crouch_config(source).maps()[0])


def _crouch_config(source: RegionSource) -> Level0Config:
    return replace(
        Level0Config(batch=4, episode_seconds=2.0), region_sources={"crouch_coop": source}, region_count=1, held_out=()
    )


def test_the_sight_tables_with_cover_hide_a_crouched_bot_behind_the_wall() -> None:
    source, region = _crouch_yard()
    visible, sight = lowcover.covered_sight(region, source)
    assert region.sight is not None
    assert not (sight & ~region.sight).any()
    changed = np.argwhere(region.sight & ~sight)
    assert len(changed) > 0
    # Only a crouched eye is below the wall: every pair that changes has the crouch-only area at one end.
    here = list(region.area_ids).index(12)
    assert all(here in (int(row[0]), int(row[1])) for row in changed)
    assert visible.shape == region.visible.shape


def test_the_sight_tables_with_cover_do_not_change_for_standing_bots() -> None:
    source = _flat_yard()
    config = _config(False)
    region = cast(Region, config.maps()[0])
    visible, sight = lowcover.covered_sight(region, source)
    assert region.sight is not None
    assert np.array_equal(sight, region.sight)
    assert np.array_equal(visible, region.visible)


def test_map_tables_carry_the_covered_sight_only_when_the_switch_is_on() -> None:
    source, _ = _crouch_yard()
    base = _crouch_config(source)
    off, on = map_tables(base), map_tables(replace(base, low_cover=True))
    assert np.asarray(on.sight).sum() < np.asarray(off.sight).sum()
    plain = map_tables(replace(base, low_cover=False))
    assert np.array_equal(np.asarray(plain.sight), np.asarray(off.sight))


def test_with_the_switch_off_the_sight_tables_are_the_regions_own() -> None:
    config = _config(False)
    region = cast(Region, config.maps()[0])
    tables = map_tables(config)
    n = len(region.area_ids)
    assert region.sight is not None
    assert np.array_equal(np.asarray(tables.sight)[0, :n, :n], region.sight)
    assert np.array_equal(np.asarray(tables.visible)[0, :n, :n], region.visible)
