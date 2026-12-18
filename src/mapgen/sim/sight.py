"""Who sees whom: the one sight test of every level.

Level 0's environment, and the match simulator of levels 1 and 2 (`mapgen.sim.jaxbatch.JaxBatch`), decide sight
with these functions, so a fix to sight reaches every level. The test has two steps:

- the coarse step, a table cast on the collision mesh: for an eye at the centre of area i, whether it sees an
  eye standing at each point of a G x G grid over area j (`mapgen.sim.regions.Region.sight`). Levels 0 and 1
  play regions, which carry the table. Level 2 plays whole maps, where the table would be area count squared
  times G x G rays: with a hull field it skips this step. A world with no cast grid (level 2 without a hull
  field, a level-1 world built without its region) reads the map's ray matrix as the table, one cell per area
  (G = 1), as level 0's tables hold for a region cast without a mesh;
- the eye line: the straight line from one bot's eye to the other's stays in open space of the hull field
  (`mapgen.sim.hullfield.hull_sight`). Each bot looks from its own eye, at the height of its stance, so a bot
  crouched behind low cover is hidden from an eye that would see it standing. The field holds every floor and
  roof of each cell, so the line is also blocked by a floor between two storeys.

What stays elsewhere by design: smoke, fire, fog and flash still filter the pairs in
`mapgen.sim.jaxbatch.JaxBatch._lines_of_sight`; the grenade and explosive tables (`mapgen.sim.jaxexplosives`,
`mapgen.sim.explosive_use`) and the NumPy core decide where a grenade lands, not who sees whom.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import hullfield
from mapgen.sim.regions import SIGHT_GRID, Region


def region_table(region: Region, area_ids: Sequence[int]) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The coarse table of `region` (`sight`, A x A x G x G, and `bounds`, A x 4) with its areas in the order of
    `area_ids`. A region cast without a collision mesh has no grid: its areas see each other as a whole, as its
    `visible` matrix says, which is what level 0's tables hold for it too."""
    local = {a: i for i, a in enumerate(region.area_ids)}
    rows = np.array([local[a] for a in area_ids], np.intp)
    if region.sight is None or region.bounds is None:
        sight = np.broadcast_to(region.visible[:, :, None, None], (*region.visible.shape, SIGHT_GRID, SIGHT_GRID))
        bounds = np.zeros((len(region.area_ids), 4), np.float32)
    else:
        sight, bounds = region.sight, region.bounds
    return np.ascontiguousarray(sight[np.ix_(rows, rows)]), np.asarray(bounds, np.float32)[rows]


def grid_seen(sight: Any, bounds: Any, viewer_area: Any, area: Any, point: Any) -> jax.Array:
    """Whether the eye of a player in area `viewer_area` sees the eye of a player standing at `point` in area
    `area`, by the coarse table (`sight`, A x A x G x G, and `bounds`, A x 4, of one map; G is 1 for a table of
    whole areas). The point picks the
    grid point of its area nearest it, so a player behind cover in a large area is not seen as the whole area
    is."""
    x0, y0, x1, y1 = bounds[area]
    last = sight.shape[-1] - 1
    ix = jnp.clip(jnp.round((point[0] - x0) / jnp.maximum(x1 - x0, 1e-3) * last), 0, last).astype(jnp.int32)
    iy = jnp.clip(jnp.round((point[1] - y0) / jnp.maximum(y1 - y0, 1e-3) * last), 0, last).astype(jnp.int32)
    return jnp.asarray(sight[viewer_area, area, ix, iy])


def eye_line_clear(grid: tuple[Any, ...], from_eye: Any, to_eye: Any) -> jax.Array:
    """Whether the line between two eyes stays in open space of the hull field `grid`."""
    return hullfield.hull_sight(grid, from_eye, to_eye)


def sees(coarse: Any, grid: tuple[Any, ...] | None, from_eye: Any, to_eye: Any, has_hull: Any = True) -> jax.Array:
    """The sight test of one pair: the coarse step's answer (`coarse`) and, with a hull field (`grid`, and
    `has_hull` true), a clear eye line from `from_eye` to `to_eye`."""
    if grid is None:
        return jnp.asarray(coarse)
    result: jax.Array = coarse & (eye_line_clear(grid, from_eye, to_eye) | ~jnp.asarray(has_hull))
    return result


def pair_sight(
    table: tuple[Any, Any] | None, grid: tuple[Any, ...] | None, areas: Any, points: Any, eyes: Any
) -> jax.Array:
    """A x A: `sees` for every ordered pair of bots (row sees column), from each bot's area (`areas`, A), the
    point it stands on (`points`, A x 3) and its eye (`eyes`, A x 3). `table` is the coarse step's
    (`sight`, `bounds`), or None to skip it."""
    count = areas.shape[0]
    if table is None:
        coarse = jnp.ones((count, count), jnp.bool_)
    else:
        sight, bounds = table
        coarse = jax.vmap(
            lambda viewer: jax.vmap(lambda area, point: grid_seen(sight, bounds, viewer, area, point))(areas, points)
        )(areas)
    if grid is None:
        return coarse
    clear = jax.vmap(lambda eye: jax.vmap(lambda other: eye_line_clear(grid, eye, other))(eyes))(eyes)
    result: jax.Array = coarse & clear
    return result


__all__ = ["eye_line_clear", "grid_seen", "pair_sight", "region_table", "sees"]
