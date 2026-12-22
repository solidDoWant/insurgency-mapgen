"""Who sees whom: the one sight test of every level.

Level 0's environment, and the match simulator of levels 1 and 2 (`mapgen.sim.jaxbatch.JaxBatch`), decide sight
with these functions, so a fix to sight reaches every level. The test has two steps:

- the coarse step, a table cast on the collision mesh: for an eye at the centre of area i, whether it sees an
  eye standing at each point of a G x G grid over area j (`mapgen.sim.regions.Region.sight`). Levels 0 and 1
  play regions, which carry the table. Level 2 plays whole maps, where the table would be area count squared
  times G x G rays, so it skips this step: the eye line decides alone, as it does in a level-1 world that has a
  hull field but no region. A world with neither (tests and measurements only: `require_walls` refuses one to
  training and the exams) reads the map's ray matrix as the table, one cell per area (G = 1), as level 0's
  tables hold for a region cast without a mesh;
- the eye line: the straight line from one bot's eye to the other's stays in open space of the hull field
  (`mapgen.sim.hullfield.hull_sight`). Each bot looks from its own eye, at the height of its stance, so a bot
  crouched behind low cover is hidden from an eye that would see it standing. The field holds every floor and
  roof of each cell, so the line is also blocked by a floor between two storeys.

Then the obscurants (`Obscurants`) filter the pairs: smoke clouds and flames block a line, a burning or backlit
player is a silhouette, fog hides a target with a chance that falls with range, and a blinded viewer detects with
the chance `1 - strength`. Each is an optional input, None when none is in play: level 0's world has no clouds,
fires, fog or flash timers and passes none; the match simulator passes those of its state and map. Smoke, flames
and silhouettes are tested from each player's standing eye over where it stands, and fog over the distance
between the players' feet.

What stays elsewhere by design: the grenade and explosive tables (`mapgen.sim.jaxexplosives`,
`mapgen.sim.explosive_use`) decide where a grenade lands, not who sees whom.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import hullfield
from mapgen.sim.explosive_use import blind_strength, smoke_blocks
from mapgen.sim.firesight import backlit, flames_block
from mapgen.sim.fogsight import see_chance
from mapgen.sim.map import SimMap
from mapgen.sim.regions import SIGHT_GRID, Region

# The seed of the draws that decide whether a blinded agent detects another agent.
DETECT_SEED: Final = 7
# The seed of the draws that decide whether fog lets an agent see another agent.
FOG_SEED: Final = 11


class SightError(ValueError):
    """A world whose sight no wall would decide."""


def require_walls(sim_map: SimMap, hull_field: Any = None) -> None:
    """Refuse a training or exam world on `sim_map` with neither a hull field (the map's own or `hull_field`) nor a
    region's sight table. Such a world reads the map's area matrix: a player would be seen through a wall, or
    behind cover, whenever any point of its area is visible."""
    if hull_field is None and sim_map.hull_field is None and sim_map.region is None:
        raise SightError(
            f"map {sim_map.map_name!r} has neither a hull field nor a region sight table, so walls would not decide"
            " who sees whom; build it with level0tables.region_world or level0tables.map_world"
        )


class Smoke(NamedTuple):
    """The smoke clouds in play: centres (C x 3), the tick each clears (`until`, C), the peak radius and the life of
    a cloud in ticks (`mapgen.sim.explosive_use.smoke_radii`)."""

    centers: Any
    until: Any
    radius: float
    life: int


class Fire(NamedTuple):
    """The fires in play: the floor under each (`centres`, F x 3), its radius now and whether it burns (`radius`,
    `live`, F), and which players burn (`burning`, A)."""

    centres: Any
    radius: Any
    live: Any
    burning: Any


class Fog(NamedTuple):
    """The map's master fog (`mapgen.sim.fogsight.master_fog`)."""

    start: float
    end: float
    max_density: float


class Flash(NamedTuple):
    """Each player's flash blindness (A each): its peak, the blast tick and the fade in ticks."""

    peak: Any
    start: Any
    length: Any


class Obscurants(NamedTuple):
    """What hides players beyond walls. Each is None when none is in play."""

    smoke: Smoke | None = None
    fire: Fire | None = None
    fog: Fog | None = None
    flash: Flash | None = None


def smoke_hides(xp: Any, eyes: Any, smoke: Smoke, tick: Any) -> Any:
    """N x N: whether a smoke cloud up at `tick` lies on the line between two of the points `eyes` (N x 3).
    `xp` is `numpy` or `jax.numpy`."""
    return smoke_blocks(xp, eyes, smoke.centers, smoke.until, radius=smoke.radius, tick=tick, life=smoke.life)


def flash_passes(xp: Any, flash: Flash, tick: Any) -> Any:
    """A: whether each blinded player detects at `tick`, with the chance `1 - strength`. The draws depend on the
    tick and the player only, so they are the same in every round of a batch. `xp` is `numpy` or `jax.numpy`."""
    strength = blind_strength(xp, flash.peak, flash.start, flash.length, tick)
    key = jax.random.fold_in(jax.random.PRNGKey(DETECT_SEED), tick)
    draws = xp.asarray(jax.random.uniform(key, strength.shape[-1:]))
    return draws < 1.0 - strength


def clear_of(feet: Any, floors: Any, tick: Any, obscurants: Obscurants) -> jax.Array:
    """A x A: the pairs (row sees column) that the obscurants let through at `tick`, for players standing at `feet`
    (A x 3, the floor height under each eye) on `floors` (A x 3, where each stands, which a fire on another storey
    does not backlight). The fog draws are seeded by the tick and drawn for every ordered pair."""
    count = feet.shape[0]
    clear = jnp.ones((count, count), jnp.bool_)
    eyes = feet + jnp.asarray([0.0, 0.0, EYE_HEIGHT], feet.dtype)
    if obscurants.smoke is not None:
        clear = clear & ~smoke_hides(jnp, eyes, obscurants.smoke, tick)
    lit: Any = False
    if obscurants.fire is not None:
        fire = obscurants.fire
        clear = clear & ~flames_block(jnp, eyes, fire.centres, fire.radius, fire.live)
        lit = backlit(jnp, eyes, floors, fire.centres, fire.radius, fire.live, fire.burning)
    if obscurants.fog is not None:
        fog = obscurants.fog
        distance = jnp.sqrt(((feet[None, :, :] - feet[:, None, :]) ** 2).sum(-1))
        chance = see_chance(jnp, distance, fog.start, fog.end, fog.max_density)
        draws = jax.random.uniform(jax.random.fold_in(jax.random.PRNGKey(FOG_SEED), tick), chance.shape)
        # A silhouette is seen at any range inside the view distance, with no fog chance.
        clear = clear & ((draws < chance) | (lit & (distance < fog.end)))
    if obscurants.flash is not None:
        clear = clear & flash_passes(jnp, obscurants.flash, tick)[:, None]
    return clear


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


def grid_seen(sight: Any, bounds: Any, viewer_area: Any, area: Any, point: Any, *, map_id: Any = None) -> jax.Array:
    """Whether the eye of a player in area `viewer_area` sees the eye of a player standing at `point` in area
    `area`, by the coarse table (`sight`, A x A x G x G, and `bounds`, A x 4, of one map; G is 1 for a table of
    whole areas). The point picks the
    grid point of its area nearest it, so a player behind cover in a large area is not seen as the whole area
    is. With `map_id`, `sight` and `bounds` hold one table per map (a leading axis) and the read is of that map's:
    one indexed read, as taking the map's table out first copies all of it for every episode of a batch."""
    of_map = () if map_id is None else (map_id,)
    x0, y0, x1, y1 = bounds[(*of_map, area)]
    last = sight.shape[-1] - 1
    ix = jnp.clip(jnp.round((point[0] - x0) / jnp.maximum(x1 - x0, 1e-3) * last), 0, last).astype(jnp.int32)
    iy = jnp.clip(jnp.round((point[1] - y0) / jnp.maximum(y1 - y0, 1e-3) * last), 0, last).astype(jnp.int32)
    return jnp.asarray(sight[(*of_map, viewer_area, area, ix, iy)])


def eye_line_clear(grid: tuple[Any, ...], from_eye: Any, to_eye: Any) -> jax.Array:
    """Whether the line between two eyes stays in open space of the hull field `grid`."""
    return hullfield.hull_sight(grid, from_eye, to_eye)


def sees(  # noqa: PLR0917
    coarse: Any,
    grid: tuple[Any, ...] | None,
    from_eye: Any,
    to_eye: Any,
    has_hull: Any = True,
    obscurants: Obscurants | None = None,
    *,
    feet: Any = None,
    tick: Any = 0,
) -> jax.Array:
    """The sight test of one pair: the coarse step's answer (`coarse`) and, with a hull field (`grid`, and
    `has_hull` true), a clear eye line from `from_eye` to `to_eye`; then, with `obscurants`, what they let
    through at `tick` for the viewer and the target standing at `feet` (2 x 3, the viewer first)."""
    result: jax.Array = jnp.asarray(coarse)
    if grid is not None:
        result = result & (eye_line_clear(grid, from_eye, to_eye) | ~jnp.asarray(has_hull))
    if obscurants is not None:
        result = result & clear_of(feet, feet, tick, obscurants)[0, 1]
    return result


def pair_sight(  # noqa: PLR0917
    table: tuple[Any, Any] | None,
    grid: tuple[Any, ...] | None,
    areas: Any,
    points: Any,
    eyes: Any,
    obscurants: Obscurants | None = None,
    *,
    feet: Any = None,
    tick: Any = 0,
) -> jax.Array:
    """A x A: `sees` for every ordered pair of bots (row sees column), from each bot's area (`areas`, A), the
    point it stands on (`points`, A x 3) and its eye (`eyes`, A x 3). `table` is the coarse step's
    (`sight`, `bounds`), or None to skip it. With `obscurants`, only the pairs they let through at `tick`, for
    bots standing at `feet` (A x 3, `points` when None) on `points`."""
    count = areas.shape[0]
    if table is None:
        coarse = jnp.ones((count, count), jnp.bool_)
    else:
        sight, bounds = table
        coarse = jax.vmap(
            lambda viewer: jax.vmap(lambda area, point: grid_seen(sight, bounds, viewer, area, point))(areas, points)
        )(areas)
    result: jax.Array = coarse
    if grid is not None:
        result = result & jax.vmap(lambda eye: jax.vmap(lambda other: eye_line_clear(grid, eye, other))(eyes))(eyes)
    if obscurants is not None:
        result = result & clear_of(points if feet is None else feet, points, tick, obscurants)
    return result


__all__ = [
    "DETECT_SEED",
    "FOG_SEED",
    "Fire",
    "Flash",
    "Fog",
    "Obscurants",
    "SightError",
    "Smoke",
    "clear_of",
    "eye_line_clear",
    "flash_passes",
    "grid_seen",
    "pair_sight",
    "region_table",
    "require_walls",
    "sees",
    "smoke_hides",
]
