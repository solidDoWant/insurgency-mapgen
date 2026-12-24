"""Who sees whom: the one sight test of every level.

Level 0's environment, and the match simulator of levels 1 and 2 (`mapgen.sim.jaxbatch.JaxBatch`), decide sight
with these functions, so a fix to sight reaches every level. One of two tests decides about walls:

- the eye line, in every world with a collision mesh: the straight line from one bot's eye to the other's stays in
  open space of the sight field (`mapgen.sim.sightfield`). Each bot looks from its own eye, at the height of its
  stance, so a bot crouched behind low cover is hidden from an eye that would see it standing. A line is the same
  in both directions, so of two bots at their eyes' places both see the other or neither does;
- the coarse step, a table, in a world without one: for an eye at the centre of area i, whether it sees an eye
  standing at each point of a G x G grid over area j (`mapgen.sim.regions.Region.sight`). A match world with
  neither (tests and measurements only: `require_walls` refuses one to training and the exams) reads the map's ray
  matrix as the table, one cell per area (G = 1), as level 0's tables hold for a region cast without a mesh.

Then the obscurants (`Obscurants`) filter the pairs. Flames block a line, and a burning or backlit player is a
silhouette. Fog, smoke, foliage, darkness and glare each leave a chance to see a target, and a blinded viewer detects
with the chance `1 - strength`. The chances of one viewer and one target are multiplied and meet one draw, which holds
for `LOOK_SECONDS` (`held_draws`): a target that is missed stays missed for a time, and one in light fog does not
blink. A miss is a miss for every reader: the memory, the callouts and the gun. The game's own bots (`Viewers.stock`)
see otherwise: smoke is a solid ball to them, fog hides a target only near its full density, a plant hides a target far
away and nothing near (`mapgen.sim.foliage`), and darkness and glare do nothing.
Each obscurant is an optional input, None when none is in play: level 0's world has no clouds,
fires, fog or flash timers and passes none; the match simulator passes those of its state and map. Smoke, foliage,
flames and silhouettes are tested from each player's eye at the height of its stance, and fog over the distance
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
from mapgen.sim import foliage, sightfield
from mapgen.sim.concealment import cover_volumes, depth_through
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import blind_strength, smoke_blocks
from mapgen.sim.firesight import backlit, flames_block
from mapgen.sim.fogsight import ramp, see_chance
from mapgen.sim.map import SimMap
from mapgen.sim.regions import SIGHT_GRID, Region
from mapgen.sim.settings import Concealment

# The streams of a round's key are above every tick, as the hooks fold the tick into the same key.
# The stream of the draws that decide whether a blinded agent detects another agent.
DETECT_SEED: Final = 0x10_0007
# The stream of the draws that decide whether an agent sees another through fog, smoke, foliage, darkness and glare.
LOOK_SEED: Final = 0x10_000B
# The draws of the looks at points (a bullet impact) through smoke.
POINT_SEED: Final = 0x10_000E
# The draws of the looks at points through plants.
PLANT_SEED: Final = 0x10_0014
# The draw of each round's strength of low light (`mapgen.sim.settings.Darkness`).
LOW_LIGHT_SEED: Final = 0x10_0012
# The seconds for which one draw of a viewer holds. A choice of this project: no measurement gives it.
LOOK_SECONDS: Final = 2.0
LOOK_TICKS: Final = round(LOOK_SECONDS / TICK)
# The fog density at which the game's own bots lose a target (static read of the server library).
STOCK_FOG: Final = 0.95
# How our bots see through smoke without a setting of their own.
DEFAULT_COVER: Final = Concealment()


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
    a cloud in ticks (`mapgen.sim.explosive_use.smoke_radii`), and which clouds are dust (`dust`, C rows of
    `mapgen.sim.explosive_use.DUST_ROWS`; None with no dust in play)."""

    centers: Any
    until: Any
    radius: float
    life: int
    dust: Any = None


class Fire(NamedTuple):
    """The fires in play: the floor under each (`centres`, F x 3), its radius now and whether it burns (`radius`,
    `live`, F), and which players burn (`burning`, A)."""

    centres: Any
    radius: Any
    live: Any
    burning: Any


class Fog(NamedTuple):
    """The map's master fog (`mapgen.sim.fogsight.master_fog`)."""

    start: Any
    end: Any
    max_density: Any
    # One over the distance from `start` to `end`.
    per_unit: Any = None


class Flash(NamedTuple):
    """Each player's flash blindness (A each): its peak, the blast tick and the fade in ticks."""

    peak: Any
    start: Any
    length: Any


class Viewers(NamedTuple):
    """How the players of a round see: the round's key (`key`, None for a fixed one), who is one of the game's own
    bots (`stock`, A, or False for nobody), the chance that each player misses each other one because of darkness and
    glare (`miss`, A x A or 0), what cover does to a line (`cover`) and the share of it that hides each target
    (`hidden`, A or 1), and the map's plants and view brushes (`veils`, None without any)."""

    key: Any = None
    stock: Any = False
    miss: Any = 0.0
    cover: Concealment = DEFAULT_COVER
    hidden: Any = 1.0
    veils: foliage.Veils | None = None

    @property
    def partly(self) -> bool:
        """Whether these viewers miss targets with neither smoke nor fog in play."""
        return bool(self.cover.foliage) or self.veils is not None or not isinstance(self.miss, float)


class Obscurants(NamedTuple):
    """What hides players beyond walls, and how they see (`viewers`). Each is None when none is in play."""

    smoke: Smoke | None = None
    fire: Fire | None = None
    fog: Fog | None = None
    flash: Flash | None = None
    viewers: Viewers = Viewers()


def held_draws(key: Any, stream: int, shape: tuple[int, ...], tick: Any) -> jax.Array:
    """Uniform draws of `shape` at `tick` from the round's `key`, each held for `LOOK_TICKS`. Each entry changes at
    a tick of its own, so a team does not lose or find a target all at once."""
    base = jax.random.fold_in(jax.random.PRNGKey(0) if key is None else key, stream)
    phase = jax.random.randint(jax.random.fold_in(base, 0), shape, 0, LOOK_TICKS)
    look = tick // LOOK_TICKS
    now = jax.random.uniform(jax.random.fold_in(base, look + 1), shape)
    later = jax.random.uniform(jax.random.fold_in(base, look + 2), shape)
    return jnp.where(tick % LOOK_TICKS + phase >= LOOK_TICKS, later, now)


def smoke_hides(xp: Any, eyes: Any, smoke: Smoke, tick: Any) -> Any:
    """N x N: whether a smoke cloud up at `tick` lies on the line between two of the points `eyes` (N x 3).
    `xp` is `numpy` or `jax.numpy`."""
    return smoke_blocks(
        xp, eyes, smoke.centers, smoke.until, radius=smoke.radius, tick=tick, life=smoke.life, dust=smoke.dust
    )


def flash_passes(flash: Flash, tick: Any, key: Any) -> jax.Array:
    """A: whether each blinded player detects at `tick`, with the chance `1 - strength`. The draw is the player's own
    and holds for a time (`held_draws` of the round's `key`), so a player gets its sight back once."""
    strength = blind_strength(jnp, flash.peak, flash.start, flash.length, tick)
    return held_draws(key, DETECT_SEED, strength.shape, tick) < 1.0 - strength


def cover_chance(
    eyes: Any, targets: Any, tick: Any, smoke: Smoke | None, *, cover: Concealment, hidden: Any = 1.0
) -> Any:
    """P x C: the chance that an eye (`eyes`, P x 3) sees each of `targets` (C x 3) through the smoke clouds and the
    foliage of `cover`. It falls with the depth of the line inside them. `hidden` (C or 1) is the share of the depth
    that counts for a target."""
    volumes = cover_volumes(
        jnp,
        cover.foliage,
        smoke_center=None if smoke is None else smoke.centers,
        smoke_until=None if smoke is None else smoke.until,
        smoke_radius=None if smoke is None else smoke.radius,
        smoke_life=1 if smoke is None else smoke.life,
        smoke_density=cover.smoke_density,
        dust=None if smoke is None else smoke.dust,
        tick=tick,
    )
    return jnp.exp(-cover.miss_per_depth * hidden * depth_through(jnp, eyes, targets, **volumes))


def plant_chance(depth: Any, cover: Concealment, hidden: Any = 1.0) -> Any:
    """The chance that one of our bots sees a target through `depth` of plants: the rule of `cover_chance`."""
    return jnp.exp(-cover.miss_per_depth * hidden * depth)


def clear_of(feet: Any, floors: Any, tick: Any, obscurants: Obscurants, eyes: Any = None) -> jax.Array:
    """A x A: the pairs (row sees column) that the obscurants let through at `tick`, for players standing at `feet`
    (A x 3, the floor height under each eye) on `floors` (A x 3, where each stands, which a fire on another storey
    does not backlight) with their eyes at `eyes` (A x 3; a standing eye over `feet` when None)."""
    count = feet.shape[0]
    clear = jnp.ones((count, count), jnp.bool_)
    if eyes is None:
        eyes = feet + jnp.asarray([0.0, 0.0, EYE_HEIGHT], feet.dtype)
    viewers = obscurants.viewers
    stock = jnp.broadcast_to(jnp.asarray(viewers.stock), (count,))[:, None]
    # The chance that our bots see each target.
    chance: Any = 1.0 - jnp.broadcast_to(jnp.asarray(viewers.miss, jnp.float32), (count, count))
    if obscurants.smoke is not None or viewers.cover.foliage:
        chance = chance * cover_chance(eyes, eyes, tick, obscurants.smoke, cover=viewers.cover, hidden=viewers.hidden)
    if obscurants.smoke is not None:
        clear = clear & ~(stock & smoke_hides(jnp, eyes, obscurants.smoke, tick))
    lit: Any = False
    if viewers.veils is not None:
        depth = foliage.depth_in(viewers.veils, eyes, eyes)
        chance = chance * plant_chance(depth, viewers.cover, viewers.hidden)
        clear = clear & ~(stock & foliage.hides_from_stock(viewers.veils, feet, eyes, eyes, depth))
    if obscurants.fire is not None:
        fire = obscurants.fire
        clear = clear & ~flames_block(jnp, eyes, fire.centres, fire.radius, fire.live)
        lit = backlit(jnp, eyes, floors, fire.centres, fire.radius, fire.live, fire.burning)
    if obscurants.fog is not None:
        fog = obscurants.fog
        distance = jnp.sqrt(((feet[None, :, :] - feet[:, None, :]) ** 2).sum(-1))
        seen = see_chance(jnp, distance, fog.start, fog.end, fog.max_density, fog.per_unit)
        # A silhouette is seen at any range inside the view distance, with no fog chance.
        chance = chance * jnp.where(lit & (distance < fog.end), 1.0, seen)
        density = fog.max_density * ramp(jnp, distance, fog.start, fog.end, fog.per_unit)
        clear = clear & ~(stock & (density >= STOCK_FOG))
    if obscurants.smoke is not None or obscurants.fog is not None or viewers.partly:
        clear = clear & (stock | (held_draws(viewers.key, LOOK_SEED, (count, count), tick) < chance))
    if obscurants.flash is not None:
        clear = clear & flash_passes(obscurants.flash, tick, viewers.key)[:, None]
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
    """Whether the line between two eyes stays in open space of the sight field `grid` (`sightfield.lines_clear`)."""
    return sightfield.line_clear(grid, from_eye, to_eye)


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
    opened: Any = False,
) -> jax.Array:
    """The sight test of one pair: with a sight field (`grid`, and `has_hull` true), a clear eye line from `from_eye`
    to `to_eye`, else the coarse step's answer (`coarse`); then, with `obscurants`, what they let through at `tick`
    for the viewer and the target standing at `feet` (2 x 3, the viewer first). `opened` says
    that something broke which the field still holds on the line (`breakage.past_boards`)."""
    result: jax.Array = jnp.asarray(coarse)
    if grid is not None:
        result = jnp.where(jnp.asarray(has_hull), eye_line_clear(grid, from_eye, to_eye) | opened, result)
    if obscurants is not None:
        result = result & clear_of(feet, feet, tick, obscurants)[0, 1]
    return result


# The view cone of the game's bots, whole angles in degrees: in an attack and at rest (`bot_vis_fov_attack_base` and
# `bot_vis_fov_idle_base`, `tests/fixtures/perception_reads.json`). The game narrows it for easy bots and widens it for
# hard and impossible ones. It has no factor for the fourth difficulty, normal, which our servers set.
ATTACK_CONE: Final = 90.0
IDLE_CONE: Final = 150.0


def in_cone(view: Any, cone: Any, eyes: Any) -> jax.Array:
    """A x A: whether the row looks toward the column's eye: at most half of its `cone` (A, degrees) off its `view` (A x
    2, the yaw and the pitch in degrees, up positive) in any direction. A cone is at most 180 degrees wide. A bot
    without a view (a NaN yaw) looks to all sides."""
    gap = eyes[None] - eyes[:, None]
    yaw, pitch = jnp.radians(view[:, 0]), jnp.radians(view[:, 1])
    level = jnp.cos(pitch)
    looks = jnp.stack([level * jnp.cos(yaw), level * jnp.sin(yaw), jnp.sin(pitch)], axis=-1)
    ahead = (gap * looks[:, None]).sum(-1)
    # Squares, because the play loop takes no root of every pair.
    edge = (gap**2).sum(-1) * (jnp.cos(jnp.radians(cone) / 2) ** 2)[:, None]
    return ((ahead >= 0.0) & (ahead**2 >= edge)) | ~jnp.isfinite(view[:, 0])[:, None]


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
    views: tuple[Any, Any] | None = None,
) -> jax.Array:
    """A x A: `sees` for every ordered pair of bots (row sees column), from each bot's area (`areas`, A), the
    point it stands on (`points`, A x 3) and its eye (`eyes`, A x 3). `grid` is the world's
    sight field, and `table` the coarse step's (`sight`, `bounds`), read only without one. With `obscurants`, only the
    pairs they let through at `tick`, for bots standing at `feet` (A x 3, `points` when None) on `points`. With
    `views` (each bot's view and cone, A x 2 and A), only the pairs `in_cone`."""
    count = areas.shape[0]
    result: jax.Array
    if grid is not None:
        result = jax.vmap(lambda eye: jax.vmap(lambda other: eye_line_clear(grid, eye, other))(eyes))(eyes)
    elif table is None:
        result = jnp.ones((count, count), jnp.bool_)
    else:
        sight, bounds = table
        result = jax.vmap(
            lambda viewer: jax.vmap(lambda area, point: grid_seen(sight, bounds, viewer, area, point))(areas, points)
        )(areas)
    if obscurants is not None:
        result = result & clear_of(points if feet is None else feet, points, tick, obscurants, eyes)
    if views is not None:
        result = result & in_cone(*views, eyes)
    return result


__all__ = [
    "ATTACK_CONE",
    "DETECT_SEED",
    "IDLE_CONE",
    "LOOK_SECONDS",
    "LOOK_SEED",
    "LOW_LIGHT_SEED",
    "PLANT_SEED",
    "POINT_SEED",
    "Fire",
    "Flash",
    "Fog",
    "Obscurants",
    "SightError",
    "Smoke",
    "Viewers",
    "clear_of",
    "cover_chance",
    "eye_line_clear",
    "flash_passes",
    "grid_seen",
    "held_draws",
    "in_cone",
    "pair_sight",
    "plant_chance",
    "region_table",
    "require_walls",
    "sees",
    "smoke_hides",
]
