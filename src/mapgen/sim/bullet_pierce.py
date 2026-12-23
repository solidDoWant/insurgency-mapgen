"""A round that goes through bodies and walls (the rule of `docs/dev/bullet-penetration.md`).

One round along a line can hit several players and walls. The hits are taken in order of distance from the shooter. The
round carries a penetration value ``P`` that starts at 0. At a hit:

1. The power left is the ammo's ``PenetrationPower`` curve at the distance of the hit, minus ``P``. At 0 or less
   the round stops before it damages the body.
2. The damage of the hit is scaled by the ammo's ``PenetrationDamage`` curve read at ``P`` (1 for no curve).
3. The use is the cost of a wall times its thickness. ``P`` grows by the use. A use above the power left leaves no
   power for what is further on, so the round stops there.
4. A body leaves a fixed share of the damage to what is behind it (`body_share`) and takes no power.

A wall is one more hit on the line, which takes no damage: `wall_hits` gives its use from the walls that
`mapgen.sim.hullfield.walls_on_line` finds. `chain_factors` takes bodies and walls together, so ``P`` runs over both.

A body that the round misses changes nothing. The armour loss is 0 in both theaters, so armour adds nothing to
``P``. The shares of a body are measured on the game server with two players in line. They do not follow from one
thickness of a body, so the simulator plays the measured shares and not the use of the page.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.geometry.materials import NAMES
from mapgen.sim import bullet_damage, theater_values, wall_penetration
from mapgen.sim.bullet_damage import HIT_GROUPS, _cells
from mapgen.sim.bullet_hits import interp
from mapgen.sim.hullfield import _GRAZE, CELL, UNKNOWN_MATERIAL, Walls, _extent, _heights
from mapgen.sim.joined import longest_side

# The share of a round's damage that a body leaves to the players behind it, measured: through the front or the back
# (the mean of 60 rounds up the chest, 0 for the 37 that stop in the body: 0.13 for an AK-74, 0.12 for an M9), through a
# side, and through an arm first.
BODY_SHARE_FRONT: Final = 0.13
BODY_SHARE_SIDE: Final = 0.7
BODY_SHARE_ARM: Final = 0.9
_ARMS: Final = tuple(HIT_GROUPS.index(arm) for arm in ("leftarm", "rightarm"))
_POWER: Final = "penetrationpower/"
_SCALE: Final = "penetrationdamage/"

Floats = npt.NDArray[np.float64]


@dataclass(frozen=True)
class PierceTable:
    """Each weapon's two curves as arrays (W x P, padded by repeating the last point). A weapon without a
    ``PenetrationDamage`` curve has the points (0, 1)."""

    power_x: Floats
    power_y: Floats
    scale_x: Floats
    scale_y: Floats


def _pad(curves: Sequence[list[tuple[float, float]]]) -> tuple[Floats, Floats]:
    longest = max(len(c) for c in curves)
    padded = [c + [c[-1]] * (longest - len(c)) for c in curves]
    return np.array([[x for x, _ in c] for c in padded]), np.array([[y for _, y in c] for c in padded])


def has_power(values: Mapping[str, object], weapon: str, theater: str = "tug") -> bool:
    """Whether the theater values hold a penetration power curve for `weapon`."""
    return bool(bullet_damage.ammo_curve(values, weapon, theater, _POWER))


def pierce_table(
    weapons: Sequence[str], theater: str = "tug", values: Mapping[str, object] | None = None
) -> PierceTable:
    """The `PierceTable` of `weapons` from the theater values (the committed file by default)."""
    values = theater_values.load() if values is None else values
    power, scale = [], []
    for weapon in weapons:
        if not has_power(values, weapon, theater):
            raise ValueError(f"the {theater} theater values hold no penetration power for {weapon}")
        power.append(bullet_damage.ammo_curve(values, weapon, theater, _POWER))
        scale.append(bullet_damage.ammo_curve(values, weapon, theater, _SCALE) or [(0.0, 1.0)])
    power_x, power_y = _pad(power)
    scale_x, scale_y = _pad(scale)
    return PierceTable(power_x, power_y, scale_x, scale_y)


def ammo_pierce_table(ammos: Sequence[Mapping[str, float]]) -> PierceTable:
    """The `PierceTable` of rounds given by their stat rows (`weapon_stats`, TUG). Raises `ValueError` for a row without
    a power curve."""
    power, scale = [], []
    for row in ammos:
        power.append(bullet_damage._points(row, _POWER))
        scale.append(bullet_damage._points(row, _SCALE) or [(0.0, 1.0)])
        if not power[-1]:
            raise ValueError("a round has no penetration power")
    return PierceTable(*_pad(power), *_pad(scale))


def wall_costs(values: Mapping[str, object] | None = None, theater: str = "tug") -> Floats:
    """The power that a unit of each material code (`mapgen.geometry.materials`, 256) takes from a round; inf for a code
    of no material. A grate costs nothing: the trace of a bullet goes through it (static read of the server library).
    The costs of the stock theater are not read."""
    player = _cells(theater_values.load() if values is None else values, "player", "player_settings", theater)
    costs = np.full(256, np.inf)
    for code, name in NAMES.items():
        costs[code] = 0.0 if name == "char_tex_grate" else wall_penetration.cost_per_unit(player, name)
    return costs


# The power that a unit of a free material takes in `line_use`, far below that of any other.
_TRACE: Final = 1e-6


def longest_way(values: Mapping[str, object] | None = None, theater: str = "tug") -> float:
    """The longest way through one wall that a round can go (``damage/max_penetration_distance``), in units."""
    player = _cells(theater_values.load() if values is None else values, "player", "player_settings", theater)
    return player["damage/max_penetration_distance"]


def wall_hits(walls: Walls, costs: Any, longest: float) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The walls on the lines of R rounds (each field with R first) as hits of `chain_factors`, each R x (W + 1): the
    distance, whether there is a wall, and its use. `costs` is `wall_costs`, and `longest` the longest way through one
    wall (``damage/max_penetration_distance``). The last hit is where the query stops: a wall that nothing passes."""
    use = jnp.asarray(costs, jnp.float32)[walls.material] * walls.thickness
    use = jnp.where(walls.thickness > longest, jnp.inf, use)
    slots = jnp.arange(walls.entry.shape[-1])
    distance = jnp.concatenate([walls.entry, walls.stop_at[..., None]], axis=-1)
    there = jnp.concatenate([slots < walls.held[..., None], jnp.isfinite(walls.stop_at)[..., None]], axis=-1)
    use = jnp.concatenate([use, jnp.full((*walls.stop_at.shape, 1), jnp.inf)], axis=-1)
    return distance, there, jnp.where(there, use, 0.0)


def body_share(group: Any, from_side: Any) -> jax.Array:
    """The share of its damage that a round keeps after a body it hit at `group` (an index into `HIT_GROUPS`), entering
    through a side (`from_side`) or through the front or the back. A head or a leg counts as the chest: only the chest
    and the arms are measured."""
    side = jnp.where(jnp.isin(group, jnp.asarray(_ARMS)), BODY_SHARE_ARM, BODY_SHARE_SIDE)
    return jnp.where(from_side, side, BODY_SHARE_FRONT)


def chain_factors(
    *,
    power_x: Any,
    power_y: Any,
    scale_x: Any,
    scale_y: Any,
    distance: Any,
    hit: Any,
    use: Any = 0.0,
    walls: Any = 0.0,
    share: Any = 1.0,
) -> jax.Array:
    """The damage factor of each body a round meets (0 where the round never gets there or misses).

    `power_x`, `power_y`, `scale_x` and `scale_y` are the curves of the round's weapon (each R x P, one row for each
    round). `distance` and `hit` (R x K) are the distance of each of the K bodies from the shooter and whether the
    round hits it, in any order: the bodies are taken nearest first. `share` (one number or R x K) is the part of
    the damage that each one leaves to those behind it (`body_share`), and `use` the power it takes: 0 for a body, the
    one of `wall_hits` for a wall. `walls` (one number or R x K) is the power that walls which are not in the K take
    before each one (`wall_use`), inf where they stop the round. Gives R x K, in the order given."""
    order = jnp.argsort(distance, axis=-1)
    near = jnp.take_along_axis(distance, order, axis=-1)
    struck = jnp.take_along_axis(hit, order, axis=-1)
    uses = jnp.take_along_axis(jnp.broadcast_to(jnp.asarray(use, jnp.float32), distance.shape), order, axis=-1)
    before = jnp.take_along_axis(jnp.broadcast_to(jnp.asarray(walls, jnp.float32), distance.shape), order, axis=-1)
    shares = jnp.take_along_axis(jnp.broadcast_to(jnp.asarray(share, jnp.float32), distance.shape), order, axis=-1)
    curve = jax.vmap(interp)

    def step(carry: tuple[Any, Any], column: tuple[Any, Any, Any, Any, Any]) -> tuple[tuple[Any, Any], Any]:
        (used, kept), (at, hits, takes, wall, leaves) = carry, column
        passes = hits & (curve(at, power_x, power_y) - used - wall > 0.0)
        factor = jnp.where(passes, kept * curve(jnp.where(passes, used + wall, 0.0), scale_x, scale_y), 0.0)
        # A body with power left takes its damage and adds its use to `used`. When the use is above the power left,
        # `used` ends above the power of every body further on (the power curve never rises), so the round stops
        # there: the stop needs no test of its own.
        return (jnp.where(passes, used + takes, used), jnp.where(passes, kept * leaves, kept)), factor

    # Few bodies stand on a line, so the steps are written out: a loop costs the GPU a copy to the host at every pass.
    carry, factors = (jnp.zeros(distance.shape[0], jnp.float32), jnp.ones(distance.shape[0], jnp.float32)), []
    for k in range(distance.shape[1]):
        carry, factor = step(carry, (near[:, k], struck[:, k], uses[:, k], before[:, k], shares[:, k]))
        factors.append(factor)
    ordered = jnp.stack(factors, axis=1)
    result: jax.Array = jnp.take_along_axis(ordered, jnp.argsort(order, axis=-1), axis=-1)
    return result


def _crossed_cells(start: Any, delta: Any, corner: Any, cells: int) -> tuple[Any, Any, Any]:
    """The cells that the ground line `start` + t x `delta` (t from 0 to 1) crosses in a field of at most `cells` cells
    on a side whose corner is `corner`: their numbers (2 x `cells`, 2) and the range of t in each (empty for a cell that
    is not crossed). In a row of cells across the longer way of the line, the line crosses at most two."""
    flip = jnp.abs(delta[1]) > jnp.abs(delta[0])

    def along(point: Any) -> tuple[Any, Any]:
        return jnp.where(flip, point[1], point[0]), jnp.where(flip, point[0], point[1])

    (start_a, start_b), (delta_a, delta_b), (corner_a, corner_b) = along(start), along(delta), along(corner)
    delta_a = jnp.where(jnp.abs(delta_a) < 1e-6, 1e-6, delta_a)
    number = jnp.arange(cells, dtype=jnp.float32)
    one = (corner_a + (number - 0.5) * CELL - start_a) / delta_a
    two = one + CELL / delta_a
    first, last = jnp.clip(jnp.minimum(one, two), 0.0, 1.0), jnp.clip(jnp.maximum(one, two), 0.0, 1.0)
    enters = jnp.round((start_b + delta_b * first - corner_b) / CELL)
    leaves = jnp.round((start_b + delta_b * last - corner_b) / CELL)
    border = corner_b + jnp.minimum(enters, leaves) * CELL + CELL / 2
    turn = (border - start_b) / jnp.where(jnp.abs(delta_b) < 1e-6, 1e-6, delta_b)
    turn = jnp.where(enters == leaves, last, jnp.clip(turn, first, last))
    first, last = jnp.concatenate([first, turn]), jnp.concatenate([turn, last])
    # The cell of each part is that of its middle: a line on the edge of two cells rounds to either at its ends.
    across = jnp.round((start_b + delta_b * (first + last) / 2 - corner_b) / CELL)
    number = jnp.concatenate([number, number])
    cell = jnp.stack([jnp.where(flip, across, number), jnp.where(flip, number, across)], axis=1).astype(jnp.int32)
    return cell, first, last


def solid_on_line(grid: tuple[Any, ...], materials: Any, start: Any, end: Any, weights: Any) -> tuple[Any, Any]:
    """How far (units) the line from `start` to `end` (points, 3) goes through solid of the field `grid`, and the sum
    over its solid parts of their length times the weight of their material code (`weights`, 256). `grid` and
    `materials` are those of `walls_on_line`, which gives the walls one by one at many times the cost. A touch of a
    solid (`_GRAZE`) counts for nothing, and neither does a material of weight 0. A solid of a field for rounds
    (`mapgen.sim.roundfield`) counts by the share of its cell that it fills."""
    floors, free, origin = grid[:3]
    nx, ny = _extent(floors)
    delta = end - start
    length = jnp.linalg.norm(delta)
    cell, first, last = _crossed_cells(start[:2], delta[:2], origin[:2], longest_side(floors, nx, ny))
    inside = (cell[:, 0] >= 0) & (cell[:, 0] < nx) & (cell[:, 1] >= 0) & (cell[:, 1] < ny) & (last > first)
    i, j = jnp.clip(cell[:, 0], 0, nx - 1), jnp.clip(cell[:, 1], 0, ny - 1)
    at = (i, j) if len(grid) == 3 else (grid[3], i, j)
    f, room = _heights(floors, free, at, origin)
    has = jnp.isfinite(f)
    codes = jnp.zeros(f.shape, jnp.uint8) if materials is None else materials[at]
    share = jnp.ones((len(first), f.shape[1] + 1), jnp.float32)
    if codes.dtype == jnp.uint16:
        share = share.at[:, :-1].set((codes >> 8) / 255.0)
        codes = (codes & 255).astype(jnp.uint8)
    # The solid spans of a cell, lowest first: under each floor, and above the last one (of unknown material).
    edge = jnp.full((len(first), 1), jnp.inf)
    low = jnp.concatenate([-edge, jnp.where(has, f + room, jnp.inf)], axis=1)
    high = jnp.concatenate([jnp.where(has, f, jnp.inf), edge], axis=1)
    codes = jnp.concatenate([jnp.where(has, codes, UNKNOWN_MATERIAL), jnp.zeros((len(first), 1), jnp.uint8)], axis=1)
    rise = jnp.where(jnp.abs(delta[2]) < 1e-3, 1e-3, delta[2])
    one, two = (low - start[2]) / rise, (high - start[2]) / rise
    enter = jnp.maximum(jnp.minimum(one, two), first[:, None])
    leave = jnp.minimum(jnp.maximum(one, two), last[:, None])
    long = (leave - enter) * length
    # A cell with no floor at all is not read as a wall, as in `hull_sight`.
    long = jnp.where((long > _GRAZE) & (jnp.any(has, axis=1) & inside)[:, None], long, 0.0)
    weight = jnp.asarray(weights, jnp.float32)[codes]
    long = jnp.where(weight > 0.0, long * share, 0.0)
    return jnp.sum(long), jnp.sum(jnp.where(long > 0.0, long * weight, 0.0))


def wall_use(grid: tuple[Any, ...], start: Any, end: Any, *, materials: Any, costs: Any, longest: float) -> jax.Array:
    """The power (a scalar) that the walls between `start` and `end` (points, 3) take from a round; inf where nothing
    passes. `grid` and `materials` are those of `mapgen.sim.hullfield.walls_on_line`, `costs` and `longest` those of
    `wall_hits`. Solid of more than `longest` units in all counts as one wall that is too thick."""
    solid, use = solid_on_line(grid, materials, start, end, costs)
    return jnp.where(solid > longest, jnp.inf, use)


def line_use(
    grid: tuple[Any, ...], start: Any, end: Any, *, materials: Any, costs: tuple[Any, ...], shut: Any
) -> jax.Array:
    """The power that a round loses from `start` to `end`, a line that sight does not pass (`shut`) or does. `costs` are
    those of `mapgen.sim.roundfield.costs` for the two. A shut line with no solid of the field on it stops the round:
    the wall that sight meets is a sheet with no thickness, or stands over a drop."""
    closed, clear = costs
    longest = longest_way()
    # On a shut line a free material (a grate) takes a trace, so that it is not read as no solid at all.
    costs_here = jnp.where(shut, jnp.maximum(closed, _TRACE), clear)
    used = wall_use(grid, start, end, materials=materials, costs=costs_here, longest=longest)
    return jnp.where(used <= _TRACE * longest, jnp.where(shut & (used <= 0.0), jnp.inf, 0.0), used)


def factor_after(used: Any, away: Any, curves: tuple[Any, ...]) -> jax.Array:
    """The damage factor (a scalar) of a round that gave `used` of its power to the walls and bodies before the target
    `away`; 0 when they stopped it. `curves` are the four curves of the round's row of a `PierceTable`. The power left
    never grows with the distance, so a round that has power left at the target had it at every wall before."""
    power_x, power_y, scale_x, scale_y = curves
    return jnp.where(interp(away, power_x, power_y) > used, interp(used, scale_x, scale_y), 0.0)


__all__ = [
    "BODY_SHARE_ARM",
    "BODY_SHARE_FRONT",
    "BODY_SHARE_SIDE",
    "PierceTable",
    "ammo_pierce_table",
    "body_share",
    "chain_factors",
    "factor_after",
    "line_use",
    "longest_way",
    "pierce_table",
    "solid_on_line",
    "wall_costs",
    "wall_hits",
    "wall_use",
]
