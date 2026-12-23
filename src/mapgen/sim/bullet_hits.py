"""Per-round bullet hits: where a fired round meets the target's hitboxes, and the health it takes.

This is the hit model behind the cores' bullet-damage switch (off by default). With it off, a shooter kills
with the engagement model's calibrated rate; with it on, every round a gun fires is one hit test:

* **Direction.** The round leaves toward the shooter's aim point on the target (`aim_height` units above
  the target's origin, on its centre line) plus an aim error, a normal angle of standard deviation
  `mapgen.sim.limits.aim_spread_at` of the distance in yaw and in pitch, plus the gun's spread
  (`mapgen.sim.guns.Gun.spread`, a uniform disc of that radius, one draw for each pellet).
  At distance d an angle e moves the point d * tan(e) across and up.
* **Hit group.** The point is looked up in the target's hit-group map for its stance (`HitGroupMap`): a
  grid of rays, 2 units apart, that the measurement puppet cast at a player in the engine
  (``mapgen.build.measure_hitgroup``), with each ray's hit group or a miss. The puppet was measured from
  its front and from its left side. `seen_view` picks the map by the angle between the target's body and
  the line to the shooter: the front map within 45 degrees of its front or its back, else the side map.
  It also says which way the map lies for the shooter, so the legs of a prone target that faces to the
  shooter's right are on the shooter's left. The map of the theater the sim plays is used for every
  weapon. The split between groups is exact only for the pose of the weapon the puppet held (stock
  ``weapon_mp5``, TUG ``weapon_m4a1``): about 2 % of the prone front cells move between the stomach and
  the arms with another weapon, and the head cells do not move. Per-weapon poses are not modelled.
* **Damage.** A hit takes `mapgen.sim.bullet_damage.health_lost` of the weapon, group and distance: the
  ammo's damage curve times the ammo and player hit-group factors, the armour's factor and the factor of the
  bodies the round went through, then capped at full health and rounded once, as the engine rounds. Nothing
  here is fitted.
* **Range.** A round that travels further than the weapon's ``maxrange`` (`mapgen.sim.guns.max_range`) misses.

`DamageTable` holds each weapon's curve and factors as arrays, and `round_damage` (NumPy) and
`jax_round_damage` (JAX) give the health that rounds take from the same inputs, so the two cores agree.
The committed maps are ``hit_groups/<theater>.json``: numbers only, written by
``python -m mapgen.build.measure_hitgroup`` from the operator's measurement.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.sim import bullet_damage, guns, theater_values

MAP_DIR: Final = Path(__file__).with_name("hit_groups")
THEATER_MAPS: Final = {"stock": "stock.json", "tug": "tug.json"}
STANCES: Final = ("stand", "crouch", "prone")
# The measured views of a target. A `HitGroupMap` stacks them in this order, every stance of a view together.
VIEWS: Final = ("front", "side")
# The front map holds for a shooter within this angle of the target's front or back, the side map for the rest.
FRONT_DEGREES: Final = 45.0
# A cell that no hitbox covers.
MISS: Final = -1
# In place of a hit group: the shooter aims at the centre line of the target, whichever side it shows, at the height of
# the middle of the stomach in the front map. A stock bot counts its own aim error from there.
CENTRE_LINE: Final = len(bullet_damage.HIT_GROUPS)
# The units beside every target at which a round passes that leaves a quarter turn or more off its aim point.
BEHIND: Final = 1e6
# The measured map's group numbers (the Source SDK's hit groups) of `bullet_damage.HIT_GROUPS`, in order.
_GROUP_NUMBERS: Final = {"head": 1, "chest": 2, "stomach": 3, "leftarm": 4, "rightarm": 5, "leftleg": 6, "rightleg": 7}

Ints = npt.NDArray[np.int32]
Floats = npt.NDArray[np.float64]


class HitGroupMapError(ValueError):
    """A hit-group map file that this module cannot read."""


@dataclass(frozen=True)
class HitGroupMap:
    """The hit-group grid of each view and stance, stacked: `cells` is (V * S) x H x W, each cell an index into
    `bullet_damage.HIT_GROUPS` or `MISS`. The front view of every stance comes first (`shape_index`). Cell
    (k, i, j) is the ray at height `bottom + i * step` and at `left + j * step` along the axis across the view:
    to the target's left in the front view, to its front in the side view. All share one grid: smaller grids
    pad with `MISS`."""

    cells: Ints
    left: float
    bottom: float
    step: float

    def stance_index(self, stance: str) -> int:
        return STANCES.index(stance)

    def shape_index(self, stance: str, view: str = "front") -> int:
        """The first index of `cells` for `stance` seen in `view`."""
        return VIEWS.index(view) * len(STANCES) + STANCES.index(stance)

    def groups(self, shape: Ints, across: Floats, up: Floats) -> Ints:
        """The hit group index (or `MISS`) of the points (`across`, `up`, on the map's own axes) on targets of
        `shape` (`shape_index`)."""
        col = np.rint((np.asarray(across) - self.left) / self.step).astype(np.int64)
        row = np.rint((np.asarray(up) - self.bottom) / self.step).astype(np.int64)
        _, height, width = self.cells.shape
        inside = (col >= 0) & (col < width) & (row >= 0) & (row < height)
        found = self.cells[np.asarray(shape), np.clip(row, 0, height - 1), np.clip(col, 0, width - 1)]
        result: Ints = np.where(inside, found, MISS).astype(np.int32)
        return result

    def middle(self, stance: str, group: str, view: str = "front") -> float:
        """The mean height of the cells of `group` in `stance`: a default aim point."""
        return self._centre(stance, group, view)[1]

    def aim_point(self, stance: str, group: str, view: str = "front") -> tuple[float, float]:
        """Where a shooter that aims at `group` aims: across (on the map's own axis) and up. In the front view it
        is on the body's centre line. In the side view it is the middle of the group in both directions, because
        a prone body lies behind its origin."""
        across, up = self._centre(stance, group, view)
        return (across if view == "side" else 0.0), up

    def _centre(self, stance: str, group: str, view: str) -> tuple[float, float]:
        cells = self.cells[self.shape_index(stance, view)]
        rows, cols = np.nonzero(cells == bullet_damage.HIT_GROUPS.index(group))
        if rows.size == 0:
            raise HitGroupMapError(f"the {stance} {view} map has no {group} cells")
        return float(self.left + self.step * cols.mean()), float(self.bottom + self.step * rows.mean())


def read_map(document: Mapping[str, Any]) -> HitGroupMap:
    """The `HitGroupMap` of a ``hit_group_map`` document (``mapgen.build.measure_hitgroup``)."""
    if document.get("schema_version") != 1:
        raise HitGroupMapError("unknown hit-group map schema")
    stances = document.get("stances")
    if not isinstance(stances, Mapping) or set(stances) != set(STANCES):
        raise HitGroupMapError(f"the map needs the stances {list(STANCES)}")
    miss = str(document.get("miss", "."))
    by_number = {n: i for i, n in enumerate(_GROUP_NUMBERS[g] for g in bullet_damage.HIT_GROUPS)}
    views = [stances[s][view] for view in VIEWS for s in STANCES]
    steps = {float(v["step"]) for v in views}
    if len(steps) != 1:
        raise HitGroupMapError("the stances' grids have different steps")
    step = steps.pop()
    left = min(float(r["from"]) for v in views for r in v["rows"])
    bottom = min(float(r["z"]) for v in views for r in v["rows"])
    top = max(float(r["z"]) for v in views for r in v["rows"])
    right = max(float(r["from"]) + step * (len(r["cells"]) - 1) for v in views for r in v["rows"])
    height = round((top - bottom) / step) + 1
    width = round((right - left) / step) + 1
    cells = np.full((len(views), height, width), MISS, dtype=np.int32)
    for s, view in enumerate(views):
        for row in view["rows"]:
            i = round((float(row["z"]) - bottom) / step)
            j0 = round((float(row["from"]) - left) / step)
            for k, char in enumerate(str(row["cells"])):
                # Groups the damage tables do not hold (generic, gear) take no health: a miss here.
                if char != miss:
                    cells[s, i, j0 + k] = by_number.get(int(char, 16), MISS)
    return HitGroupMap(cells, left, bottom, step)


@cache
def committed_map(theater: str = "tug") -> HitGroupMap:
    """The committed hit-group map of `theater` (``stock`` or ``tug``)."""
    if theater not in THEATER_MAPS:
        raise HitGroupMapError(f"no hit-group map for theater {theater!r}")
    return read_map(json.loads((MAP_DIR / THEATER_MAPS[theater]).read_text()))


@dataclass(frozen=True)
class DamageTable:
    """Each agent's weapon as arrays: its damage curve (A x P distances and damages, padded by repeating the
    last point, which keeps the curve flat after it) and the product of the ammo and player factors of each
    hit group (A x G)."""

    distances: Floats
    damages: Floats
    factors: Floats
    max_ranges: Floats  # per weapon, inf without one


def damage_table(
    weapons: Sequence[str], theater: str = "tug", values: Mapping[str, object] | None = None
) -> DamageTable:
    """The `DamageTable` of `weapons` (one per agent) from the theater values (the committed file by default)."""
    values = theater_values.load() if values is None else values
    curves = []
    factors = []
    for weapon in weapons:
        points = bullet_damage.ammo_curve(values, weapon, theater)
        if not points:
            raise ValueError(f"the {theater} theater values hold no damage curve for {weapon}")
        curves.append(points)
        row = []
        for group in bullet_damage.HIT_GROUPS:
            hit = bullet_damage.hit(values, weapon, group, 0.0, theater)
            if hit.ammo_factor is None or hit.player_factor is None:
                raise ValueError(f"the {theater} theater sets no hit-group factor for {weapon} {group}")
            row.append(hit.ammo_factor * hit.player_factor)
        factors.append(row)
    longest = max(len(c) for c in curves)
    padded = [c + [c[-1]] * (longest - len(c)) for c in curves]
    return DamageTable(
        np.array([[d for d, _ in c] for c in padded]),
        np.array([[v for _, v in c] for c in padded]),
        np.array(factors),
        np.array([guns.max_range(w) or np.inf for w in weapons]),
    )


def seen_view(seen_from: Any, xp: Any) -> tuple[Any, Any]:
    """The view (an index into `VIEWS`) of a target seen from `seen_from`, and the sign that turns a point across the
    shooter's line (positive to the shooter's left) into one on the axis of that view's map.

    `seen_from` is the bearing from the target to the shooter less the yaw of the target's body, in radians: 0 in
    front of it, a quarter turn to its left. The left and the right side share one map, the measured left side."""
    ahead, left = xp.cos(seen_from), xp.sin(seen_from)
    side = xp.abs(ahead) < math.cos(math.radians(FRONT_DEGREES))
    sign = xp.where(side, xp.where(left > 0.0, 1.0, -1.0), xp.where(ahead > 0.0, -1.0, 1.0))
    return side.astype(xp.int32), sign


def _offsets(distance: Any, error: Any, xp: Any) -> Any:
    """How far beside its aim point a round passes, `error` radians off. The tangent repeats every half turn, so alone
    it would let a round hit who stands behind the shooter: a quarter turn off, a round passes `BEHIND`, outside every
    map."""
    return xp.where(xp.cos(error) > 0.0, distance * xp.tan(error), BEHIND)


def round_damage(
    hit_map: HitGroupMap,
    table: DamageTable,
    *,
    shooter: Ints,
    stance: Ints,
    distance: Floats,
    aim_height: Floats,
    yaw_error: Floats,
    pitch_error: Floats,
    damage_factor: Floats | None = None,
    armour: Floats | None = None,
    seen_from: Floats | None = None,
) -> tuple[Ints, Floats]:
    """The hit group (or `MISS`) and the health taken by each round (NumPy). Every argument has one entry
    per round; the errors are radians, already drawn, from the line to the target's origin. `damage_factor` and
    `armour` as in `jax_health_taken`. `seen_from` is where the shooter is about each target's body (`seen_view`);
    without it the points are on the front map's own axes."""
    across = _offsets(distance, yaw_error, np)
    up = aim_height + _offsets(distance, pitch_error, np)
    shape = np.asarray(stance)
    if seen_from is not None:
        view, sign = seen_view(np.asarray(seen_from), np)
        shape, across = shape + len(STANCES) * view, across * sign
    group = hit_map.groups(shape, across, up)
    group = np.where(distance > table.max_ranges[shooter], MISS, group)
    curve = np.array(
        [np.interp(d, table.distances[s], table.damages[s]) for s, d in zip(shooter, distance, strict=True)]
    ).reshape(np.shape(distance))
    factor = table.factors[shooter, np.maximum(group, 0)]
    if damage_factor is not None:
        factor = factor * damage_factor
    if armour is not None:
        factor = factor * armour[np.arange(len(group)), np.maximum(group, 0)]
    lost = bullet_damage.health_taken(curve * factor)
    return group, np.where(group == MISS, 0.0, lost)


def jax_hit_group(
    cells: Any,
    *,
    left: float,
    bottom: float,
    step: float,
    shooter: Any,
    stance: Any,
    distance: Any,
    aim_height: Any,
    yaw_error: Any,
    pitch_error: Any,
    max_ranges: Any = None,
    seen_from: Any = None,
) -> Any:
    """The hit group (or `MISS`) of each round, on the arrays of a `HitGroupMap`. With `max_ranges` (one per weapon
    row), a round past its row's value misses. `seen_from` as in `round_damage`."""
    across = _offsets(distance, yaw_error, jnp)
    up = aim_height + _offsets(distance, pitch_error, jnp)
    if seen_from is not None:
        view, sign = seen_view(seen_from, jnp)
        stance, across = stance + len(STANCES) * view, across * sign
    col = jnp.round((across - left) / step).astype(jnp.int32)
    row = jnp.round((up - bottom) / step).astype(jnp.int32)
    _, height, width = cells.shape
    inside = (col >= 0) & (col < width) & (row >= 0) & (row < height)
    found = cells[stance, jnp.clip(row, 0, height - 1), jnp.clip(col, 0, width - 1)]
    group = jnp.where(inside, found, MISS)
    return group if max_ranges is None else jnp.where(distance > max_ranges[shooter], MISS, group)


def jax_health_taken(
    group: Any,
    *,
    distances: Any,
    damages: Any,
    factors: Any,
    shooter: Any,
    distance: Any,
    damage_factor: Any = None,
    armour: Any = None,
) -> Any:
    """The health each round takes in hit group `group` (0 for a `MISS`), on the arrays of a `DamageTable` (as float32
    device arrays). Every factor comes before the cap at full health and the one rounding, as in the engine:
    `damage_factor` (one per round: a drawn weapon's damage, the bodies the round went through) and `armour` (rounds x
    hit groups: the armour of the player each round hits)."""
    curve = jax.vmap(interp)(distance, distances[shooter], damages[shooter])
    at = jnp.maximum(group, 0)[..., None]
    damage = curve * jnp.take_along_axis(factors[shooter], at, axis=-1)[..., 0]
    if damage_factor is not None:
        damage = damage * damage_factor
    if armour is not None:
        damage = damage * jnp.take_along_axis(armour, at, axis=-1)[..., 0]
    return jnp.where(group == MISS, 0.0, bullet_damage.health_taken(damage, jnp))


def jax_round_damage(
    cells: Any,
    *,
    left: float,
    bottom: float,
    step: float,
    distances: Any,
    damages: Any,
    factors: Any,
    shooter: Any,
    stance: Any,
    distance: Any,
    aim_height: Any,
    yaw_error: Any,
    pitch_error: Any,
    damage_factor: Any = None,
    armour: Any = None,
    max_ranges: Any = None,
    seen_from: Any = None,
) -> tuple[Any, Any]:
    """`round_damage` in JAX: `jax_hit_group` and `jax_health_taken` of each round."""
    group = jax_hit_group(
        cells,
        left=left,
        bottom=bottom,
        step=step,
        shooter=shooter,
        stance=stance,
        distance=distance,
        aim_height=aim_height,
        yaw_error=yaw_error,
        pitch_error=pitch_error,
        max_ranges=max_ranges,
        seen_from=seen_from,
    )
    return group, jax_health_taken(
        group,
        distances=distances,
        damages=damages,
        factors=factors,
        shooter=shooter,
        distance=distance,
        damage_factor=damage_factor,
        armour=armour,
    )


def interp(x: Any, xs: Any, ys: Any) -> jax.Array:
    """`jnp.interp` for one number `x` and one curve (`xs` and `ys` are P, finite, and `xs` never falls), without its
    search loop: a loop costs the GPU a copy of its condition to the host at every pass. The last bit can differ."""
    x, xs, ys = (jnp.asarray(a, jnp.float32) for a in (x, xs, ys))
    i = jnp.clip(jnp.sum(xs <= x), 1, len(xs) - 1)
    left, right = xs[i - 1], xs[i]
    same = left == right
    share = (jnp.clip(x, xs[0], xs[-1]) - left) / jnp.where(same, 1.0, right - left)
    inner = ys[i - 1] + share * jnp.where(same, 0.0, ys[i] - ys[i - 1])
    inner = jnp.where(same & (x >= right), ys[i], inner)
    return jnp.where(x < xs[0], ys[0], jnp.where(x > xs[-1], ys[-1], inner))


__all__ = [
    "CENTRE_LINE",
    "MISS",
    "STANCES",
    "VIEWS",
    "DamageTable",
    "HitGroupMap",
    "HitGroupMapError",
    "committed_map",
    "damage_table",
    "interp",
    "jax_health_taken",
    "jax_hit_group",
    "jax_round_damage",
    "read_map",
    "round_damage",
    "seen_view",
]
