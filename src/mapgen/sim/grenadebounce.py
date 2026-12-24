"""What a thrown grenade does after its first contact: it loses speed at the contact, slides along the floor and stops.

The engine check threw an m67 and an m18 on pads of concrete, dirt, wood and metal and at a wall, and logged every tick
(`grenade_bounce.*` in `tests/fixtures/engine_golden.json`). The model reads this from it:

- **Contact.** No grenade jumps back: it rises 2 to 7 units off a floor, and a wall leaves it at its foot. So a contact
  takes all of the speed into the surface, and the model has no rebound. Friction takes `CONTACT_FRICTION` times that
  speed off the speed along the surface. A level throw meets the floor at about 290 units a second. There the m67 falls
  from 993 to 830 along the floor, and the m18 to 863 (its log shows 909 between the two: the tick of the contact).
- **Floor.** A grenade then slows down by a constant `SLIDE` for its shape and the material, so that each travels as
  far as its golden row says. The theory agrees: the friction 0.8 of the grenade times the 0.8 of a floor, at the fall
  of 680 units per second squared, is 435, and the m67 on metal needs 439. So the engine multiplies the two frictions.
  The small rebounds make the other floors a little less rough.
- **Glass.** A grenade breaks a pane and flies on with `PANE_SPEED` of its speed, a frag with a contact fuse too (static
  read of `CBaseGrenade::VPhysicsCollision`). The engine check threw frags and smokes at panes of 64 x 64 units: all
  broke. Behind a window (`func_breakable_surf`) they had 0.46 to 0.48 of their speed. Behind glass of the class
  `func_breakable` 0.5 to 0.62 in 14 of 30 tries; in the others the grenade met the pane a second time before it was
  gone and fell down there. That is not played. Other glass, a fence and a grate stop it as a wall does. The pane is
  whole again for the next grenade.
- **Edge.** A grenade that slides over an edge falls again.

The throw distances of the engine check (`grenade.*.distance`) are not in the fit. The model gives them within 3 % when
the grenade is not cooked.

A single throw is an example and not a constant: the engine rounds each contact, so another place on a map moves the
stop by up to 6 % (measured on two builds of the same map).

Not measured, and so chosen here: the f1, the flashbang and the incendiary slide as the m67 does; an unknown material is
concrete; the material classes in `FLOORS` go with the pad that has the same friction and nearly the same elasticity; a
slope does not speed a grenade up; and a contact at an angle to a wall follows the rule of the floor.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from mapgen.geometry.collision import CollisionMesh, Hits
from mapgen.geometry.materials import material_name

Floats = npt.NDArray[np.float64]

# The two shapes that were thrown: the round m67 and the long m18.
ROUND, LONG = 0, 1
# The speed along the surface that a contact takes, as a share of the speed into it, for each shape.
CONTACT_FRICTION: Final = (163.0 / 290.0, 130.0 / 290.0)
# The share of its speed that a grenade keeps when it breaks a pane.
PANE_SPEED: Final = 0.5
FLOORS: Final = ("concrete", "dirt", "wood", "metal")
# The slowing on each of `FLOORS` (units per second squared), for each shape: fitted to `grenade_bounce.*.x_travel`.
SLIDE: Final = ((404.0, 340.8, 373.9, 439.2), (359.7, 302.8, 356.3, 329.4))
# The floors that a material class goes with, by the friction and elasticity of its surface.
_LIKE: Final = {
    "dirt": ("dirt", "grass", "sand", "snow", "plaster", "mud", "clay", "carpet", "cloth", "plastic", "upholstery"),
    "wood": ("wood", "foliage", "cardboard", "paper"),
    "metal": ("metal", "grate", "vent"),
}
# A surface is a floor when its normal points at least this much upward: the steepest ground a player stands on.
FLOOR_NORMAL: Final = 0.7
# The seconds of one step, and how far below a sliding grenade the floor may be before the grenade falls.
STEP: Final = 1.0 / 32.0
FOLLOW: Final = 12.0
# A grenade rests this far off a surface, so that the next ray does not start inside it.
OFF: Final = 0.25


def _floor_table() -> npt.NDArray[np.int64]:
    """The index in `FLOORS` of each material code; concrete for a code that is not listed."""
    table = np.zeros(256, np.int64)
    for code in range(256):
        name = material_name(code).removeprefix("char_tex_")
        for floor, names in _LIKE.items():
            if name in names:
                table[code] = FLOORS.index(floor)
    return table


FLOOR_OF: Final = _floor_table()


def settle(  # noqa: PLR0917
    meshes: Mapping[Any, CollisionMesh],
    keys: Any,
    points: Floats,
    velocity: Floats,
    seconds: Floats,
    shape: Any,
    gravity: Any,
    met: list[tuple[Any, Floats, Floats]] | None = None,
    first: Floats | None = None,
) -> Floats:
    """Where N grenades are `seconds` after they were at `points` (N x 3) with `velocity`, each on the mesh of its key.
    A point lies in the open, just before a contact. `shape` is `ROUND` or `LONG` and `gravity` the fall of each. The
    panes that they fly into go to `met`: the grenades, the points on the glass and the seconds until then. With `first`
    (N) each goes off at its first contact that is no pane, and `first` takes the seconds until then."""
    at, speed = np.array(points, np.float64), np.array(velocity, np.float64)
    left = np.array(seconds, np.float64)
    shape, gravity, keys = np.asarray(shape), np.broadcast_to(gravity, left.shape), np.asarray(keys)
    slide = np.zeros(len(at))  # 0: in the air
    friction, slowing = np.asarray(CONTACT_FRICTION), np.asarray(SLIDE)

    def cast(rows: Any, start: Floats, end: Floats) -> Hits:
        found = Hits(
            np.zeros(len(rows), np.bool_),
            end.copy(),
            np.zeros((len(rows), 3)),
            np.zeros(len(rows), np.uint8),
            np.zeros(len(rows), np.bool_),
            np.zeros(len(rows), np.bool_),
        )
        for key in sorted(set(keys[rows].tolist())):
            own = np.flatnonzero(keys[rows] == key)
            for part, value in zip(
                found, meshes[key].first_hits(np.stack([start[own], end[own]], axis=1)), strict=True
            ):
                part[own] = value
        return found

    # Each pass moves a grenade one step or to its next contact. The second half of the passes is for contacts.
    for _ in range(2 * math.ceil(float(left.max(initial=0.0)) / STEP) + 8):
        rows = np.flatnonzero(left > 1e-9)
        if not len(rows):
            break
        step = np.minimum(left[rows], STEP)
        on, v, start = slide[rows] > 0, speed[rows], at[rows]
        fast = np.linalg.norm(v, axis=1)
        # On the floor it stops when its speed is used up; in the air it falls.
        step = np.where(on, np.minimum(step, fast / np.maximum(slide[rows], 1e-9)), step)
        change = np.where(
            on[:, None],
            -v / np.maximum(fast, 1e-9)[:, None] * slide[rows, None],
            np.array([0.0, 0.0, -1.0]) * gravity[rows, None],
        )
        end = start + v * step[:, None] + 0.5 * change * step[:, None] ** 2
        hit, place, normal, code, pane, inside = cast(rows, start, end)
        way = np.linalg.norm(end - start, axis=1)
        share = np.where(hit, np.linalg.norm(place - start, axis=1) / np.maximum(way, 1e-9), 1.0)
        used = step * share
        v = v + change * used[:, None]
        into = np.maximum(-np.einsum("ij,ij->i", v, normal), 0.0)
        along = v + into[:, None] * normal
        length = np.linalg.norm(along, axis=1)
        kept = np.maximum(length - friction[shape[rows]] * into, 0.0) / np.maximum(length, 1e-9)
        after = np.where((pane & ~inside)[:, None], v * PANE_SPEED, np.where(pane[:, None], v, along * kept[:, None]))
        v = np.where(hit[:, None], after, v)
        # It goes on at the other side of a face of a pane.
        aside = np.where(pane, -OFF, OFF)[:, None]
        at[rows], speed[rows] = np.where(hit[:, None], place + normal * aside, end), v
        left[rows] -= used
        enters = np.flatnonzero(hit & pane & ~inside)
        if met is not None and len(enters):
            met.append((rows[enters], place[enters], np.asarray(seconds)[rows[enters]] - left[rows[enters]]))
        ground = hit & ~pane & (normal[:, 2] >= FLOOR_NORMAL)
        slide[rows[ground]] = slowing[shape[rows[ground]], FLOOR_OF[code[ground]]]
        # A grenade on the floor follows it, over a new material too, and falls where it ends.
        slid = np.flatnonzero(on & ~hit)
        if len(slid):
            under = at[rows[slid]]
            near, floor, up, stuff, *_ = cast(
                rows[slid], under + np.array([0.0, 0.0, OFF]), under - np.array([0.0, 0.0, FOLLOW])
            )
            near &= up[:, 2] >= FLOOR_NORMAL
            at[rows[slid[near]]] = floor[near] + up[near] * OFF
            slide[rows[slid]] = np.where(near, slowing[shape[rows[slid]], FLOOR_OF[stuff]], 0.0)
        if first is not None:
            ends = rows[hit & ~pane]
            first[ends], left[ends] = np.asarray(seconds)[ends] - left[ends], 0.0
        # At rest on a floor: nothing more happens.
        still = (slide[rows] > 0) & (np.linalg.norm(speed[rows], axis=1) < 1.0)
        left[rows[still]] = 0.0
    return at


__all__ = ["CONTACT_FRICTION", "FLOORS", "FLOOR_OF", "LONG", "PANE_SPEED", "ROUND", "SLIDE", "settle"]
