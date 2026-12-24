"""Where a person's gun points beside the view: free aim from the hip and sway.

A person's rounds leave along the drawn gun, not along the view (`C_INSPlayer::CreateMove` sends the gun's muzzle
direction, and `CINSWeapon::FindMuzzle` takes it for everyone who is not one of the game's own bots). A learned bot
stands for a person. All of this is a static read of the client library and not confirmed by a run of the client: a
client that stood still showed no wider rounds from the hip, though by the read the sway moves its gun there too.

* Free aim. The mouse moves the free-aim angles first. Inside their edge (`distance`) the view gets `screen_ratio`
  times how far out the angles are of the same move, at the edge all of it (`mouse`). They are 0 with the sights up.
* The drawn gun turns by `DRAWN_FRACTION` of the free-aim angles, and the weapon's own field of view, narrower than
  the player's, widens that (`offset`).
* Sway is a turning speed, not an offset. It turns the view as far as the sights are up, and the free-aim angles as
  far as they are not (`swayed`). Its size follows stamina, suppression, stance, speed, lean, bipod and upgrades; its
  direction wanders by a smoothed noise.
* A round kicks the free-aim angles on top of the view, while the sights are not up (`kicked`, `rounds`).

Angles are degrees, yaw first, and pitch is positive up. The values of each weapon and upgrade come from the theater
(`theater_handling.json`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import server_settings, theater_reads

# The share of the free-aim angles that turns the drawn gun (the client's view model code).
DRAWN_FRACTION: Final = 0.4
# The settings that turn the gun, with the game's defaults: the field of view of the player and of a weapon that names
# none (`fov_wpn_default`), and whether a gun sways at all.
SETTINGS: Final[dict[str, float]] = {"fov_desired": 90.0, "viewmodel_fov": 56.0, "sv_simulatebreathing": 1.0}
# The engine moves the angles once a frame. A step of the simulator plays its move in this many equal parts.
PARTS: Final = 6
# The engine keeps the sway radius within this.
MOST_RADIUS: Final = 10.0
# The curves of the sway, in the order of `GunAimTable.curves`: over stamina, speed and suppression, each for the
# radius and for the speed of the sway.
CURVES: Final = (
    "SwayRadiusByStamina",
    "SwaySpeedByStamina",
    "SwayRadiusFracBySpeed",
    "SwaySpeedFracBySpeed",
    "SwayRadiusBySuppression",
    "SwaySpeedBySuppression",
)
_CURVE_POINTS: Final = 6
_OCTAVES: Final = (1.0, 2.0, 4.0)


class GunAimTable(NamedTuple):
    """The values of one weapon with its upgrades."""

    distance: Any  # 2: how far the free-aim angles go, from the hip and with the sights up
    in_sights: Any  # 1 when the drawn gun keeps its free aim with the sights up
    screen_ratio: Any
    mouse_fraction: Any
    kick_fraction: Any
    widening: Any  # how much more the gun points off the view than its model is turned
    curves: Any  # 6 x P x 2, in the order of `CURVES`
    stances: Any  # 3: the radius standing, crouched and prone
    lean: Any
    sights: Any  # 2: radius and speed with the sights up
    bipod: Any  # 2: radius and speed
    upgrades: Any  # 2: radius and speed
    noise_speed: Any
    shares: Any  # 3: of the sway for the view with the sights up, and for the free aim from the hip and in the sights
    settling: Any  # how fast the radius follows its target, a second


class GunAim(NamedTuple):
    """The state of one bot's gun."""

    free: Any  # 2: the free-aim angles, yaw and pitch
    radius: Any  # the turning speed of the sway, degrees a second
    phase: Any  # how far the noise that gives the sway its direction has run; under 0: not drawn yet
    off: Any  # 2: how far the gun points beside the view, yaw and pitch (`offset`)


def initial(shape: tuple[int, ...] = ()) -> GunAim:
    """Guns along the view. The first step of each draws where its noise starts (`step`)."""
    none = jnp.zeros((*shape, 2), jnp.float32)
    return GunAim(none, jnp.zeros(shape, jnp.float32), jnp.full(shape, -1.0, jnp.float32), none)


def _curve(points: Sequence[Sequence[float]], fallback: float = 1.0) -> np.ndarray:
    """The points of a curve, with the last one repeated so that every curve has the same shape."""
    points = list(points) or [[0.0, fallback]]
    if len(points) > _CURVE_POINTS:
        raise ValueError(f"a sway curve has {len(points)} points, more than {_CURVE_POINTS}")
    return np.asarray([*points, *[points[-1]] * (_CURVE_POINTS - len(points))], np.float32)


def table_of(weapon: str, upgrades: Sequence[str] = (), values: Mapping[str, float] | None = None) -> GunAimTable:
    """The table of a weapon. A weapon that the theater gives no sway and no free aim points along the view. `values`
    are those of `SETTINGS`, by default the server's."""
    values = {n: server_settings.load().number(n, d) for n, d in SETTINGS.items()} | dict(values or {})
    doc = theater_reads.load_handling()
    row = doc["weapons"].get(weapon) or {"free_aim": {}, "fov": {}, "recoil": {}, "sway": {}, "curves": {}}
    aim, sway = row["free_aim"], row["sway"]
    if sway and not row["sway_noise"]:
        raise ValueError(f"the sway of {weapon} is no noise: only that style is modelled")
    fitted = [doc["upgrades"].get(up, {}) for up in upgrades]

    def share(name: str) -> float:
        return math.prod(up.get(name, 1.0) for up in fitted)

    def number(*names: str) -> np.ndarray:
        return np.asarray([sway.get(n, 1.0) for n in names], np.float32)

    curves = {name: row["curves"].get(name, []) for name in CURVES}
    if not sway or not values["sv_simulatebreathing"]:
        curves["SwayRadiusByStamina"] = [[0.0, 0.0]]
    fov = row["fov"].get("fov_wpn_default", values["viewmodel_fov"])
    far = share("freeaim_distance_frac")
    return GunAimTable(
        distance=np.asarray([aim.get(n, 0.0) * far for n in ("freeaim_distance", "freeaim_distance_ads")], np.float32),
        in_sights=np.float32(aim.get("freeaim_ads", 0.0) > 0.0),
        screen_ratio=np.float32(aim.get("freeaim_screenratio", 0.0)),
        mouse_fraction=np.float32(aim.get("freeaim_frac", 1.0)),
        kick_fraction=np.float32(row["recoil"].get("recoil_freeaim_frac", 0.0)),
        widening=np.float32(math.tan(math.radians(values["fov_desired"] / 2)) / math.tan(math.radians(fov / 2))),
        curves=np.stack([_curve(curves[name]) for name in CURVES]),
        stances=number("sway_radius_stand_frac", "sway_radius_crouch_frac", "sway_radius_prone_frac"),
        lean=number("sway_radius_lean_frac")[0],
        sights=number("sway_radius_ironsight_frac", "sway_speed_ironsight_frac"),
        bipod=number("sway_radius_bipod_frac", "sway_speed_bipod_frac"),
        upgrades=np.asarray([share("sway_radius_frac"), share("sway_speed_frac")], np.float32),
        noise_speed=number("sway_speed")[0],
        shares=number("sway_screen_ads_ratio", "sway_viewmodel_ratio", "sway_viewmodel_ads_ratio"),
        settling=number("sway_radius_interp_speed")[0],
    )


def reach(table: GunAimTable, sights: Any, deployed: Any = False) -> Any:
    """How far the free-aim angles go now: not at all with a bipod down, nor in the sights of a weapon without
    `in_sights`, on their way up or down included."""
    far = table.distance[0] + (table.distance[1] - table.distance[0]) * sights
    return jnp.where(deployed | ((sights > 0.0) & (table.in_sights <= 0.0)), 0.0, far)


def _kept(free: Any, far: Any) -> Any:
    """The free-aim angles, no farther out than `far`."""
    out = jnp.linalg.norm(free)
    return jnp.where(out > far, free * far / jnp.maximum(out, 1e-6), free)


def mouse(table: GunAimTable, free: Any, move: Any, far: Any) -> tuple[Any, Any]:
    """The free-aim angles after the bot's own turn `move` (2) of this step, and how far that turns the view."""
    part, view = move / PARTS, jnp.zeros(2, jnp.float32)
    for _ in range(PARTS):
        free = free + part * table.mouse_fraction
        out = jnp.linalg.norm(free)
        inside = table.screen_ratio * out / jnp.maximum(far, 1e-6)
        view = view + part * jnp.where(out > far, 1.0, inside)
        free = _kept(free, far)
    # Without free aim the whole move is the view's, to the bit.
    return free, jnp.where(far > 0.0, view, move)


def _draw(i: Any) -> Any:
    """The engine's noise at a whole number, -1 to 1."""
    i = i.astype(jnp.uint32)
    mixed = (i * (i * i * jnp.uint32(0x3D73) + jnp.uint32(0xC0AE5)) + jnp.uint32(0x5208DD0D)) & jnp.uint32(0x7FFFFFFF)
    return 1.0 - mixed.astype(jnp.float32) * jnp.float32(2.0**-30)


def noise(x: Any) -> Any:
    """The engine's smoothed noise at `x` (0 or more)."""
    at = jnp.floor(x).astype(jnp.int32)
    part = x - at
    before, here, after, last = (_draw(at + k) for k in (-1, 0, 1, 2))
    here, after = 0.5 * here + 0.25 * (before + after), 0.5 * after + 0.25 * (here + last)
    return here * (1.0 - part) + after * part


def _at(curve: Any, x: Any) -> Any:
    """The curve at `x`, held at its ends."""
    xs, ys = curve[:, 0], curve[:, 1]
    run = xs[1:] - xs[:-1]
    share = jnp.clip((x - xs[:-1]) / jnp.where(run > 0.0, run, 1.0), 0.0, 1.0)
    return ys[0] + jnp.sum(jnp.where(run > 0.0, share, 0.0) * (ys[1:] - ys[:-1]))


def sway(  # noqa: PLR0917 - what the sway reads
    table: GunAimTable, stance: Any, speed: Any, stamina: Any, suppression: Any, sights: Any, lean: Any, deployed: Any
) -> tuple[Any, Any]:
    """The radius that the sway goes to (degrees a second) and how fast its direction wanders. `stance` is 0 standing,
    1 crouched, 2 prone; `stamina` the player's stamina and `suppression` its level, 0 to 100."""
    by = [_at(jnp.asarray(table.curves)[i], x) for i, x in enumerate((stamina, stamina, speed, speed))]
    pressed = [_at(jnp.asarray(table.curves)[i], suppression) for i in (4, 5)]
    radius = by[0] * by[2] * pressed[0] * jnp.asarray(table.stances)[stance] * table.upgrades[0]
    radius = radius * jnp.where((lean != 0.0) & (stance != 2), table.lean, 1.0)
    wander = by[1] * by[3] * pressed[1] * table.upgrades[1]
    radius, wander = (v * (1.0 + (table.sights[i] - 1.0) * sights) for i, v in enumerate((radius, wander)))
    radius, wander = (v * jnp.where(deployed, table.bipod[i], 1.0) for i, v in enumerate((radius, wander)))
    return jnp.minimum(radius, MOST_RADIUS), wander


def swayed(  # noqa: PLR0917
    table: GunAimTable, aim: GunAim, radius: Any, wander: Any, sights: Any, far: Any, dt: Any
) -> tuple[GunAim, Any]:
    """The gun after `dt` seconds of sway (`radius` and `wander` from `sway`), and how far that turns the view."""
    change = jnp.asarray(table.settling) * dt
    now = aim.radius + jnp.clip(radius - aim.radius, -change, change)
    # The noise repeats for no player: it starts over long before a float loses the parts of a step.
    phase = jnp.where(aim.phase + wander * dt >= 4096.0, 0.0, aim.phase + wander * dt)
    along = phase * table.noise_speed
    angle = jnp.pi * (1.0 + sum(noise(along * octave) for octave in _OCTAVES))
    # The first of the engine's two angles is its pitch, positive down.
    turn = jnp.stack([jnp.sin(angle), -jnp.cos(angle)]) * now * dt
    share = table.shares[1] + (table.shares[2] - table.shares[1]) * sights
    return _pointed(table, aim._replace(radius=now, phase=phase), aim.free + turn * share, sights, far), (
        turn * sights * table.shares[0]
    )


def offset(table: GunAimTable, free: Any, sights: Any) -> Any:
    """How far the gun, and so its next round, points beside the view (2: yaw and pitch)."""
    turned = DRAWN_FRACTION * free * jnp.where(table.in_sights > 0.0, 1.0, 1.0 - sights)
    return jnp.degrees(jnp.arctan(jnp.tan(jnp.radians(turned)) * table.widening))


def _pointed(table: GunAimTable, aim: GunAim, free: Any, sights: Any, far: Any) -> GunAim:
    """`aim` with its free-aim angles at `free`, no farther out than `far`."""
    free = _kept(free, far)
    return GunAim(*(jnp.asarray(v, jnp.float32) for v in (free, aim.radius, aim.phase, offset(table, free, sights))))


def step(
    table: GunAimTable,
    aim: GunAim,
    move: Any,
    key: Any,
    dt: Any,
    *,
    stance: Any,
    speed: Any,
    stamina: Any,
    suppression: Any,
    sights: Any,
    lean: Any,
    deployed: Any,
) -> tuple[GunAim, Any]:
    """The gun after a step in which the bot turns by `move` (2: its mouse) and the gun sways, and how far both turn
    the view (2). The other arguments are those of `sway`."""
    start = jax.random.uniform(key, (), jnp.float32, 0.0, 1000.0)
    aim = aim._replace(phase=jnp.where(aim.phase < 0.0, start, aim.phase))
    far = reach(table, sights, deployed)
    free, view = mouse(table, aim.free, move, far)
    radius, wander = sway(table, stance, speed, stamina, suppression, sights, lean, deployed)
    aim, turn = swayed(table, aim._replace(free=free), radius, wander, sights, far, dt)
    return aim, view + turn


def _kick_share(table: GunAimTable, sights: Any) -> Any:
    """The share of a view kick that the free-aim angles take on top of the view: none with the sights up."""
    return jnp.where(sights > 0.0, 0.0, table.kick_fraction)


def kicked(table: GunAimTable, aim: GunAim, kick: Any, sights: Any, deployed: Any = False) -> GunAim:
    """The gun after a view kick `kick` (2)."""
    far = reach(table, sights, deployed)
    return _pointed(table, aim, aim.free + kick * _kick_share(table, sights), sights, far)


def rounds(table: GunAimTable, aim: GunAim, kicks: Any, sights: Any, deployed: Any = False) -> Any:
    """R x 2: how far each round of a step leaves beside the view, when the kicks before it have turned the view by
    `kicks` (R x 2). The turn of the view itself is not in it."""
    return jax.vmap(lambda kick: kicked(table, aim, kick, sights, deployed).off)(kicks)


__all__ = [
    "CURVES",
    "DRAWN_FRACTION",
    "MOST_RADIUS",
    "PARTS",
    "SETTINGS",
    "GunAim",
    "GunAimTable",
    "initial",
    "kicked",
    "mouse",
    "noise",
    "offset",
    "reach",
    "rounds",
    "step",
    "sway",
    "swayed",
    "table_of",
]
