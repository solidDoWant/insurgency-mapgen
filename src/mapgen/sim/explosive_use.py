"""Thrown grenades, launchers, blasts and smoke in the simulator, driven by explosive commands.

`mapgen.sim.jaxexplosives.JaxExplosives` plays these rules on the JAX core. An agent uses an explosive
through an `ExplosiveCommand`: at a tick, throw a grenade or fire a launcher at a nav area. The scripted
policies send no such command (tactics are learned, not programmed), so today only the caller and the tests
send them.

Kinds. Five kinds, each behind its own switch of `ExplosiveFeatures` (all off by default):

* ``frag``: a thrown fragmentation grenade (`grenade_m67` by default);
* ``smoke``: a thrown smoke grenade (`grenade_m18`);
* ``launcher``: a rocket or grenade launcher (`rocket_rpg7` by default);
* ``flash``: a thrown flashbang (`grenade_m84`);
* ``bundle``: the Geballte Ladung (`grenade_geballteladung`), a frag grenade that is heavier in every way: more damage
  over a wider radius, a longer fuse and a slower throw. The switch of the frags turns it on;
* ``c4``: a charge with a remote trigger, the C4 of Security and the IED of the insurgents (`grenade_c4`; the
  theater gives `grenade_ied` the same numbers).

A command of a kind that is switched off does nothing. A batch without the hook, or with every switch off,
plays the same bytes as before: the hook changes no core state unless a switch is on.

Rules, for each command at its tick (ticks count from 1, as `JaxBatch` ticks do):

* The agent must be alive, its round not over, and it must hold at least one explosive of the kind. Each use
  takes one from its count; an agent with none cannot use one.
* A throw needs the throw table (`mapgen.sim.explosives.ExplosiveTables.throw`) to reach the target area
  from the agent's area. A throw the table refuses is not made and costs nothing. A thrown grenade goes off
  at the centre of the target area after its fuse (the theater's ``fusetime``, in whole ticks).
* A launcher shot costs one round. It fires at a target whose centre is within `launcher_range` of the
  agent; beyond it, the round is spent and hits nothing. The round flies (`mapgen.sim.launcher_flight`): it
  stops at a wall or where it lands, and an armed round blasts there; a dud hurts no one. An attacker's
  explosive or fire takes health of the active cache by its distance, and the cache is destroyed when it has none
  left. The checkpoint rules read the loss (``cache_lost``) in the same tick, so the hook goes before them in the
  hook list. `launcher_spread` (degrees by stance) has no default and is needed with launchers on. One round flies
  per round per tick (`defer_launches`): a second launcher command due in the same tick moves to the next. The cache
  belongs to the defending side (the teams other than `SimMap.attacking_team`), so a defender's hit leaves it
  standing, and so does every hit on a map with no attacking team.
* A blast (a frag, or a launcher hit) damages each living agent in an area that the blast table of its radius
  reaches from the blast's area. The damage at the agent falls off linearly from the full ``detonatedamage``
  at the centre to 0 at ``detonatedamageradius`` (the Source engine's radius damage). It is taken from the
  agent's health (the cores' ``health``, 100 at a spawn); an agent whose health falls to 0 dies.
* A charge is thrown a short way and stays where it lands, or a C4 is planted on a surface close by. It has no timer:
  its owner sets it off with the trigger (`detonate_request` in the core state), and it goes off its ``fusetime``
  later as any blast does. The charge of an owner who dies vanishes, unless its fuse already runs, and an owner can
  take a lying one back (`mapgen.sim.jaxexplosives`).
* A smoke grenade makes a cloud of `smoke_radius`, centred on the point where it goes off. From the tick after
  it goes off, for `smoke_seconds`, two agents do not see each other when the line between their
  eyes passes through the cloud.
* A flashbang is thrown like a frag, and it does no damage. It blinds and suppresses each living agent that its line
  reaches (`mapgen.sim.jaxexplosives`): `flash_blinds` gives the strength and duration
  (`mapgen.sim.flash`), by the distance from the agent's eye and the angle off its view. The view is the one
  the agent's motor turns (`driven_yaw`). An agent without a motor has a stand-in (`stand_in_yaw`): toward the
  nearest enemy it sees, else its last move. A second flash adds its time to
  what is left of the first, and `blind_strength` gives the strength at a tick.

Parameters the theater does not hold, each with its default and where it comes from:

* `smoke_seconds` (25 s) and `smoke_radius` (270 units): the life and radius of the sight blocker of a smoke grenade
  when the theater leaves the smoke keys unset, as the owner's theater does. The grenade expires 20 s after it goes
  off, and its blocker then shrinks for 5 s and is gone
  (`static_reads` of `tests/fixtures/engine_golden.json` names the library offsets).
* `launcher_range` (4096 units): the simulator's sight range (`mapgen.sim.map.MAX_RANGE`). The simulator
  sees no cache further away, so a longer range would change nothing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, NamedTuple

import numpy as np

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import limits, settings
from mapgen.sim.agentspec import SimCoreError
from mapgen.sim.constants import TICK
from mapgen.sim.explosives import ExplosiveTables, Fact, explosive_facts
from mapgen.sim.fire import FireValues, area_damage_facts
from mapgen.sim.fire import fire_values as fire_values_of
from mapgen.sim.flash import FLASH_DELAY, FLASH_RADIUS, USUAL_FLASH, facing_side, flash_peaks, flash_stops
from mapgen.sim.jaxsuppression import FLASH_RISE, FLASH_SIDE_SHARES
from mapgen.sim.launcher_flight import (
    RoundValues,
    fly,
    round_values,
    spread_degrees,
    turned,
    wobble_count,
    wobble_turns,
)
from mapgen.sim.limits import AIM_ERROR_DEG
from mapgen.sim.map import MAX_RANGE
from mapgen.sim.theater_reads import load_items
from mapgen.sim.thrown import default_definitions, holds_of, touch_of

KINDS: Final = ("frag", "smoke", "launcher", "flash", "c4", "bundle")
FRAG, SMOKE, LAUNCHER, FLASH, C4, BUNDLE = range(6)
# Fire adds two kinds after these, a molotov and an incendiary, that exist only with `ExplosiveFeatures.fire`:
# without it the counts, the tables and the observation keep the columns of `KINDS`.
FIRE_KINDS: Final = ("fire", "incendiary")
FIRE, INCENDIARY = len(KINDS), len(KINDS) + 1
# Every kind a kit can hold, in the order of the counts.
ALL_KINDS: Final = (*KINDS, *FIRE_KINDS)
# How many charges of one player can be out: the columns of the `charge_*` arrays are each player's last one, and then
# each player's one before it. The game sets no limit; a kit holds one, and a resupply gives another.
CHARGES: Final = 2
# What of one player can lie on the ground and hurt who is near: its last grenade and its charges.
DANGERS: Final = 1 + CHARGES
# The round of a launcher where no kit says which launcher a player carries (`mapgen.sim.launcher_flight`).
LAUNCHER_DEFINITION: Final = "rocket_rpg7"
DEFAULT_SMOKE_RADIUS: Final = 270.0
# The engine's blocker is a sphere that grows from this radius to the peak, and shrinks back, over this long.
SMOKE_START_RADIUS: Final = 67.5
SMOKE_GROW_SECONDS: Final = 5.0
# A smoke grenade expires this long after it goes off. The server then ends its blocker with the shrink. The 60 s in
# the library is only the life of a blocker whose grenade never expires.
SMOKE_EXPIRE_SECONDS: Final = 20.0
DEFAULT_SMOKE_SECONDS: Final = SMOKE_EXPIRE_SECONDS + SMOKE_GROW_SECONDS
DEFAULT_SMOKE_LIFE_TICKS: Final = round(DEFAULT_SMOKE_SECONDS / TICK)


class Dust(NamedTuple):
    """The sphere that blocks sight after an explosion: `radius` units for its first seconds, then over the last
    `shrink` of its `seconds` in a straight line down to `end`, and then gone."""

    radius: float
    seconds: float
    end: float
    shrink: float


# Static read of `CVisibilityBlockers::FireGameEvent` and `UpdateGrenadePositions` in the server library. It is the
# engine's list of smoke clouds. The engine moves the radius every 0.25 s, the simulator at every tick.
DUST: Final = {
    "rocket": Dust(90.0, 4.0, 22.5, 3.5),
    "frag": Dust(135.0, 5.0, 33.75, 4.0),
    "c4": Dust(270.0, 4.0, 67.5, 3.0),
    "fire": Dust(135.0, 25.0, 90.0, 3.0),
}
# A cloud's row says what it is. Row 0 is smoke.
DUST_ROWS: Final = (Dust(0.0, 0.0, 0.0, 1.0), *DUST.values())
DEFAULT_LAUNCHER_RANGE: Final = float(MAX_RANGE)
# Height of a standing player's eye over the surface its sight starts from.
# A command's state: not yet due; refused, or spent with no effect; used and waiting for its fuse; gone off.
WAITING, NOTHING, PENDING, GONE_OFF = -1, 0, 1, 2


@dataclass(frozen=True)
class ExplosiveFeatures:
    """The switches of the explosive kinds; each is off by default."""

    frag: bool = False
    smoke: bool = False
    launcher: bool = False
    flash: bool = False
    # A charge with a remote trigger (C4 and IED); JAX core with `policy_throws` only.
    c4: bool = False
    # A thrown molotov (`grenade_molotov`) or incendiary (`grenade_anm14`) starts a burning area (`mapgen.sim.fire`);
    # JAX core only.
    fire: bool = False
    # A player the fire hurts goes on burning, and sets others alight (`mapgen.sim.fire`). That is a rule of a server
    # plugin and not of the game, so no level plays it. It needs `fire`.
    player_burn: bool = False
    # Off: a thrown grenade goes off its fuse after the command's tick. On, the command is the press of the throw
    # and the fuse starts where the game starts it (`JaxExplosives` only): see `mapgen.sim.jaxexplosives`.
    fuse_timing: bool = False

    def enabled(self) -> tuple[bool, ...]:
        """The switch of each kind: those of `KINDS`, and the two fire kinds only when the fire switch is on."""
        # The bundle is a frag grenade of the game with other values, so it has no switch of its own.
        base = (self.frag, self.smoke, self.launcher, self.flash, self.c4, self.frag)
        return (*base, True, True) if self.fire else base

    def kinds(self) -> tuple[str, ...]:
        """The kinds the counts and tables hold: `KINDS`, and the fire kinds after them when it is on."""
        return ALL_KINDS if self.fire else KINDS


# A command target that means the area of the nearest living agent of another team, found when the command is due
# (JAX core only).
NEAREST_ENEMY: Final = -1


@dataclass(frozen=True)
class ExplosiveCommand:
    """At `tick` of round `round`, agent `agent` uses an explosive of `kind` on the nav area `target` (or on
    `NEAREST_ENEMY`)."""

    round: int
    tick: int
    agent: int
    kind: str
    target: int
    # Only with `ExplosiveFeatures.fuse_timing`: seconds the armed grenade is held after the press, an underhand
    # throw, and a switch to another weapon (a cancel) after the hold.
    cook: float = 0.0
    underhand: bool = False
    cancel: bool = False


def ticks(seconds: float) -> int:
    return round(seconds / TICK)


def dust_of(kind: str, definition: str) -> int:
    """The row of `DUST_ROWS` that an explosive of `kind` with this theater `definition` raises, 0 for none. A 40 mm
    grenade raises the dust of a frag, and an incendiary grenade that of a molotov."""
    if kind == "launcher":
        kind = "rocket" if load_items()["explosives"][definition]["entity_class"] == "rocket" else "frag"
    kind = "fire" if kind == "incendiary" else kind
    return 1 + list(DUST).index(kind) if kind in DUST else 0


def smoke_radii(
    xp: Any, until: Any, *, peak: float, tick: Any, life: int = DEFAULT_SMOKE_LIFE_TICKS, dust: Any = None
) -> Any:
    """C: the radius of each cloud at `tick`. A cloud grows in a straight line from `SMOKE_START_RADIUS` to `peak`
    over the first `SMOKE_GROW_SECONDS`, holds `peak`, and shrinks back over the last `SMOKE_GROW_SECONDS` of its
    `life` ticks. `until` is the tick the cloud ends at (the detonation tick plus `life` plus 1), so it started
    `life + 1` ticks before it. `dust` (C) is each cloud's row of `DUST_ROWS`, 0 for
    smoke."""
    ramp = max(ticks(SMOKE_GROW_SECONDS), 1)
    age = tick - (until - life - 1)
    left = until - tick
    share = xp.clip(xp.minimum(age, left) / ramp, 0.0, 1.0)
    smoke = SMOKE_START_RADIUS + (peak - SMOKE_START_RADIUS) * share
    if dust is None:
        return smoke
    full, _, end, shrink = xp.moveaxis(xp.asarray(DUST_ROWS, xp.float32)[dust], -1, 0)
    shrunk = xp.clip(1.0 - (left - 1) * TICK / shrink, 0.0, 1.0)
    return xp.where(dust > 0, full + (end - full) * shrunk, smoke)


def smoke_blocks(
    xp: Any,
    eyes: Any,
    centers: Any,
    until: Any,
    *,
    radius: float,
    tick: Any,
    life: int = DEFAULT_SMOKE_LIFE_TICKS,
    dust: Any = None,
) -> Any:
    """A x A: whether the line between two agents' eyes passes within a cloud still up at `tick`
    (`tick < until`), the cloud being the sphere of `smoke_radii` with `radius` as its peak and its row of `dust`. `xp`
    is `numpy` or `jax.numpy`; `eyes` is A x 3, `centers` C x 3 and `until` C."""
    line = eyes[None] - eyes[:, None]  # A x A x 3
    to_cloud = centers[None] - eyes[:, None]  # A x C x 3
    length = xp.maximum((line**2).sum(-1), 1e-6)[..., None]
    along = xp.einsum("abx,acx->abc", line, to_cloud)
    t = xp.clip(along / length, 0.0, 1.0)
    # The squared distance from each cloud's centre to the nearest point of the line, without that point itself.
    apart = (to_cloud**2).sum(-1)[:, None, :] - t * (2.0 * along - t * length)
    now = smoke_radii(xp, until, peak=radius, tick=tick, life=life, dust=dust)
    inside = apart <= (now**2)[None, None, :]
    return (inside & (tick < until)[None, None, :]).any(-1)


def blind_strength(xp: Any, peak: Any, start: Any, length: Any, tick: Any) -> Any:
    """Each agent's flash strength at `tick`: its peak at the blast tick `start`, fading in a straight line to 0
    over `length` ticks (`mapgen.sim.flash`). `xp` is `numpy` or `jax.numpy`."""
    since = (tick - start).astype(xp.float32)
    fade = 1.0 - since / xp.maximum(length, 1).astype(xp.float32)
    return xp.where((since >= 0) & (since < length), peak * fade, 0.0)


# Seconds an agent remembers where it last saw an enemy or heard fire, for where it looks (interim, not read
# from the game; the sight memory has no forget time of its own).
VIEW_MEMORY: Final = 10.0
# Where a bot turns that sees no enemy, as the game's own bots do (`CINSBotTacticalMonitor`, `CINSNextBot`). It looks
# this many seconds at who hit it, and at an enemy that fires, the last only when its own last shot is `TURN_FIGHT`
# seconds ago. An enemy it lost it follows for `TURN_LOST` seconds, within `TURN_RANGE` units.
TURN_HIT: Final = 1.0
TURN_SHOT: Final = 0.75
TURN_FIGHT: Final = 5.0
TURN_LOST: Final = 3.0
TURN_RANGE: Final = 256.0


def stand_in_yaw(xp: Any, yaw: Any, last: Any, positions: Any, sight: Any) -> Any:
    """The view yaw (radians) of agents with no view of their own: toward the nearest enemy each sees, else the
    direction of its last move, else the yaw it had. `yaw` is A, `last` and `positions` A x 3 (the positions of
    the tick before and of this one) and `sight` A x A (who sees which enemy)."""
    step = positions[:, :2] - last[:, :2]
    moved = (step**2).sum(-1) > 1e-6
    yaw = xp.where(moved, xp.arctan2(step[:, 1], step[:, 0]), yaw)
    gap = positions[None, :, :2] - positions[:, None, :2]
    far = xp.where(sight, (gap**2).sum(-1), xp.inf)
    nearest = xp.argmin(far, axis=1)
    to_enemy = xp.take_along_axis(gap, nearest[:, None, None], axis=1)[:, 0]
    return xp.where(sight.any(axis=1), xp.arctan2(to_enemy[:, 1], to_enemy[:, 0]), yaw)


# The body of a player that stands still keeps its direction until the view is this many degrees away, and is then
# dragged along (measured: 45 behind a turned view, up to 45 on bots that stood or crouched still). A player that moves
# faster than the second value, in units a second, has its body where it looks (1 to 4 degrees apart).
BODY_BEHIND: Final = 45.0
BODY_FOLLOWS: Final = 5.0


def body_behind(xp: Any, body: Any, view: Any, speed: Any) -> Any:
    """The way each agent's body faces now (radians): `body` is where it faced before, `view` the way the agent looks
    and `speed` its speed over the ground."""
    apart = (body - view + xp.pi) % (2.0 * xp.pi) - xp.pi
    most = xp.radians(BODY_BEHIND)
    return view + xp.where(speed > BODY_FOLLOWS, 0.0, xp.clip(apart, -most, most))


def driven_yaw(xp: Any, view: Any, stand_in: Any) -> Any:
    """The yaw (radians, A) each agent looks along: the view its motor turns (`view`, A x 2 in degrees, NaN for an
    agent no motor drives), else `stand_in` (A). `view` is None in a world without a motor."""
    if view is None:
        return stand_in
    return xp.where(xp.isfinite(view[:, 0]), xp.radians(view[:, 0]), stand_in)


def turned_view(
    xp: Any, yaw: Any, last: Any, positions: Any, sight: Any, *, point: Any, remembered: Any, max_turn: Any
) -> Any:
    """The view yaw (radians) after one tick of a view that turns at most `max_turn` radians a tick toward where
    the agent would look: the nearest enemy it sees, else `point` (A x 3) when `remembered` (A) says it is
    inside the agent's memory, else the direction of its last move, else where it looks now. Before its first tick an
    agent has no view to turn from (`last` is NaN), so it looks there at once."""
    moving = stand_in_yaw(xp, yaw, last, positions, xp.zeros_like(sight))
    toward = positions_to(xp, positions, point)
    wanted = xp.where(remembered, toward, moving)
    wanted = xp.where(sight.any(axis=1), stand_in_yaw(xp, wanted, last, positions, sight), wanted)
    delta = (wanted - yaw + xp.pi) % (2 * xp.pi) - xp.pi
    return xp.where(xp.isfinite(last[:, 0]), yaw + xp.clip(delta, -max_turn, max_turn), wanted)


def remembered_view_point(
    xp: Any,
    tick: Any,
    memory: float,
    *,
    seen_tick: Any,
    seen_point: Any,
    heard_tick: Any | None = None,
    heard_point: Any | None = None,
) -> tuple[Any, Any]:
    """The point (A x 3) an agent would look toward when it sees no enemy, and whether it is inside the agent's
    memory (A): the newer of where an enemy was last seen and where fire was last heard, if at most `memory`
    seconds ago. A tick of -1 means never."""
    point, newest = seen_point, seen_tick
    if heard_tick is not None and heard_point is not None:
        newer = heard_tick > seen_tick
        point = xp.where(newer[:, None], heard_point, seen_point)
        newest = xp.where(newer, heard_tick, seen_tick)
    return point, (newest >= 0) & ((tick - newest) * TICK <= memory)


def positions_to(xp: Any, positions: Any, point: Any) -> Any:
    """The yaw (radians) from each position (A x 3) to its point (A x 3)."""
    gap = point[:, :2] - positions[:, :2]
    return xp.arctan2(gap[:, 1], gap[:, 0])


def seen_from(xp: Any, eyes: Any, yaw: Any, centre: Any) -> tuple[Any, Any]:
    """The distance from each eye (A x 3) to `centre`, and the angle (degrees) between the view (`yaw`, radians) and
    `centre`. The angle is in the horizontal plane, as the view of an agent is a yaw."""
    line = centre[None, :] - eyes
    flat = xp.sqrt((line[:, :2] ** 2).sum(-1))
    cos = (line[:, 0] * xp.cos(yaw) + line[:, 1] * xp.sin(yaw)) / xp.maximum(flat, 1e-6)
    angle = xp.where(flat > 1e-6, xp.degrees(xp.arccos(xp.clip(cos, -1.0, 1.0))), 0.0)
    return xp.sqrt((line**2).sum(-1)), angle


def flash_rise(xp: Any, eyes: Any, yaw: Any, centre: Any, sees: Any, *, radius: Any = FLASH_RADIUS) -> Any:
    """A: the suppression a flash at `centre` adds to each player it `sees`: `FLASH_RISE`, less with the distance, times
    the share of the side the player sees it from."""
    distance, angle = seen_from(xp, eyes, yaw, centre)
    share = xp.asarray(FLASH_SIDE_SHARES, xp.float32)[facing_side(xp, angle)]
    return xp.where(sees, FLASH_RISE * xp.maximum(1.0 - distance / radius, 0.0) * share, 0.0)


def flash_blinds(
    xp: Any,
    eyes: Any,
    yaw: Any,
    centre: Any,
    share: Any,
    *,
    tick: Any,
    blind: Any,
    flash: Any = USUAL_FLASH,
    delay: Any = FLASH_DELAY,
) -> Any:
    """The blind state (`blind_peak`, `blind_from`, `blind_ticks`, each A) after a flash at `centre` this tick.
    `eyes` is A x 3, `yaw` A (radians) and `share` A (the part of the flash's time that
    reaches each agent: `mapgen.sim.flashlines`). Blindness starts `delay` seconds after the bang (the theater's
    `FlashDelay`), so `blind_from` is in ticks and parts of a tick. A flash on a blinded agent starts at once: it
    lasts its own time plus what is left of the first, at the stronger of the two strengths."""
    peak0, start0, length0 = blind
    distance, angle = seen_from(xp, eyes, yaw, centre)
    peak, seconds = flash_peaks(xp, distance, angle, share > 0.0, flash)
    length = xp.round(seconds * share / TICK).astype(xp.int32)
    hit = length > 0
    left = xp.maximum(start0 + length0 - tick, 0)
    start = xp.where(left > 0, tick, tick + delay / TICK)
    return (
        xp.where(hit, xp.where(left > 0, xp.maximum(peak, peak0), peak), peak0).astype(xp.float32),
        xp.where(hit, start, start0).astype(xp.float32),
        xp.where(hit, length + left, length0).astype(xp.int32),
    )


def flash_stop_end(
    xp: Any, eyes: Any, yaw: Any, centre: Any, share: Any, *, tick: Any, until: Any, flash: Any = USUAL_FLASH
) -> Any:
    """A: the tick until which a stock bot does nothing (`mapgen.sim.flash.flash_stops`) after a flash at `centre` this
    tick, times the `share` (A) of the flash that reaches the bot. A second flash adds its time to what is left of the
    first (`until`)."""
    distance, angle = seen_from(xp, eyes, yaw, centre)
    length = xp.round(flash_stops(xp, distance, angle, share > 0.0, flash) * share / TICK).astype(xp.int32)
    return xp.where(length > 0, xp.maximum(until, tick) + length, until).astype(xp.int32)


def _spread_at(xp: Any, spread: float, distance: Any) -> Any:
    if xp is np:
        return limits.aim_spread_at(spread, float(distance))
    from mapgen.sim.jaxmotor import aim_spread_at  # noqa: PLC0415

    return aim_spread_at(spread, distance)


def _pitch_at(xp: Any, spread: float, distance: Any) -> Any:
    if xp is np:
        return limits.aim_pitch_at(spread, float(distance))
    from mapgen.sim.jaxmotor import aim_pitch_at  # noqa: PLC0415

    return aim_pitch_at(spread, distance)


def _aim_error(xp: Any, draw: Any, scale: Any) -> Any:
    """The aim error in degrees of a standard draw: clipped as `mapgen.sim.jaxmotor.aim_error` clips it."""
    if xp is np:
        error = draw * scale
        return (
            float(np.clip(error, -limits.AIM_MAX_ERROR_DEG, limits.AIM_MAX_ERROR_DEG)) if settings.HUMAN_AIM else error
        )
    from mapgen.sim.jaxmotor import aim_error  # noqa: PLC0415

    return aim_error(draw, scale)


def defer_launches(command_tick: Any, waiting: Any, kind: Any, tick: Any) -> Any:
    """One launcher round flies per round per tick: of the launcher commands due at `tick` and still waiting, the
    first slot keeps its tick and the others move to the next tick. Returns the new command ticks (and, when
    given a NumPy array, sets them in place)."""
    due = waiting & (kind == LAUNCHER) & (command_tick == tick)
    first = due & (np.cumsum(due) == 1) if isinstance(due, np.ndarray) else due & (due.cumsum() == 1)
    later = due & ~first
    if isinstance(command_tick, np.ndarray):
        command_tick[later] += 1
        return command_tick
    return command_tick + later.astype(command_tick.dtype)


class ExplosiveSettings:
    """What the explosives hook takes. `counts` gives each agent its count of each kind (a mapping from kind to
    count; a missing kind is 0)."""

    def __init__(  # noqa: PLR0912, PLR0915
        self,
        tables: ExplosiveTables,
        counts: Sequence[Mapping[str, int]],
        commands: Sequence[ExplosiveCommand] = (),
        *,
        features: ExplosiveFeatures | None = None,
        definitions: Mapping[str, str] | None = None,
        facts: Mapping[str, Mapping[str, Fact]] | None = None,
        smoke_seconds: float = DEFAULT_SMOKE_SECONDS,
        smoke_radius: float = DEFAULT_SMOKE_RADIUS,
        launcher_range: float = DEFAULT_LAUNCHER_RANGE,
        fuse_from_pin: Sequence[bool] = (True, True, False, True, False, True),
        fire_values: FireValues | Mapping[str, FireValues] | None = None,
        launcher_spread: Mapping[str, float] | None = None,
        aim_spread: float | Sequence[float] = AIM_ERROR_DEG,
        game_settings: settings.GameSettings = settings.ROUND_SERVER,
    ) -> None:
        # The factors on the damage to a teammate of the thrower, outside and inside a spawn area.
        self.friendly_factors = (
            game_settings.friendly_fire_damage,
            game_settings.friendly_fire_damage_spawn_area,
        )
        # Whether the blast of a teammate sets a lying grenade off too.
        self.set_off_by_mates = game_settings.friendly_fire_explosives
        self.features = ExplosiveFeatures() if features is None else features
        self.kinds = self.features.kinds()
        for command in commands:
            if command.kind not in self.kinds:
                raise SimCoreError(f"unknown explosive kind {command.kind!r}")
        for count in counts:
            if any(kind not in self.kinds or n < 0 for kind, n in count.items()):
                raise SimCoreError(f"explosive counts need known kinds and counts of 0 or more: {dict(count)}")
        known = explosive_facts() if facts is None else facts
        self.tables = tables
        self.counts = tuple(dict(c) for c in counts)
        self.commands = tuple(commands)
        self.smoke_seconds, self.smoke_radius, self.launcher_range = smoke_seconds, smoke_radius, launcher_range
        # Where no kit says which item a player carries, a kind plays the theater's usual one.
        definitions = {**default_definitions(), "launcher": LAUNCHER_DEFINITION, **(definitions or {})}
        fact = [known[definitions[kind]] for kind in self.kinds]
        self.dust = tuple(dust_of(kind, definitions[kind]) for kind in self.kinds)
        # A launcher round flies (`mapgen.sim.launcher_flight`): its values come from the launcher table, and the
        # launcher's own spread has no default, since the game's spread is not measured yet.
        # The shooter's aim error knob (degrees), one per agent (`mapgen.sim.jaxmotor.Level0Knobs.aim_spread`).
        spreads = [aim_spread] * len(counts) if isinstance(aim_spread, int | float) else list(aim_spread)
        if len(spreads) != len(counts):
            raise SimCoreError(f"aim_spread gives {len(spreads)} agents, the counts {len(counts)}")
        self.aim_spread = tuple(float(v) for v in spreads)
        self.launcher_spread = (0.0, 0.0, 0.0)
        self.launcher_entity = definitions["launcher"]
        # What each kind does to a player that it touches in flight.
        self.touches = tuple(touch_of(definitions[kind]) for kind in self.kinds)
        self.holds = tuple(holds_of(definitions[kind]) for kind in self.kinds)
        self.round = round_values(definitions["launcher"]) if self.features.launcher else None
        if self.features.launcher:
            if launcher_spread is None:
                raise SimCoreError("launchers need a launcher_spread (degrees: stand, move, aimed)")
            self.launcher_spread = spread_degrees(launcher_spread)
        self.fuse_from_pin = (*(bool(v) for v in fuse_from_pin), *([False, True] if self.features.fire else []))
        # The values of each fire kind: one `FireValues` given applies to both kinds, none is read from the theater.
        self.fire_values: dict[str, FireValues] = {}
        if self.features.fire:
            if isinstance(fire_values, FireValues):
                self.fire_values = dict.fromkeys(FIRE_KINDS, fire_values)
            elif fire_values is not None:
                self.fire_values = {kind: fire_values[kind] for kind in FIRE_KINDS}
            else:
                area = area_damage_facts()
                self.fire_values = {
                    kind: fire_values_of(area[definitions[kind]], known[definitions[kind]]) for kind in FIRE_KINDS
                }
        # The engine's default of `Cookable` is 1, so a grenade whose theater leaves it unset is cookable.
        # A charge has no pin: the game never holds one armed in the hand.
        self.cookable = tuple(
            kind != "c4" and (f["cookable"].value != 0 if "cookable" in f else True)
            for kind, f in zip(self.kinds, fact, strict=True)
        )
        self.fuse = tuple(f["fuse"].value if "fuse" in f else 0.0 for f in fact)
        self.radius = tuple(f["radius"].value if "radius" in f else 0.0 for f in fact)
        self.damage = tuple(f["damage"].value if "damage" in f else 0.0 for f in fact)
        # A wall nearer to a blast than this does not stop it.
        self.penetration = tuple(f["penetration_radius"].value if "penetration_radius" in f else 0.0 for f in fact)
        if self.features.fire:
            burst = [self.fire_values[kind] for kind in FIRE_KINDS]
            self.radius = (*self.radius[:FIRE], *(v.burst_radius for v in burst))
            self.damage = (*self.damage[:FIRE], *(v.burst_damage for v in burst))
        wanted = {kind: self.radius[kind] for kind in (FRAG, LAUNCHER, FLASH, C4, BUNDLE)}
        if self.features.fire:
            wanted |= {
                kind: max(self.fire_values[name].radius, self.fire_values[name].burst_radius)
                for kind, name in ((FIRE, "fire"), (INCENDIARY, "incendiary"))
            }
        for kind, radius in wanted.items():
            if radius > 0 and radius not in tables.radii:
                raise SimCoreError(f"the blast tables hold no radius {radius} for {self.kinds[kind]}")

    def command_table(self, rounds: int, agents: int, index: Mapping[int, int]) -> dict[str, np.ndarray[Any, Any]]:
        """The commands of each round as R x C arrays (tick -1 pads), in tick order; and each agent's counts."""
        if len(self.counts) != agents:
            raise SimCoreError(f"explosive counts for {len(self.counts)} agents, the batch has {agents}")
        per_round: list[list[ExplosiveCommand]] = [[] for _ in range(rounds)]
        for c in self.commands:
            if not 0 <= c.round < rounds or not 0 <= c.agent < agents:
                raise SimCoreError(f"explosive command out of the batch: {c}")
            if c.target == NEAREST_ENEMY and not self.features.fire:
                raise SimCoreError(f"a throw at the nearest enemy needs the fire switch on: {c}")
            if c.target != NEAREST_ENEMY and c.target not in index:
                raise SimCoreError(f"explosive command out of the batch: {c}")
            per_round[c.round].append(c)
        width = max(1, *(len(r) for r in per_round))
        table = {
            "command_tick": np.full((rounds, width), -1, dtype=np.int32),
            "command_agent": np.zeros((rounds, width), dtype=np.int32),
            "command_kind": np.zeros((rounds, width), dtype=np.int32),
            "command_target": np.zeros((rounds, width), dtype=np.int32),
            "command_state": np.full((rounds, width), WAITING, dtype=np.int32),
            "blast_tick": np.full((rounds, width), -1, dtype=np.int32),
            "command_cook": np.zeros((rounds, width), dtype=np.int32),
            "command_under": np.zeros((rounds, width), dtype=np.int32),
            "command_cancel": np.zeros((rounds, width), dtype=np.int32),
            "blast_kills": np.zeros(rounds, dtype=np.int32),
        }
        for r, row in enumerate(per_round):
            # Commands of one tick run in the order given.
            for i, c in enumerate(sorted(row, key=lambda c: c.tick)):
                table["command_tick"][r, i] = c.tick
                table["command_agent"][r, i] = c.agent
                table["command_kind"][r, i] = self.kinds.index(c.kind)
                table["command_target"][r, i] = NEAREST_ENEMY if c.target == NEAREST_ENEMY else index[c.target]
                table["command_cook"][r, i] = ticks(c.cook)
                table["command_under"][r, i] = int(c.underhand)
                table["command_cancel"][r, i] = int(c.cancel)
        counts = np.array([[c.get(k, 0) for k in self.kinds] for c in self.counts], dtype=np.int32).reshape(
            agents, len(self.kinds)
        )
        table["count"] = np.tile(counts, (rounds, 1, 1))
        if self.features.launcher:
            # Where each launcher round stops, whether it was armed there, and its speed there.
            table["launch_point"] = np.zeros((rounds, width, 3), dtype=np.float32)
            table["launch_origin"] = np.zeros((rounds, width, 3), dtype=np.float32)
            table["launch_armed"] = np.zeros((rounds, width), dtype=bool)
            table["launch_speed"] = np.zeros((rounds, width), dtype=np.float32)
            # The player that stopped it before it was armed (-1: none).
            table["launch_body"] = np.full((rounds, width), -1, dtype=np.int32)
            table["last_position"] = np.full((rounds, agents, 3), np.nan, dtype=np.float32)
        return table

    def flight_values(self, played: RoundValues | None = None) -> tuple[float, ...]:
        """The numbers of `fly` for the launcher round `played` (the hook's own one by default), and its wobble."""
        r = self.round if played is None else played
        assert r is not None
        return (r.start_speed, r.acceleration, r.top_speed, r.gravity, r.arm_delay, r.drag, r.appear_delay, r.wobble)

    def wobbles(self) -> int:
        """How many turns the wobble of the launcher round has in its longest flight (0 for no rocket)."""
        assert self.round is not None
        return wobble_count(self.round.wobble_interval) if self.round.wobble > 0 and self.round.acceleration > 0 else 0

    def launch(  # noqa: PLR0917
        self,
        xp: Any,
        position: Any,
        moving: Any,
        aim_point: Any,
        aim_spread: Any,
        draws: Any,
        launch_area: Any,
        geometry: tuple[Any, Any, Any, Any, Any],
        wobble: Any = None,
        solid: Any = None,
        passed: Any = None,
        aimed: tuple[Any, Any] | None = None,
        values: Any = None,
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Fire a launcher round from a player at `position` (feet) at `aim_point`, with the aim error knob
        `aim_spread` (degrees): the stop tick of its flight, point, area, armed flag and speed
        (`mapgen.sim.launcher_flight.fly`). `draws` holds four standard draws: the shooter's aim error in yaw and
        pitch (`aim_noise` on the JAX core) and the launcher spread in yaw and pitch (normal). `wobble` (`wobbles` x
        2) holds the even draws in -1..1 of a rocket's turns. `geometry` is (area rectangles, corner heights, sight
        matrix, flight times, area grid), and `solid` the field whose walls stop the round (JAX only), but for
        the places that are open by `passed`.

        `aimed` is the eye (3) and the view direction (3, a unit vector) of a shooter that aims for itself: where the
        direction is finite, the round leaves from that eye along it, with no hold-over and no aim error on top.
        `values` are the numbers of the shooter's own round (`flight_values`, the default)."""
        rects, heights, sight, times, grid = geometry
        eye = position + xp.asarray([0.0, 0.0, EYE_HEIGHT], dtype=position.dtype)
        line = aim_point - eye
        distance = xp.maximum(xp.linalg.norm(line), 1.0)
        # The shooter holds over for the round's drop on the way (its leaf sight): the drop at the start speed.
        values = xp.asarray(self.flight_values() if values is None else values, dtype=times.dtype)
        held = distance / values[0]
        line = line + xp.asarray([0.0, 0.0, 1.0], dtype=times.dtype) * (0.5 * values[3] * held**2)
        direction = line / xp.linalg.norm(line)
        yaw_scale = _spread_at(xp, aim_spread, distance)
        pitch_scale = _pitch_at(xp, aim_spread, distance)
        spread = xp.where(moving, self.launcher_spread[1], self.launcher_spread[0])
        yaw, pitch = _aim_error(xp, draws[0], yaw_scale), _aim_error(xp, draws[1], pitch_scale)
        if aimed is not None:
            itself = xp.isfinite(aimed[1]).all()
            eye, direction = xp.where(itself, aimed[0], eye), xp.where(itself, aimed[1], direction)
            yaw, pitch = xp.where(itself, 0.0, yaw), xp.where(itself, 0.0, pitch)
        yaw, pitch = yaw + draws[2] * spread, pitch + draws[3] * spread
        turned_line = turned(xp, direction, xp.radians(yaw), xp.radians(pitch))
        turns = None
        if wobble is not None and self.wobbles():
            assert self.round is not None
            turns = wobble_turns(xp, times, values, values[7], self.round.wobble_interval, wobble)
        return fly(xp, eye, turned_line, values, launch_area, rects, heights, sight, times, grid, turns, solid, passed)

    def blast_matrices(self, areas: int) -> np.ndarray[Any, np.dtype[np.bool_]]:
        """K x N x N: whether a blast of each kind's radius in area i reaches area j (none for smoke). A fire kind
        uses its full-size radius or that of its first hit, the farther one."""
        radii = list(self.radius)
        if self.features.fire:
            values = (self.fire_values[k] for k in FIRE_KINDS)
            radii[FIRE], radii[INCENDIARY] = (max(v.radius, v.burst_radius) for v in values)
        return np.stack(
            [
                np.unpackbits(self.tables.blast[self.tables.radii.index(r)], axis=1, count=areas).astype(bool)
                if r > 0
                else np.zeros((areas, areas), dtype=bool)
                for r in radii
            ]
        )


__all__ = [
    "ALL_KINDS",
    "BUNDLE",
    "C4",
    "DEFAULT_LAUNCHER_RANGE",
    "DEFAULT_SMOKE_LIFE_TICKS",
    "DEFAULT_SMOKE_RADIUS",
    "DEFAULT_SMOKE_SECONDS",
    "EYE_HEIGHT",
    "KINDS",
    "SMOKE_GROW_SECONDS",
    "SMOKE_START_RADIUS",
    "ExplosiveCommand",
    "ExplosiveFeatures",
    "ExplosiveSettings",
    "dust_of",
    "smoke_blocks",
    "smoke_radii",
]
