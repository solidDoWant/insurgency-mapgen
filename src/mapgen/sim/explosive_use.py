"""Thrown grenades, launchers, blasts and smoke in the simulator, driven by explosive commands.

`Explosives` is the tick hook of the NumPy core (`mapgen.sim.core.Batch`), and
`mapgen.sim.jaxexplosives.JaxExplosives` plays the same rules on the JAX core. An agent uses an explosive
through an `ExplosiveCommand`: at a tick, throw a grenade or fire a launcher at a nav area. The scripted
policies send no such command (tactics are learned, not programmed), so today only the caller and the tests
send them.

Kinds. Four kinds, each behind its own switch of `ExplosiveFeatures` (all off by default):

* ``frag``: a thrown fragmentation grenade (`grenade_m67` by default);
* ``smoke``: a thrown smoke grenade (`grenade_m18`);
* ``launcher``: a rocket or grenade launcher (`rocket_rpg7` by default);
* ``flash``: a thrown flashbang (`grenade_m84`).

A command of a kind that is switched off does nothing. A batch without the hook, or with every switch off,
plays the same bytes as before: the hook changes no core state unless a switch is on.

Rules, for each command at its tick (ticks count from 1, as `Batch.tick` does):

* The agent must be alive, its round not over, and it must hold at least one explosive of the kind. Each use
  takes one from its count; an agent with none cannot use one.
* A throw needs the throw table (`mapgen.sim.explosives.ExplosiveTables.throw`) to reach the target area
  from the agent's area. A throw the table refuses is not made and costs nothing. A thrown grenade goes off
  at the centre of the target area after its fuse (the theater's ``fusetime``, in whole ticks).
* A launcher shot costs one round. It fires at a target whose centre is within `launcher_range` of the
  agent; beyond it, the round is spent and hits nothing. The round flies (`mapgen.sim.launcher_flight`): it
  stops at a wall or where it lands, and an armed round blasts there; a dud hurts no one. An
  attacker's round that stops on an area of the active cache destroys the cache: the checkpoint rules of each
  core read the area (``cache_hit``) in the tick the round stops, so the hook goes before them in the hook
  list. `launcher_spread` (degrees by stance) has no default and is needed with launchers on. One round flies
  per round per tick (`defer_launches`): a second launcher command due in the same tick moves to the next. The cache
  belongs to the defending side (the teams other than `SimMap.attacking_team`), so a defender's hit leaves it
  standing, and so does every hit on a map with no attacking team.
* A blast (a frag, or a launcher hit) damages each living agent in an area that the blast table of its radius
  reaches from the blast's area. The damage at the agent falls off linearly from the full ``detonatedamage``
  at the centre to 0 at ``detonatedamageradius`` (the Source engine's radius damage). It is taken from the
  agent's health (the cores' ``health``, 100 at a spawn); an agent whose health falls to 0 dies.
* A smoke grenade makes a cloud of `smoke_radius`, `EYE_HEIGHT` above the centre of the target area. From the
  tick after it goes off, for `smoke_seconds`, two agents do not see each other when the line between their
  eyes passes through the cloud.
* A flashbang is thrown like a frag, and its blast damages like one. It also blinds each living agent that the
  blast's area sees (the ray matrix): `flash_blinds` gives the strength and duration from the measured curve
  (`mapgen.sim.flash`), by the distance from the agent's eye and the angle off its view. The view is a stand-in
  (`stand_in_yaw`): toward the nearest enemy the agent sees, else its last move. A flash stronger than an
  agent's current one replaces it, and `blind_strength` gives the strength at a tick.

Parameters the theater does not hold, each with its default and where it comes from:

* `smoke_seconds` (60 s) and `smoke_radius` (270 units): the built-in life and radius of the smoke that the server
  adds to its sight blockers when the theater leaves the smoke keys unset, as the owner's theater does
  (`static_reads` of `tests/fixtures/engine_golden.json` names the library offsets).
* `launcher_range` (4096 units): the simulator's sight range (`mapgen.sim.map.MAX_RANGE`). The simulator
  sees no cache further away, so a longer range would change nothing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import limits, settings, turning
from mapgen.sim.agentspec import SimCoreError
from mapgen.sim.constants import TICK
from mapgen.sim.explosives import ExplosiveTables, Fact, explosive_facts
from mapgen.sim.fire import FireValues, area_damage_facts
from mapgen.sim.fire import fire_values as fire_values_of
from mapgen.sim.flash import flash_peaks
from mapgen.sim.launcher_flight import (
    area_grid,
    flight_times,
    fly,
    round_values,
    spread_degrees,
    turned,
)
from mapgen.sim.limits import AIM_ERROR_DEG
from mapgen.sim.map import MAX_RANGE

if TYPE_CHECKING:
    from mapgen.sim.areageometry import Bools
    from mapgen.sim.core import Batch

KINDS: Final = ("frag", "smoke", "launcher", "flash")
FRAG, SMOKE, LAUNCHER, FLASH = 0, 1, 2, 3
# Fire adds two kinds after the four, a molotov and an incendiary, that exist only with `ExplosiveFeatures.fire`:
# without it the counts, the tables and the observation keep their four columns.
FIRE_KINDS: Final = ("fire", "incendiary")
FIRE, INCENDIARY = 4, 5
DEFAULT_DEFINITIONS: Final = {
    "frag": "grenade_m67",
    "smoke": "grenade_m18",
    "launcher": "rocket_rpg7",
    "flash": "grenade_m84",
    "fire": "grenade_molotov",
    "incendiary": "grenade_anm14",
}
DEFAULT_SMOKE_SECONDS: Final = 60.0
DEFAULT_SMOKE_RADIUS: Final = 270.0
# The engine's blocker is a sphere that grows from this radius to the peak, and shrinks back, over this long.
SMOKE_START_RADIUS: Final = 67.5
SMOKE_GROW_SECONDS: Final = 5.0
DEFAULT_SMOKE_LIFE_TICKS: Final = round(DEFAULT_SMOKE_SECONDS / TICK)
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
    # A thrown molotov (`grenade_molotov`) or incendiary (`grenade_anm14`) starts a burning area (`mapgen.sim.fire`);
    # JAX core only.
    fire: bool = False
    # Off: a thrown grenade goes off its fuse after the command's tick. On, the command is the press of the throw
    # and the fuse starts where the game starts it (`JaxExplosives` only): see `mapgen.sim.jaxexplosives`.
    fuse_timing: bool = False

    def enabled(self) -> tuple[bool, ...]:
        """The switch of each kind: the four of `KINDS`, and fire as a fifth only when the fire switch is on."""
        base = (self.frag, self.smoke, self.launcher, self.flash)
        return (*base, True, True) if self.fire else base

    def kinds(self) -> tuple[str, ...]:
        """The kinds the counts and tables hold: `KINDS`, and the fire kinds after them when it is on."""
        return (*KINDS, *FIRE_KINDS) if self.fire else KINDS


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


def smoke_radii(xp: Any, until: Any, *, peak: float, tick: Any, life: int = DEFAULT_SMOKE_LIFE_TICKS) -> Any:
    """C: the radius of each cloud at `tick`. A cloud grows in a straight line from `SMOKE_START_RADIUS` to `peak`
    over the first `SMOKE_GROW_SECONDS`, holds `peak`, and shrinks back over the last `SMOKE_GROW_SECONDS` of its
    `life` ticks. `until` is the tick the cloud ends at (the detonation tick plus `life` plus 1), so it started
    `life + 1` ticks before it."""
    ramp = max(ticks(SMOKE_GROW_SECONDS), 1)
    age = tick - (until - life - 1)
    left = until - tick
    share = xp.clip(xp.minimum(age, left) / ramp, 0.0, 1.0)
    return SMOKE_START_RADIUS + (peak - SMOKE_START_RADIUS) * share


def smoke_blocks(
    xp: Any, eyes: Any, centers: Any, until: Any, *, radius: float, tick: Any, life: int = DEFAULT_SMOKE_LIFE_TICKS
) -> Any:
    """A x A: whether the line between two agents' eyes passes within a cloud still up at `tick`
    (`tick < until`), the cloud being the sphere of `smoke_radii` with `radius` as its peak. `xp` is `numpy` or
    `jax.numpy`; `eyes` is A x 3, `centers` C x 3 and `until` C."""
    start = eyes[:, None, None, :]
    line = eyes[None, :, None, :] - start
    length = xp.maximum((line**2).sum(-1), 1e-6)
    t = xp.clip(((centers[None, None, :, :] - start) * line).sum(-1) / length, 0.0, 1.0)
    nearest = start + t[..., None] * line
    now = smoke_radii(xp, until, peak=radius, tick=tick, life=life)
    inside = ((nearest - centers[None, None, :, :]) ** 2).sum(-1) <= (now**2)[None, None, :]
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


def turned_view(
    xp: Any, yaw: Any, last: Any, positions: Any, sight: Any, *, point: Any, remembered: Any, max_turn: Any
) -> Any:
    """The view yaw (radians) after one tick of a view that turns at most `max_turn` radians a tick toward where
    the agent would look: the nearest enemy it sees, else `point` (A x 3) when `remembered` (A) says it is
    inside the agent's memory, else the direction of its last move, else where it looks now."""
    moving = stand_in_yaw(xp, yaw, last, positions, xp.zeros_like(sight))
    toward = positions_to(xp, positions, point)
    wanted = xp.where(remembered, toward, moving)
    wanted = xp.where(sight.any(axis=1), stand_in_yaw(xp, wanted, last, positions, sight), wanted)
    delta = (wanted - yaw + xp.pi) % (2 * xp.pi) - xp.pi
    return yaw + xp.clip(delta, -max_turn, max_turn)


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


def flash_blinds(xp: Any, eyes: Any, yaw: Any, centre: Any, sees: Any, *, tick: Any, blind: Any) -> Any:
    """The blind state (`blind_peak`, `blind_from`, `blind_ticks`, each A) after a flash at `centre` this tick.
    `eyes` is A x 3, `yaw` A (radians) and `sees` A (whether the blast sees each agent). A flash that is stronger
    now than an agent's current one replaces it."""
    peak0, start0, length0 = blind
    line = centre[None, :] - eyes
    distance = xp.sqrt((line**2).sum(-1))
    # The angle is in the horizontal plane, as the view of an agent is a yaw.
    flat = xp.sqrt((line[:, :2] ** 2).sum(-1))
    cos = (line[:, 0] * xp.cos(yaw) + line[:, 1] * xp.sin(yaw)) / xp.maximum(flat, 1e-6)
    angle = xp.where(flat > 1e-6, xp.degrees(xp.arccos(xp.clip(cos, -1.0, 1.0))), 0.0)
    peak, seconds = flash_peaks(xp, distance, angle, sees)
    length = xp.round(seconds / TICK).astype(xp.int32)
    stronger = (length > 0) & (peak > blind_strength(xp, peak0, start0, length0, tick))
    return (
        xp.where(stronger, peak, peak0).astype(xp.float32),
        xp.where(stronger, tick, start0).astype(xp.int32),
        xp.where(stronger, length, length0).astype(xp.int32),
    )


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
    first slot keeps its tick and the others move to the next tick. Returns the new command ticks (and, on the
    NumPy core, sets them in place)."""
    due = waiting & (kind == LAUNCHER) & (command_tick == tick)
    first = due & (np.cumsum(due) == 1) if isinstance(due, np.ndarray) else due & (due.cumsum() == 1)
    later = due & ~first
    if isinstance(command_tick, np.ndarray):
        command_tick[later] += 1
        return command_tick
    return command_tick + later.astype(command_tick.dtype)


class ExplosiveSettings:
    """What both cores' hooks take. `counts` gives each agent its count of each kind (a mapping from kind to
    count; a missing kind is 0)."""

    def __init__(  # noqa: PLR0912
        self,
        tables: ExplosiveTables,
        counts: Sequence[Mapping[str, int]],
        commands: Sequence[ExplosiveCommand] = (),
        *,
        features: ExplosiveFeatures | None = None,
        definitions: Mapping[str, str] = DEFAULT_DEFINITIONS,
        facts: Mapping[str, Mapping[str, Fact]] | None = None,
        smoke_seconds: float = DEFAULT_SMOKE_SECONDS,
        smoke_radius: float = DEFAULT_SMOKE_RADIUS,
        launcher_range: float = DEFAULT_LAUNCHER_RANGE,
        fuse_from_pin: Sequence[bool] = (True, True, False, True),
        fire_values: FireValues | Mapping[str, FireValues] | None = None,
        launcher_spread: Mapping[str, float] | None = None,
        aim_spread: float | Sequence[float] = AIM_ERROR_DEG,
    ) -> None:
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
        definitions = {**DEFAULT_DEFINITIONS, **definitions}
        fact = [known[definitions[kind]] for kind in self.kinds]
        # A launcher round flies (`mapgen.sim.launcher_flight`): its values come from the launcher table, and the
        # launcher's own spread has no default, since the game's spread is not measured yet.
        # The shooter's aim error knob (degrees), one per agent (`mapgen.sim.jaxmotor.Level0Knobs.aim_spread`).
        spreads = [aim_spread] * len(counts) if isinstance(aim_spread, int | float) else list(aim_spread)
        if len(spreads) != len(counts):
            raise SimCoreError(f"aim_spread gives {len(spreads)} agents, the counts {len(counts)}")
        self.aim_spread = tuple(float(v) for v in spreads)
        self.launcher_spread = (0.0, 0.0, 0.0)
        self.launcher_entity = definitions["launcher"]
        self.round = round_values(definitions["launcher"]) if self.features.launcher else None
        if self.features.launcher:
            if launcher_spread is None:
                raise SimCoreError("launchers need a launcher_spread (degrees: stand, move, aimed)")
            self.launcher_spread = spread_degrees(launcher_spread)
        self.fuse_from_pin = (*(bool(v) for v in fuse_from_pin), *([True, True] if self.features.fire else []))
        # The values of each fire kind: one `FireValues` given applies to both kinds, none is read from the theater.
        self.fire_values: dict[str, FireValues] = {}
        if self.features.fire:
            if isinstance(fire_values, FireValues):
                self.fire_values = dict.fromkeys(FIRE_KINDS, fire_values)
            elif fire_values is not None:
                self.fire_values = {kind: fire_values[kind] for kind in FIRE_KINDS}
            else:
                area = area_damage_facts()
                self.fire_values = {kind: fire_values_of(area[definitions[kind]]) for kind in FIRE_KINDS}
        # The engine's default of `Cookable` is 1, so a grenade whose theater leaves it unset is cookable.
        self.cookable = tuple(f["cookable"].value != 0 if "cookable" in f else True for f in fact)
        self.fuse = tuple(f["fuse"].value if "fuse" in f else 0.0 for f in fact)
        self.radius = tuple(f["radius"].value if "radius" in f else 0.0 for f in fact)
        self.damage = tuple(f["damage"].value if "damage" in f else 0.0 for f in fact)
        wanted = {kind: self.radius[kind] for kind in (FRAG, LAUNCHER, FLASH)}
        if self.features.fire:
            wanted |= {FIRE: self.fire_values["fire"].radius, INCENDIARY: self.fire_values["incendiary"].radius}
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
            table["last_position"] = np.full((rounds, agents, 3), np.nan, dtype=np.float64)
        return table

    def flight_values(self) -> tuple[float, float, float, float, float, float, float]:
        """The launcher round's (start speed, acceleration, top speed, gravity, arm delay)."""
        assert self.round is not None
        r = self.round
        return (r.start_speed, r.acceleration, r.top_speed, r.gravity, r.arm_delay, r.drag, r.appear_delay)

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
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Fire a launcher round from a player at `position` (feet) at `aim_point`, with the aim error knob
        `aim_spread` (degrees): the stop tick of its flight, point, area, armed flag and speed
        (`mapgen.sim.launcher_flight.fly`). `draws` holds four standard draws:
        the shooter's aim error in yaw and pitch (`aim_noise` on the JAX core) and the launcher spread in yaw and
        pitch (normal). `geometry` is (area rectangles, corner heights, sight matrix, flight times, area grid)."""
        rects, heights, sight, times, grid = geometry
        eye = position + xp.asarray([0.0, 0.0, EYE_HEIGHT], dtype=position.dtype)
        line = aim_point - eye
        distance = xp.maximum(xp.linalg.norm(line), 1.0)
        # The shooter holds over for the round's drop on the way (its leaf sight): the drop at the start speed.
        values = xp.asarray(self.flight_values(), dtype=times.dtype)
        held = distance / values[0]
        line = line + xp.asarray([0.0, 0.0, 1.0], dtype=times.dtype) * (0.5 * values[3] * held**2)
        direction = line / xp.linalg.norm(line)
        yaw_scale = _spread_at(xp, aim_spread, distance)
        pitch_scale = _pitch_at(xp, aim_spread, distance)
        spread = xp.where(moving, self.launcher_spread[1], self.launcher_spread[0])
        yaw = _aim_error(xp, draws[0], yaw_scale) + draws[2] * spread
        pitch = _aim_error(xp, draws[1], pitch_scale) + draws[3] * spread
        turned_line = turned(xp, direction, xp.radians(yaw), xp.radians(pitch))
        return fly(xp, eye, turned_line, values, launch_area, rects, heights, sight, times, grid)

    def blast_matrices(self, areas: int) -> np.ndarray[Any, np.dtype[np.bool_]]:
        """K x N x N: whether a blast of each kind's radius in area i reaches area j (none for smoke). A fire kind
        uses its full-size radius, the farthest its fire burns."""
        radii = list(self.radius)
        if self.features.fire:
            radii[FIRE], radii[INCENDIARY] = (self.fire_values[k].radius for k in FIRE_KINDS)
        return np.stack(
            [
                np.unpackbits(self.tables.blast[self.tables.radii.index(r)], axis=1, count=areas).astype(bool)
                if r > 0
                else np.zeros((areas, areas), dtype=bool)
                for r in radii
            ]
        )


class Explosives(ExplosiveSettings):
    """The explosives hook of the NumPy core. Put it before `mapgen.sim.checkpoint.CheckpointRules`."""

    def __init__(self, *args: Any, view_turns: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._batch: Batch | None = None
        # With `view_turns`, the flash's view turns as in the JAX core: toward the nearest enemy in sight, else
        # where one was last seen (`VIEW_MEMORY` seconds), else the move, at the motor's standing turn limit.
        self.view_turns = view_turns

    def _start(self, batch: Batch) -> None:
        if self.features.fire:
            raise SimCoreError("fire is played by the JAX core only")
        if self.features.fuse_timing:
            raise SimCoreError("fuse timing is played by the JAX core only")
        g = batch.geometry
        rounds, agents = batch.alive.shape
        self.state = self.command_table(rounds, agents, g.index)
        n = len(g.ids)
        self._blast = self.blast_matrices(n)
        self._throw = np.unpackbits(self.tables.throw, axis=1, count=n).astype(bool)
        packed = batch.sim_map.ray_visibility
        assert packed is not None
        self._vis = np.unpackbits(packed, axis=1, count=n).astype(bool)
        self._centers = g.centers
        self._attacks = batch.team == batch.sim_map.attacking_team
        self._flight = (g.rects, g.heights, self._vis, np.asarray(flight_times()), area_grid(g.rects))
        self._seed = batch.seed
        width = self.state["command_tick"].shape[1]
        if self.features.smoke:
            batch.smoke = (
                np.zeros((rounds, width, 3)),
                np.full((rounds, width), -1, dtype=np.int64),
                self.smoke_radius,
                ticks(self.smoke_seconds),
            )
        if self.features.flash:
            self.state["view_yaw"] = np.zeros((rounds, agents), dtype=np.float32)
            # No position yet: the first tick keeps the yaw.
            self.state["view_from"] = np.full((rounds, agents, 3), np.nan)
            self.state["view_memory_point"] = np.zeros((rounds, agents, 3), dtype=np.float64)
            self.state["view_memory_tick"] = np.full((rounds, agents), -1, dtype=np.int64)
            self.state["blind_peak"] = np.zeros((rounds, agents), dtype=np.float32)
            self.state["blind_from"] = np.zeros((rounds, agents), dtype=np.int32)
            self.state["blind_ticks"] = np.zeros((rounds, agents), dtype=np.int32)
            batch.blind = (self.state["blind_peak"], self.state["blind_from"], self.state["blind_ticks"])
        self._batch = batch

    def __call__(self, batch: Batch, sight: Bools) -> None:
        if self._batch is not batch:
            self._start(batch)
        s = self.state
        tick = batch.tick
        live = ~batch.round_over
        if self.features.flash:
            for r in np.flatnonzero(live):
                if self.view_turns:
                    self._turn_view(batch, int(r), sight[r], tick)
                else:
                    s["view_yaw"][r] = stand_in_yaw(
                        np, s["view_yaw"][r], s["view_from"][r], batch.positions[r], sight[r]
                    )
            s["view_from"] = np.array(batch.positions, dtype=np.float64)
        if self.features.launcher:
            batch.cache_hit = np.full(len(live), -1, dtype=np.int64)
        for r in np.flatnonzero(live):
            if self.features.launcher:
                defer_launches(s["command_tick"][r], s["command_state"][r] == WAITING, s["command_kind"][r], tick)
            for i in range(s["command_tick"].shape[1]):
                self._command(batch, int(r), i, tick)
        if self.features.launcher:
            s["last_position"] = np.array(batch.positions, dtype=np.float64)

    def _turn_view(self, batch: Batch, r: int, sight: Bools, tick: int) -> None:
        s = self.state
        positions = batch.positions[r]
        sees = sight.any(axis=1)
        gap = positions[None, :, :2] - positions[:, None, :2]
        nearest = np.argmin(np.where(sight, (gap**2).sum(-1), np.inf), axis=1)
        s["view_memory_point"][r] = np.where(sees[:, None], positions[nearest], s["view_memory_point"][r])
        s["view_memory_tick"][r] = np.where(sees, tick, s["view_memory_tick"][r])
        point, remembered = remembered_view_point(
            np,
            tick,
            VIEW_MEMORY,
            seen_tick=s["view_memory_tick"][r],
            seen_point=s["view_memory_point"][r],
        )
        s["view_yaw"][r] = turned_view(
            np,
            s["view_yaw"][r],
            s["view_from"][r],
            positions,
            sight,
            point=point,
            remembered=remembered,
            max_turn=np.radians(turning.turn_limit("stand").yaw) * TICK,
        )

    def _fire(self, batch: Batch, r: int, i: int, tick: int, agent: int, area: int, target: int) -> tuple[int, int]:  # noqa: PLR0917
        """Fly the launcher round of command `i`; returns the ticks until it stops and the area it stops in."""
        s = self.state
        rng = np.random.default_rng([self._seed, r, tick, i])
        aim = rng.standard_t(limits.AIM_TAIL_DF, 2) if settings.HUMAN_AIM else rng.normal(size=2)
        draws = np.concatenate([aim, rng.normal(size=2)])
        position = np.asarray(batch.positions[r, agent], dtype=np.float64)
        last = s["last_position"][r, agent]
        moving = bool(np.isfinite(last).all() and np.linalg.norm(position - last) > 0)
        stop, point, where, armed, speed = self.launch(
            np, position, moving, self._centers[target], self.aim_spread[agent], draws, area, self._flight
        )
        s["launch_point"][r, i] = point
        s["launch_origin"][r, i] = position + np.array([0.0, 0.0, EYE_HEIGHT])
        s["launch_armed"][r, i] = bool(armed)
        s["launch_speed"][r, i] = float(speed)
        s["command_target"][r, i] = int(where)
        return int(stop), int(where)

    def _dud(self, batch: Batch, r: int, i: int, point: Any) -> None:
        """A round that stops before it is armed: no blast, and no damage to a player it hits (measured)."""

    def _command(self, batch: Batch, r: int, i: int, tick: int) -> None:
        s = self.state
        kind, agent, target = (int(s[k][r, i]) for k in ("command_kind", "command_agent", "command_target"))
        area = int(batch.area_index[r, agent])
        if s["command_tick"][r, i] == tick and s["command_state"][r, i] == WAITING:
            usable = self.features.enabled()[kind] and batch.alive[r, agent] and s["count"][r, agent, kind] > 0
            used = usable and (kind == LAUNCHER or bool(self._throw[area, target]))
            # A launcher fires only at a target within its range; the round then flies and stops where it hits.
            lands = kind != LAUNCHER or (
                float(np.linalg.norm(self._centers[target] - batch.positions[r, agent])) <= self.launcher_range
            )
            if used:
                s["count"][r, agent, kind] -= 1
            fuse = ticks(self.fuse[kind])
            if used and lands and kind == LAUNCHER:
                fuse, target = self._fire(batch, r, i, tick, agent, area, target)
            s["command_state"][r, i] = PENDING if used and lands else NOTHING
            s["blast_tick"][r, i] = tick + fuse if used and lands else -1
        if s["command_state"][r, i] != PENDING or s["blast_tick"][r, i] != tick:
            return
        s["command_state"][r, i] = GONE_OFF
        centre = self._centers[target]
        if kind == LAUNCHER:
            centre = s["launch_point"][r, i].astype(np.float64)
            if not s["launch_armed"][r, i]:
                self._dud(batch, r, i, centre)
                return
        if kind == SMOKE:
            if batch.smoke is not None:
                batch.smoke[0][r, i] = centre + np.array([0.0, 0.0, EYE_HEIGHT])
                batch.smoke[1][r, i] = tick + ticks(self.smoke_seconds) + 1
            return
        if kind == FLASH and self.features.flash:
            eyes = batch.positions[r] + np.array([0.0, 0.0, EYE_HEIGHT])
            sees = self._vis[target][batch.area_index[r]] | (batch.area_index[r] == target)
            blind = (s["blind_peak"][r], s["blind_from"][r], s["blind_ticks"][r])
            peak, start, length = flash_blinds(
                np,
                eyes,
                s["view_yaw"][r],
                centre,
                sees & batch.alive[r],
                tick=tick,
                blind=blind,
            )
            s["blind_peak"][r], s["blind_from"][r], s["blind_ticks"][r] = peak, start, length
        if kind == LAUNCHER and batch.cache_hit is not None and self._attacks[agent]:
            batch.cache_hit[r] = target
        if self.radius[kind] <= 0:
            return
        distance = np.linalg.norm(batch.positions[r] - centre, axis=-1)
        strength = np.maximum(self.damage[kind] * (1.0 - distance / self.radius[kind]), 0.0)

        struck = self._blast[kind, target][batch.area_index[r]] & batch.alive[r]
        batch.health[r] = np.where(struck, np.maximum(batch.health[r] - strength, 0.0), batch.health[r])
        killed = struck & (batch.health[r] <= 0.0)
        s["blast_kills"][r] += int(killed.sum())
        batch.alive[r] &= ~killed


__all__ = [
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
    "Explosives",
    "smoke_blocks",
    "smoke_radii",
]
