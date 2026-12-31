"""The throws of the puppets: the brain gives the arc of the simulator's thrower, the plugin carries it out.

An intent orders a throw as a kind and a nav area (`Intent.throw_kind`, `throw_area`). The plugin has no nav mesh, so
the brain turns the order into view angles with the simulator's own rule (`mapgen.sim.grenadeenv.scripted_policy`,
which also makes the landing table): the low arc and the high arc from the standing eye to the point just above the
area's centre, each with its cook. The simulator throws the low arc when nothing is in its way, else the high arc, else
not at all. The plugin does the same, with traces in the running game instead of the collision mesh.

The puppet stands still from the order to the release, as the thrower of the landing table does. It is still a step away
from where it will stand when the order comes, and it needs time to draw the grenade. So the brain keeps the order open
and sends new arcs with every answer until the plugin says that the pin is out (`ARMED`).

A model of the simulator's core orders a view in place of an area (`Intent.throw_view`). The puppet then throws overhand
along that view (`view_throw`), and walks on meanwhile. Nothing checks the way: the model decides. It orders a launcher
by the kind of its round (`LAUNCHER_ROUNDS`), and the plugin picks a launcher of the puppet with such a round.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Final

import numpy as np

from mapgen.analyze.output import FLOAT_PLACES
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim.explosive_use import DEFAULT_LAUNCHER_RANGE
from mapgen.sim.explosives import LAND_HEIGHT, START_FORWARD, launch_pitch
from mapgen.sim.grenadeenv import (
    ENTITIES,
    GRAVITIES,
    OPEN,
    OVER,
    Episode,
    landing_time,
    scripted_policy,
    throw_speeds,
)
from mapgen.sim.intent import LAUNCHER_ROUNDS, Intent
from mapgen.sim.launcher_flight import acts_as, flight_times, round_values, travelled
from mapgen.sim.launchers import load_table
from mapgen.sim.policy import CarriedGun, Vec3
from mapgen.sim.theater_reads import load_items
from mapgen.sim.thrown import kinds

# The kinds of `mapgen.sim.explosive_use` that a puppet throws, and their names in `grenadeenv.ENTITIES`.
THROWN: Final[dict[str, str]] = {
    "frag": "frag",
    "smoke": "smoke",
    "flash": "flash",
    "fire": "molotov",
    "incendiary": "incendiary",
    # A charge (C4 or IED) lies where it was thrown until `Intent.detonate` sets it off.
    "c4": "c4",
}
# The ordnance choices 1 to 8 of a model of the simulator's core, in the order of its numbers. A request gives the
# stock of each in this order (`BodyState.ordnance`).
ORDNANCE: Final = ("frag", "smoke", "flash", "incendiary", "c4", *LAUNCHER_ROUNDS)
# The kind that is fired and not thrown: the round of a launcher, at the middle of the area. Each launcher has its row
# in the launcher table (`mapgen.sim.launchers`), and its round flies as in the simulator (`launcher_flight.travelled`).
LAUNCHER: Final = "launcher"
# The plugin checks the flight up to this far before the middle of the area, which lies on the floor (units).
FLOOR_MARGIN: Final = 32.0
# What the plugin says of a puppet's throw: the grenade comes out, or the pin is out.
DRAWING, ARMED = "drawing", "armed"
THROW_STATES: Final = (DRAWING, ARMED)
# The plugin starts a throw with the first answer that orders it. An order it has not started after this long (game
# seconds) is one it refused.
REFUSED_AFTER: Final = 1.0


@dataclass(frozen=True)
class ThrowArc:
    """One way to throw: the view's yaw and pitch (degrees, up is positive), the cook and the flight (seconds)."""

    yaw: float
    pitch: float
    cook: float
    flight: float


@dataclass(frozen=True)
class WireThrow:
    """A throw as the plugin reads it: `arcs` in the order in which it tries them."""

    kind: str
    arcs: tuple[ThrowArc, ...]
    speed: float
    gravity: float = 0.0
    weapon: str | None = None  # the class name of the launcher to fire, for the kind `LAUNCHER` alone
    # An order of a model of the simulator's core: the puppet walks on, and the plugin looks for no wall in the way.
    along_view: bool = False
    # One of `LAUNCHER_ROUNDS` in place of `weapon`: the plugin picks the launcher. Only along a view, where it looks
    # along no flight and `speed` is 0.
    round: str | None = None
    # For a grenade alone. True: the puppet keeps the pin out while each answer says so. False: it lets go of a held
    # one and starts no throw. None: the order says nothing of it, and the arc's cook decides.
    hold: bool | None = None
    underhand: bool = False  # the bipod key's throw, fixed from the start of the throw; only along a view

    def to_dict(self) -> dict[str, object]:
        return {
            **({} if self.weapon is None else {"weapon": self.weapon}),
            **({} if self.round is None else {"round": self.round}),
            "arcs": [{"cook": a.cook, "flight": a.flight, "pitch": a.pitch, "yaw": a.yaw} for a in self.arcs],
            "gravity": self.gravity,
            "kind": self.kind,
            "speed": self.speed,
            **({"along_view": True} if self.along_view else {}),
            **({} if self.hold is None else {"hold": self.hold}),
            **({"underhand": True} if self.underhand else {}),
        }


@cache
def throwables() -> Mapping[str, tuple[str, ...]]:
    """The classnames of the theater's weapons of each kind of `THROWN`. The theater gives a weapon its kind
    (`mapgen.sim.thrown.kind_of`), so a new grenade needs no change of the plugin."""
    return {kind: tuple(name for name, of in kinds().items() if of == kind) for kind in THROWN}


@cache
def charges() -> tuple[str, ...]:
    """The classnames that the theater's charges have out of the hand."""
    weapons = load_items()["weapons"]
    return tuple(sorted({weapons[name]["entity"] for name in throwables()["c4"]}))


@cache
def launcher_rounds() -> Mapping[str, tuple[str, ...]]:
    """The classnames of the launchers that fire a rocket and of those that fire smoke, from what the launcher table
    says of each round. The plugin counts every other launcher as a 40 mm one with a round that blows up or burns."""
    rows = load_table().values()
    return {
        "rockets": tuple(sorted({row["weapon"] for row in rows if row["entity_class"] == "rocket"})),
        "smoke_launchers": tuple(sorted({row["weapon"] for row in rows if acts_as(row) == "smoke"})),
    }


def launcher_to_fire(guns: Sequence[CarriedGun] | None) -> str | None:
    """The launcher that a player with `guns` fires next, or None. As in the simulator (`launcher_in_use`), the rounds
    of a launcher of its own go before those of one under a barrel. An empty one with a spare round reloads first."""
    known = {row["weapon"] for row in load_table().values()}
    held = [g for g in guns or () if g.weapon in known and g.loaded]
    return min(held, key=lambda g: g.under_barrel).weapon if held else None


def wire_throw(kind: str, position: Vec3, target: Vec3, guns: Sequence[CarriedGun] | None = None) -> WireThrow | None:
    """The throw of `kind` by a puppet that stands at `position` at the area whose centre is `target`; None when no
    throw carries that far or the kind is not thrown. `guns` is what the puppet holds: its launcher is among them."""
    if kind == LAUNCHER:
        weapon = launcher_to_fire(guns)
        return None if weapon is None else _shot(weapon, position, target)
    if kind not in THROWN:
        return None
    index = list(ENTITIES).index(THROWN[kind])
    eye = np.asarray(position, np.float64) + np.array([0.0, 0.0, EYE_HEIGHT])
    way = np.asarray(target, np.float64) + np.array([0.0, 0.0, LAND_HEIGHT]) - eye
    distance, gravity = float(np.hypot(way[0], way[1])), GRAVITIES[index]
    both = np.array([OPEN, OVER])
    episode = Episode(
        grenade=np.full(2, index),
        geometry=both,
        map_id=np.zeros(2, np.int64),
        origin=np.tile(eye, (2, 1)),
        target=np.tile(eye + way, (2, 1)),
        bearing=np.full(2, math.atan2(way[1], way[0])),
        distance=np.full(2, distance),
        rise=np.full(2, way[2]),
        prone=np.zeros(2, np.bool_),
        velocity=np.zeros((2, 3)),
    )
    action = scripted_policy(episode, 0)
    speed = float(throw_speeds(index, False))
    flight = landing_time(episode, action)
    arcs = tuple(
        ThrowArc(
            yaw=round(math.degrees(float(episode.bearing[i] + action.yaw[i])), FLOAT_PLACES),
            pitch=round(math.degrees(float(action.pitch[i])), FLOAT_PLACES),
            cook=round(float(action.cook[i]), FLOAT_PLACES),
            flight=round(float(flight[i]), FLOAT_PLACES),
        )
        for i in range(2)
        if np.isfinite(launch_pitch(max(distance, 1.0), way[2], speed, gravity, bool(both[i] == OVER)))
    )
    return WireThrow(kind, arcs, speed=speed, gravity=gravity) if arcs else None


def _shot(weapon: str, position: Vec3, target: Vec3) -> WireThrow | None:
    """The shot of the launcher `weapon`: the lowest line whose round, with its own drop, drag and thrust, comes down on
    the middle of the area."""
    entity = next(row["entity"] for _, row in sorted(load_table().items()) if row["weapon"] == weapon)
    v = round_values(entity)
    way = np.asarray(target, np.float64) - np.asarray(position, np.float64) - np.array([0.0, 0.0, EYE_HEIGHT])
    if np.linalg.norm(way) > DEFAULT_LAUNCHER_RANGE:
        return None
    times = np.concatenate([[0.0], np.asarray(flight_times(), np.float64)])
    along, _ = travelled(np, (v.start_speed, v.acceleration, v.top_speed, v.gravity, v.arm_delay, v.drag), times)
    # The line points above the target by the drop of the flight. It fits where the round has flown just that far.
    rise = way[2] + 0.5 * v.gravity * times**2
    short = np.hypot(np.hypot(way[0], way[1]), rise) - along
    if not (short <= 0.0).any():
        return None
    after = max(int(np.argmax(short <= 0.0)), 1)
    share = short[after - 1] / (short[after - 1] - short[after])
    flight = float(times[after - 1] + share * (times[after] - times[after - 1]))
    if flight <= 0.0:
        return None
    ahead, up = math.hypot(way[0], way[1]), float(way[2] + 0.5 * v.gravity * flight**2)
    length = math.hypot(ahead, up)
    # The plugin checks the flight at one speed: the mean one from where it starts to look.
    speed = max(length - START_FORWARD, 1.0) / flight
    line = ThrowArc(
        yaw=round(math.degrees(math.atan2(way[1], way[0])), FLOAT_PLACES),
        pitch=round(math.degrees(math.atan2(up, ahead)), FLOAT_PLACES),
        cook=0.0,
        flight=round(max(flight - FLOOR_MARGIN / speed, 0.0), FLOAT_PLACES),
    )
    return WireThrow(LAUNCHER, (line,), speed=round(speed, FLOAT_PLACES), gravity=v.gravity, weapon=weapon)


def view_throw(kind: str, view: Vec3, *, hold: bool | None = None, underhand: bool = False) -> WireThrow:
    """The throw of `kind` along `view`, the yaw and the pitch (up) in degrees. A charge leaves the hand at its
    own speed. For one of `LAUNCHER_ROUNDS` it is the shot of a launcher along
    `view`. `hold` and `underhand` are those of `WireThrow`, for a grenade alone."""
    arc = ThrowArc(round(view[0], FLOAT_PLACES), round(view[1], FLOAT_PLACES), 0.0, 0.0)
    if kind in LAUNCHER_ROUNDS:
        return WireThrow(LAUNCHER, (arc,), 0.0, along_view=True, round=kind)
    index = list(ENTITIES).index(THROWN[kind])
    speed, gravity = float(throw_speeds(index, False)), GRAVITIES[index]
    return WireThrow(kind, (arc,), speed, gravity, along_view=True, hold=hold, underhand=underhand)


@dataclass(frozen=True)
class HandIntent(Intent):
    """The order of a grenade that a model of core has in the hand (`Intent.throw_view`): hold it or let go."""

    throw_hold: bool = True
    underhand: bool = False


@dataclass
class _Open:
    kind: str
    area: int
    since: float
    started: bool = False


class ThrowOrders:
    """The open throw of each puppet of a round. An order counts once, when it appears or changes, as level 0's press
    does in the simulator. An order with a view counts for as long as it stands, as in core: it goes out with each
    answer while the puppet has no throw, and the plugin starts it when it can."""

    def __init__(self) -> None:
        self._open: dict[int, _Open] = {}
        self._last: dict[int, tuple[str, int]] = {}

    def step(
        self,
        player: int,
        intent: Intent,
        state: str | None,
        *,
        time: float,
        position: Vec3,
        center: Callable[[int], Vec3],
        guns: Sequence[CarriedGun] | None = None,
    ) -> WireThrow | None:
        """The throw to send to `player` now; `state` is what the plugin says of its throw, None for no throw. `guns` is
        what the player holds (`Observation.guns`)."""
        if isinstance(intent, HandIntent) and intent.throw_kind is not None and intent.throw_view is not None:
            # Each answer says whether to hold, also while the throw runs.
            return view_throw(intent.throw_kind, intent.throw_view, hold=intent.throw_hold, underhand=intent.underhand)
        kind, area = intent.throw_kind, intent.throw_area
        order = None if kind is None or area is None else (kind, area)
        before = self._last.get(player)
        if order is None:
            self._last.pop(player, None)
        else:
            self._last[player] = order
        running = self._open.get(player)
        if running is not None:
            if state == DRAWING:
                running.started = True
            elif state == ARMED or running.started or time - running.since > REFUSED_AFTER:
                running = None
                del self._open[player]
        if running is None and order is not None and order != before and state is None:
            running = self._open[player] = _Open(*order, since=time)
        if running is not None:
            return wire_throw(running.kind, position, center(running.area), guns)
        if kind is None or intent.throw_view is None or state is not None:
            return None
        # A launcher along a view is ordered by its round, and a bundle is not thrown.
        if kind not in THROWN and kind not in LAUNCHER_ROUNDS:
            return None
        return view_throw(kind, intent.throw_view)
