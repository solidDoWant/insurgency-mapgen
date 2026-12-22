"""The throws of the puppets: the brain gives the arc of the simulator's thrower, the plugin carries it out.

An intent orders a throw as a kind and a nav area (`Intent.throw_kind`, `throw_area`). The plugin has no nav mesh, so
the brain turns the order into view angles with the simulator's own rule (`mapgen.sim.grenadeenv.scripted_policy`,
which also makes the landing table): the low arc and the high arc from the standing eye to the point just above the
area's centre, each with its cook. The simulator throws the low arc when nothing is in its way, else the high arc, else
not at all. The plugin does the same, with traces in the running game instead of the collision mesh.

The puppet stands still from the order to the release, as the thrower of the landing table does. It is still a step away
from where it will stand when the order comes, and it needs time to draw the grenade. So the brain keeps the order open
and sends new arcs with every answer until the plugin says that the pin is out (`ARMED`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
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
from mapgen.sim.intent import Intent
from mapgen.sim.launcher_flight import round_values
from mapgen.sim.policy import Vec3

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
# The kind that is fired and not thrown: a rocket, which flies straight at the middle of the area (`launcher_flight`).
LAUNCHER: Final = "launcher"
# The start speed of the rocket (`rocket_rpg7`). The plugin checks the line with it; the rocket speeds up on its way.
ROCKET_SPEED: Final = round_values("rocket_rpg7").start_speed
# The plugin checks the line up to this far before the middle of the area, which lies on the floor (units).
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

    def to_dict(self) -> dict[str, object]:
        return {
            "arcs": [{"cook": a.cook, "flight": a.flight, "pitch": a.pitch, "yaw": a.yaw} for a in self.arcs],
            "gravity": self.gravity,
            "kind": self.kind,
            "speed": self.speed,
        }


def wire_throw(kind: str, position: Vec3, target: Vec3) -> WireThrow | None:
    """The throw of `kind` by a puppet that stands at `position` at the area whose centre is `target`; None when no
    throw carries that far or the kind is not thrown."""
    if kind == LAUNCHER:
        return _rocket(position, target)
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


def _rocket(position: Vec3, target: Vec3) -> WireThrow | None:
    way = np.asarray(target, np.float64) - np.asarray(position, np.float64) - np.array([0.0, 0.0, EYE_HEIGHT])
    distance = float(np.linalg.norm(way))
    if distance > DEFAULT_LAUNCHER_RANGE:
        return None
    line = ThrowArc(
        yaw=round(math.degrees(math.atan2(way[1], way[0])), FLOAT_PLACES),
        pitch=round(math.degrees(math.atan2(way[2], np.hypot(way[0], way[1]))), FLOAT_PLACES),
        cook=0.0,
        flight=round(max(distance - FLOOR_MARGIN - START_FORWARD, 0.0) / ROCKET_SPEED, FLOAT_PLACES),
    )
    return WireThrow(LAUNCHER, (line,), speed=ROCKET_SPEED)


@dataclass
class _Open:
    kind: str
    area: int
    since: float
    started: bool = False


class ThrowOrders:
    """The open throw of each puppet of a round. An order counts once, when it appears or changes, as level 0's press
    does in the simulator."""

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
    ) -> WireThrow | None:
        """The throw to send to `player` now; `state` is what the plugin says of its throw, None for no throw."""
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
        return None if running is None else wire_throw(running.kind, position, center(running.area))
