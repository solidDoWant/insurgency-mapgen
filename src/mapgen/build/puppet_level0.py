"""Level 0 of the puppets, as the `mapgen_puppet` plugin runs it every tick.

The brain decides at 10 Hz and sends an intent (`mapgen.sim.intent`); the plugin holds the latest intent
and turns it into a user command in every tick of `OnPlayerRunCmd` (64 per game second). This module is
the Python form of the plugin's per-tick aim, so its rules can be tested; the plugin source carries the
same constants. It follows the shared aim model of `mapgen.sim.kinematics`:

- A new aim target is not turned to until `MIN_REACTION` seconds after the plugin first holds it.
- The view then turns at most `TURN_RATE` degrees per second toward the target plus the aim error.
- The aim error is drawn by the brain once per new target (`AimErrors`), so the plugin needs no random
  source of its own and a recorded stream replays the same errors.
- The puppet fires only at an enemy it sees (`fire_allowed`); the brain drops any other fire.
- Every player id on the wire is the engine's userid: the observation lists a seen player under its
  userid, Insurgents as enemies and Security as allies (`contacts`), and the plugin finds the player an
  aim names by that userid (`aim_player`) and turns to its eyes (`view_angles`).
- The wished move goes into the user command in the frame of the view the same command carries
  (`view_frame_move`).
- A puppet whose wished move does not move it is stuck and steps aside with a jump (`StuckGuard`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from mapgen.sim.intent import PEEK, STRAFE_SHOOT, Intent
from mapgen.sim.limits import AIM_ERROR_DEG, MIN_REACTION, TURN_RATE
from mapgen.sim.policy import Contact, Observation, Vec3

# A wished move whose read speed stays below this many units per second for STUCK_SECONDS is stuck.
STUCK_SPEED = 20.0
STUCK_SECONDS = 1.0
# How long a stuck puppet steps aside before it walks its wished move again.
RECOVER_SECONDS = 0.5

AimKey = tuple[str, object] | None

# The engine's team numbers; the puppets play Security.
SECURITY_TEAM = 2
INSURGENT_TEAM = 3


def aim_key(intent: Intent) -> AimKey:
    """What the intent aims at, as the plugin compares it from one intent to the next.

    An agent first, then a point, then the point of a peek or a strafe-shoot; None aims nowhere.
    """
    if intent.aim_at is not None:
        return ("agent", intent.aim_at)
    if intent.aim_point is not None:
        return ("point", intent.aim_point)
    p = intent.primitive
    if p is not None and p.kind in (PEEK, STRAFE_SHOOT):
        return ("point", p.point)
    return None


def wrap(angle: float) -> float:
    """The angle in degrees in [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def turn_toward(current: float, wanted: float, step: float) -> float:
    """`current` turned toward `wanted` by at most `step` degrees, the short way round."""
    delta = max(-step, min(step, wrap(wanted - current)))
    return current + delta


class AimErrors:
    """The brain's aim errors: one (yaw, pitch) draw in degrees per player for each new aim target."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._held: dict[int, tuple[AimKey, tuple[float, float]]] = {}

    def error(self, player: int, intent: Intent) -> tuple[float, float]:
        key = aim_key(intent)
        held = self._held.get(player)
        if held is not None and held[0] == key:
            return held[1]
        error = (0.0, 0.0)
        if key is not None:
            error = (float(self._rng.normal(0.0, AIM_ERROR_DEG)), float(self._rng.normal(0.0, AIM_ERROR_DEG)))
        self._held[player] = (key, error)
        return error


@dataclass
class TickAim:
    """One puppet's view between intents: `tick` runs once per game tick, as `OnPlayerRunCmd` does."""

    yaw: float = 0.0
    pitch: float = 0.0
    _key: AimKey = None
    _since: float = 0.0

    def tick(
        self, key: AimKey, wanted: tuple[float, float] | None, error: tuple[float, float], now: float, dt: float
    ) -> tuple[float, float]:
        """Turn for the tick at `now`; `wanted` is the (yaw, pitch) to the target, or None when it is gone."""
        if key != self._key:
            self._key = key
            self._since = now
        if wanted is not None and now >= self._since + MIN_REACTION - 1e-9:
            step = TURN_RATE * dt
            self.yaw = wrap(turn_toward(self.yaw, wanted[0] + error[0], step))
            self.pitch = turn_toward(self.pitch, wanted[1] + error[1], step)
        return self.yaw, self.pitch


def view_frame_move(dx: float, dy: float, yaw: float) -> tuple[float, float]:
    """A wished move on the map plane (`dx`, `dy`) as the user command's (forward, side) in the view's frame.

    `yaw` is the view's yaw in degrees, the one the same user command carries. Forward is along the
    yaw; side is positive to the right, as the game's `sidemove` is.
    """
    rad = math.radians(yaw)
    ahead = dx * math.cos(rad) + dy * math.sin(rad)
    side = dx * math.sin(rad) - dy * math.cos(rad)
    return ahead, side


@dataclass(frozen=True)
class EnginePlayer:
    """One player as the plugin reads it: its client index, its userid, its team and where it stands."""

    client: int
    userid: int
    team: int
    origin: Vec3
    eye: Vec3


def contacts(puppet: EnginePlayer, seen: Iterable[EnginePlayer]) -> tuple[tuple[Contact, ...], tuple[Contact, ...]]:
    """The (enemies, allies) of a puppet's observation from the living players it sees, as `AddContacts` builds them."""
    enemies: list[Contact] = []
    allies: list[Contact] = []
    for other in seen:
        if other.client == puppet.client or other.team not in (SECURITY_TEAM, INSURGENT_TEAM):
            continue
        contact = Contact(other.userid, other.origin)
        (allies if other.team == SECURITY_TEAM else enemies).append(contact)
    return tuple(enemies), tuple(allies)


def aim_player(userid: int, players: Iterable[EnginePlayer]) -> EnginePlayer | None:
    """The player an aim at agent `userid` turns to, as `GetClientOfUserId` finds it."""
    return next((p for p in players if p.userid == userid), None)


def view_angles(eye: Vec3, target: Vec3) -> tuple[float, float]:
    """The view (pitch, yaw) in degrees from `eye` to `target`, as `GetVectorAngles` gives it (pitch grows downward)."""
    dx, dy, dz = (t - e for t, e in zip(target, eye, strict=True))
    return -math.degrees(math.atan2(dz, math.hypot(dx, dy))), math.degrees(math.atan2(dy, dx))


def fire_allowed(aim_at: int | None, observation: Observation) -> bool:
    """Whether a puppet may fire: only at an enemy it sees. An observation lists only the players in sight."""
    return aim_at is not None and any(c.id == aim_at for c in observation.enemies)


@dataclass(frozen=True)
class Recovery:
    """A stuck puppet's way out: jump once at the start, then step aside to `side` (1 right, -1 left)."""

    jump: bool
    side: int


@dataclass
class StuckGuard:
    """Stuck detection and recovery for one puppet, one `tick` per user command.

    A puppet is stuck when its move input asks to walk but the speed the game read back after the
    last command stayed below `STUCK_SPEED` for `STUCK_SECONDS`. It then recovers for
    `RECOVER_SECONDS`: it jumps on the first tick and walks half aside, each time to the other side.
    """

    _blocked_since: float | None = None
    _recover_until: float = -math.inf
    _side: int = -1

    def tick(self, now: float, wished: float, read_speed: float) -> Recovery | None:
        """The recovery for this tick, or None; `wished` is the asked move speed, `read_speed` the horizontal one."""
        if now < self._recover_until:
            return Recovery(jump=False, side=self._side)
        if wished <= 0.0 or read_speed >= STUCK_SPEED:
            self._blocked_since = None
            return None
        if self._blocked_since is None:
            self._blocked_since = now
            return None
        if now - self._blocked_since < STUCK_SECONDS - 1e-9:
            return None
        self._blocked_since = None
        self._side = -self._side
        self._recover_until = now + RECOVER_SECONDS
        return Recovery(jump=True, side=self._side)


def recovery_direction(dx: float, dy: float, side: int) -> tuple[float, float]:
    """The unit move of a recovering puppet: half ahead, half to `side` of the wished move (`dx`, `dy`)."""
    rx, ry = dy * side, -dx * side
    x, y = dx + rx, dy + ry
    length = math.hypot(x, y)
    return (x / length, y / length) if length > 0.0 else (0.0, 0.0)


_INPUT = re.compile(
    r"mapgen_puppet input uid=(?P<uid>\d{1,10}) .*?\bvel=(?P<vx>-?[\d.]+),(?P<vy>-?[\d.]+),-?[\d.]+ "
    r".*?\bread_vel=(?P<rx>-?[\d.]+),(?P<ry>-?[\d.]+),-?[\d.]+ .*?\bt=(?P<t>-?[\d.]+)"
)


def stuck_from_input(lines: Iterable[str]) -> list[tuple[int, float]]:
    """The (user id, round time) of each recovery `StuckGuard` starts on the plugin's `input` lines.

    A line gives the move input and the read velocity of the same user command; a non-zero move
    input counts as a wished move. Lines of other kinds are skipped.
    """
    guards: dict[int, StuckGuard] = {}
    started: list[tuple[int, float]] = []
    for line in lines:
        m = _INPUT.search(line)
        if m is None:
            continue
        uid = int(m["uid"])
        wished = math.hypot(float(m["vx"]), float(m["vy"]))
        read = math.hypot(float(m["rx"]), float(m["ry"]))
        recovery = guards.setdefault(uid, StuckGuard()).tick(float(m["t"]), wished, read)
        if recovery is not None and recovery.jump:
            started.append((uid, float(m["t"])))
    return started


__all__ = [
    "AimErrors",
    "AimKey",
    "Recovery",
    "StuckGuard",
    "TickAim",
    "aim_key",
    "fire_allowed",
    "recovery_direction",
    "stuck_from_input",
    "turn_toward",
    "view_frame_move",
    "wrap",
]
