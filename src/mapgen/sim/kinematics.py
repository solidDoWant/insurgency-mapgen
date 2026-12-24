"""Level 0 in the simulator: one bot's intents turned into kinematic steps.

`Motor.step` moves a bot and turns its view for a time step. Movement is a straight walk at the speed
the game allows (`mapgen.sim.limits`), or a primitive:

- `pie_corner`: an arc of radius `CORNER_RADIUS` around the corner, swept through `PIE_SWEEP` degrees.
- `peek`: `PEEK_OFFSET` units sideways, `PEEK_HOLD` seconds in the open, then back.
- `strafe_shoot`: sidesteps that change direction every `STRAFE_PERIOD` seconds, firing.

Aim is smooth and follows the bot's level-0 knobs (`mapgen.sim.settings.Level0Knobs`). A new aim target
is not looked at until `reaction_time` seconds after it appeared. The view then turns at most the smaller
of `turn_rate` and the theater's turn limit for the bot's state (`mapgen.sim.turning`) toward where the target was
`tracking_lag` seconds ago, plus a random error with the standard deviation `aim_spread_at` (from `aim_spread` and the
distance) that is drawn for each new target and again after a while (`aim_corrected`). An agent that comes back into
view within `KNOWN_SECONDS` is no new target. The lagged point comes from the
last `TRACK_HISTORY` positions of the target, interpolated in time; before the target has been held that long, the
oldest position is used. The bot fires only with the view within `FIRE_CONE` degrees of the
target's true position.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mapgen.sim import turning
from mapgen.sim.intent import PEEK, PIE_CORNER, STRAFE_SHOOT, Intent, Primitive
from mapgen.sim.limits import (
    KNOWN_SECONDS,
    RUN_SPEED,
    SPRINT_ABOVE,
    aim_corrected,
    aim_draw,
    aim_pitch_at,
    aim_spread_at,
    limit_speed,
)
from mapgen.sim.lookat import look_at
from mapgen.sim.motorconstants import (
    CORNER_RADIUS,
    FIRE_CONE,
    LOOK_AHEAD_MIN,
    PEEK_HOLD,
    PEEK_OFFSET,
    PIE_SWEEP,
    STRAFE_PERIOD,
    STRAFE_SPEED_FACTOR,
    TRACK_HISTORY,
)
from mapgen.sim.policy import Vec3
from mapgen.sim.settings import DEFAULT_KNOBS, Level0Knobs

# Times are compared with this slack, so a sample exactly at the lagged time counts as reached.
_TIME_SLACK = 1e-6


@dataclass(frozen=True)
class Pose:
    """Where a bot is and where it looks (yaw and pitch in degrees)."""

    position: Vec3
    yaw: float
    pitch: float


def lagged_point(samples: Sequence[tuple[float, Vec3]], when: float) -> Vec3:
    """The position at time `when` from `(time, position)` samples, newest first.

    It interpolates between the two samples around `when`; the newest sample if `when` is not before it,
    and the oldest if `when` is before every sample.
    """
    for i, (t, p) in enumerate(samples):
        if t <= when + _TIME_SLACK:
            if i == 0:
                return p
            t_new, p_new = samples[i - 1]
            w = (when - t) / (t_new - t)
            return (p[0] + (p_new[0] - p[0]) * w, p[1] + (p_new[1] - p[1]) * w, p[2] + (p_new[2] - p[2]) * w)
    return samples[-1][1]


def _wrap(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def _toward(a: Vec3, b: Vec3, distance: float) -> Vec3:
    """The point `distance` from `a` toward `b`, or `b` if it is closer."""
    d = math.dist(a, b)
    if d <= distance or d == 0.0:
        return b
    f = distance / d
    return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f)


def _turn_state(intent: Intent, before: Vec3, after: Vec3, dt: float) -> str:
    """The state whose theater turn limit applies to a step from `before` to `after`: crouching, sprinting (a
    standing step above the run speed) or standing."""
    if intent.crouch:
        return "crouch"
    step = math.hypot(after[0] - before[0], after[1] - before[1])
    return "sprint" if step > SPRINT_ABOVE * dt else "stand"


class Motor:
    """Level 0 for one bot. Its random draws come from `rng`, which is the bot's own seeded generator, and
    its reaction and aim follow its own `knobs`."""

    def __init__(self, pose: Pose, rng: np.random.Generator, knobs: Level0Knobs = DEFAULT_KNOBS) -> None:
        self.pose = pose
        self.rng = rng
        self.knobs = knobs
        self._track: deque[tuple[float, Vec3]] = deque(maxlen=TRACK_HISTORY)
        self._aim_key: object = None
        self._aim_since = 0.0
        self._error = (0.0, 0.0)
        # The agent it last aimed at: its key, when it began to, when it last did, and the error it had then.
        self._known: tuple[tuple[str, Any], float, float, tuple[float, float]] | None = None
        self._primitive: Primitive | None = None
        self._primitive_since = 0.0
        self._origin: Vec3 = pose.position
        self.fired = False

    def _aim_target(self, intent: Intent, agents: dict[int, Vec3]) -> tuple[tuple[str, Any] | None, Vec3 | None]:
        p = intent.primitive
        if intent.aim_at is not None and intent.aim_at in agents:
            return ("agent", intent.aim_at), agents[intent.aim_at]
        if intent.aim_point is not None:
            return ("point", intent.aim_point), intent.aim_point
        if p is not None and p.kind in (PEEK, STRAFE_SHOOT):
            return ("point", p.point), p.point
        return None, None

    def _drawn_error(self, distance: float | None) -> tuple[float, float]:
        """A new aim error in degrees of yaw and pitch, for a target `distance` units away (None for no target)."""
        yaw_spread = pitch_spread = self.knobs.aim_spread
        if distance is not None:
            yaw_spread, pitch_spread = aim_spread_at(yaw_spread, distance), aim_pitch_at(pitch_spread, distance)
        return aim_draw(self.rng, yaw_spread), aim_draw(self.rng, pitch_spread)

    def _turn(self, intent: Intent, agents: dict[int, Vec3], now: float, dt: float, pos: Vec3) -> bool:
        """Turn the view for the step that moves the bot to `pos`; True if it is on the target."""
        knobs = self.knobs
        key, target = self._aim_target(intent, agents)
        known = self._known
        if known is not None and (known[0][1] not in agents or now - known[2] > KNOWN_SECONDS + 1e-9):
            known = self._known = None
        if key != self._aim_key:
            self._aim_key = key
            self._track.clear()
            if known is not None and target is not None and key == known[0]:
                # It lost this agent from view and knows it still: no new target.
                self._aim_since, self._error = known[1], known[3]
                if aim_corrected(self.rng, now - known[2], math.dist(pos, target)):
                    self._error = self._drawn_error(math.dist(pos, target))
            else:
                self._aim_since = now
                self._error = self._drawn_error(None if target is None else math.dist(pos, target))
        elif target is not None and aim_corrected(self.rng, dt, math.dist(pos, target)):
            self._error = self._drawn_error(math.dist(pos, target))
        if target is not None:
            self._track.appendleft((now, target))
        if key is not None and key[0] == "agent":
            self._known = (key, self._aim_since, now, self._error)
        if target is None or now < self._aim_since + knobs.reaction_time - 1e-9:
            return False
        yaw, pitch = look_at(pos, lagged_point(self._track, now - knobs.tracking_lag))
        yaw, pitch = yaw + self._error[0], pitch + self._error[1]
        state = _turn_state(intent, self.pose.position, pos, dt)
        theater = turning.turn_limit(state)
        yaw_limit = min(knobs.turn_rate, theater.yaw) * dt
        pitch_limit = min(knobs.turn_rate, theater.pitch) * dt
        dyaw = max(-yaw_limit, min(yaw_limit, _wrap(yaw - self.pose.yaw)))
        dpitch = max(-pitch_limit, min(pitch_limit, pitch - self.pose.pitch))
        self.pose = Pose(pos, self.pose.yaw + dyaw, self.pose.pitch + dpitch)
        true_yaw, true_pitch = look_at(pos, target)
        return abs(_wrap(true_yaw - self.pose.yaw)) <= FIRE_CONE and abs(true_pitch - self.pose.pitch) <= FIRE_CONE

    def _look_along(self, intent: Intent, new: Vec3, areas: dict[int, Vec3], dt: float) -> None:
        """Turn the view of a bot that walks with nothing to aim at along its way."""
        goal = intent.move_point
        if goal is None and intent.move_to is not None:
            goal = areas.get(intent.move_to)
        if goal is None or limit_speed(intent.speed, intent.crouch) <= 0.0:
            return
        way, slope = look_at(new, goal)
        if math.dist(new, goal) <= LOOK_AHEAD_MIN:
            if new == self.pose.position:
                return
            way, slope = self.pose.yaw, 0.0
        theater = turning.turn_limit(_turn_state(intent, self.pose.position, new, dt))
        yaw_limit = min(self.knobs.turn_rate, theater.yaw) * dt
        pitch_limit = min(self.knobs.turn_rate, theater.pitch) * dt
        dyaw = max(-yaw_limit, min(yaw_limit, _wrap(way - self.pose.yaw)))
        dpitch = max(-pitch_limit, min(pitch_limit, slope - self.pose.pitch))
        self.pose = Pose(self.pose.position, self.pose.yaw + dyaw, self.pose.pitch + dpitch)

    def _walk(self, intent: Intent, areas: dict[int, Vec3], dt: float) -> Vec3:
        pos = self.pose.position
        goal = intent.move_point
        if goal is None and intent.move_to is not None:
            goal = areas.get(intent.move_to)
        if goal is None:
            return pos
        return _toward(pos, goal, limit_speed(intent.speed, intent.crouch) * dt)

    def _primitive_position(self, p: Primitive, intent: Intent, now: float, dt: float) -> Vec3:
        speed = min(limit_speed(intent.speed, intent.crouch), RUN_SPEED)  # a primitive never sprints
        t = now - self._primitive_since
        ox, oy, oz = self._origin
        if p.kind == PIE_CORNER:
            cx, cy = p.point[0], p.point[1]
            start = math.atan2(oy - cy, ox - cx)
            sweep = math.radians(PIE_SWEEP) * p.side
            angle = start + max(-1.0, min(1.0, speed * t / (CORNER_RADIUS * abs(sweep)))) * sweep
            return (cx + CORNER_RADIUS * math.cos(angle), cy + CORNER_RADIUS * math.sin(angle), oz)
        yaw, _ = look_at(self._origin, p.point)
        right = (math.sin(math.radians(yaw)), -math.cos(math.radians(yaw)))
        if p.kind == PEEK:
            out = PEEK_OFFSET / max(speed, 1e-9)
            if t < out:
                offset = speed * t
            elif t < out + PEEK_HOLD:
                offset = PEEK_OFFSET
            else:
                offset = max(0.0, PEEK_OFFSET - speed * (t - out - PEEK_HOLD))
            offset *= p.side
        else:  # strafe_shoot
            width = speed * STRAFE_SPEED_FACTOR * STRAFE_PERIOD
            phase = (t / STRAFE_PERIOD) % 2.0
            offset = p.side * width * (phase if phase <= 1.0 else 2.0 - phase)
        return (ox + right[0] * offset, oy + right[1] * offset, oz)

    def step(self, intent: Intent, now: float, dt: float, agents: dict[int, Vec3], areas: dict[int, Vec3]) -> Pose:
        """Move and turn for the step that ends at `now + dt`; `agents` and `areas` give positions by id."""
        pos = self.pose.position
        if intent.primitive != self._primitive:
            self._primitive = intent.primitive
            self._primitive_since = now
            self._origin = pos
        if intent.primitive is not None:
            new = self._primitive_position(intent.primitive, intent, now + dt, dt)
            cap = min(limit_speed(intent.speed, intent.crouch), RUN_SPEED) * dt
            new = _toward(pos, new, cap)
        else:
            new = self._walk(intent, areas, dt)
        on_target = self._turn(intent, agents, now, dt, new)
        if intent.primitive is not None and intent.primitive.kind == PIE_CORNER and self._aim_key is None:
            yaw = look_at(pos, new)[0] if new != pos else self.pose.yaw
            self.pose = Pose(new, yaw, self.pose.pitch)
        elif intent.primitive is None and self._aim_key is None:
            self._look_along(intent, new, areas, dt)
        self.pose = Pose(new, self.pose.yaw, self.pose.pitch)
        self.fired = intent.fire and on_target
        return self.pose


__all__ = ["Motor", "Pose", "lagged_point"]
