"""Level 0 of the puppets, as the `mapgen_puppet` plugin runs it every tick.

The brain decides at 10 Hz and sends an intent (`mapgen.sim.intent`); the plugin holds the latest intent
and turns it into a user command in every tick of `OnPlayerRunCmd` (64 per game second). This module is
the Python form of the plugin's per-tick aim, so its rules can be tested; the plugin source carries the
same constants. It follows the shared aim model of `mapgen.sim.kinematics`:

- The aim knobs (`AimKnobs`) set how human the aim is: the reaction time, the aim spread, the tracking
  lag and the turn rate. The build writes them into the plugin's settings and records them in the build
  summary. They have the names and units of the simulator's level-0 knobs.
- A new aim target, or one that comes back into sight, is not turned to until `reaction_time` seconds
  after the plugin first holds it in sight.
- The view aims at where the target was `tracking_lag` seconds ago (`TargetHistory`), so it trails a
  moving target as a person's aim does.
- Decision noise holds the aim back as the simulator's scripted aim is held back (`DecisionLag`): at each
  decision step the plugin draws 0 to `decision_noise` seconds in whole steps, never going back to an
  older decision, and the view aims at the target as it was that much earlier, on top of the tracking lag.
- The view then turns at most `turn_limits` degrees per second for the puppet's state (`turn_state`): the
  smaller of `turn_rate` and the theater's turn limit for the state (`mapgen.sim.turning`), as the
  simulator's motor turns. It turns so that the barrel, not the view, points at
  the target plus the aim error. Free aim and sway hold the barrel a few degrees off the view, and the
  bullets follow the barrel. The view aims at the target less an estimate of that offset, which each
  tick moves `OFFSET_GAIN` of the way toward the offset read from the game and never grows past
  `MAX_BARREL_OFFSET` (`TickAim`). The error is never integrated into the view, so a barrel that lags
  the view cannot wind the view up.
- The aim error is drawn by the brain for each new target and again after a while (`AimErrors`, standard deviation
  `aim_spread_at(aim_spread, distance)` on each axis, the same rule as the simulator's), for a
  command with an intent and for one without, so the plugin needs no random source
  of its own and a recorded stream replays the same errors.
- The puppet fires only at an enemy it sees (`fire_allowed`); the brain drops any other fire.
- The check that a bullet can reach the target traces the barrel with the aim error taken back out
  (`aimed_barrel`): a wall or a prop in front of the target holds the shot, but the drawn error makes the
  bullets miss instead of stopping every shot at a far target.
- It holds fire while a teammate stands in its line of fire (`line_of_fire_blocker`); a shotgun's spread needs
  the wider `SHOTGUN_LINE_OF_FIRE_RADIUS`. With the movement helpers (below) it also steps sideways out of the line
  (`sidestep`).
- The movement helpers are this step, the spacing and the stuck recovery. They are for scripted puppets, under one
  setting (`mapgen_puppet_movement_helpers`, the brain's `movement_helpers`). A bot that a model plays has none.
- A scripted puppet that walks close behind a teammate keeps `LATERAL_SPACING` to its side (`spaced_move_point`),
  so a file of puppets in a corridor does not stand in each other's line of fire.
- Every player id on the wire is the engine's userid: the observation lists a seen player under its
  userid, Insurgents as enemies and Security as allies (`contacts`), and the plugin finds the player an
  aim names by that userid (`aim_player`) and turns to its eyes (`view_angles`).
- The wished move goes into the user command in the frame of the view the same command carries
  (`view_frame_move`).
- A scripted puppet whose wished move does not move it is stuck and steps aside with a jump (`StuckGuard`).
"""

from __future__ import annotations

import functools
import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field

import numpy as np

from mapgen.sim import turning
from mapgen.sim.intent import PEEK, STRAFE_SHOOT, Intent
from mapgen.sim.limits import (
    AIM_ERROR_DEG,
    MIN_REACTION,
    SPRINT_ABOVE,
    TURN_RATE,
    aim_corrected,
    aim_draw,
    aim_pitch_at,
    aim_spread_at,
)
from mapgen.sim.motorconstants import FIRE_CONE
from mapgen.sim.policy import Contact, Observation, Vec3
from mapgen.sim.settings import DEFAULT_KNOBS

# A wished move whose read speed stays below this many units per second for STUCK_SECONDS is stuck.
STUCK_SPEED = 20.0
STUCK_SECONDS = 1.0
# How long a stuck puppet steps aside before it walks its wished move again.
RECOVER_SECONDS = 0.5

# The estimate of the barrel's offset from the view moves this share of the way toward the offset read
# in each tick, so a barrel that lags the view by a tick or two only nudges it.
OFFSET_GAIN = 0.25
# The free-aim deadzone holds the barrel at most this many degrees off the view on each axis.
MAX_BARREL_OFFSET = 10.0
# A barrel read further than this from the view on either axis is not free aim: the view is used as the
# barrel. A barrel further than this from the aimed point resets the estimate, as during a long turn.
BARREL_TRUST = 30.0
# The view pitch the engine allows, in degrees either way.
PITCH_LIMIT = 89.0

# The puppet fires only when the barrel, read in the same tick, points within `fire_cone` degrees of the
# target. The cone is the angle that half a body (TARGET_HALF_WIDTH units) covers at the range, so a
# far target needs a closer aim, but never wider than the simulator's FIRE_CONE and never narrower
# than MIN_FIRE_CONE, which sway alone can reach.
TARGET_HALF_WIDTH = 16.0
MIN_FIRE_CONE = 1.5

AimKey = tuple[str, object] | None

# A teammate whose body comes closer than this many units to the shot, from the eye to the target,
# blocks the shot. A body is about 32 units wide; the rest is room for the aim error.
LINE_OF_FIRE_RADIUS = 32.0
# The pellets of a shotgun spread wider, so its line of fire is wider. A gun counts as one by the pellets of the round
# that it fires, which the theater says, and never by its name: the server may have new ones.
SHOTGUN_LINE_OF_FIRE_RADIUS = 64.0
# A puppet that a teammate blocked holds fire until every teammate is this many units further from the
# shot than the radius, so a teammate at the edge of the radius does not let it fire every other tick.
LINE_OF_FIRE_RELEASE_MARGIN = 32.0
# How far a blocked puppet steps sideways, in units, before it tries the shot again.
SIDESTEP_DISTANCE = 64.0
# A puppet walking within SPACING_AHEAD units behind a teammate keeps LATERAL_SPACING units to its side.
LATERAL_SPACING = 64.0
SPACING_AHEAD = 256.0

# Seconds the view trails a moving target by, measured from human traces (`mapgen.sim.settings`).
TRACKING_LAG = DEFAULT_KNOBS.tracking_lag

# Seconds between the brain's decisions: the plugin's step, and the step of the simulator's decision noise.
DECISION_STEP = 0.1
# The states whose theater turn limit the plugin applies, in the simulator motor's names: the stances, a
# standing puppet that sprints, and a prone puppet that moves (crawls).
TURN_STATES = ("stand", "crouch", "prone", "sprint", "crawl")
# A standing puppet faster than this, in units per second, turns as a sprinting one: the simulator's motor
# counts a standing step above `SPRINT_ABOVE` (the run speed with room for rounding) as sprinting.
SPRINT_SPEED = round(SPRINT_ABOVE, 6)
# A prone puppet faster than this, in units per second, crawls. Not zero, so that the small speed the engine
# reports for a player lying still does not count as a crawl.
CRAWL_SPEED = 1.0


@dataclass(frozen=True)
class AimKnobs:
    """How human a puppet's aim is: the level-0 skill knobs, in the simulator's names and units.

    `reaction_time` is in seconds, `aim_spread` the angle of the sideways aim error in degrees, `tracking_lag` in
    seconds, `turn_rate` in degrees per game second and `decision_noise` in seconds. The defaults are the
    simulator's values (`mapgen.sim.limits`). The simulator's scripted rounds run with no decision noise, so its
    default is 0.
    """

    reaction_time: float = MIN_REACTION
    aim_spread: float = AIM_ERROR_DEG
    tracking_lag: float = TRACKING_LAG
    turn_rate: float = TURN_RATE
    decision_noise: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    def convar_lines(self) -> list[str]:
        """The plugin settings that apply the knobs the plugin runs and the theater's turn limits; the brain
        applies `aim_spread`."""
        return [
            f"mapgen_puppet_reaction_time {self.reaction_time!r}",
            f"mapgen_puppet_tracking_lag {self.tracking_lag!r}",
            f"mapgen_puppet_turn_rate {self.turn_rate!r}",
            f"mapgen_puppet_decision_noise {self.decision_noise!r}",
            *(f"mapgen_puppet_turn_limit_{state} {limit!r}" for state, limit in theater_turn_limits().items()),
            f"mapgen_puppet_sprint_speed {SPRINT_SPEED!r}",
        ]


def theater_turn_limits() -> dict[str, float]:
    """The theater's turn limit of each of `TURN_STATES`, in degrees per second (`mapgen.sim.turning`).

    The theater limits yaw and pitch alike; the smaller of the two is taken, so the plugin needs one value."""
    return dict(_theater_turn_limits())


@functools.cache
def _theater_turn_limits() -> tuple[tuple[str, float], ...]:
    # The brain asks for the limits at every tick, and the committed theater values do not change while it runs.
    limits = {state: turning.turn_limit(state) for state in TURN_STATES}
    return tuple((state, min(limit.yaw, limit.pitch)) for state, limit in limits.items())


def turn_limits(knobs: AimKnobs) -> dict[str, float]:
    """The most the view turns in each of `TURN_STATES`, in degrees per second: the smaller of the
    `turn_rate` knob and the theater's limit, as the simulator's motor (`mapgen.sim.jaxmotor.view_limit`)."""
    return {state: min(knobs.turn_rate, limit) for state, limit in theater_turn_limits().items()}


def turn_state(stance: str, speed: float, *, sprinting: bool = False) -> str:
    """The state of `TURN_STATES` whose turn limit applies to a puppet in `stance` (stand, crouch or prone)
    moving at `speed` units per second on the map plane: a prone puppet that moves crawls, and a standing one
    sprints when it holds sprint or moves faster than `SPRINT_SPEED`."""
    if stance == "prone":
        return "crawl" if speed > CRAWL_SPEED else "prone"
    if stance == "stand" and (sprinting or speed > SPRINT_SPEED):
        return "sprint"
    return stance


@dataclass
class DecisionLag:
    """How far decision noise holds a puppet's aim back, drawn at each decision step (`draw`).

    It follows the simulator's level-0 environment: each step draws a whole number of steps from 0 to
    `noise` / `DECISION_STEP`, and the held-back aim never goes back to an older decision than the one before,
    so the number of steps grows by one at most. The aim then trails the target by this many decision steps
    more than its tracking lag.
    """

    noise: float
    rng: np.random.Generator
    steps: int = 0

    def draw(self) -> float:
        """The seconds the aim is held back by for the next decision step."""
        most = math.floor(self.noise / DECISION_STEP + 1e-6)
        drawn = int(self.rng.integers(0, most + 1))
        self.steps = min(drawn, self.steps + 1)
        return self.steps * DECISION_STEP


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
    """The angle in degrees in (-180, 180]."""
    return -((180.0 - angle) % 360.0 - 180.0)


def turn_toward(current: float, wanted: float, step: float) -> float:
    """`current` turned toward `wanted` by at most `step` degrees, the short way round."""
    delta = max(-step, min(step, wrap(wanted - current)))
    return current + delta


class AimErrors:
    """The brain's aim errors: a (yaw, pitch) draw in degrees per player for each new aim target, and the next one
    at the same target after a while, as in the simulator (`mapgen.sim.limits.aim_corrected`).

    The yaw error has the scale `aim_spread_at(spread, distance)` and the pitch error `aim_pitch_at(spread,
    distance)`. Without the measured aim both are normal with that standard deviation: `spread` near the target,
    and the angle of the same offset at the target farther away. With it (the default) each is a
    Student-t draw (`mapgen.sim.limits.AIM_TAIL_DF`) with that scale, an angle plus an offset in units.
    """

    def __init__(self, seed: int, spread: float = AIM_ERROR_DEG) -> None:
        self._rng = np.random.default_rng(seed)
        self._spread = spread
        self._held: dict[int, tuple[AimKey, tuple[float, float], float | None]] = {}

    def error(
        self, player: int, intent: Intent, distance: float | None = None, now: float | None = None
    ) -> tuple[float, float]:
        """The error for the aim target of an intent, `distance` units away (None: as if near), at the time `now`."""
        return self.error_for(player, aim_key(intent), distance, now)

    def error_for(
        self, player: int, key: AimKey, distance: float | None = None, now: float | None = None
    ) -> tuple[float, float]:
        """The error for the aim target `key`; while the player keeps the target, the same as before until the player
        corrects it. Without `now` or `distance` it is never corrected.

        A new target draws with the scales `aim_spread_at(spread, distance)` (yaw) and `aim_pitch_at(spread,
        distance)` (pitch), as the simulator does; with no distance, `spread` on both axes.
        """
        held = self._held.get(player)
        if held is not None and held[0] == key:
            since = held[2]
            kept = now is None or since is None or key is None or distance is None or now <= since
            if kept or not aim_corrected(self._rng, now - since, distance):
                self._held[player] = (key, held[1], now)
                return held[1]
        error = (0.0, 0.0)
        if key is not None:
            yaw_spread = pitch_spread = self._spread
            if distance is not None:
                yaw_spread, pitch_spread = aim_spread_at(self._spread, distance), aim_pitch_at(self._spread, distance)
            error = (aim_draw(self._rng, yaw_spread), aim_draw(self._rng, pitch_spread))
        self._held[player] = (key, error, now)
        return error


@dataclass
class TargetHistory:
    """The recent positions of one player, as the plugin keeps them each game frame.

    `at(now, lag)` is the newest position recorded at or before `now - lag`, or the oldest one kept.
    `kept` positions are kept, enough for a lag of `kept` ticks.
    """

    kept: int = 64
    _samples: deque[tuple[float, Vec3]] = field(default_factory=deque)

    def record(self, now: float, position: Vec3) -> None:
        self._samples.append((now, position))
        while len(self._samples) > self.kept:
            self._samples.popleft()

    def at(self, now: float, lag: float) -> Vec3 | None:
        if not self._samples:
            return None
        found = self._samples[0][1]
        for time, position in self._samples:
            if time > now - lag + 1e-9:
                break
            found = position
        return found


@dataclass
class TickAim:
    """One puppet's view between intents: `tick` runs once per game tick, as `OnPlayerRunCmd` does.

    `offset_yaw` and `offset_pitch` are the estimate of the barrel less the view, in degrees.
    """

    yaw: float = 0.0
    pitch: float = 0.0
    offset_yaw: float = 0.0
    offset_pitch: float = 0.0
    knobs: AimKnobs = field(default_factory=AimKnobs)
    _key: AimKey = None
    _since: float = 0.0
    _unseen: bool = False

    def tick(
        self,
        key: AimKey,
        wanted: tuple[float, float] | None,
        error: tuple[float, float],
        now: float,
        dt: float,
        *,
        barrel: tuple[float, float] = (0.0, 0.0),
        state: str = "stand",
    ) -> tuple[float, float]:
        """Turn for the tick at `now`; `wanted` is the (yaw, pitch) to the target, or None when it is out of sight.

        An agent target out of sight starts the reaction time again: the view turns to it only
        `reaction_time` seconds after it is back in sight.

        `barrel` is the (yaw, pitch) of the barrel less that of the view, read before the turn. Pitch
        grows upward. `state` (one of `TURN_STATES`) picks the turn limit (`turn_limits`).
        """
        if key != self._key:
            self._key = key
            self._since = now
            self._unseen = False
            self.offset_yaw = 0.0
            self.offset_pitch = 0.0
        if wanted is None:
            # Only a player leaves sight; the plugin checks no sight to a point.
            self._unseen = key is not None and key[0] == "agent"
            return self.yaw, self.pitch
        if self._unseen:
            self._unseen = False
            self._since = now
        if now < self._since + self.knobs.reaction_time - 1e-9:
            return self.yaw, self.pitch
        step = turn_limits(self.knobs)[state] * dt
        read_yaw = wrap(barrel[0])
        read_pitch = wrap(barrel[1])
        if abs(read_yaw) > BARREL_TRUST or abs(read_pitch) > BARREL_TRUST:
            # Not free aim: the reading is not a barrel, so the view is the barrel.
            read_yaw = 0.0
            read_pitch = 0.0
        aimed_yaw = wanted[0] + error[0]
        aimed_pitch = wanted[1] + error[1]
        miss_yaw = wrap(aimed_yaw - self.yaw - read_yaw)
        miss_pitch = wrap(aimed_pitch - self.pitch - read_pitch)
        if abs(miss_yaw) > BARREL_TRUST or abs(miss_pitch) > BARREL_TRUST:
            self.offset_yaw = 0.0
            self.offset_pitch = 0.0
        else:
            self.offset_yaw = _clamp(
                self.offset_yaw + OFFSET_GAIN * (read_yaw - self.offset_yaw), -MAX_BARREL_OFFSET, MAX_BARREL_OFFSET
            )
            self.offset_pitch = _clamp(
                self.offset_pitch + OFFSET_GAIN * (read_pitch - self.offset_pitch),
                -MAX_BARREL_OFFSET,
                MAX_BARREL_OFFSET,
            )
        goal_yaw = aimed_yaw - self.offset_yaw
        goal_pitch = _clamp(aimed_pitch - self.offset_pitch, -PITCH_LIMIT, PITCH_LIMIT)
        self.yaw = wrap(self.yaw + _clamp(wrap(goal_yaw - self.yaw), -step, step))
        self.pitch = _clamp(self.pitch + _clamp(wrap(goal_pitch - self.pitch), -step, step), -PITCH_LIMIT, PITCH_LIMIT)
        return self.yaw, self.pitch


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def aimed_barrel(barrel: tuple[float, float], error: tuple[float, float]) -> tuple[float, float]:
    """The barrel (yaw, pitch up) with the aim `error` (yaw, pitch up) taken out, as the plugin's `AimedBulletPath`.

    The plugin fires only when a trace along this direction hits the target first. A trace along the
    barrel itself goes as wide of the target as the error puts it, so a puppet with an error larger than
    the target's size would never fire.
    """
    return wrap(barrel[0] - error[0]), barrel[1] - error[1]


def fire_cone(distance: float) -> float:
    """The largest angle in degrees between the barrel and a target `distance` units away that lets the puppet fire."""
    if distance <= 0.0:
        return FIRE_CONE
    size = math.degrees(math.atan2(TARGET_HALF_WIDTH, distance))
    return max(MIN_FIRE_CONE, min(FIRE_CONE, size))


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


def line_of_fire_radius(pellets: int, held: bool = False) -> float:
    """The line-of-fire radius of a gun whose round fires `pellets` pellets (1 for a bullet).

    `held` is whether a teammate blocked the puppet's last check: the radius then grows by
    `LINE_OF_FIRE_RELEASE_MARGIN` until no teammate blocks.
    """
    radius = SHOTGUN_LINE_OF_FIRE_RADIUS if pellets > 1 else LINE_OF_FIRE_RADIUS
    return radius + LINE_OF_FIRE_RELEASE_MARGIN if held else radius


@dataclass
class LineOfFireHold:
    """The per-tick line-of-fire check of one puppet, as the plugin's `CheckLineOfFire` keeps it.

    After a teammate blocks a shot, the puppet holds fire until no teammate comes within the radius
    plus `LINE_OF_FIRE_RELEASE_MARGIN` of the shot.
    """

    _held: bool = False

    def check(
        self,
        eye: Vec3,
        target: Vec3,
        allies: Iterable[Contact],
        pellets: int = 1,
        eyes: Mapping[int, Vec3] | None = None,
    ) -> Contact | None:
        """The teammate that blocks this tick's shot, or None when the puppet may fire."""
        blocker = line_of_fire_blocker(eye, target, allies, line_of_fire_radius(pellets, self._held), eyes)
        self._held = blocker is not None
        return blocker


def _segment_miss(point: np.ndarray, start: np.ndarray, line: np.ndarray, length2: float) -> float:
    """The distance from `point` to the segment from `start` along `line`, its ends included."""
    along = min(max(float((point - start) @ line) / length2, 0.0), 1.0)
    return float(np.linalg.norm(point - (start + along * line)))


def line_of_fire_blocker(
    eye: Vec3,
    target: Vec3,
    allies: Iterable[Contact],
    radius: float,
    eyes: Mapping[int, Vec3] | None = None,
) -> Contact | None:
    """The teammate nearest the shooter whose body comes within `radius` of the shot, or None.

    The shot is the segment from `eye` to `target`, its ends included: a teammate pressed against the
    shooter, even a step behind its eyes, stands where the bullets leave the gun. A teammate's body is
    its feet (`position`), its eyes (`eyes[id]`, the feet when not given) and the point between, so
    a low shot through the chest of a standing teammate, or a crouched one, is caught too.
    """
    start = np.asarray(eye, dtype=np.float64)
    line = np.asarray(target, dtype=np.float64) - start
    length2 = float(line @ line)
    if length2 <= 0.0:
        return None
    nearest: tuple[float, int, Contact] | None = None
    for ally in allies:
        feet = np.asarray(ally.position, dtype=np.float64)
        head = np.asarray((eyes or {}).get(ally.id, ally.position), dtype=np.float64)
        miss = min(_segment_miss(point, start, line, length2) for point in (feet, (feet + head) / 2.0, head))
        if miss >= radius:
            continue
        distance = float(np.linalg.norm(feet - start))
        if nearest is None or (distance, ally.id) < (nearest[0], nearest[1]):
            nearest = (distance, ally.id, ally)
    return None if nearest is None else nearest[2]


def sidestep(eye: Vec3, target: Vec3, blocker: Vec3) -> tuple[float, float]:
    """The unit move on the map plane across the line of fire, to the side away from `blocker`."""
    lx, ly = target[0] - eye[0], target[1] - eye[1]
    length = math.hypot(lx, ly)
    if length <= 0.0:
        return (0.0, 0.0)
    left = (-ly / length, lx / length)
    cross = lx * (blocker[1] - eye[1]) - ly * (blocker[0] - eye[0])
    # The blocker on the left (or on the line) sends the puppet right.
    return (-left[0], -left[1]) if cross >= 0.0 else left


@dataclass(frozen=True)
class FireDecision:
    """Whether a puppet fires this step, and the sideways move (`dx`, `dy`) it makes instead, if any."""

    fire: bool
    step: tuple[float, float] | None = None


def fire_decision(aim_at: int | None, observation: Observation) -> FireDecision:
    """Fire only at an enemy in sight with no teammate in the line of fire of the gun in the hands; a blocked puppet
    steps aside. A world that does not list the guns gives every gun the line of a bullet."""
    if not fire_allowed(aim_at, observation):
        return FireDecision(fire=False)
    target = next(c for c in observation.enemies if c.id == aim_at)
    pellets = next((g.pellets for g in observation.guns or () if g.held), 1)
    blocker = line_of_fire_blocker(
        observation.position, target.position, observation.allies, line_of_fire_radius(pellets)
    )
    if blocker is None:
        return FireDecision(fire=True)
    return FireDecision(fire=False, step=sidestep(observation.position, target.position, blocker.position))


def spaced_move_point(position: Vec3, move_point: Vec3, allies: Iterable[Contact]) -> Vec3:
    """`move_point`, moved sideways to keep `LATERAL_SPACING` from a teammate just ahead on the way there.

    A teammate counts when it stands ahead within `SPACING_AHEAD` units and closer than
    `LATERAL_SPACING` to the line of the move. The point moves to the side of the line away from the
    nearest such teammate, so that teammate is `LATERAL_SPACING` from the new line at its own distance.
    """
    dx, dy = move_point[0] - position[0], move_point[1] - position[1]
    length = math.hypot(dx, dy)
    if length <= 0.0:
        return move_point
    ux, uy = dx / length, dy / length
    nearest: tuple[float, int, float] | None = None
    for ally in allies:
        ox, oy = ally.position[0] - position[0], ally.position[1] - position[1]
        along = ox * ux + oy * uy
        lateral = uy * ox - ux * oy  # positive: the teammate is to the right of the move
        close = 0.0 < along <= SPACING_AHEAD and abs(lateral) < LATERAL_SPACING
        if close and (nearest is None or (along, ally.id) < (nearest[0], nearest[1])):
            nearest = (along, ally.id, lateral)
    if nearest is None:
        return move_point
    along, _, lateral = nearest
    side = -1.0 if lateral >= 0.0 else 1.0  # -1 steps left, away from a teammate on the right
    # The new line passes the teammate's spot at LATERAL_SPACING from it, on the chosen side.
    shift = (lateral + side * LATERAL_SPACING) * max(1.0, length / along)
    return (move_point[0] + shift * uy, move_point[1] - shift * ux, move_point[2])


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
    "BARREL_TRUST",
    "MAX_BARREL_OFFSET",
    "MIN_FIRE_CONE",
    "OFFSET_GAIN",
    "PITCH_LIMIT",
    "TARGET_HALF_WIDTH",
    "TRACKING_LAG",
    "AimErrors",
    "AimKey",
    "AimKnobs",
    "FireDecision",
    "Recovery",
    "StuckGuard",
    "TargetHistory",
    "TickAim",
    "aim_key",
    "fire_allowed",
    "fire_cone",
    "fire_decision",
    "line_of_fire_blocker",
    "line_of_fire_radius",
    "recovery_direction",
    "sidestep",
    "spaced_move_point",
    "stuck_from_input",
    "turn_toward",
    "view_frame_move",
    "wrap",
]
