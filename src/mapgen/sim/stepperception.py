"""Footsteps: what a player hears of the others' walking (observations only, on the device).

The rules are static reads of the server library (`CINSPlayer::UpdateStepSound`, `PlayFootstepSound`,
`AdjustFootstepVolume`), the values those of the server.

* **Which steps sound.** A step's volume is the walker's speed over its sprint speed. Below `QUIET_VOLUME` it makes no
  sound. The walk gait makes none, standing or crouched, and neither does a player who lies, who is in the air, or who
  crouches with the sights up. On a ladder the volume is the climbing speed over `LADDER_SPEED`.
* **Jumps.** A take-off and a landing are heard too, much more quietly (`jump_volume`): to about 135 and 155 units.
* **When.** The pause to the next step falls with the speed (`step_pause`), from 0.74 s to 0.34 s in a sprint.
* **How far.** The client plays a step by the same rule as a shot (`mapgen.sim.fireperception.gunshot_gain`), times
  the volume, less `WALL_DB` behind a wall. Deafness lowers it too. It is heard down to `STEP_GAIN`.

A listener keeps the last step it heard of every other player, friend or foe, at the noisy bearing and distance of heard
fire, and which of the `SOUND_CLASSES` it was: other sounds of a player go the same way (`mapgen.sim.soundevents`).
`rows` gives the network `SLOTS` of them, and a row never says whose sound it is.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.bullet_hits import interp
from mapgen.sim.constants import STEP_DB, TICK
from mapgen.sim.fireperception import (
    BEARING_NOISE,
    DISTANCE_NOISE,
    RECENT_SECONDS,
    SLOTS,
    WALL_DB,
    gunshot_gain,
)
from mapgen.sim.movement import CROUCH_WALK_SPEED, SPRINT_SPEED, WALK_SPEED

# The kinds of sound that a listener tells apart, by their column in the inputs of the models. The set is fixed: a new
# sound names one of them in its data (`sound_events.json`) and needs no new input. A jump and a landing are steps.
SOUND_CLASSES: Final = ("step", "gun", "sights", "body", "pain", "voice", "melee", "other")
STEP_CLASS: Final = SOUND_CLASSES.index("step")
# The level of a ladder step, dB (the sound scripts); that of a step is `constants.STEP_DB`.
LADDER_DB: Final = 75.0
# The volume below which a step makes no sound.
QUIET_VOLUME: Final = 0.1
# The climbing speed of a ladder step at full volume, units per second.
LADDER_SPEED: Final = 120.0
# The volume of a take-off and of a landing, at `LADDER_DB` (measured in the running game on concrete).
TAKE_OFF_VOLUME: Final = 0.07
LANDING_VOLUME: Final = 0.08
# The pause between two steps, seconds: `sv_footstep_low_time_sound`, `_run_time_sound` and `_sprint_time_sound`.
LOW_PAUSE: Final = 0.9
RUN_PAUSE: Final = 0.74
SPRINT_PAUSE: Final = 0.34
# A step below this gain is not heard. A choice, not measured.
STEP_GAIN: Final = 0.1
# The game's own bots hear steps by a rule of their own (`told_steps`): tested this often, within this many units at
# `STEP_SPEED` and less at a lower speed. A bot looks at them for `LOOK_STEPS` seconds.
STEP_EVERY: Final = 0.5
STEP_RADIUS: Final = 800.0
STEP_SPEED: Final = 320.0
LOOK_STEPS: Final = 1.0
# A walker faster than this times its sprint speed did not walk there: a respawn moved it.
_MOVED: Final = 2.0
# The gains of a step at full volume at distances up to `_FAR` units, for the way back from a gain to a distance.
_FAR: Final = 8192.0
_DISTANCES: Final = np.geomspace(1.0, _FAR, 128)


class StepBuffers(NamedTuple):
    """The last step each of P players heard of each of A agents (P x A); NaN and 0 for none."""

    time: Any
    yaw: Any  # the noisy bearing, degrees (+x is 0, +y is 90)
    distance: Any  # the noisy distance
    sound: Any  # which of the `SOUND_CLASSES` it was


def empty_buffers(players: int, agents: int) -> StepBuffers:
    zero = jnp.zeros((players, agents), jnp.float32)
    return StepBuffers(
        jnp.full((players, agents), jnp.nan, jnp.float32), zero, zero, jnp.zeros((players, agents), jnp.int8)
    )


def step_pause(volume: Any) -> Any:
    """The seconds from a step at `volume` (0 to 1) to the next one: the game's spline (`Hermite_Spline`) through the
    low, the run and the sprint pause, from the run pause at 0 to the sprint pause at 1."""
    t = volume
    enter, leave = RUN_PAUSE - LOW_PAUSE, SPRINT_PAUSE - RUN_PAUSE
    return (
        (2 * t**3 - 3 * t**2 + 1) * RUN_PAUSE
        + (3 * t**2 - 2 * t**3) * SPRINT_PAUSE
        + (t**3 - 2 * t**2 + t) * enter
        + (t**3 - t**2) * leave
    )


def step_volume(
    velocity: Any, *, crouched: Any, prone: Any, climbing: Any, aims: Any = False, airborne: Any = False
) -> Any:
    """How loud the steps of each walker are (A, 0 to 1; 0 is silent), from its `velocity` (A x 3). `aims`: whose
    sights are up."""
    speed = jnp.hypot(velocity[:, 0], velocity[:, 1])
    # A small slack, because the speed is a difference of single-precision places.
    walks = speed <= jnp.where(crouched, CROUCH_WALK_SPEED, WALK_SPEED) + 1.0
    silent = walks | prone | airborne | (crouched & aims)
    ground = jnp.where(silent | (speed > _MOVED * SPRINT_SPEED), 0.0, speed / SPRINT_SPEED)
    ladder = jnp.abs(velocity[:, 2]) / LADDER_SPEED
    volume = jnp.minimum(jnp.where(climbing, ladder, ground), 1.0)
    return jnp.where(volume < QUIET_VOLUME, 0.0, volume)


def jump_volume(before: Any, airborne: Any, rises: Any) -> Any:
    """How loud each player (A) leaves the ground by a jump or lands, 0 for neither: from who was in the air a tick
    `before`, who is `airborne` now and who `rises`. A drop starts without a sound, and every landing has the same."""
    volume = jnp.where(~before & airborne & rises, TAKE_OFF_VOLUME, 0.0)
    return jnp.where(before & ~airborne, LANDING_VOLUME, volume)


def step_range(share: Any) -> Any:
    """The distance (units) at which a step of `STEP_DB` that is played at `share` of its gain is last heard."""
    with jax.ensure_compile_time_eval():
        gains = np.asarray(gunshot_gain(STEP_DB, _DISTANCES), np.float64)
    # `interp` wants rising values: the gain falls with the distance. Nearly a line in the logarithms.
    needed = jnp.log(STEP_GAIN / jnp.maximum(share, 1e-6))
    rising, ranges = np.log(gains[::-1]), np.log(_DISTANCES[::-1])
    # Without the search loop of `jnp.interp`, which the GPU pays for in every tick.
    found = jax.vmap(lambda x: interp(x, rising, ranges))(jnp.ravel(needed)).reshape(jnp.shape(needed))
    return jnp.where(needed > np.log(gains[0]), 0.0, jnp.exp(found))


def played_range(volume: float, level_db: float) -> float:
    """The distance (units) at which a sound that is no shot is last heard in the open: the rule and the threshold of a
    step, for a sound script's `volume` (0 to 1) and `level_db`."""
    return float(step_range(volume * 10.0 ** ((level_db - STEP_DB) / 20.0)))


def steps_made(left: Any, volume: Any, alive: Any) -> tuple[Any, Any]:
    """Who makes a step in this tick (A) and the seconds until each may make the next, from the seconds `left`."""
    # A step falls on the nearest tick, and the next pause counts from the time it was due: so the mean pause is right.
    left = jnp.maximum(left - TICK, -TICK / 2)
    made = alive & (volume > 0.0) & (left < TICK / 2)
    return made, jnp.where(made, left + step_pause(volume), left)


def hear_steps(
    buffers: StepBuffers,
    *,
    made: Any,
    volume: Any,
    climbing: Any,
    now: Any,
    players: Any,
    positions: Any,
    alive: Any,
    walled: Any,
    key: Any,
    hearing: Any = None,
    place_error: Any = 1.0,
    sound: Any = STEP_CLASS,
) -> StepBuffers:
    """The buffers after the steps `made` (A) in one tick. `sound` (A, or one number) is the class of each. `players`
    is the P agent ids, `alive` (P) who of them lives, `walled` (P x A) where a wall is between the two. `hearing` (P,
    or None for 1) is the share of a sound's gain that each player hears (`mapgen.sim.deafness`). `place_error` (one
    number or P x 1) is the players' habit (`mapgen.sim.habits`), a factor on the errors."""
    gap = positions[None, :, :] - positions[players][:, None, :]
    distance = jnp.linalg.norm(gap, axis=-1)
    share = volume * jnp.where(climbing, 10.0 ** ((LADDER_DB - STEP_DB) / 20.0), 1.0)
    share = share[None, :] * jnp.where(walled, 10.0 ** (-WALL_DB / 20.0), 1.0)
    if hearing is not None:
        share = share * hearing[:, None]
    reach = step_range(share)
    own = players[:, None] == jnp.arange(positions.shape[0])[None, :]
    heard = made[None, :] & alive[:, None] & ~own & (distance <= reach)
    far = jnp.clip(distance / jnp.maximum(reach, 1.0), 0.0, 1.0)
    noise = jax.random.normal(key, (*distance.shape, 2)) * jnp.asarray(place_error, jnp.float32)[..., None]
    yaw = jnp.degrees(jnp.arctan2(gap[..., 1], gap[..., 0]))
    yaw = yaw + (BEARING_NOISE[0] + (BEARING_NOISE[1] - BEARING_NOISE[0]) * far) * noise[..., 0]
    error = (DISTANCE_NOISE[0] + (DISTANCE_NOISE[1] - DISTANCE_NOISE[0]) * far) * noise[..., 1]
    # A dead player forgets what it heard: it comes back somewhere else.
    time = jnp.where(alive[:, None], buffers.time, jnp.nan)
    return StepBuffers(
        time=jnp.where(heard, jnp.asarray(now, jnp.float32), time),
        yaw=jnp.where(heard, (yaw + 180.0) % 360.0 - 180.0, buffers.yaw),
        distance=jnp.where(heard, jnp.maximum(distance * (1.0 + error), 0.0), buffers.distance),
        sound=jnp.where(heard, jnp.asarray(sound, jnp.int8), buffers.sound),
    )


def told_steps(away_squared: Any, speed: Any, *, due: Any, listens: Any, foes: Any) -> Any:
    """P x A: the enemies (`foes`, P x A or A) whose steps the game tells each bot of when a test is `due`.
    `away_squared` is P x A, `speed` A, `listens` P. Our scripted bots and the stock bots share this rule. The game
    tells one bot of each walker: the first in range, in the order of the players (`CINSPlayer::PostThink`)."""
    # An agent that a respawn moved did not run there.
    loud = STEP_RADIUS * jnp.where(speed > 2 * STEP_SPEED, 0.0, jnp.minimum(speed / STEP_SPEED, 1.0))
    steps = foes & due & listens[:, None] & (away_squared < loud[None, :] ** 2)
    return steps & (jnp.cumsum(steps, axis=0) == 1)


def heard_places(buffers: StepBuffers, positions: Any, *, now: Any, window: float, skip: Any) -> tuple[Any, Any]:
    """A x 3: where the team last heard each agent step in the last `window` seconds, as its nearest listener places it;
    NaN for an agent that nobody heard and for those in `skip` (A). And A: the class of that sound. `positions` (P x 3)
    is where the listeners are."""
    fresh = (now - buffers.time < window - TICK / 2) & ~skip[None, :]
    nearest = jnp.argmin(jnp.where(fresh, buffers.distance, jnp.inf), axis=0)
    walker = jnp.arange(skip.shape[0])
    yaw, away = jnp.radians(buffers.yaw[nearest, walker]), buffers.distance[nearest, walker]
    place = positions[nearest] + away[:, None] * jnp.stack([jnp.cos(yaw), jnp.sin(yaw), jnp.zeros_like(yaw)], axis=-1)
    return jnp.where(fresh.any(axis=0)[:, None], place, jnp.nan), buffers.sound[nearest, walker]


class StepRows(NamedTuple):
    """The steps P players heard, newest first (R x P x `SLOTS`)."""

    known: Any
    ago: Any
    bearing: Any
    distance: Any
    sound: Any  # R x P x `SLOTS` x `SOUND_CLASSES`: one of them, none in an empty row


def rows(buffers: StepBuffers, *, now: float, mates: Any, memory: Any = 1.0, xp: Any = np) -> StepRows:
    """The heard steps the network gets, from buffers with a leading axis of rounds, on the host. One row for each
    walker heard in the last `RECENT_SECONDS` times `memory` (one number or P: the players' habit `fire_memory`,
    `mapgen.sim.habits`). With more than `SLOTS`, the nearest enemies go first: a player knows where the teammates are
    (`mates`, P x A) and listens for the others."""
    time = xp.asarray(buffers.time, xp.float32)
    known = xp.nan_to_num(now - time, nan=np.inf) <= RECENT_SECONDS * xp.asarray(memory, xp.float32)[..., None]
    away = xp.asarray(buffers.distance, xp.float32)
    order = xp.where(known, away + np.where(mates, 1e6, 0.0), np.inf)
    # Agents beyond the slots of a small team count as walkers nobody hears.
    pad = max(SLOTS - time.shape[-1], 0)
    picked = xp.argsort(order, axis=-1, stable=True)[..., :SLOTS]
    ago = xp.where(xp.take_along_axis(known, picked, -1), now - xp.take_along_axis(time, picked, -1), np.inf)
    picked = xp.take_along_axis(picked, xp.argsort(ago, axis=-1, stable=True), -1)

    def take(values: Any) -> np.ndarray[Any, Any]:
        taken = xp.where(xp.take_along_axis(known, picked, -1), xp.take_along_axis(values, picked, -1), 0.0)
        return xp.pad(taken, [(0, 0)] * (taken.ndim - 1) + [(0, pad)]).astype(xp.float32)

    known_rows = take(xp.ones_like(time)).astype(bool)
    kinds = take(xp.asarray(buffers.sound, xp.float32))[..., None] == np.arange(len(SOUND_CLASSES))
    return StepRows(
        known=known_rows,
        ago=take(xp.nan_to_num(now - time)),
        bearing=take(xp.asarray(buffers.yaw)),
        distance=take(away),
        sound=kinds & known_rows[..., None],
    )


__all__ = [
    "LADDER_DB",
    "LOOK_STEPS",
    "QUIET_VOLUME",
    "SOUND_CLASSES",
    "STEP_CLASS",
    "STEP_DB",
    "STEP_EVERY",
    "STEP_GAIN",
    "STEP_RADIUS",
    "STEP_SPEED",
    "StepBuffers",
    "StepRows",
    "empty_buffers",
    "hear_steps",
    "heard_places",
    "jump_volume",
    "played_range",
    "rows",
    "step_pause",
    "step_range",
    "step_volume",
    "steps_made",
    "told_steps",
]
