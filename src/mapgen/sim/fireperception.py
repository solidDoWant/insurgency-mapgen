"""What a bot perceives of gunfire, before it walks into the fire (observations only).

A player hears shots and sees impacts, near misses and tracers. A bot gets the same
inputs, as fixed-size buffers of the latest few perceived events per player, so the cost does not grow with
the number of shots. Nothing here is a rule or a reward about avoiding fire: a policy learns what to do with
it. The fields are optional on `mapgen.sim.policy.TeamObservations`, so the level-0 inputs do not change.

* **Heard fire.** The server sends a shot to every player, however far, so the player's own game decides how loud
  it is. A shot is heard inside `gunshot_range` of its sound level: where the game's gain is above `HEARD_GAIN`.
  The level is that of the gun (`shot_level`), less `WALL_DB` behind a wall; a silenced shot is quieter only through
  its lower level. Other sounds have the engine's rule for which players a networked sound reaches (`hearing_range`;
  `docs/design/game-mechanics.md`, sound table). The bot gets a noisy bearing and a noisy distance; the nearer the
  shot, the smaller the noise. It never gets the shooter's id.
* **Seen fire.** An impact, near miss or hit is seen when it is inside the view cone and the caller's line of
  sight reaches the impact point, but not when it lies in the bot's own body; a tracer is also seen when the line
  of sight reaches its origin. The position is the true impact point and its time is the true time, unless a
  `PositionNoise` is given: then the position is off by `near + per_range * distance` and the time by `fire_time`
  seconds.
* **The line of a tracer.** A player who sees either end of it knows where it came from. The shot then counts as a
  heard one, also out of earshot: its bearing has the error of the nearest shot, and its distance too when the line of
  sight reaches the gun.

* **Passing rounds.** A round that passes within `PASS_DISTANCE` of a player is heard as a `near_miss`, wherever the
  player looks. Its row holds a rough bearing of the shooter, as a point `PASS_DISTANCE` away, and no distance.

Each tick a player takes in at most the nearest heard shot, the nearest seen one and one passing round. An entry older
than `RECENT_SECONDS` is dropped. Times are game seconds; an empty slot holds NaN (and kind -1).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim import hullfield
from mapgen.sim.hullfield import HULL_HALF_WIDTH
from mapgen.sim.joined import line_numbers, line_samples, whole
from mapgen.sim.settings import PositionNoise

# The engine's clip distance of a sound with attenuation 1; a networked sound reaches twice this over the
# attenuation (`CPASAttenuationFilter::Filter` in the server library).
SOUND_NORMAL_CLIP_DIST: Final = 1000.0
# The sound that other players get from a shot, dB: `.Single` (measured in the engine), and `.SingleSilenced` for a
# silenced weapon (sound scripts). The scripts also hold `.SingleDistant` sounds, but no weapon names one.
UNSILENCED_DB: Final = 94.0
SILENCED_DB: Final = 90.0
# What a wall between the ear and the gun takes from a shot, dB (the client's default).
WALL_DB: Final = 2.7
# The client's gain rule (`SND_GetGain` in the client's engine library) with its default settings: the level of
# full gain at `_REF_DISTANCE`, and the dB that the air takes per `_AIR_UNITS` (`snd_refdb`, `snd_refdist`,
# `snd_foliage_db_loss`).
_REF_DB: Final = 60.0
_REF_DISTANCE: Final = 36.0
_AIR_DB: Final = 4.0
_AIR_UNITS: Final = 1200.0
# A shot below this gain is not heard. A choice: it is the client's `snd_gain_min`, below which the game itself fades
# a sound out to nothing. It does not count the noise of play.
HEARD_GAIN: Final = 0.01
# Units within which the game's own bots hear a shot, by the theater's weapon class
# (`CINSNextBotManager::OnWeaponFired`). They do not use the sound's level, and a silencer scales it by a setting.
BOT_SHOT_RADIUS: Final[dict[str, float]] = {
    "pistol": 1200.0,
    "smg": 1700.0,
    "rifle_automatic_fire": 2400.0,
    "rifle_controlled_fire": 2200.0,
    "lmg": 2500.0,
    "shotgun": 2200.0,
    "sniper_rifle": 3000.0,
}
# The classes with which the game's bots fire at the place where they lost an enemy (`CINSBotCombat::Update`), and the
# longest range at which such a gun is fired from the hip (`CINSNextBot::GetMaxHipFireAttackRange`).
BOT_SUPPRESSES: Final[dict[str, float]] = {"smg": 300.0, "rifle_automatic_fire": 480.0, "lmg": 1.0}
# The ranges by which the game's bots choose their attack delay, by the class of the gun in their hands: the longest
# from the hip, the desired one and the longest at which they fire at all (`CINSNextBot::GetMaxHipFireAttackRange`,
# `GetDesiredAttackRange`, `GetMaxAttackRange`), without a scope.
BOT_ATTACK_RANGES: Final[dict[str, tuple[float, float, float]]] = {
    "pistol": (48.0, 240.0, 1200.0),
    "smg": (300.0, 480.0, 2800.0),
    "rifle_automatic_fire": (480.0, 600.0, 4200.0),
    "rifle_controlled_fire": (300.0, 1200.0, 4800.0),
    "lmg": (1.0, 600.0, 4200.0),
    "shotgun": (480.0, 360.0, 2000.0),
    "sniper_rifle": (1.0, 1800.0, 7200.0),
    "launcher": (200.0, 2000.0, 4000.0),
    "melee": (200.0, 50.0, 150.0),
}
# How the game's bots move in an attack, by the class of the gun: the share of the distance to the enemy that each leg
# of an advance within the desired range covers (`CINSBotAttackAdvance`), whether the bot sprints at an enemy beyond
# that range (`CINSBotAttackPistol::Update`, `CINSBotAttackCQC::Update`), whether an attack can begin with an advance
# (`InitialContainedAction` of each class), and whether it stops one near the enemy.
BOT_ATTACK_MOVES: Final[dict[str, tuple[float, float, float, float]]] = {
    "pistol": (0.25, 1.0, 1.0, 0.0),
    "smg": (0.25, 1.0, 1.0, 1.0),
    "rifle_automatic_fire": (0.0, 0.0, 1.0, 1.0),
    "rifle_controlled_fire": (0.15, 0.0, 1.0, 1.0),
    "lmg": (0.15, 0.0, 1.0, 1.0),
    "shotgun": (0.25, 1.0, 1.0, 1.0),
    "sniper_rifle": (0.15, 0.0, 0.0, 1.0),
}
# The latest events a player keeps, per kind of input.
SLOTS: Final = 4
# An event older than this many game seconds is forgotten.
RECENT_SECONDS: Final = 5.0
# The horizontal field of view of a player, degrees.
FIELD_OF_VIEW: Final = 90.0
# The kinds of seen fire, by index.
IMPACT, NEAR_MISS, HIT = 0, 1, 2
SEEN_KINDS: Final = ("impact", "near_miss", "hit")
# A round that passes a player this near the head is heard (units), at most once in `PASS_SECONDS` for each player: the
# `bullet_whiz` values of the TUG theater and the client library (`FX_TracerSound`). A player behind the muzzle hears
# none.
PASS_DISTANCE: Final = 200.0
PASS_SECONDS: Final = 0.1
# The bearing error (degrees, standard deviation) of the shooter that a player hears in a passing round: that of a shot
# at the edge of its range. A choice, not measured.
PASS_BEARING_NOISE: Final = 30.0
# Noise of heard fire: the bearing error (degrees, standard deviation) from precise to the edge of the hearing
# range, and the relative distance error likewise.
BEARING_NOISE: Final = (4.0, 30.0)
DISTANCE_NOISE: Final = (0.05, 0.4)


def shot_level(silenced: bool, own: float | None = None) -> float:
    """The sound level of a gun's shot, dB: its `own` when the gun has one (`mapgen.sim.guns.shot_db`), or that of
    a silenced or a loud gun."""
    if own is not None:
        return own
    return SILENCED_DB if silenced else UNSILENCED_DB


def hearing_range(level_db: Any) -> Any:
    """The distance (Hammer units) past which a sound of `level_db` reaches no player: `2000 / attenuation`,
    where the attenuation is `20 / (dB - 50)` above 50 dB, 4 from 0 to 50 dB, and 0 (heard everywhere) at
    0 dB, as the engine's sound-level conversion gives it. So 100 x (dB - 50) above 50 dB."""
    level = jnp.asarray(level_db, jnp.float32)
    attenuation = jnp.where(level > 50.0, 20.0 / jnp.maximum(level - 50.0, 1e-6), jnp.where(level > 0.0, 4.0, 0.0))
    return jnp.where(attenuation > 0.0, 2.0 * SOUND_NORMAL_CLIP_DIST / jnp.maximum(attenuation, 1e-6), jnp.inf)


def gunshot_gain(level_db: Any, distance: Any) -> Any:
    """The gain (1 is full) at which the client plays a shot of `level_db` at `distance` units: the reference distance
    of the level over the distance, less the loss in the air. It leaves out what the client does to a gain above
    0.5 or below `HEARD_GAIN`, and the `WALL_DB` that it takes from a sound behind a wall."""
    near = _REF_DISTANCE * 10.0 ** ((jnp.asarray(level_db, jnp.float32) - _REF_DB) / 20.0)
    air = 10.0 ** (-_AIR_DB * distance / (_AIR_UNITS * 20.0))
    return near * air / jnp.maximum(distance, 1.0)


def gunshot_range(level_db: Any, hearing: Any = 1.0) -> Any:
    """The distance (Hammer units) past which a shot of `level_db` is below `HEARD_GAIN` for a player that hears the
    share `hearing` of its gain (`mapgen.sim.deafness`). The gain only falls with the distance, so halving an interval
    finds it."""
    level, share = jnp.broadcast_arrays(jnp.asarray(level_db, jnp.float32), jnp.asarray(hearing, jnp.float32))
    low, high = jnp.zeros_like(level), jnp.full_like(level, 65536.0)
    for _ in range(24):
        middle = (low + high) / 2.0
        heard = share * gunshot_gain(level, middle) > HEARD_GAIN
        low, high = jnp.where(heard, middle, low), jnp.where(heard, high, middle)
    return low


class Shots(NamedTuple):
    """The shots of one tick, S slots (a slot with `live` false is empty)."""

    live: Any  # S bool
    shooter: Any  # S: the shooter's agent id
    origin: Any  # S x 3
    impact: Any  # S x 3: where the round ended
    level_db: Any  # S: the shot's sound level, dB
    kind: Any  # S: a `SEEN_KINDS` index
    tracer: Any  # S bool: the round draws a tracer
    past: Any = None  # S x 3: a far point on the way of a round that ended nowhere (`impact` is NaN)


class FireBuffers(NamedTuple):
    """What one team's P players keep; the names are those of the `TeamObservations` fields."""

    heard_time: Any  # P x SLOTS, newest first
    heard_yaw: Any  # P x SLOTS: the noisy bearing, degrees (+x is 0, +y is 90)
    heard_distance: Any  # P x SLOTS: the noisy distance
    seen_fire_time: Any  # P x SLOTS
    seen_fire_kind: Any  # P x SLOTS: a `SEEN_KINDS` index, or -1
    seen_fire_position: Any  # P x SLOTS x 3: the noisy position


def empty_buffers(players: int) -> FireBuffers:
    nan = jnp.full((players, SLOTS), jnp.nan, jnp.float32)
    return FireBuffers(
        heard_time=nan,
        heard_yaw=nan,
        heard_distance=nan,
        seen_fire_time=nan,
        seen_fire_kind=jnp.full((players, SLOTS), -1, jnp.int32),
        seen_fire_position=jnp.full((players, SLOTS, 3), jnp.nan, jnp.float32),
    )


def _push(old: Any, new: Any, take: Any) -> Any:
    """`new` (P x ...) at the front of `old` (P x SLOTS x ...) for the players in `take` (P)."""
    pushed = jnp.concatenate([new[:, None], old[:, :-1]], axis=1)
    return jnp.where(take.reshape(-1, *([1] * (old.ndim - 1))), pushed, old)


def _forget(time: Any, now: Any, *arrays: Any, memory: Any = 1.0) -> tuple[Any, ...]:
    """The rows without those older than `memory` (one number or P) times `RECENT_SECONDS`."""
    stale = ~((now - time) <= RECENT_SECONDS * jnp.asarray(memory, jnp.float32)[..., None])
    cleared = [jnp.where(stale.reshape(stale.shape + (1,) * (a.ndim - 2)), _empty(a), a) for a in arrays]
    return (jnp.where(stale, jnp.nan, time), *cleared)


def _empty(array: Any) -> Any:
    return jnp.full_like(array, -1 if jnp.issubdtype(array.dtype, jnp.integer) else jnp.nan)


def in_view(yaw: Any, origin: Any, point: Any) -> Any:
    """P x S: the point is inside the player's horizontal field of view."""
    delta = point[None, :, :2] - origin[:, None, :2]
    bearing = jnp.degrees(jnp.arctan2(delta[..., 1], delta[..., 0]))
    off = jnp.abs((bearing - yaw[:, None] + 180.0) % 360.0 - 180.0)
    return off <= FIELD_OF_VIEW / 2


def observe_fire(
    buffers: FireBuffers,
    shots: Shots,
    *,
    now: Any,
    players: Any,
    positions: Any,
    yaw: Any,
    alive: Any,
    impact_visible: Any,
    origin_visible: Any,
    walled: Any | None = None,
    key: Any,
    noise: PositionNoise | None = None,
    hearing: Any = None,
    place_error: Any = 1.0,
    memory: Any = 1.0,
) -> FireBuffers:
    """The buffers after one tick of `shots`. `place_error` and `memory` (one number or P) are the players' habits
    (`mapgen.sim.habits`): factors on every error here, and on the seconds a row stays. Below 1 it also keeps fewer
    rows.

    `players` is the P agent ids; `positions` is A x 3 (every agent); `yaw` and `alive` are P. The line of
    sight from each player to each shot's impact point and origin is `impact_visible` and `origin_visible`
    (P x S). `walled` (P x S) tells where a wall is between the player and the shooter; None is no walls. `hearing`
    (P, or None for 1) is the share of a sound's gain that each player hears (`mapgen.sim.deafness`)."""
    now = jnp.asarray(now, jnp.float32)
    draw = _errors(place_error)
    eyes = positions[players]
    live = shots.live[None, :] & alive[:, None] & (shots.shooter[None, :] != players[:, None])

    # Heard: inside the hearing range of the shot's sound level, measured to the shooter.
    to_shooter = shots.origin[None, :, :] - eyes[:, None, :]
    distance = jnp.linalg.norm(to_shooter, axis=-1)
    share = (jnp.ones(players.shape[0]) if hearing is None else jnp.asarray(hearing))[:, None]
    reach = gunshot_range(shots.level_db[None, :], share)
    heard = live & (distance <= reach) & (reach > 0.0)
    if walled is not None:
        heard = heard & (~walled | (distance <= gunshot_range(shots.level_db[None, :] - WALL_DB, share)))
    # A round that ends in the player's own body is felt (the hit mark), not seen.
    outside = jnp.linalg.norm((shots.impact[None] - eyes[:, None])[..., :2], axis=-1) > HULL_HALF_WIDTH
    at_impact = in_view(yaw, eyes, shots.impact) & outside & impact_visible
    from_origin = in_view(yaw, eyes, shots.origin) & origin_visible & shots.tracer[None, :]
    # The line of a tracer leads back to the gun.
    line = live & shots.tracer[None, :] & (at_impact | from_origin)
    located = heard | line
    nearest = jnp.argmin(jnp.where(located, distance, jnp.inf), axis=1)
    rows = jnp.arange(players.shape[0])
    take_heard = located[rows, nearest]
    far = jnp.clip(distance[rows, nearest] / jnp.clip(reach[rows, nearest], 1.0, 1e9), 0.0, 1.0)
    k_bearing, k_distance = jax.random.split(key)
    bearing_sd = BEARING_NOISE[0] + (BEARING_NOISE[1] - BEARING_NOISE[0]) * jnp.where(line[rows, nearest], 0.0, far)
    to_gun = (line & from_origin)[rows, nearest]
    distance_sd = DISTANCE_NOISE[0] + (DISTANCE_NOISE[1] - DISTANCE_NOISE[0]) * jnp.where(to_gun, 0.0, far)
    delta = to_shooter[rows, nearest]
    noisy_yaw = jnp.degrees(jnp.arctan2(delta[:, 1], delta[:, 0])) + bearing_sd * draw(k_bearing, rows.shape)
    noisy_yaw = (noisy_yaw + 180.0) % 360.0 - 180.0
    noisy_distance = jnp.maximum(distance[rows, nearest] * (1.0 + distance_sd * draw(k_distance, rows.shape)), 0.0)

    # Seen: the impact is inside the view cone and in sight; a tracer is also seen from its origin.
    # A round that hit nothing has no impact.
    seen = live & (at_impact | (from_origin & ~jnp.isnan(shots.impact).any(axis=-1)[None, :]))
    gap = jnp.linalg.norm(shots.impact[None, :, :] - eyes[:, None, :], axis=-1)
    near = jnp.argmin(jnp.where(seen, gap, jnp.inf), axis=1)
    take_seen = seen[rows, near]
    spot = shots.impact[near]
    stamp = jnp.full(rows.shape, now, jnp.float32)
    if noise is not None:
        # The errors come from streams of their own, so the heard fire keeps its bytes.
        k_spot, k_time = jax.random.split(jax.random.fold_in(key, 7))
        spot = spot + (noise.near + noise.per_range * gap[rows, near])[:, None] * draw(k_spot, spot.shape)
        late = noise.fire_time * jax.random.normal(k_time, rows.shape)
        seen_stamp = jnp.minimum(stamp + late + (place_error - 1.0) * late, now)  # as in `_hear_passes`
    else:
        seen_stamp = stamp

    (heard_time, heard_yaw, heard_distance) = _forget(
        buffers.heard_time, now, buffers.heard_yaw, buffers.heard_distance, memory=memory
    )
    seen_time, seen_kind, seen_position = _forget(
        buffers.seen_fire_time, now, buffers.seen_fire_kind, buffers.seen_fire_position, memory=memory
    )

    seen_time = _push(seen_time, seen_stamp, take_seen)
    seen_kind = _push(seen_kind, shots.kind[near].astype(jnp.int32), take_seen)
    seen_position = _push(seen_position, spot, take_seen)
    updated = FireBuffers(
        heard_time=_push(heard_time, stamp, take_heard),
        heard_yaw=_push(heard_yaw, noisy_yaw, take_heard),
        heard_distance=_push(heard_distance, noisy_distance, take_heard),
        seen_fire_time=seen_time,
        seen_fire_kind=seen_kind,
        seen_fire_position=seen_position,
    )
    passes = passing_rounds(shots, players=players, positions=positions, alive=alive) & (share > 0.0)
    passed = _hear_passes(
        updated, passes, to_shooter, now=now, eyes=eyes, key=jax.random.fold_in(key, 8), place_error=place_error
    )
    return _first_rows(passed, memory)


def _errors(place_error: Any) -> Callable[[Any, tuple[int, ...]], Any]:
    """Standard normal draws (P x ...) times the habit `place_error` (one number or P). The factor is on the draw, not
    on the finished error, so a habit of 1 leaves each result as it was to the last bit: the compiler may round a
    product and a sum in one step."""
    scale = jnp.asarray(place_error, jnp.float32)

    def draw(key: Any, shape: tuple[int, ...]) -> Any:
        return jax.random.normal(key, shape) * scale.reshape(scale.shape + (1,) * (len(shape) - 1) * (scale.ndim > 0))

    return draw


def _first_rows(buffers: FireBuffers, memory: Any) -> FireBuffers:
    """The buffers with the newest `SLOTS` times `memory` rows (rounded up, all from 1 on); the others are empty."""
    kept = jnp.ceil(SLOTS * jnp.asarray(memory, jnp.float32) - 1e-4)[..., None]
    late = jnp.arange(SLOTS) >= kept
    return FireBuffers(*(jnp.where(late.reshape(*late.shape, *(1,) * (a.ndim - 2)), _empty(a), a) for a in buffers))


def _hear_passes(
    buffers: FireBuffers, passes: Any, to_shooter: Any, *, now: Any, eyes: Any, key: Any, place_error: Any
) -> FireBuffers:
    """The buffers with a row for the nearest shooter whose round passes each player (`passes`, P x S).

    A passing round tells the player that it is shot at. It gives a rough bearing of the shooter and no distance, so its
    point is always `PASS_DISTANCE` away. Only the newest one keeps a row: a burst past the head must not push out the
    impacts."""
    times, kinds = buffers.seen_fire_time, buffers.seen_fire_kind
    is_pass = kinds == NEAR_MISS
    last = jnp.where(is_pass, times, -jnp.inf).max(axis=1)
    take = passes.any(axis=1) & (now - last > PASS_SECONDS - 1e-4)
    rows = jnp.arange(passes.shape[0])
    toward = to_shooter[rows, jnp.argmin(jnp.where(passes, jnp.linalg.norm(to_shooter, axis=-1), jnp.inf), axis=1)]
    error = jnp.radians(PASS_BEARING_NOISE * jax.random.normal(key, rows.shape))
    # The compiler folds the constants of `error` and of its draw into one. So the habit adds its share at the end, and
    # a habit of 1 adds exactly nothing.
    angle = jnp.arctan2(toward[:, 1], toward[:, 0]) + error + (place_error - 1.0) * error
    beside = eyes + PASS_DISTANCE * jnp.stack([jnp.cos(angle), jnp.sin(angle), jnp.zeros_like(angle)], axis=-1)
    old = jnp.where(is_pass.any(axis=1), jnp.argmax(is_pass, axis=1), SLOTS - 1)
    kept = jnp.arange(SLOTS - 1)[None, :] + (jnp.arange(SLOTS - 1)[None, :] >= old[:, None])
    kept = jnp.concatenate([kept, old[:, None]], axis=1)

    def pushed(values: Any, new: Any) -> Any:
        others = jnp.take_along_axis(values, kept.reshape(*kept.shape, *([1] * (values.ndim - 2))), axis=1)
        return jnp.where(take.reshape(-1, *([1] * (values.ndim - 1))), _push(others, new, take), values)

    return buffers._replace(
        seen_fire_time=pushed(times, jnp.full(rows.shape, now, jnp.float32)),
        seen_fire_kind=pushed(kinds, jnp.full(rows.shape, NEAR_MISS, jnp.int32)),
        seen_fire_position=pushed(buffers.seen_fire_position, beside),
    )


def observation_fields(buffers: FireBuffers) -> dict[str, Any]:
    """The `TeamObservations` fields for `buffers`."""
    return buffers._asdict()


def passing_rounds(shots: Shots, *, players: Any, positions: Any, alive: Any) -> Any:
    """P x S: the round passes the player within `PASS_DISTANCE` between its start and its end. The start and
    the player are measured at the feet, and the end at the feet of a player it hit or where it met a wall."""
    end = shots.impact if shots.past is None else jnp.where(jnp.isnan(shots.impact), shots.past, shots.impact)
    way = end - shots.origin
    length2 = jnp.sum(way**2, axis=-1)
    gap = positions[players][:, None, :] - shots.origin[None, :, :]
    along = jnp.sum(gap * way[None, :, :], axis=-1)
    part = jnp.clip(along / jnp.maximum(length2, 1e-6), 0.0, 1.0)
    off = jnp.linalg.norm(gap - part[..., None] * way[None, :, :], axis=-1)
    listens = alive[:, None] & (shots.shooter[None, :] != players[:, None])
    return shots.live[None, :] & listens & (length2 > 0.0)[None, :] & (along >= 0.0) & (off < PASS_DISTANCE)


def shots_of(live: Any, positions: Any, ends: Any, level_db: Any, tracer: Any = False, *, past: Any = None) -> Shots:
    """The shots of one tick from the engagement model, one slot per agent: which agents fired (`live`, A) and where
    the round of each ended (`ends`, A x 3; NaN: it hit nothing). `tracer` (A): a round of the tick draws a line.
    `past` (A x 3) is a far point on the way of a round that hit nothing."""
    count = live.shape[0]
    return Shots(
        live=live,
        shooter=jnp.arange(count, dtype=jnp.int32),
        origin=positions,
        impact=ends,
        level_db=jnp.broadcast_to(jnp.asarray(level_db, jnp.float32), (count,)),
        kind=jnp.full(count, IMPACT, jnp.int32),
        tracer=jnp.broadcast_to(jnp.asarray(tracer, jnp.bool_), (count,)),
        past=past,
    )


def empty_teammate_hits(players: int) -> Any:
    """P x P x `SLOTS` of NaN: no teammate hit seen."""
    return jnp.full((players, players, SLOTS), jnp.nan, jnp.float32)


def observe_teammates(hits: Any, *, now: Any, sees: Any, hit: Any, alive: Any) -> Any:
    """The teammate hits each of P players has seen, newest first, after one tick: player `i` takes in a hit
    on teammate `j` (`hit`, P) when it sees it (`sees`, P x P, false on the diagonal) and is alive (`alive`,
    P). `hits[i, j]` holds the times, game seconds; a slot older than `RECENT_SECONDS` is emptied (NaN)."""
    now = jnp.asarray(now, jnp.float32)
    kept = jnp.where((now - hits) <= RECENT_SECONDS, hits, jnp.nan)
    take = sees & hit[None, :] & alive[:, None]
    stamp = jnp.full(take.shape, now, jnp.float32)
    pushed = jnp.concatenate([stamp[..., None], kept[..., :-1]], axis=-1)
    return jnp.where(take[..., None], pushed, kept)


# An area's recent-fire amount below this is dropped to zero, so old fire fades out completely.
FADE_FLOOR: Final = 0.01


def empty_area_fire(areas: int) -> Any:
    """A of zeros: no recent fire in any area."""
    return jnp.zeros(areas, jnp.float32)


def nearest_area(points: Any, centers: Any) -> Any:
    """The index of the area whose center is nearest each point (`points` N x 3, `centers` A x 3); -1 for a
    point with a NaN. Of equally near areas it is the first, as `argmin` gives it; two plain minima take a CPU a small
    part of the time of an `argmin` over the thousands of areas of a map."""
    centers = whole(centers, jnp.inf)
    dx, dy, dz = (points[:, None, i] - centers[None, :, i] for i in range(3))
    away = dx * dx + dy * dy + dz * dz
    count = centers.shape[0]
    index = jnp.arange(count, dtype=jnp.int32)
    first = jnp.where(away == away.min(axis=-1, keepdims=True), index, count).min(axis=-1)
    return jnp.where(jnp.isnan(points).any(axis=-1), -1, first)


def observe_area_fire(amount: Any, *, dt: Any, areas: Any, adds: float = 1.0) -> Any:
    """The team's recent fire in each of A areas after one tick: the old amounts fade by `exp(-dt /
    RECENT_SECONDS)` (and drop to zero under `FADE_FLOOR`), and each entry of `areas` (N area indexes, -1 for
    none) adds `adds` to its area. The amount counts the fire events the team's players perceived, never fire that
    none of them perceived."""
    faded = amount * jnp.exp(-jnp.asarray(dt, jnp.float32) / RECENT_SECONDS)
    faded = jnp.where(faded < FADE_FLOOR, 0.0, faded)
    taken = areas >= 0
    return faded.at[jnp.where(taken, areas, 0)].add(adds * taken.astype(jnp.float32))


def open_point(grid: tuple[Any, ...], start: Any, end: Any) -> jax.Array:
    """Where the straight line from `start` to `end` (points, 3) meets the first wall of the field `grid`, at the
    sample points of `hull_sights`: the last sample point in open space before it. NaN when nothing is in the way."""
    floors, free, origin = grid[:3]
    nx, ny = hullfield._extent(floors)
    numbers, over = line_numbers(floors, lambda: line_samples(nx, ny))
    # Only the part over the field can meet a wall, so the samples go there.
    delta = end - start
    step = jnp.where(jnp.abs(delta[:2]) < 1e-6, 1e-6, delta[:2])
    low = (origin[:2] - hullfield.CELL / 2 - start[:2]) / step
    high = (origin[:2] + (jnp.asarray([nx, ny], jnp.float32) - 0.5) * hullfield.CELL - start[:2]) / step
    last = jnp.clip(jnp.min(jnp.maximum(low, high)), 0.0, 1.0)
    t = over(last * numbers, 0.0)
    points = start + delta * t[:, None]
    cell = jnp.round((points[:, :2] - origin[:2]) / hullfield.CELL).astype(jnp.int32)
    inside = (cell[:, 0] >= 0) & (cell[:, 0] < nx) & (cell[:, 1] >= 0) & (cell[:, 1] < ny)
    i, j = jnp.clip(cell[:, 0], 0, nx - 1), jnp.clip(cell[:, 1], 0, ny - 1)
    f, room = hullfield._heights(floors, free, (i, j) if len(grid) == 3 else (grid[3], i, j), origin)
    z = points[:, 2:3]
    shut = ~jnp.any((f <= z) & (z <= f + room), axis=-1) & jnp.any(jnp.isfinite(f), axis=-1) & inside
    first = jnp.argmax(shut)
    before = jnp.where(first > 0, t[jnp.maximum(first - 1, 0)], 0.0)
    result: jax.Array = jnp.where(jnp.any(shut), start + delta * before, jnp.nan)
    return result
