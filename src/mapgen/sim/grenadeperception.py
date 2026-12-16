"""What a bot perceives of live grenades, before one goes off (observations only, host side).

A player sees a grenade lying on the ground, hears one land and hears a teammate shout "grenade!". A bot gets the
same three inputs, as fixed-size rows. Nothing here is a rule or a reward about avoiding grenades: a policy learns
what to do with them. It never gets the fuse time left, which a player cannot see: a grenade is simply there until
it goes off.

* **Seen.** A grenade is seen when its position is inside the observer's field of view and its area is in sight of
  the observer's area (`area_sees`). The row holds the position relative to the observer, the seconds since it
  landed and its kind. The simulator has no flight: a grenade lands in the tick it leaves the hand.
* **Heard.** A landing is heard from its tick for `RECENT_SECONDS` inside the hearing range of `LANDING_DB`
  (`mapgen.sim.fireperception.hearing_range`), by every player but the thrower. The row holds a noisy bearing and
  a noisy distance (the noise of heard fire) and never the kind or the thrower.
* **Launcher rounds** (with launchers on, `round_events`). A round in flight is a seen row of kind `launcher` at
  its place now, which is on the line from the muzzle to where it stops; it is seen from the area under that
  place. The firing is a heard row at the muzzle, at `LAUNCHER_DB` for its weapon, from the firing tick. The
  impact is a heard row at the stop point (`IMPACT_DB`, or `DUD_DB` for a round that stops before it arms) and,
  for an armed round only, a seen row for `IMPACT_SEEN_SECONDS`. Nothing keeps the aim point, so no row can show it.
* **Called.** The sight of any grenade is what a teammate calls out; the environment delivers it after the share
  delay (`mapgen.sim.teamchannels.CHANNELS`), as a flag per teammate and with no position.

All functions take numpy arrays with a leading axis of rounds (R), then agents (A) or players (P) and grenade
commands (C).
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core import TICK
from mapgen.sim.fireperception import (
    BEARING_NOISE,
    DISTANCE_NOISE,
    FIELD_OF_VIEW,
    RECENT_SECONDS,
    hearing_range,
)

# The sound level of a grenade that lands, dB. Interim: the sound scripts of the grenades are not read yet, so it
# takes the level of the physics impact and footstep sounds (`docs/design/game-mechanics.md`, sound table).
LANDING_DB: Final = 90.0
# The sound level of each launcher's firing, dB, as other players hear it (not the distant variant: the hearing
# range, `hearing_range`, already models distance). Source: the operator's read of the server's sound scripts
# (TUG 3.9 with the server's overrides).
# Keyed by the round's entity, as the launcher table keys it. The M79 has no script entry of its own: the M203
# level stands in for it.
LAUNCHER_DB: Final[dict[str, float]] = {
    "rocket_rpg7": 140.0,
    "rocket_at4": 140.0,
    "grenade_m203_he": 90.0,
    "grenade_gp25_he": 90.0,
    "grenade_m79": 90.0,
    "grenade_rifle_enfield": 90.0,
}
# The explosion of an armed round (a rocket or a 40 mm HE round), dB. Same source.
IMPACT_DB: Final = 140.0
# A dud or the bounce of a launcher round, dB. Same source. A dud is not seen: the game sends no detonation, so
# there is no flash and no smoke (operator measurement of duds).
DUD_DB: Final = 80.0
# How long the impact of an armed round stays clearly in sight after it stops, seconds. Measured on a rocket
# filmed in the client from 500 units: a dense cloud for 6 s, faint for about 16 s. The 40 mm round was not
# filmed: its particle lifetimes say about 8 s, so this is not measured for it yet.
IMPACT_SEEN_SECONDS: Final = 6.0
# The layout of the launcher rows in the grenade rows. The network input has the same width with and without them,
# so a checkpoint records this value (`mapgen.sim.fingerprint`) and one trained without launcher rows is retrained.
ROUND_ROWS_LAYOUT: Final = 1
IMPACT_SECONDS_TICKS: Final = round(IMPACT_SEEN_SECONDS / TICK)
# The rows of each kind an observer keeps.
SLOTS: Final = 4


class SeenRows(NamedTuple):
    """The seen grenades of P players, nearest first (R x P x SLOTS; `position` has a trailing 3)."""

    known: Any
    position: Any
    landed_ago: Any
    kind: Any


class HeardRows(NamedTuple):
    """The heard landings of P players, newest first (R x P x SLOTS)."""

    known: Any
    ago: Any
    bearing: Any
    distance: Any


def visible(
    where: Any, live: Any, positions: Any, alive: Any, *, yaw: Any, area_sees: Any
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """R x A x C: agent `a` sees live grenade `c`. `where` is R x C x 3, `positions` R x A x 3, `yaw` R x A (degrees,
    the view), `area_sees` R x A x C (the observer's area is in sight of the grenade's area, or the same)."""
    delta = where[:, None, :, :2] - positions[:, :, None, :2]
    bearing = np.degrees(np.arctan2(delta[..., 1], delta[..., 0]))
    off = np.abs((bearing - yaw[:, :, None] + 180.0) % 360.0 - 180.0)
    inside = (off <= FIELD_OF_VIEW / 2) | (np.linalg.norm(delta, axis=-1) == 0.0)
    return np.asarray(live[:, None, :] & alive[:, :, None] & area_sees & inside)


def _first(order_key: Any, mask: Any) -> tuple[Any, Any]:
    """The first `SLOTS` columns of `mask` (R x P x C) by ascending `order_key`, stable: their indexes and whether
    each is a real, set column (R x P x SLOTS). With fewer than `SLOTS` columns the rest are padding."""
    keyed = np.where(mask, order_key, np.inf)
    picked = np.argsort(keyed, axis=-1, kind="stable")[..., :SLOTS]
    pad = SLOTS - picked.shape[-1]
    if pad > 0:
        picked = np.concatenate([picked, np.zeros((*picked.shape[:-1], pad), picked.dtype)], axis=-1)
    real = np.arange(SLOTS) < mask.shape[-1]
    return picked, np.take_along_axis(mask, picked, axis=-1) & real


def seen_rows(seen: Any, where: Any, positions: Any, landed_ago: Any, kind: Any) -> SeenRows:
    """The nearest `SLOTS` grenades of each player of `seen` (R x P x C). `positions` is R x P x 3, `landed_ago`
    and `kind` are R x C."""
    gap = where[:, None, :, :] - positions[:, :, None, :]
    distance = np.linalg.norm(gap, axis=-1)
    idx, known = _first(distance, seen)
    position = np.take_along_axis(gap, idx[..., None], axis=2)
    ago = np.take_along_axis(np.broadcast_to(landed_ago[:, None, :], seen.shape), idx, axis=-1)
    kinds = np.take_along_axis(np.broadcast_to(kind[:, None, :], seen.shape), idx, axis=-1)
    return SeenRows(
        known=known,
        position=np.where(known[..., None], position, 0.0).astype(np.float32),
        landed_ago=np.where(known, ago, 0.0).astype(np.float32),
        kind=np.where(known, kinds, -1).astype(np.int32),
    )


def _reach(level_db: Any, shape: Any) -> Any:
    """R x C: the hearing range of each sound, from its level (`LANDING_DB` for all when none is given)."""
    level = np.full(shape, LANDING_DB, np.float32) if level_db is None else np.asarray(level_db, np.float32)
    return np.asarray(hearing_range(level), np.float64)


def heard_mask(
    landed: Any,
    where: Any,
    landed_tick: Any,
    thrower: Any,
    *,
    tick: int,
    step_seconds: float,
    players: Any,
    positions: Any,
    alive: Any,
    level_db: Any = None,
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """R x P x C: player (agent id in `players`) hears landing `c` now. The arguments are those of `heard_rows`."""
    distance = np.linalg.norm(where[:, None, :, :] - positions[:, players, None, :], axis=-1)
    age = (tick - landed_tick) * step_seconds
    return np.asarray(
        landed[:, None, :]
        & (age[:, None, :] >= 0.0)
        & (age[:, None, :] <= RECENT_SECONDS)
        & (distance <= _reach(level_db, landed.shape)[:, None, :])
        & (thrower[:, None, :] != np.asarray(players)[None, :, None])
        & alive[:, players, None]
    )


def heard_rows(
    landed: Any,
    where: Any,
    landed_tick: Any,
    thrower: Any,
    *,
    tick: int,
    step_seconds: float,
    players: Any,
    positions: Any,
    alive: Any,
    noise: Any,
    level_db: Any = None,
) -> HeardRows:
    """The landings each player (agent ids `players`) hears. `landed` is R x C (the grenade has landed),
    `landed_tick` and `thrower` R x C, `where` R x C x 3, `positions` R x A x 3 and `alive` R x A for every agent.
    `noise` is R x P x C x 2 of standard normals, one pair per player and grenade slot, so a landing keeps its
    error for as long as it is heard."""
    gap = where[:, None, :, :] - positions[:, players, None, :]
    distance = np.linalg.norm(gap, axis=-1)
    age = (tick - landed_tick) * step_seconds
    reach_all = _reach(level_db, landed.shape)
    heard = heard_mask(
        landed,
        where,
        landed_tick,
        thrower,
        tick=tick,
        step_seconds=step_seconds,
        players=players,
        positions=positions,
        alive=alive,
        level_db=level_db,
    )
    idx, known = _first(np.broadcast_to(age[:, None, :], heard.shape), heard)
    d = np.take_along_axis(distance, idx, axis=-1)
    delta = np.take_along_axis(gap, idx[..., None], axis=2)
    reach = np.take_along_axis(np.broadcast_to(reach_all[:, None, :], heard.shape), idx, axis=-1)
    far = np.clip(d / reach, 0.0, 1.0)
    z = np.take_along_axis(noise, idx[..., None], axis=2)
    bearing_sd = BEARING_NOISE[0] + (BEARING_NOISE[1] - BEARING_NOISE[0]) * far
    distance_sd = DISTANCE_NOISE[0] + (DISTANCE_NOISE[1] - DISTANCE_NOISE[0]) * far
    bearing = np.degrees(np.arctan2(delta[..., 1], delta[..., 0])) + bearing_sd * z[..., 0]
    bearing = (bearing + 180.0) % 360.0 - 180.0
    noisy = np.maximum(d * (1.0 + distance_sd * z[..., 1]), 0.0)
    ago = np.take_along_axis(np.broadcast_to(age[:, None, :], heard.shape), idx, axis=-1)
    return HeardRows(
        known=known,
        ago=np.where(known, ago, 0.0).astype(np.float32),
        bearing=np.where(known, bearing, 0.0).astype(np.float32),
        distance=np.where(known, noisy, 0.0).astype(np.float32),
    )


def _one_landing(key: Any, r: Any, player: Any, tick: Any) -> Any:
    k = key
    for part in (r, player, tick):
        k = jax.random.fold_in(k, part)
    return jax.random.normal(k, (2,))


_landing_normals = jax.jit(jax.vmap(_one_landing, in_axes=(None, 0, 0, 0)))


def landing_noise(key: Any, landed_tick: Any, players: Any) -> Any:
    """R x P x C x 2 standard normals, one pair for each player and landing: a function of the round, the player and
    the tick the grenade landed, never of the command slot (which would tell the thrower), so a landing keeps its
    error while it is heard and a later landing, from the same thrower or not, gets its own. Two grenades that land in
    the same tick share their error."""
    rounds, commands = landed_tick.shape
    ids = np.asarray(players)
    r, p, _ = np.meshgrid(np.arange(rounds), np.arange(len(ids)), np.arange(commands), indexing="ij")
    ticks = np.broadcast_to(landed_tick[:, None, :], r.shape)
    out = _landing_normals(
        key,
        jnp.asarray(r.ravel(), jnp.uint32),
        jnp.asarray(ids[p].ravel(), jnp.uint32),
        jnp.asarray(ticks.ravel().astype(np.int64) & 0xFFFFFFFF, jnp.uint32),
    )
    return np.asarray(out).reshape(rounds, len(ids), commands, 2)


class RoundEvents(NamedTuple):
    """The three things a launcher round gives a bot to perceive, each a block of C columns like the grenades of
    `mapgen.sim.level1env.Level1Env._grenade_world`: the round in flight, its firing sound and its impact."""

    flight_where: Any
    flight_live: Any
    fired_where: Any
    fired: Any
    fired_tick: Any
    impact_where: Any
    impact: Any
    impact_live: Any
    impact_db: Any
    impact_tick: Any


def round_events(
    *,
    is_round: Any,
    state: Any,
    fired_tick: Any,
    impact_tick: Any,
    origin: Any,
    stop: Any,
    armed: Any,
    tick: int,
    pending: int,
    gone_off: int,
) -> RoundEvents:
    """The state of every launcher command (R x C; `origin` and `stop` R x C x 3) at `tick`.

    A round is in flight from its firing tick until it stops, at a point on the line from the muzzle to where it
    stops (the same on both cores, which keep only these two points). Its aim point is never kept, so nothing
    here can show it. The firing is heard from the firing tick, at the muzzle, and the impact from the stop tick,
    at the stop point; a dud (`armed` false) is heard at `DUD_DB` and not seen."""
    started = is_round & ((state == pending) | (state == gone_off)) & (fired_tick <= tick)
    flying = started & (state == pending)
    span = np.maximum(impact_tick - fired_tick, 1)
    along = np.clip((tick - fired_tick) / span, 0.0, 1.0)[..., None]
    where = origin + along * (stop - origin)
    landed = started & (impact_tick <= tick)
    recent = tick - impact_tick < IMPACT_SECONDS_TICKS
    return RoundEvents(
        flight_where=where,
        flight_live=flying,
        fired_where=origin,
        fired=started,
        fired_tick=fired_tick,
        impact_where=stop,
        impact=landed,
        impact_live=landed & recent & armed,
        impact_db=np.where(armed, IMPACT_DB, DUD_DB).astype(np.float32),
        impact_tick=impact_tick,
    )
