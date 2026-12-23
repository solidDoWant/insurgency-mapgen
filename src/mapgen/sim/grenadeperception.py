"""What a bot perceives of live grenades, before one goes off (observations only, host side).

A player sees a grenade lying on the ground, hears one land and hears a teammate shout "grenade!". A bot gets the
same three inputs, as fixed-size rows. Nothing here is a rule or a reward about avoiding grenades: a policy learns
what to do with them. It never gets the fuse time left, which a player cannot see: a grenade is simply there until
it goes off.

* **Seen.** A grenade is seen when its position is inside the observer's field of view and its area is in sight of
  the observer's area (`area_sees`). The row holds the position relative to the observer, the seconds since it
  landed and its kind. The simulator has no flight: a grenade lands in the tick it leaves the hand.
* **Heard.** A sound plays once. A landing is heard by every living player but the thrower who is inside the hearing
  range of `LANDING_DB` (`mapgen.sim.fireperception.hearing_range`) in the tick it lands. The row holds a noisy
  bearing and a noisy distance (the noise of heard fire) from where the player stood in that tick, and never the kind
  or the thrower. It then stays as it is for `RECENT_SECONDS`, as a row of heard gunfire does: only its age grows. A
  player who comes into range, or back to life, later gets no row (`SoundLog`).
* **Launcher rounds** (with launchers on, `round_events`). A round in flight is a seen row of kind `launcher` at
  its place now, which is on the line from the muzzle to where it stops; it is seen from the area under that
  place. The firing is a heard row at the muzzle, at `LAUNCHER_DB` for its weapon, from the firing tick. The
  impact is a heard row at the stop point (`IMPACT_DB`, or `DUD_DB` for a round that stops before it arms) and
  a seen row (the impact of an armed round, the round lying there for a dud) for the time its round type has in
  the launcher table. Nothing keeps the aim point, so no row can show it.
* **Lying charges** (C4 and IED, with that kind on). A charge is a seen row of kind `c4` by the same sight test, for
  both teams. Its age stays 0, because a player cannot tell how long it has been there, and the row does not say whose
  it is. Its landing is heard like that of a grenade.
* **Called.** The sight of any grenade is what a teammate calls out; the environment delivers it after the share
  delay (`mapgen.sim.teamchannels.CHANNELS`), as a flag per teammate and with no position.

All functions take numpy arrays with a leading axis of rounds (R), then agents (A) or players (P) and grenade
commands (C).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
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
# A dud or the bounce of a launcher round, dB. Same source. A dud has no explosion: the round itself lies there and
# is seen for `RoundValues.dud_seen_seconds` (operator measurement of duds).
DUD_DB: Final = 80.0
# The layout of the launcher rows in the grenade rows. The network input has the same width with and without them,
# so a checkpoint records this value (`mapgen.sim.fingerprint`) and one trained without launcher rows is retrained.
ROUND_ROWS_LAYOUT: Final = 1
# The rows of each kind an observer keeps.
SLOTS: Final = 4
# The tick of an empty row of heard sounds: older than any tick a row can be read at. Not the least integer, so that
# its negative still fits.
_NEVER: Final = np.iinfo(np.int64).min // 2


class SeenRows(NamedTuple):
    """The seen grenades of P players, nearest first (R x P x SLOTS; `position` has a trailing 3)."""

    known: Any
    position: Any
    landed_ago: Any
    kind: Any


class HeardRows(NamedTuple):
    """The sounds P players heard, newest first (R x P x SLOTS)."""

    known: Any
    ago: Any
    bearing: Any
    distance: Any


def visible(
    where: Any, live: Any, positions: Any, alive: Any, *, yaw: Any, area_sees: Any
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """R x A x C: agent `a` sees live grenade `c`. `where` is R x C x 3, `positions` R x A x 3, `yaw` R x A (degrees,
    the view), `area_sees` R x A x C (the observer's area is in sight of the grenade's area, or the same)."""
    return np.asarray(live[:, None, :] & alive[:, :, None] & area_sees & in_view(where, positions, yaw))


def in_view(where: Any, positions: Any, yaw: Any) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """R x A x C: the thing at `where` (R x C x 3) is inside the field of view of each agent at `positions` (R x A x 3)
    that looks along `yaw` (R x A, degrees), or right under it."""
    delta = where[:, None, :, :2] - positions[:, :, None, :2]
    bearing = np.degrees(np.arctan2(delta[..., 1], delta[..., 0]))
    off = np.abs((bearing - yaw[:, :, None] + 180.0) % 360.0 - 180.0)
    return np.asarray((off <= FIELD_OF_VIEW / 2) | (np.linalg.norm(delta, axis=-1) == 0.0))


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


class Sounds(NamedTuple):
    """The sounds of one tick as S columns: whether column `s` made one in this tick (R x S), where (R x S x 3), the
    agent that made it and so does not hear it (R x S, -1 for nobody), and its sound level, dB (R x S). `reach` (R x S,
    units) is the range of a sound that does not get it from the level (`hearing_range`)."""

    made: Any
    where: Any
    maker: Any
    level_db: Any
    reach: Any = None


def _reach(sounds: Sounds) -> np.ndarray[Any, Any]:
    if sounds.reach is not None:
        return np.asarray(sounds.reach, np.float64)
    return np.asarray(hearing_range(np.asarray(sounds.level_db, np.float32)), np.float64)


def joined(blocks: Sequence[Sounds]) -> Sounds:
    """The columns of all `blocks`, in order."""
    blocks = [block._replace(reach=_reach(block)) for block in blocks]
    return Sounds(*(np.concatenate(field, axis=1) for field in zip(*blocks, strict=True)))


class SoundLog:
    """The last `SLOTS` sounds each agent of R rounds heard, newest first, as they were in the tick they were made."""

    def __init__(self, rounds: int, agents: int, key: Any, *, place_error: Any = 1.0, memory: Any = 1.0) -> None:
        """`place_error` and `memory` are the habits of each agent (`mapgen.sim.habits`): factors on errors and on the
        seconds a sound stays."""
        self._key = key
        self._place_error = np.broadcast_to(np.asarray(place_error, np.float64), (agents,))
        self._memory = np.broadcast_to(np.asarray(memory, np.float64), (agents,))
        self._tick = np.full((rounds, agents, SLOTS), _NEVER, np.int64)
        self._bearing = np.zeros((rounds, agents, SLOTS), np.float64)
        self._distance = np.zeros((rounds, agents, SLOTS), np.float64)

    def hear(
        self, sounds: Sounds, *, tick: int, positions: Any, alive: Any, hearing: Any = None
    ) -> np.ndarray[Any, np.dtype[np.bool_]]:
        """Give the agents alive (R x A) and in range at `tick`, from their `positions` (R x A x 3), the sounds made
        in it. `hearing` (R x A, or None for 1) is the share of a sound's range at which each agent hears it
        (`mapgen.sim.deafness`). Returns who heard which (R x A x S). A second call for the same tick replaces the
        first."""
        made = np.asarray(sounds.made)
        rounds, agents = alive.shape
        self._tick = np.where(self._tick == tick, _NEVER, self._tick)
        if not made.any():
            return np.zeros((rounds, agents, made.shape[1]), bool)
        gap = sounds.where[:, None, :, :] - positions[:, :, None, :]
        distance = np.linalg.norm(gap, axis=-1)
        reach = _reach(sounds)[:, None, :]
        if hearing is not None:
            reach = reach * np.asarray(hearing, np.float64)[:, :, None]
        own = sounds.maker[:, None, :] == np.arange(agents)[None, :, None]
        heard = made[:, None, :] & alive[:, :, None] & (distance <= reach) & (reach > 0.0) & ~own
        far = np.clip(distance / np.maximum(reach, 1.0), 0.0, 1.0)
        z = landing_noise(self._key, tick, rounds, agents)[:, :, None, :] * self._place_error[None, :, None, None]
        bearing_sd = BEARING_NOISE[0] + (BEARING_NOISE[1] - BEARING_NOISE[0]) * far
        distance_sd = DISTANCE_NOISE[0] + (DISTANCE_NOISE[1] - DISTANCE_NOISE[0]) * far
        bearing = np.degrees(np.arctan2(gap[..., 1], gap[..., 0])) + bearing_sd * z[..., 0]
        bearing = (bearing + 180.0) % 360.0 - 180.0
        noisy = np.maximum(distance * (1.0 + distance_sd * z[..., 1]), 0.0)
        ticks = np.concatenate([np.where(heard, tick, _NEVER), self._tick], axis=-1)
        newest = np.argsort(-ticks, axis=-1, kind="stable")[..., :SLOTS]
        self._tick = np.take_along_axis(ticks, newest, axis=-1)
        self._bearing = np.take_along_axis(np.concatenate([bearing, self._bearing], axis=-1), newest, axis=-1)
        self._distance = np.take_along_axis(np.concatenate([noisy, self._distance], axis=-1), newest, axis=-1)
        return np.asarray(heard)

    def rows(self, players: Any, *, tick: int, alive: Any) -> HeardRows:
        """What the living agents of `players` (agent ids) heard in the last `RECENT_SECONDS`, at `tick`."""
        made = self._tick[:, players]
        known = recent(made, tick, self._memory[players][None, :, None]) & alive[:, players, None]
        ago = np.where(known, tick - made, 0) * TICK
        return HeardRows(
            known=known,
            ago=ago.astype(np.float32),
            bearing=np.where(known, self._bearing[:, players], 0.0).astype(np.float32),
            distance=np.where(known, self._distance[:, players], 0.0).astype(np.float32),
        )


def recent(made: Any, tick: int, memory: Any = 1.0) -> Any:
    """Whether a sound made at tick `made` is still in the rows at `tick`; `memory` is a factor on the time it stays."""
    return made >= tick - np.rint(RECENT_SECONDS * np.asarray(memory) / TICK).astype(np.int64)


def _one_landing(key: Any, r: Any, player: Any, tick: Any) -> Any:
    k = key
    for part in (r, player, tick):
        k = jax.random.fold_in(k, part)
    return jax.random.normal(k, (2,))


_landing_normals = jax.jit(jax.vmap(_one_landing, in_axes=(None, 0, 0, None)))


def landing_noise(key: Any, tick: int, rounds: int, agents: int) -> np.ndarray[Any, Any]:
    """R x A x 2 standard normals, one pair for each agent and tick: a function of the round, the agent and the tick
    the sound was made, never of the command slot (which would tell the thrower), so a later landing, from the same
    thrower or not, gets its own error. Two sounds made in the same tick share their error."""
    r, a = np.meshgrid(np.arange(rounds), np.arange(agents), indexing="ij")
    out = _landing_normals(
        key,
        jnp.asarray(r.ravel(), jnp.uint32),
        jnp.asarray(a.ravel(), jnp.uint32),
        jnp.asarray(tick & 0xFFFFFFFF, jnp.uint32),
    )
    return np.asarray(out).reshape(rounds, agents, 2)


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
    impact_seen_seconds: float,
    dud_seen_seconds: float,
) -> RoundEvents:
    """The state of every launcher command (R x C; `origin` and `stop` R x C x 3) at `tick`.

    A round is in flight from its firing tick until it stops, at a point on the line from the muzzle to where it
    stops (the batch keeps only these two points). Its aim point is never kept, so nothing
    here can show it. The firing is heard from the firing tick, at the muzzle, and the impact from the stop tick,
    at the stop point; a dud (`armed` false) is heard at `DUD_DB` and its round is seen lying there for
    `dud_seen_seconds`; an armed impact is seen for `impact_seen_seconds` (both from the launcher table, by
    round type)."""
    started = is_round & ((state == pending) | (state == gone_off)) & (fired_tick <= tick)
    flying = started & (state == pending)
    span = np.maximum(impact_tick - fired_tick, 1)
    along = np.clip((tick - fired_tick) / span, 0.0, 1.0)[..., None]
    where = origin + along * (stop - origin)
    landed = started & (impact_tick <= tick)
    since = tick - impact_tick
    recent = np.where(armed, since < round(impact_seen_seconds / TICK), since < round(dud_seen_seconds / TICK))
    return RoundEvents(
        flight_where=where,
        flight_live=flying,
        fired_where=origin,
        fired=started,
        fired_tick=fired_tick,
        impact_where=stop,
        impact=landed,
        impact_live=landed & recent,
        impact_db=np.where(armed, IMPACT_DB, DUD_DB).astype(np.float32),
        impact_tick=impact_tick,
    )
