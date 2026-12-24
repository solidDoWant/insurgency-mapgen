"""Level 1's per-tick event trackers, kill credit and killer log as jitted functions over leading game axes.

Kill credit and killers are what `Level1Env` plays (`step_credit`); the rest are the device twins of
`Level1Env._before_tick` and `_notice` and of
`mapgen.sim.enemyevents.EnemyEvents.update`. Every array has any number of leading axes (games, rounds) before the
axes named in the docstrings, so one call covers all games. Random draws are inputs (the tracker's seeded stream
draws them on the host: `tracker_draws`), so the results repeat byte for byte and match the NumPy tracker.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim import level1draws
from mapgen.sim.constants import TICK
from mapgen.sim.enemyevents import (
    BURST_GAP,
    DEATH,
    HIT,
    KINDS,
    METRES_PER_UNIT,
    RELOAD,
    SHOT,
    SHOT_COUNT_CAP,
    SHOT_COUNT_STEP,
)
from mapgen.sim.teamchannels import CHANNELS


class Tracker(NamedTuple):
    """The state of one `EnemyEvents`: `at` (..., P, E, KINDS) the tick of each event (-1 for none),
    `rounds_in_burst` (..., P, E) and `was_reloading` (..., E)."""

    at: Any
    rounds_in_burst: Any
    was_reloading: Any


def new_tracker(lead: tuple[int, ...], observers: int, targets: int) -> Tracker:
    """A tracker with nothing noticed, for `lead` leading axes."""
    return Tracker(
        jnp.full((*lead, observers, targets, KINDS), -1, jnp.int32),
        jnp.zeros((*lead, observers, targets), jnp.int32),
        jnp.zeros((*lead, targets), bool),
    )


def tracker_draws(seed: int, stream: int, tick: int, shape: tuple[int, ...]) -> Any:
    """The three uniform draws of each (observer, enemy) pair of one tick (`level1draws.tracker_draws`), of `shape`
    rounds x observers x enemies."""
    keys = level1draws.round_keys(seed, shape[0])
    return level1draws.tracker_draws(keys, tick, team=stream, shape=shape[1:])


def notice_chance(distance: Any, covered: Any, *, shot: bool = False) -> Any:
    """`mapgen.sim.enemyevents.notice_chance` on the device."""
    c = CHANNELS
    near, far = (
        (c.notice_shot_near_chance, c.notice_shot_far_chance) if shot else (c.notice_near_chance, c.notice_far_chance)
    )
    metres = distance * METRES_PER_UNIT
    ramp = (metres - c.notice_near_metres) / (c.notice_far_metres - c.notice_near_metres)
    chance = near + (far - near) * jnp.clip(ramp, 0.0, 1.0)
    return jnp.where(covered, chance * c.notice_cover_factor, chance)


def roughly(count: Any) -> Any:
    """`mapgen.sim.enemyevents.roughly` on the device."""
    count = jnp.minimum(count, SHOT_COUNT_CAP)
    rounded = jnp.rint(count / SHOT_COUNT_STEP) * SHOT_COUNT_STEP
    return jnp.where(count <= SHOT_COUNT_STEP, count, rounded)


@jax.jit
def sight_now(last_tick: Any, observers: Any, targets: Any, tick: Any) -> Any:
    """(..., P, E): who of `observers` sees which of `targets` at `tick`, from the sight memory (..., A, A)."""
    seen = jnp.take(jnp.take(last_tick, observers, axis=-2), targets, axis=-1)
    return seen == tick


@jax.jit
def before_tick(alive: Any, health: Any, respawns: Any) -> tuple[Any, Any, Any]:
    """The state a tick's events are read against (copies, so a later in-place change cannot reach them)."""
    return jnp.array(alive), jnp.array(health), jnp.array(respawns)


@jax.jit
def deaths_and_hurt(
    alive_before: Any, *, health_before: Any, respawns_before: Any, alive: Any, health: Any, respawns: Any
) -> tuple[Any, Any]:
    """(hurt, died) (..., A): who lost health, and who died (also when a respawn followed in the same tick)."""
    hurt = alive_before & (health < health_before)
    died = alive_before & (~alive | (respawns > respawns_before))
    return hurt, died


@jax.jit
def update_tracker(
    tracker: Tracker,
    tick: Any,
    *,
    observers: Any,
    targets: Any,
    shots: Any,
    reloading: Any,
    hurt: Any,
    died: Any,
    sight: Any,
    positions: Any,
    covered: Any,
    reached: Any,
    draws: Any,
    factor: Any = 1.0,
) -> Tracker:
    """`EnemyEvents.update` for every leading axis at once. `covered` (..., P, E) is bool (all False for none),
    `reached` (..., A, A) bool (all True for none), `draws` (..., P, E, 3) the tick's uniform draws and `factor`
    (one number or (..., P)) each observer's habit of noticing."""
    own = jnp.take(positions, observers, axis=-2)
    foes = jnp.take(positions, targets, axis=-2)
    distance = jnp.linalg.norm(own[..., :, None, :] - foes[..., None, :, :], axis=-1)
    factor = jnp.asarray(factor)[..., None]
    chance = jnp.minimum(notice_chance(distance, covered) * factor, 1.0)
    shot_chance = jnp.minimum(notice_chance(distance, covered, shot=True) * factor, 1.0)
    fired = (jnp.take(shots, observers, axis=-1) > 0)[..., :, None]
    fired = fired & jnp.take(jnp.take(reached, observers, axis=-2), targets, axis=-1)
    hurt_t = jnp.take(hurt, targets, axis=-1)[..., None, :]
    landed = fired & sight & hurt_t & (draws[..., 0] < chance)
    at = tracker.at
    hit = jnp.where(landed, tick, at[..., HIT])
    theirs = jnp.take(shots, targets, axis=-1)[..., None, :]
    seen_fire = sight & (theirs > 0) & (draws[..., 2] < shot_chance)
    fresh = (tick - at[..., SHOT]) * TICK > BURST_GAP
    burst = jnp.where(
        seen_fire,
        jnp.where(fresh, 0, tracker.rounds_in_burst) + theirs.astype(jnp.int32),
        tracker.rounds_in_burst,
    )
    shot = jnp.where(seen_fire, tick, at[..., SHOT])
    now = jnp.take(reloading, targets, axis=-1)
    started = (now & ~tracker.was_reloading)[..., None, :]
    noticed = started & sight & (draws[..., 1] < chance)
    reload = jnp.where(noticed, tick, at[..., RELOAD])
    gone = sight & jnp.take(died, targets, axis=-1)[..., None, :]
    death = jnp.where(gone, tick, at[..., DEATH])
    return Tracker(jnp.stack([hit, shot, reload, death], axis=-1).astype(jnp.int32), burst, now)


@jax.jit
def reading(tracker: Tracker, tick: Any) -> tuple[Any, Any, Any]:
    """`EnemyEvents.reading` on the device: (ago, known, shot_count)."""
    known = tracker.at >= 0
    ago = jnp.where(known, (tick - tracker.at) * TICK, 0.0).astype(jnp.float32)
    count = jnp.where(known[..., SHOT], roughly(tracker.rounds_in_burst), 0).astype(jnp.float32)
    return ago, known, count


@jax.jit
def credit_tick(
    credit: Any, *, kills: Any, mates: Any, now_kills: Any, now_mates: Any, victims: Any, thrower: Any, team: Any
) -> Any:
    """The kills of one tick: `credit` (2, ..., A) plus this tick's gunfire kills (counts now minus before) and
    blast kills. `victims` (..., C, A) are who each command's blast killed, `thrower` (..., C) its thrower, `team`
    (A,). Without throws pass `victims` with zero commands."""
    players = team.shape[0]
    same = team[None, :] == team[thrower][..., :, None]
    not_self = jnp.arange(players) != thrower[..., :, None]
    enemy = (victims & ~same).sum(axis=-1)
    mate = (victims & same & not_self).sum(axis=-1)
    own = thrower[..., :, None] == jnp.arange(players)
    add_enemy = (own * enemy[..., :, None]).sum(axis=-2)
    add_mate = (own * mate[..., :, None]).sum(axis=-2)
    return credit + jnp.stack([now_kills - kills + add_enemy, now_mates - mates + add_mate])


@jax.jit
def log_killers(killers: Any, *, died: Any, gun_killer: Any, victims: Any, thrower: Any, team: Any) -> Any:
    """`killers` (..., A) with the killer of each player in `died` set: the gunfire
    killer, or the thrower of the last command whose blast killed an opponent. `victims` and `thrower` as in
    `credit_tick`."""
    out = jnp.where(died, gun_killer, killers)
    commands = thrower.shape[-1]
    if commands == 0:
        return out
    hits = victims & died[..., None, :] & (team[None, :] != team[thrower][..., :, None])
    last = commands - 1 - jnp.argmax(hits[..., ::-1, :], axis=-2)
    who = jnp.take_along_axis(thrower, last, axis=-1)
    return jnp.where(hits.any(axis=-2), who, out)


def step_setup(rounds: int, agents: int) -> dict[str, Any]:
    """What a decision step adds up over its ticks, R x A each, at its start: `step.kills` and `step.team_kills`, the
    enemies and teammates each player killed, and `step.killers`, who killed each player that died (-1: nobody)."""
    zero = jnp.zeros((rounds, agents), jnp.int32)
    return {"step.kills": zero, "step.team_kills": zero, "step.killers": jnp.full((rounds, agents), -1, jnp.int32)}


@jax.jit
def step_credit(
    memory: Mapping[str, Any],
    *,
    kills: Any,
    mates: Any,
    now_kills: Any,
    now_mates: Any,
    victims: Any,
    thrower: Any,
    died: Any,
    gun_killer: Any,
    team: Any,
) -> dict[str, Any]:
    """`memory` with one tick's kills (`credit_tick`) and killers (`log_killers`) added to the step's (`step_setup`).
    `died` (R x A) are the players of whom a killer is noted."""
    credit = jnp.stack([memory["step.kills"], memory["step.team_kills"]])
    credit = credit_tick(
        credit,
        kills=kills,
        mates=mates,
        now_kills=now_kills,
        now_mates=now_mates,
        victims=victims,
        thrower=thrower,
        team=team,
    ).astype(jnp.int32)
    killers = log_killers(
        memory["step.killers"], died=died, gun_killer=gun_killer, victims=victims, thrower=thrower, team=team
    ).astype(jnp.int32)
    return {**memory, "step.kills": credit[0], "step.team_kills": credit[1], "step.killers": killers}
