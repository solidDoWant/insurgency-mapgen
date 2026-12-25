"""Combat state transitions, movement, cover, throws, and posture helpers for the stock-defender policy."""

from __future__ import annotations

import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim import (
    silhouettes,
    throwtimes,
)
from mapgen.sim._jaxstock_aim import (
    _between,
    _directions,
    _goes_to,
    _pick,
    _Places,
    _sounds,
    bearings,
    idle_draw,
    server_clock,
)
from mapgen.sim._jaxstock_tables import (
    _CROUCH,
    _PRONE,
    _SLACK,
    ATTACK_CONE,
    CALM,
    CALM_PATH,
    CHASE_AFTER,
    CHASE_ASKS,
    CHASE_RECENT,
    COMBAT,
    COMBAT_FOR,
    COVER_FIRST,
    COVER_FOR,
    COVER_LISTED,
    COVER_LOW,
    COVER_POSTURE,
    COVER_TRIES,
    DARK_CROUCH,
    DARK_PRONE,
    DARK_PRONE_OVER,
    DEATH_ADDS,
    DEATH_FALLS,
    DEATH_NAMES,
    FIGHT_ASKS,
    FIGHT_TURNS,
    FLEE_WITHIN,
    FOE_EVERY,
    FOE_FAR,
    FOE_STALE,
    FORGET,
    HIT_RANGE,
    HURRY_OVER,
    HURRY_PATH,
    IDLE,
    IDLE_KILL,
    IN_PLACE,
    JUST_KNOWN,
    KEEPS_AIM,
    LAST_ROUNDS,
    LEG_ENDS,
    LEG_EVERY,
    LOOK,
    LOOK_HIT,
    LOOK_SETTLES,
    LOOK_SHOT,
    LOW_OVER,
    LOW_ROUNDS,
    MATE_MARGIN,
    MENACE_FIRES,
    MENACE_FITS,
    MENACE_MOST,
    MENACE_NEAR,
    MENACE_RANGE,
    MENACE_SHARES,
    MENACE_SHOT,
    MENACE_STEP,
    MENACE_WITHIN,
    NAMED,
    NAMED_PASSES,
    OVER_EYE,
    PATH_EVERY,
    PLACE_ASKS,
    POINT_FOR,
    PRONE_FROM,
    RETAKE,
    RETREAT_FOR,
    RIFLE_MOVES,
    RIFLE_RANGES,
    RUN_AGAIN,
    SCARED,
    SILHOUETTE_EVERY,
    SPOT_AHEAD,
    SPOT_FREE,
    SPOT_KEPT,
    STILL_SPEED,
    STILL_UNDER,
    SUPPRESS_BREAK,
    SUPPRESS_SECONDS,
    SUPPRESSED,
    SWING,
    SWING_NOISE,
    THINK,
    THREAT_EVERY,
    THROW_RANGE,
    TOSSES,
    UNSEEN_LOW_ROUNDS,
    VIEW_AGAIN,
    VIEW_FAR,
    VIEW_LOOK,
    VIEW_PITCH,
    VIEW_STILL,
    VIEW_STOOD,
    VIEW_UP,
    VIEW_YAW,
    WAY_STANDS,
    StockSettings,
    StockState,
    StockTables,
    _bit,
    _row,
    _somewhere_in,
    cover_direction,
    toss,
)
from mapgen.sim.explosive_use import ALL_KINDS, INCENDIARY
from mapgen.sim.grenadeenv import STOCK_PRESS_SECONDS
from mapgen.sim.guns import BOT_PRIME_RATE
from mapgen.sim.policy import (
    VIEW_AHEAD,
    StockFacts,
    TeamObservations,
    TeamOrders,
)
from mapgen.sim.stepperception import LOOK_STEPS


class _Knowledge(NamedTuple):
    """What each bot knows of the enemies after this call's news (the `StockState` fields of the same names)."""

    known_at: Any
    seen_for: Any
    where: Any
    where_at: Any
    seen_at: Any
    last_seen: Any


def _struck(obs: TeamObservations, facts: StockFacts, state: StockState, foes: Any, live: Any) -> jax.Array:
    """P x A: the enemies that hit each bot since the last call."""
    hurt = live & state.was_alive & (facts.health < state.health - _SLACK)
    by = (facts.shot_target[None, :] == obs.players[:, None]) & (facts.shot_time > state.time)[None, :]
    return hurt[:, None] & by & foes[None, :]


class _Look(NamedTuple):
    """Where each bot's head turns (the `StockState` fields of the same names)."""

    look_at: Any
    look_until: Any
    look_first: Any
    stood_since: Any
    view_checked: Any
    reloading: Any


def _view_wall(
    obs: TeamObservations, facts: StockFacts, state: StockState, live: Any, held: Any
) -> tuple[Any, Any, Any, Any, Any]:
    """Which bots turn away from a wall in front of them (`CINSBotBody::CheckBadViewTarget`) and to what point (P x 3),
    then the three `StockState` fields that say when each asks. `held`: a look that the bot keeps."""
    now, here = obs.time, obs.positions[obs.players]
    moved = jnp.linalg.norm((here - state.positions[obs.players])[:, :2], axis=1)
    stands = live & state.was_alive & (moved < VIEW_STILL * jnp.nan_to_num(now - state.time) - _SLACK)
    stood_since = jnp.where(stands, jnp.minimum(state.stood_since, state.time), jnp.inf)
    reloading = jnp.zeros_like(live) if obs.reloading is None else obs.reloading & live
    checks = live & (now - stood_since > VIEW_STOOD) & (now - state.view_checked > VIEW_AGAIN)
    checks |= reloading & ~state.reloading
    view_checked = jnp.where(checks, now, state.view_checked)
    yaw = jnp.radians(VIEW_YAW)
    # The motor adds a standing eye's height to a place it looks at, so the rise above the eye counts from the feet.
    out = jnp.asarray([VIEW_FAR * jnp.cos(yaw), VIEW_FAR * jnp.sin(yaw), VIEW_UP], jnp.float32)
    walled = jnp.zeros_like(live)
    if facts.view is not None:
        steep = jnp.abs(VIEW_PITCH * jnp.sin(jnp.radians(facts.view[:, 1]))) > VIEW_AHEAD
        walled = steep if facts.view_walled is None else steep | facts.view_walled
        # The look ranks as a fight's: it does not end the attack's aim (`KEEPS_AIM`) or the rocket's, and it ends
        # another look of its rank only once the head has been still (`LOOK_SETTLES`).
        busy = state.look_first & (now < state.look_until - _SLACK) & (now - state.still < LOOK_SETTLES - _SLACK)
        walled &= checks & ~held & ~busy & (now >= state.rocket_busy)
    return walled, here + out, stood_since, view_checked, reloading


def _look(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    settings: StockSettings,
    foes: Any,
    live: Any,
    know: _Knowledge,
) -> _Look:
    """Where each bot turns its head while it sees no enemy. While it sees one, `_shoot` moves the point."""
    now, rows = obs.time, jnp.arange(obs.alive.shape[0])
    away, here = jnp.sqrt(obs.squared_distance), obs.positions[obs.players]
    seen = obs.enemies & live[:, None] & foes[None, :]
    sees = seen.any(axis=1)

    def nearest(which: Any) -> tuple[Any, Any]:
        return which.any(axis=1), jnp.where(which, away, jnp.inf).argmin(axis=1)

    at, until = state.look_at, jnp.where(live, state.look_until, -jnp.inf)
    first = state.look_first & (now < until - _SLACK)
    shots, steps = _sounds(obs, facts, state, settings, foes)
    fights = ~jnp.isneginf(know.known_at).all(axis=1)
    combat = now - facts.shot_time[obs.players] < COMBAT_FOR - _SLACK

    # Footsteps with a clear line turn a bot that knows no enemy and looks at nothing more important.
    walks, who = nearest(steps & facts.agent_open)
    walks &= live & ~fights & ~combat & ~first
    at = jnp.where(walks[:, None], obs.positions[who], at)
    until = jnp.where(walks, now + LOOK_STEPS, until)

    # The enemy it lost: their true place, while its attack still lasts.
    threat = know.known_at.argmax(axis=1)
    keeps = live & fights & ~sees & facts.agent_open[rows, threat] & (now - know.last_seen < KEEPS_AIM - _SLACK)
    at = jnp.where(keeps[:, None], obs.positions[threat], at)
    until = jnp.where(keeps, now + KEEPS_AIM, until)

    fired, shooter = nearest(shots & facts.agent_open)
    fired &= live & ~sees & ~combat
    at = jnp.where(fired[:, None], obs.positions[shooter], at)
    until = jnp.where(fired, now + LOOK_SHOT, until)
    # A bot that knew an enemy or fought turns only to who hit it from near or with a clear line.
    calm = jnp.isneginf(state.known_at).all(axis=1) & ~combat
    struck, attacker = nearest(
        _struck(obs, facts, state, foes, live) & ((away <= HIT_RANGE) | facts.agent_open | calm[:, None])
    )
    at = jnp.where(struck[:, None], obs.positions[attacker], at)
    until = jnp.where(struck, now + LOOK_HIT, until)

    # Its path turns the head of a bot that walks and looks at nothing else.
    if facts.view is not None:
        went = jnp.linalg.norm((here - state.positions[obs.players])[:, :2], axis=1) > 1.0
        ahead = here + settings.look_ahead * _directions(facts.view)
        # A bot that came to a new place by a respawn did not walk there.
        went &= live & state.was_alive & ~jnp.isnan(state.time)
        at = jnp.where((went & (now >= until - _SLACK))[:, None], ahead, at)
    first |= keeps | fired | struck | sees
    held = sees | keeps | fired | struck | (now - know.last_seen < KEEPS_AIM - _SLACK)
    walled, wall_at, stood_since, view_checked, reloading = _view_wall(obs, facts, state, live, held)
    at, until = jnp.where(walled[:, None], wall_at, at), jnp.where(walled, now + VIEW_LOOK, until)
    first |= walled
    return _Look(
        jnp.where(sees[:, None], state.look_at, at),
        jnp.where(sees, now + KEEPS_AIM, until),
        first,
        stood_since,
        view_checked,
        reloading,
    )


def _learn(  # noqa: PLR0917 - the pieces of one call
    tables: StockTables,
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    settings: StockSettings,
    foes: Any,
    live: Any,
) -> _Knowledge:
    now, agents = obs.time, obs.positions.shape[0]
    seen = obs.enemies & live[:, None] & foes[None, :]
    keep = foes[None, :] & live[:, None] & (now - state.known_at <= FORGET + _SLACK)
    known_at = jnp.where(keep, state.known_at, -jnp.inf)
    # A bot that stands where it last knew an enemy and does not see them has nothing left to follow.
    gone = (state.mode == COMBAT)[:, None] & (obs.nav_area[:, None] == state.where) & ~seen
    gone &= (now - state.last_seen >= CHASE_AFTER - _SLACK)[:, None]
    known_at = jnp.where(gone, -jnp.inf, known_at)

    # The steps of an enemy are news for a bot that knows one and does not fire, and a shot it hears for one that sees
    # an enemy or whose area could see the shooter's. A hit is news from any distance.
    shots, steps = _sounds(obs, facts, state, settings, foes)
    steps &= (~jnp.isneginf(known_at).all(axis=1) & ~(facts.shot_time[obs.players] > state.time))[:, None]
    open_to = _bit(tables.sees, _row(tables, obs.nav_area)[:, None], _row(tables, facts.agent_area)[None, :])
    shots &= seen.any(axis=1)[:, None] | open_to | (obs.nav_area[:, None] == facts.agent_area[None, :])
    news = (_struck(obs, facts, state, foes, live) | steps | shots) & live[:, None] & foes[None, :]
    where = jnp.where(seen | news, facts.agent_area[None, :], state.where)
    where_at = jnp.where((seen | news)[..., None], obs.positions[None, :], state.where_at)
    known_at = jnp.where(seen | news, now, known_at)

    last_seen = jnp.where(seen.any(axis=1), now, state.last_seen)
    passed = jnp.where(jnp.isnan(state.time), 0.0, now - state.time)
    seen_for = jnp.where(jnp.isneginf(known_at), 0.0, state.seen_for + jnp.where(seen, passed, 0.0))
    return _Knowledge(
        known_at,
        seen_for,
        where.astype(jnp.int32).reshape(-1, agents),
        where_at.astype(jnp.float32),
        jnp.where(seen, now, state.seen_at),
        last_seen,
    )


class _Engaged(NamedTuple):
    """The fields of `StockState` that lead from the sight of an enemy to an attack."""

    primary: Any
    foe: Any
    foe_at: Any
    foe_line: Any
    foe_seen: Any
    chased: Any
    ask_at: Any
    turn_until: Any
    attack_at: Any
    chase_at: Any
    view_since: Any


def _menace(obs: TeamObservations, facts: StockFacts, seen: Any) -> tuple[Any, Any]:
    """How bad each enemy is for each bot (P x A), whether it sees them (`seen`) or not, and which enemies fire at
    it."""
    at, own = obs.positions, obs.positions[obs.players]
    away = jnp.sqrt(obs.squared_distance)
    line = own[:, None, :2] - at[None, :, :2]
    # The game asks for the half in front of the enemy's eyes. An agent without a body of its own faces who aims at it.
    front = line[..., 0] * jnp.cos(facts.agent_body) + line[..., 1] * jnp.sin(facts.agent_body) > 0.0
    faces = jnp.isnan(facts.agent_body)[None, :] | front
    fires = faces & (obs.time - facts.shot_time < MENACE_SHOT)[None, :]
    ranges = jnp.asarray(RIFLE_RANGES) if facts.gun_attacks is None else facts.gun_attacks
    desired, longest = ranges[..., 1], ranges[..., 2]
    near = MENACE_NEAR * (1.0 - jnp.clip(away / MENACE_WITHIN, 0.0, 1.0))
    fits = MENACE_RANGE * (1.0 - jnp.clip(jnp.abs(away - desired) / (longest - desired), 0.0, 1.0))
    open_to = seen | facts.agent_open
    fits = jnp.nan_to_num(fits)  # an agent without a gun has no such distance
    danger = MENACE_FIRES * fires + jnp.where(near > MENACE_NEAR / 4.0, MENACE_STEP, -MENACE_STEP)
    danger = danger + MENACE_STEP * (faces.astype(jnp.float32) + open_to + seen + (fits > MENACE_FITS))
    danger = jnp.minimum(danger, MENACE_MOST)
    fire, lines = MENACE_SHARES
    return near + fits + faces + danger * (1.0 + fire * fires + lines * open_to), fires


def _exchanges(obs: TeamObservations, state: StockState, fires: Any, foe: Any, other: Any) -> Any:
    """Whether each fight takes the enemy `other` for its own one, `foe`, when it asks. `fires` (P x A): who fires at
    the bot."""
    mine = jnp.arange(foe.shape[0])
    far = jnp.sqrt(obs.squared_distance[mine, foe]) > FOE_FAR
    return ~state.foe_line | (~fires[mine, foe] & (far | fires[mine, other])) | (obs.time - state.foe_at > FOE_STALE)


def _breaks(menace: Any, view: Any, view_since: Any, now: Any) -> Any:
    """Whether each bot has had the worst of the enemies in its `view` (P x A) there for longer than
    `SUPPRESS_BREAK`."""
    mine, worst = jnp.arange(view.shape[0]), jnp.where(view, menace, -jnp.inf).argmax(axis=1)
    return view[mine, worst] & (now - view_since[mine, worst] > SUPPRESS_BREAK + _SLACK)


def _chase_from(state: StockState, now: Any, *, begins: Any, new: Any, line: Any, recent: Any) -> Any:
    """From when on each fight goes after its enemy: later only for a `new` one to whom there is no `line`. What ran
    above the fight, an attack or a throw say, lets it go at once when it is over, if the bot saw that enemy lately
    (`recent`)."""
    ran = state.attacks | (state.chased >= 0) | jnp.isfinite(state.suppress_until) | jnp.isfinite(state.cover_until)
    ran |= jnp.isfinite(state.flee_until)
    for over in (state.throw_until, state.rocket_busy):
        ran |= (state.time < over - _SLACK) & (over - _SLACK <= now)
    waits = jnp.where(new & ~line, now + CHASE_AFTER, jnp.where(begins, -jnp.inf, state.chase_at))
    return jnp.where(recent & ran, -jnp.inf, waits)


def _engage(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    settings: StockSettings,
    know: _Knowledge,
    seen: Any,
    fights: Any,
    afraid: Any,
) -> tuple[Any, Any, Any, Any, Any, _Engaged]:
    """Which bots begin an attack on the enemy that they fight now, which go on with theirs because they saw that enemy
    a moment ago, whose fight decides anew, which begin to fire at the place where they lost it, which have had the
    worst enemy in their sight there for long enough to end such fire, and what they keep. `seen` (P x A): the enemies
    each sees; `afraid`: too aroused for a chase or such fire, which the fight asks about first."""
    now, mine = obs.time, jnp.arange(fights.shape[0])
    # Each bot's own phase of the timers.
    phase = obs.players * 0.618034
    picks = ~(jnp.floor(now / THREAT_EVERY + phase) <= jnp.floor(state.time / THREAT_EVERY + phase))
    known_for = now - jnp.where(jnp.isnan(state.known_since), now, state.known_since)
    known = ~jnp.isneginf(know.known_at) & (known_for >= settings.recognise[..., None] - _SLACK) & fights[:, None]
    menace, fires = _menace(obs, facts, seen)
    first = jnp.where(known.any(axis=1), jnp.where(known, menace, -jnp.inf).argmax(axis=1), -1)
    keeps = (state.primary >= 0) & known[mine, jnp.maximum(state.primary, 0)]
    primary = jnp.where(keeps & ~picks, state.primary, first).astype(jnp.int32)

    # A fight ends with its enemy. The next one begins in the next think, and asks in the one after that. A bot with a
    # task ends that one first.
    old = jnp.maximum(state.foe, 0)
    goes_on = (state.foe >= 0) & known[mine, old]
    begins = ~goes_on & (primary >= 0)
    attacks = goes_on & state.attacks & (seen[mine, old] | (now - state.foe_seen < KEEPS_AIM - _SLACK))
    chased = jnp.where(goes_on, state.chased, -1)
    suppresses = now < state.suppress_until - _SLACK
    free = goes_on & ~attacks & (chased < 0) & ~suppresses

    # The enemy it fights. Somebody who comes into view or leaves it asks, too.
    view_since = jnp.where(seen, jnp.where(jnp.isnan(state.view_since), now, state.view_since), jnp.nan)
    changes = (seen == jnp.isnan(state.view_since)).any(axis=1)
    asks = goes_on & (free | changes) & (now - state.foe_at >= FOE_EVERY - _SLACK)
    other = _exchanges(obs, state, fires, old, jnp.maximum(primary, 0))
    foe = jnp.where(begins | (asks & other & (primary >= 0)), primary, jnp.where(goes_on, state.foe, -1))
    who, renews = jnp.maximum(foe, 0), begins | asks
    foe_at = jnp.where(renews, now, state.foe_at)
    foe_line = jnp.where(renews, seen[mine, who] | facts.agent_open[mine, who], state.foe_line)
    sees = (foe >= 0) & seen[mine, who]
    foe_seen = jnp.where(foe >= 0, know.seen_at[mine, who], -jnp.inf)
    recent = goes_on & (now - foe_seen < CHASE_RECENT - _SLACK)
    chase_at = _chase_from(state, now, begins=begins, new=foe != state.foe, line=foe_line, recent=recent)

    # A chase ends when it asks and sees its enemy, or has another one, and where it leads to. It asks for no look at
    # them: the fight does not run while it chases. A look that the fight asked for just before runs to its end.
    asked = (chased >= 0) & (now >= state.ask_at - _SLACK)
    ends = asked & (sees | (foe != chased))
    ends |= (chased >= 0) & (obs.nav_area == know.where[mine, jnp.maximum(chased, 0)])
    chased = jnp.where(ends, -1, chased)
    wait = jnp.where(state.mode == IDLE, THINK, 2.0 * THINK)
    ask_at = jnp.where(begins, now + wait, jnp.where(ends, now + THINK, state.ask_at))
    ask_at = jnp.where(asked & ~ends, jnp.maximum(ask_at + CHASE_ASKS, now), ask_at)
    due = free & (chased < 0) & (now >= ask_at - _SLACK)
    strikes = due & sees
    turn_until = jnp.where(foe == state.foe, state.turn_until, -jnp.inf)
    turn_until = jnp.where(due & ~sees & foe_line, now + FIGHT_TURNS, turn_until)
    # A bot on its way to cover does neither, nor one that is too aroused.
    lost = due & ~sees & ~afraid & jnp.isneginf(state.cover_until)
    just = known_for[mine, who] < JUST_KNOWN - _SLACK
    suppressed = lost & ~just & _may_suppress(obs, facts, settings, know, who)
    leaves = lost & (just | (~suppressed & (now >= chase_at - _SLACK)))
    chased = jnp.where(leaves, foe, chased).astype(jnp.int32)
    ask_at = jnp.where(leaves, now + THINK, jnp.where(due, jnp.maximum(ask_at + FIGHT_ASKS, now), ask_at))
    attack_at = jnp.where(strikes, now, state.attack_at)
    foe = foe.astype(jnp.int32)
    new = _Engaged(
        primary, foe, foe_at, foe_line, foe_seen, chased, ask_at, turn_until, attack_at, chase_at, view_since
    )
    return strikes, attacks, due, suppressed, _breaks(menace, seen & known, view_since, now), new


class _Lost(NamedTuple):
    """The fields of `StockState` for the enemy a bot lost."""

    lost_who: Any
    known_since: Any
    suppress_until: Any
    suppress_from: Any


def _loaded(obs: TeamObservations) -> tuple[Any, Any]:
    """The share of its magazine each bot has left, and whether its gun can go on firing."""
    share = jnp.ones(obs.alive.shape[0])
    if obs.ammo_estimate is not None and obs.magazine_size is not None:
        share = jnp.round(obs.ammo_estimate) / obs.magazine_size
    loaded = share >= LOW_ROUNDS
    return share, loaded if obs.reloading is None else loaded & ~obs.reloading


def _may_suppress(obs: TeamObservations, facts: StockFacts, settings: StockSettings, know: _Knowledge, who: Any) -> Any:
    """Whether each bot may fire at the place where it lost the enemy `who` of its fight
    (`CINSNextBot::ShouldSuppressThreat`)."""
    mine = jnp.arange(who.shape[0])
    share, loaded = _loaded(obs)
    ago, hip = obs.time - know.seen_at[mine, who], facts.gun_suppresses[obs.players]
    away = jnp.sqrt(obs.squared_distance[mine, who])
    may = loaded & ~jnp.isnan(hip) & (know.seen_for[mine, who] >= settings.suppress_seen - _SLACK)
    may &= (ago >= CALM - _SLACK) | (away >= hip)
    return may & ((ago < settings.suppress_for - _SLACK) | (share < LAST_ROUNDS))


def _suppress(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    know: _Knowledge,
    begins: Any,
    breaks: Any,
    foe: Any,
    paused: Any,
    ends: Any,
    key: Any,
) -> tuple[Any, Any, _Lost]:
    """The place each bot fires at without its enemy in sight (P x 3, NaN for none) and how many degrees its aim swings
    off it (P x 2, yaw and pitch). `begins`: its fight asks for it now, about the enemy `foe`; `breaks`: it has seen
    another one for long enough (both of `_engage`). `paused`: a throw, a rocket or the run from a grenade has it, after
    which the fire goes on until its time is over. `ends`: something ends that fire."""
    now, count = obs.time, obs.alive.shape[0]
    seen = obs.enemies & facts.agent_alive[None, :] & obs.alive[:, None]
    nearest = jnp.where(seen, obs.squared_distance, jnp.inf).argmin(axis=1)
    who = jnp.where(seen.any(axis=1), nearest, state.lost_who).astype(jnp.int32)
    unknown = jnp.isneginf(know.known_at)
    known_since = jnp.where(unknown, jnp.nan, jnp.where(jnp.isnan(state.known_since), now, state.known_since))
    loaded = _loaded(obs)[1]
    wants = begins & loaded & ~paused & ~ends
    draws = jax.random.uniform(jax.random.fold_in(key, 3), (3, count))
    going = (now < state.suppress_until - _SLACK) & obs.alive & obs.active & loaded
    going &= ~breaks & ~ends
    until = jnp.where(
        going, state.suppress_until, jnp.where(wants, now + _between(SUPPRESS_SECONDS, draws[0]), -jnp.inf)
    )
    fires = (going | wants) & ~paused
    # While it fires the place stays the one it began with.
    lost_at = know.where_at[jnp.arange(count), jnp.maximum(foe, 0)]
    at = jnp.where(going[:, None], state.suppress_from, lost_at)
    (side, turn), (up, nod) = SWING
    noise = SWING_NOISE * (2.0 * draws[1:] - 1.0)
    swing = jnp.stack([side * jnp.sin(turn * now) + noise[0], up * jnp.cos(nod * now) + noise[1]], axis=-1)
    off = jnp.degrees(
        jnp.arctan(swing / jnp.maximum(jnp.linalg.norm(at - obs.positions[obs.players], axis=-1), 1.0)[:, None])
    )
    return (
        jnp.where(fires[:, None], at, jnp.nan),
        off,
        _Lost(who, known_since, until, at),
    )


def _hiding_spot(tables: StockTables, obs: TeamObservations, enemy_at: Any) -> Any:
    """The cover each bot runs to (P, -1 for none): the farthest of its listed spots that is no farther than its enemy.
    `enemy_at` (P) is the area each bot last knew its enemy in, -1 for no enemy: then the farthest of all."""
    near = tables.cover[_row(tables, obs.nav_area)]
    column, here = _row(tables, near), obs.positions[obs.players]
    spots = jnp.where(near >= 0, tables.spot_counts[column], 0)
    listed = (near >= 0) & (jnp.cumsum(spots, axis=1) - spots <= COVER_LISTED)
    away = jnp.linalg.norm(tables.centers[column] - here[:, None], axis=-1)
    threat = jnp.linalg.norm(tables.centers[_row(tables, enemy_at)] - here, axis=-1)
    fits = listed & (away <= jnp.where(enemy_at < 0, jnp.inf, threat)[:, None])
    mine, best = jnp.arange(near.shape[0]), jnp.where(fits, away, -jnp.inf).argmax(axis=1)
    before = jnp.where(listed & (away > away[mine, best][:, None]), spots, 0).sum(axis=1)
    return jnp.where(fits.any(axis=1) & (before < COVER_TRIES), near[mine, best], -1).astype(jnp.int32)


def _way_off(tables: StockTables, obs: TeamObservations, enemy: Any) -> Any:
    """Where each bot without cover runs from its `enemy` (P x 3): an area, -1 where it can go nowhere."""
    ends = tables.retreat[_row(tables, obs.nav_area)]
    away = jnp.linalg.norm(tables.centers[_row(tables, ends)] - enemy[:, None], axis=-1)
    best = jnp.where(ends >= 0, away, -jnp.inf).argmax(axis=1)
    return ends[jnp.arange(ends.shape[0]), best].astype(jnp.int32)


def _flee(
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    settings: StockSettings,
    spot: Any,
) -> tuple[Any, Any, Any]:
    """Which grenades and charges on the ground each bot has in view since when, where it runs to from one of them (P,
    -1 for nowhere), and until when. It decides once for each time one comes into view."""
    now, live = obs.time, obs.alive & obs.active
    since = jnp.where(live[:, None] & facts.danger_seen, jnp.minimum(state.danger_since, now), jnp.inf)
    before = jnp.where(jnp.isnan(state.time), -jnp.inf, state.time)
    # Each bot's own time, by its arousal.
    recognise = jnp.asarray(settings.recognise)[..., None] - _SLACK
    knows = now - since >= recognise
    new = knows & ~(before - state.danger_since >= recognise)
    runs = (new & (facts.danger_away < FLEE_WITHIN)).any(axis=1)
    going = live & (now < state.flee_until - _SLACK) & (obs.nav_area != state.flee_to)
    to = jnp.where(runs, spot, jnp.where(going, state.flee_to, -1))
    until = jnp.where(runs, now + COVER_FOR, jnp.where(going, state.flee_until, -jnp.inf))
    return since, to.astype(jnp.int32), jnp.where(to >= 0, until, -jnp.inf)


def _take_cover(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations, state: StockState, fights: Any, spot: Any, way_off: Any, unseen: Any
) -> tuple[Any, Any, Any, Any]:
    """Where each bot goes to reload (P, -1 for nowhere), until when, who reloads now, and who runs off for want of
    cover. `spot` and `way_off` (P): its cover now, and where it runs without one. `unseen`: its fight sees no enemy and
    nothing of it is under way."""
    now = obs.time
    rounds = jnp.round(obs.ammo_estimate)
    some = obs.alive & obs.active & (obs.magazines > 0)
    low = some & (rounds < LOW_ROUNDS * obs.magazine_size)
    soon = some & (rounds < UNSEEN_LOW_ROUNDS * obs.magazine_size)
    going = soon & (state.cover_until > -jnp.inf)
    # A throw under way ends first.
    starts = (low | (soon & unseen)) & ~going & fights & ~obs.reloading & (now >= state.throw_until - _SLACK)
    # Above the lower limit a bot reloads where it stands if that is its cover, and else retreats without one.
    early = starts & ~low
    stays = early & (spot == obs.nav_area)
    runs_off = jnp.where(starts, jnp.where(early, ~stays, spot < 0), going & state.runs_off)
    cover = jnp.where(starts, jnp.where(runs_off, way_off, spot), jnp.where(going, state.cover, -1)).astype(jnp.int32)
    lasts = jnp.where(runs_off, RETREAT_FOR, COVER_FOR)
    until = jnp.where(starts, now + lasts, jnp.where(going, state.cover_until, -jnp.inf))
    ready = (cover < 0) | (obs.nav_area == cover) | (now >= until - _SLACK)
    return cover, until, (starts | going) & ready & ~obs.reloading, runs_off


def _scared(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations,
    state: StockState,
    arousal: Any,
    fights: Any,
    keeps: Any,
    strikes: Any,
    asks: Any,
    spot: Any,
    way_off: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Which bots attack, which are too aroused for that and retreat, where those go (P, -1 for nowhere) until when, and
    which of them run off for want of cover. `keeps`: an attack under way still has its enemy; `strikes`: one can begin
    now; `asks`: the fight decides anew, which it does not while a chase or the fire at a lost enemy's place runs above
    it; `spot` and `way_off`: as in `_take_cover`."""
    now = obs.time
    going = state.scared & obs.alive & obs.active & (state.cover >= 0)
    keeps_spot = going & ~state.runs_off & (now < state.cover_until - (COVER_FOR - SPOT_KEPT) - _SLACK)
    going &= (obs.nav_area != state.cover) & (now < state.cover_until - _SLACK)
    attacks = fights & state.attacks & keeps
    afraid = fights & ~attacks & ~going & (asks | state.scared) & (arousal >= SCARED)
    # A bot that arrived asks again, and gets the same spot for a while.
    stays = going | (afraid & keeps_spot)
    runs_off = jnp.where(stays, state.runs_off, afraid & (spot < 0))
    to = jnp.where(stays, state.cover, jnp.where(afraid, jnp.where(runs_off, way_off, spot), -1))
    until = jnp.where(stays, state.cover_until, now + jnp.where(runs_off, RETREAT_FOR, COVER_FOR))
    until = jnp.where(to >= 0, until, -jnp.inf)
    return attacks | (fights & strikes & ~afraid & ~going), afraid | going, to.astype(jnp.int32), until, runs_off


# What a bot does in an attack: nothing yet, walks to its firing position, fires from there, advances, fires where it
# is, has done all that; and, after it lost its enemy, walks to such a position.
NO_FIGHT, INTO_COVER, FROM_COVER, ADVANCE, PLACE, OVER, SEARCH = range(7)


def _is_still(obs: TeamObservations, state: StockState) -> Any:
    """Whether each bot lives and neither moved nor reloads since the last call."""
    gone = jnp.linalg.norm(obs.positions[obs.players] - state.positions[obs.players], axis=1)
    still = obs.alive & (gone <= jnp.nan_to_num(obs.time - state.time) * STILL_UNDER)
    if obs.reloading is not None:
        still &= ~obs.reloading
    return still


def _still_since(obs: TeamObservations, state: StockState) -> Any:
    """Since when each bot hasn't moved or reloaded."""
    return jnp.where(_is_still(obs, state), state.still_since, obs.time)


def _idle_kill(  # noqa: PLR0917 - the pieces of one call
    tables: StockTables, obs: TeamObservations, facts: StockFacts, state: StockState, foes: Any, busy: Any
) -> tuple[Any, Any]:
    """Since when each bot is idle, and whether the game kills it now (`CINSNextBot::UpdateIdleStatus`, 0x738130,
    and `CINSBotMainAction::Update`, 0x743aa0). `busy`: it shoots, starts an action, has come to life or holds a place
    that it guards, each of which ends its idle time. It dies only where no living enemy's area potentially sees its
    own (`CNavArea::IsPotentiallyVisibleToTeam`, 0x4af7c0)."""
    since = jnp.where(_is_still(obs, state) & ~busy, state.idle_since, obs.time)
    mine, theirs = obs.nav_area[:, None], facts.agent_area[None, :]
    open_to = _bit(tables.sees, _row(tables, mine), _row(tables, theirs)) | (mine == theirs)
    unseen = ~(open_to & foes[None, :]).any(axis=1)
    return since, obs.alive & obs.active & (obs.nav_area >= 0) & (obs.time - since > IDLE_KILL) & unseen


def _firing_position(
    tables: StockTables, obs: TeamObservations, facts: StockFacts, enemy: Any, enemy_at: Any, *, ahead: bool
) -> Any:
    """The area of each bot's firing position against its `enemy` (P x 3, in the area `enemy_at`), -1 for none. With
    `ahead` it is the farthest that fits of the listed spots in front of the bot, else of those in any direction."""
    here = obs.positions[obs.players]
    near = tables.cover[_row(tables, obs.nav_area)]
    column = _row(tables, near)
    spots_in = jnp.where(near >= 0, tables.spot_counts[column], 0)
    listed = (near >= 0) & (jnp.cumsum(spots_in, axis=1) - spots_in <= COVER_LISTED)
    spots = tables.centers[column]
    way, line = spots - here[:, None], enemy - here
    away, threat = jnp.linalg.norm(way, axis=-1), jnp.linalg.norm(line, axis=-1)
    # The view of a player that no motor turns leads to its enemy.
    view = bearings(line)
    if facts.view is not None:
        view = jnp.where(jnp.isnan(facts.view), view, facts.view)
    view = _directions(view)
    front = listed & (((way * view[:, None]).sum(axis=-1) > SPOT_AHEAD) | (not ahead))
    fits = front & (away < threat[:, None])
    fits &= (way * line[:, None]).sum(axis=-1) >= ATTACK_CONE * away * threat[:, None]
    fits &= _bit(tables.sees, column, _row(tables, enemy_at)[:, None])
    fits &= (tables.covers[column] & cover_direction(enemy[:, None] - spots)) != 0
    mates = jnp.linalg.norm(spots[:, :, None] - here[None, None], axis=-1) < SPOT_FREE
    fits &= ~(mates & obs.alive & ~jnp.eye(here.shape[0], dtype=jnp.bool_)[:, None]).any(axis=-1)
    fits &= (enemy_at >= 0)[:, None]
    # The bot tries the farthest first, and only so many.
    mine, best = jnp.arange(near.shape[0]), jnp.where(fits, away, -jnp.inf).argmax(axis=1)
    before = jnp.where(front & (away > away[mine, best][:, None]), spots_in, 0).sum(axis=1)
    return jnp.where(fits.any(axis=1) & (before < COVER_TRIES), near[mine, best], -1).astype(jnp.int32)


class _Fight(NamedTuple):
    """The fields of `StockState` that an attack keeps."""

    fight: Any
    fight_at: Any
    fight_until: Any
    fight_low: Any
    fight_from: Any
    fight_leg: Any
    post: Any
    post_until: Any
    still_since: Any


class _Moves(NamedTuple):
    """What an attack asks of each bot: the area it goes to (-1: stands), whether it sprints there, whether it fires no
    shot, and its stance (-1: that of its fight)."""

    area: Any
    sprints: Any
    holds: Any
    stance: Any


def _fight(  # noqa: PLR0915 - one decision, in the engine's order
    tables: StockTables,
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    *,
    fights: Any,
    attacks: Any,
    begins: Any,
    sees: Any,
    enemy: Any,
    enemy_at: Any,
    still_since: Any,
    posture: Any,
    stage: Any,
    key: jax.Array,
) -> tuple[_Fight, _Moves]:
    """How each bot that `fights`, with nothing else to do first, moves against its `enemy` (P x 3, in the area
    `enemy_at`). `attacks`: in an attack, which `begins` now. `posture`: the stance of its fight in place."""
    now, here = obs.time, obs.positions[obs.players]
    draws = jax.random.uniform(jax.random.fold_in(key, 6), (2, fights.shape[0]))
    ranges = jnp.asarray(RIFLE_RANGES) if facts.gun_attacks is None else facts.gun_attacks[obs.players]
    guns = jnp.asarray(RIFLE_MOVES) if facts.gun_moves is None else facts.gun_moves[obs.players]
    share, dashes, sets_out, stops = (guns[..., i] for i in range(4))
    away, desired = jnp.linalg.norm(enemy - here, axis=1), ranges[..., 1]
    far = away > desired
    # Each bot's own phase of the timers.
    legs, asks = (
        jnp.floor(now / every + obs.players * 0.618034) > jnp.floor(state.time / every + obs.players * 0.618034)
        for every in (LEG_EVERY, PLACE_ASKS)
    )
    suppressed = jnp.zeros_like(fights) if obs.suppression is None else obs.suppression > SUPPRESSED

    attacks, begins = attacks & fights, begins & fights
    was = jnp.where(attacks & ~begins, state.fight, NO_FIGHT)
    begins |= attacks & ((was == NO_FIGHT) | (was == SEARCH))
    searches = fights & ~attacks & ~sees
    # It gets the position that it chose last for a while, without a new test (`CINSNextBot::GetAttackCover`).
    keeps = (state.post >= 0) & (now < state.post_until - _SLACK)
    front = jnp.where(keeps, state.post, _firing_position(tables, obs, facts, enemy, enemy_at, ahead=True))
    spot = jnp.where(front < 0, _firing_position(tables, obs, facts, enemy, enemy_at, ahead=False), front)
    at = jnp.where(begins, front, jnp.where(searches, spot, state.fight_at))
    finds = ((begins & (front >= 0)) | (searches & (spot >= 0))) & ~keeps
    post, post_until = jnp.where(finds, at, state.post), jnp.where(finds, now + SPOT_KEPT, state.post_until)
    first = jnp.where(front >= 0, INTO_COVER, jnp.where(far & (sets_out > 0), ADVANCE, PLACE))
    fight = jnp.where(begins, first, jnp.where(searches, SEARCH, was))
    still_since = jnp.where(begins, now, still_since)

    there = obs.nav_area == at
    arrives = (fight == INTO_COVER) & there
    fight = jnp.where((fight == INTO_COVER) & ~there & (now - still_since > WAY_STANDS), OVER, fight)
    fight = jnp.where(arrives, FROM_COVER, fight)
    fight = jnp.where((fight == ADVANCE) & (away < LEG_ENDS) & (stops > 0), PLACE, fight)
    places = (fight == PLACE) & (begins | (was != PLACE))
    fight = jnp.where((fight == PLACE) & ~places & (now >= state.fight_until - _SLACK), OVER, fight)
    fight = jnp.where((fight == PLACE) & ~places & ~sees & asks, ADVANCE, fight)

    # At its position it changes its posture.
    low = jnp.where(arrives, now, state.fight_low)
    turns = (fight == FROM_COVER) & ~arrives & (now >= state.fight_until - _SLACK)
    clear = sees | _bit(tables.sees, _row(tables, obs.nav_area), _row(tables, enemy_at))
    rises = turns & ~jnp.isinf(low) & clear & ~suppressed
    low = jnp.where(rises, jnp.inf, jnp.where(turns & jnp.isinf(low), now, low))
    fight = jnp.where((fight == FROM_COVER) & (now - low > COVER_LOW), OVER, fight)

    until = jnp.where(places, now + _between(IN_PLACE, draws[0]), state.fight_until)
    until = jnp.where(arrives, now + COVER_FIRST, until)
    until = jnp.where(turns, now + _between(COVER_POSTURE, draws[1]), until)

    # An advance: the next leg begins at once without the enemy in sight, and else after the last one.
    gone = jnp.linalg.norm(here[:, :2] - state.fight_from, axis=1) >= state.fight_leg
    starts = (fight == ADVANCE) & ((begins | (was != ADVANCE)) | (legs & (gone | ~sees)))
    leg = jnp.where(starts, jnp.where(far, desired, share * away), state.fight_leg)
    origin = jnp.where(starts[:, None], here[:, :2], state.fight_from)
    walks = (fight == ADVANCE) & (starts | ~gone) & (leg > 0) & _goes_to(tables, stage, enemy_at)

    to_spot = ((fight == INTO_COVER) | (fight == SEARCH)) & (at >= 0) & ~there
    area = jnp.where(to_spot, at, jnp.where(walks, enemy_at, -1))
    dash = (fight == ADVANCE) & (dashes > 0) & far
    stance = jnp.where(fight == FROM_COVER, jnp.where(jnp.isinf(low), 0, _CROUCH), -1)
    # Within the desired range a bot with a rifle keeps its posture on the way, one that dashes beyond it stands.
    stance = jnp.where(fight == ADVANCE, jnp.where(far | (dashes > 0), 0, posture), stance)
    moves = _Moves(
        area.astype(jnp.int32),
        ((fight == INTO_COVER) & (far | ~sees)) | dash,
        ((fight == INTO_COVER) & far) | dash | (fight == OVER),
        jnp.where(fight == INTO_COVER, 0, stance),
    )
    kept = (post.astype(jnp.int32), post_until)
    new = _Fight(fight.astype(jnp.int8), at.astype(jnp.int32), until, low, origin, leg, *kept, still_since)
    return new, moves


class _Walk(NamedTuple):
    """The fields of `StockState` for the walk under way."""

    walk_to: Any
    walk_rank: Any
    walk_leg: Any


def _path_turns(now: Any, since: Any, bots: Any, count: int) -> Any:
    """Which of `count` bots had their turn for a new path after `since` and up to `now`, all of them with `since` NaN:
    before a round starts every bot had one. `bots`: how many there are."""
    ahead = jnp.arange(count) * PATH_EVERY / (bots + 1)
    return ~(jnp.floor((now - ahead + _SLACK) / PATH_EVERY) <= jnp.floor((since - ahead + _SLACK) / PATH_EVERY))


def _walk(
    state: StockState,
    here: Any,
    position: Any,
    *,
    asks: Any,
    rank: Any,
    leg: Any,
    fight: _Fight,
    ends: Any,
    turn: Any = True,
) -> _Walk:
    """The walk each bot is on. `asks`: the area it is asked to go to now (-1: none), with its `rank`, for `leg` units
    from `fight_from` of `fight`. `ends`: something ends the walk under way before that. `here`: the area it is in.
    `turn`: its legs can find the path to another place now."""
    gone = jnp.linalg.norm(position[:, :2] - state.fight_from, axis=1) >= state.walk_leg
    under_way = (state.walk_to >= 0) & (state.walk_to != here) & ~gone & ~ends
    takes = (asks >= 0) & (asks != here) & (~under_way | (rank >= state.walk_rank))
    takes &= turn | ((state.walk_to >= 0) & (asks == state.walk_to))  # it has the path there already
    # A leg is measured from where the last advance began: a new advance takes the place of the old leg.
    under_way &= jnp.isinf(state.walk_leg) | (fight.fight_from == state.fight_from).all(axis=1)
    return _Walk(
        jnp.where(takes, asks, jnp.where(under_way, state.walk_to, -1)).astype(jnp.int32),
        jnp.where(takes, rank, state.walk_rank).astype(jnp.int8),
        jnp.where(takes, leg, state.walk_leg),
    )


class _Throws(NamedTuple):
    """The throws of this call (`kind` and `area`, -1 for none) and the `StockState` fields of the same names."""

    named: Any
    named_at: Any
    named_until: Any
    thrown: Any
    point_at: Any
    death_area: Any
    death_load: Any
    death_at: Any
    think_at: Any
    tries: Any
    throw_at: Any
    throw_until: Any


@functools.cache
def _throw_seconds() -> tuple[float, ...]:
    """The seconds from the press until a grenade of each kind leaves the hand of a stock bot
    (`mapgen.sim.throwtimes`)."""
    times = [throwtimes.of(None, kind) for kind in ALL_KINDS]
    return tuple(0.0 if of is None else float(of.release(0, BOT_PRIME_RATE, STOCK_PRESS_SECONDS)) for of in times)


def _killers_places(obs: TeamObservations, facts: StockFacts, state: StockState) -> tuple[Any, Any, tuple[Any, ...]]:
    """The areas of the killers that the bots which just died name for smoke and for what a lost enemy gets (P, -1 for
    none), and `death_area`, `death_load` and `death_at`."""
    now = obs.time
    died = ~facts.agent_alive[obs.players] & ~jnp.isinf(state.alive_since[obs.players])
    there = state.death_area[None, :] == obs.nav_area[:, None]
    load = jnp.where(there, state.death_load - DEATH_FALLS * (now - state.death_at), 0.0).max(axis=1, initial=0.0)
    marks = (
        jnp.where(died, obs.nav_area, state.death_area).astype(jnp.int32),
        jnp.where(died, jnp.minimum(load + DEATH_ADDS, 1.0), state.death_load),
        jnp.where(died, now, state.death_at),
    )
    if facts.killed_by is None:
        nobody = jnp.full(died.shape, -1, jnp.int32)
        return nobody, nobody, marks
    killer = jnp.maximum(facts.killed_by, 0)
    names = died & (facts.killed_by >= 0) & facts.agent_alive[killer]
    place, (smokes, burns) = facts.agent_area[killer], DEATH_NAMES
    smoked = jnp.where(names & (load > smokes), place, -1)
    return smoked, jnp.where(names & (load <= smokes) & (load > burns), place, -1), marks


def _reachable(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    looks: Any,
    fits: Any,
    ages: Any,
    middles: Any,
    radius: Any,
) -> tuple[Any, Any, Any, Any]:
    """On a map with walls: which bot (P) throws now, at which place, the point and the seconds of the flight (P x 4),
    and `StockState.tries`. `fits` and `ages` (P x N) say which of the places round `middles` with `radius` each bot
    could throw at, and since when they are named. A look goes on over the next decisions until a place is in reach or
    none is left."""
    count = looks.shape[0]
    assert facts.walls is not None
    tried = jnp.maximum(state.tries, 0)
    asks = looks & (fits.sum(axis=1) > tried)
    _, bots = jax.lax.top_k(jnp.where(asks, -state.think_at, -jnp.inf), min(TOSSES, count))
    places = jnp.take_along_axis(jnp.argsort(ages[bots], axis=1), tried[bots][:, None], axis=1)[:, 0]
    agents = facts.agent_alive.shape[0]
    others = facts.agent_alive & (jnp.arange(agents) != obs.players[bots][:, None])
    reach, points, seconds = jax.vmap(toss, in_axes=(None, 0, 0, 0, 0, None, None))(
        facts.walls,
        facts.agent_eyes[obs.players[bots]],
        middles[places],
        radius[places],
        others,
        obs.positions,
        facts.agent_eyes[:, 2] + OVER_EYE,
    )
    reach &= asks[bots]
    # Of the bots that take the same place the first throws.
    good = reach & ~jnp.tril(reach[None, :] & (places[:, None] == places[None, :]), -1).any(axis=1)
    throws = jnp.zeros(count, jnp.bool_).at[bots].set(good)
    which = jnp.zeros(count, places.dtype).at[bots].set(places)
    found = jnp.where(good[:, None], jnp.concatenate([points, seconds[:, None]], axis=1), jnp.nan)
    at = jnp.full((count, 4), jnp.nan, jnp.float32).at[bots].set(found.astype(jnp.float32))
    tried = tried.at[bots].add((asks[bots] & ~reach).astype(tried.dtype))
    goes_on = looks & ~throws & (fits.sum(axis=1) > tried)
    return throws, which, at, jnp.where(goes_on, tried, -1).astype(jnp.int32)


def _throw(  # noqa: PLR0917 - the pieces of one call
    tables: StockTables,
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    stage: Any,
    lost: Any,
    lost_at: Any,
    looks: Any,
    key: Any,
) -> tuple[Any, Any, Any, _Throws]:
    """The kind and the area of each bot's throw, -1 for none, and its point with the seconds of the flight (P x 4, NaN
    on a map without walls). `lost` (P) is the area each bot names for its lost enemy, -1 for none, and `lost_at` (P x
    3) the place in it; `looks` says who looks for a place to throw at now."""
    now, count = obs.time, obs.alive.shape[0]
    live = obs.alive & obs.active

    def apart(a: Any, b: Any) -> Any:
        return jnp.linalg.norm(a[:, None] - b[None, :], axis=-1)

    draws = jax.random.uniform(jax.random.fold_in(key, 4), (6, count))
    radius, lasts = jnp.repeat(jnp.asarray([part[1:] for part in NAMED], jnp.float32), count, axis=0).T
    points = obs.counterattack & live.any() & (now >= state.point_at - _SLACK)
    smoked, burned, deaths = _killers_places(obs, facts, state)
    at_point = [
        _pick(places, stage, draw) for places, draw in zip((tables.around, tables.zone_areas), draws[:2], strict=True)
    ]
    new = jnp.concatenate([lost, smoked, burned, *(jnp.where(points, at, -1) for at in at_point)])
    killers = obs.positions[jnp.maximum(-1 if facts.killed_by is None else facts.killed_by, 0)]
    killers = jnp.broadcast_to(killers, (count, 3))
    spots = [_somewhere_in(tables, at, two) for at, two in zip(at_point, (draws[2:4], draws[4:]), strict=True)]
    # A place that overlaps one that is still named is not named. A point is named again as its time ends, so a name
    # does not stand in the way in its last moment.
    wide, middle = radius[:, None] + radius[None, :], jnp.concatenate([lost_at, killers, killers, *spots])
    stands = (state.named >= 0) & (now < state.named_until - _SLACK)
    asks = (new >= 0) & ~(stands[None, :] & (apart(middle, state.named_at) < wide)).any(axis=1)
    # Of those of one moment the first in the list goes before the others.
    near = apart(middle, middle) < wide
    adds = jnp.zeros(asks.shape, jnp.bool_)
    for _ in range(NAMED_PASSES):
        firsts = asks & ~(jnp.tril(near, -1) & asks[None, :]).any(axis=1)
        adds |= firsts
        asks &= ~(near & firsts[None, :]).any(axis=1)
    named = jnp.where(adds, new, state.named)
    named_at = jnp.where(adds[:, None], middle, state.named_at).astype(jnp.float32)
    until = jnp.where(adds, now + lasts, state.named_until)
    thrown = state.thrown & ~adds

    held = jnp.zeros((count, INCENDIARY + 1), jnp.bool_).at[:, : obs.explosives.shape[1]].set(obs.explosives > 0)
    # What each bot would throw at each place: the first kind of the list that it holds.
    kinds = jnp.stack(
        [
            jnp.where(
                held[:, jnp.asarray(of)].any(axis=1), jnp.asarray(of)[held[:, jnp.asarray(of)].argmax(axis=1)], -1
            )
            for of, *_ in NAMED
        ],
        axis=1,
    )[:, jnp.repeat(jnp.arange(len(NAMED)), count)]
    away = apart(obs.positions[obs.players], named_at)
    clear = (~live[:, None] | (away >= radius + MATE_MARGIN)).all(axis=0)
    fits = (named >= 0) & (now <= until) & ~thrown & clear & (kinds >= 0) & (away <= THROW_RANGE + radius)
    tries, at = jnp.full(count, -1, jnp.int32), jnp.full((count, 4), jnp.nan, jnp.float32)
    if facts.walls is None:
        fits &= _bit(tables.throws, _row(tables, obs.nav_area)[:, None], _row(tables, named)[None, :])
    ages = jnp.where(fits, until - lasts, jnp.inf)
    # Each bot takes the oldest place, and of the bots that take the same one the first throws.
    if facts.walls is None:
        which = ages.argmin(axis=1)
        throws = looks & fits.any(axis=1)
        throws &= ~jnp.tril(throws[None, :] & (which[:, None] == which[None, :]), -1).any(axis=1)
    else:
        throws, which, at, tries = _reachable(obs, facts, state, looks, fits, ages, named_at, radius)
    kind = jnp.where(throws, kinds[jnp.arange(count), which], -1).astype(jnp.int32)
    area = jnp.where(throws, named[which], -1).astype(jnp.int32)
    return (
        kind,
        area,
        at,
        _Throws(
            named,
            named_at,
            until,
            thrown.at[jnp.where(throws, which, named.shape[0])].set(True, mode="drop"),
            jnp.where(points, now + POINT_FOR, state.point_at),
            *deaths,
            state.think_at,
            tries,
            jnp.where(throws, now, jnp.where(live, state.throw_at, -jnp.inf)),
            jnp.where(
                throws,
                now + jnp.asarray(_throw_seconds(), jnp.float32)[jnp.maximum(kind, 0)],
                jnp.where(live, state.throw_until, -jnp.inf),
            ),
        ),
    )


def _stand_flashed(
    obs: TeamObservations, facts: StockFacts, state: StockState, orders: TeamOrders, new: StockState
) -> tuple[TeamOrders, StockState]:
    """The orders and the state with the bots that a flash stops: the game suspends all that they do. Such a bot goes on
    with the walk under way or stands, in the stance it has. It does not aim, turn, fire, reload or throw, and begins no
    callout. It goes on seeing and hearing, keeps its task, and aims anew afterwards, with the wait before the first
    shot."""
    if facts.flashed is None:
        return orders, new
    off = facts.flashed & obs.alive & obs.active

    def held(value: Any, other: Any) -> Any:
        return None if value is None else jnp.where(off, other, value).astype(value.dtype)

    listed = {name: jnp.where(off[:, None], getattr(state, name), getattr(new, name)) for name in _Places._fields}

    # Nothing asks for a walk meanwhile, and the one under way goes on to its end.
    count = obs.alive.shape[0]
    walk = _walk(
        state,
        obs.nav_area,
        obs.positions[obs.players],
        asks=jnp.full(count, -1, jnp.int32),
        rank=state.walk_rank,
        leg=state.walk_leg,
        fight=_Fight(*(getattr(state, name) for name in _Fight._fields)),
        ends=jnp.zeros(count, jnp.bool_),
    )
    walked = {name: held(getattr(new, name), value) for name, value in walk._asdict().items()}
    orders = orders._replace(
        move_area=held(
            orders.move_area,
            jnp.where(walk.walk_to >= 0, walk.walk_to, obs.nav_area if facts.halt is None else facts.halt),
        ),
        stance=held(orders.stance, facts.agent_stance[obs.players]),
        aim_agent=held(orders.aim_agent, -1),
        fire=held(orders.fire, False),
        reload=held(orders.reload, False),
        throw_kind=held(orders.throw_kind, -1),
        throw_area=held(orders.throw_area, -1),
        look=None if orders.look is None else jnp.where(off[:, None], 0.0, orders.look),
        suppress_at=None if orders.suppress_at is None else jnp.where(off[:, None], jnp.nan, orders.suppress_at),
    )
    task = ("mode", "in_combat", "area", "stage", "leave_at", "called", "counter_since", "look_after")
    new = new._replace(
        **{name: held(getattr(new, name), getattr(state, name)) for name in task},
        **listed,
        **walked,
        fight_from=jnp.where(off[:, None], state.fight_from, new.fight_from),
        fight_leg=held(new.fight_leg, state.fight_leg),
        target=held(new.target, -1),
        aware=held(new.aware, False),
        burst_end=held(new.burst_end, -jnp.inf),
        fired_at=held(new.fired_at, state.fired_at),
    )
    return orders, new


class _Posture(NamedTuple):
    """The posture each bot keeps (the `StockState` fields of the same names)."""

    sprints: Any
    low: Any
    low_until: Any
    silhouette_at: Any


def _scan(obs: TeamObservations, facts: StockFacts, state: StockState, settings: StockSettings) -> tuple[Any, Any]:
    """The silhouette of each agent for each bot (P x A), and when the next scan is. An agent without a clear line is
    `UNREAD`: one that the bot does not see and whose nav area its own does not see."""
    now, passed = obs.time, obs.time - state.time
    moved = jnp.linalg.norm((obs.positions - state.positions)[:, :2], axis=1)
    moves = moved > silhouettes.MOVES_OVER * jnp.where(passed > 0, passed, jnp.inf)
    light = facts.agent_light if facts.agent_shade is None else facts.agent_shade
    sorting = silhouettes.SETTINGS._replace(
        low=settings.light_low, medium=settings.light_medium, close=settings.dark_near
    )
    kind = silhouettes.kinds(light[obs.players], light, jnp.sqrt(obs.squared_distance), moves, sorting)
    kind = jnp.where(obs.enemies | facts.agent_open, kind, silhouettes.UNREAD).astype(jnp.int8)
    due = now >= state.scan_at - _SLACK
    return (
        jnp.where(due[:, None], kind, state.silhouettes),
        jnp.where(due, now + silhouettes.SETTINGS.every, state.scan_at),
    )


def _dark_silhouette(
    obs: TeamObservations, facts: StockFacts, state: StockState, settings: StockSettings, who: Any
) -> Any:
    """Whether the agent `who` (P) is a dark silhouette near each bot."""
    passed = obs.time - state.time
    speed = jnp.linalg.norm((obs.positions - state.positions)[:, :2], axis=1) / jnp.where(passed > 0, passed, jnp.inf)
    light = facts.agent_light
    return (
        (light[obs.players] > settings.light_medium)
        & (light[who] < settings.light_low)
        & (speed[who] <= STILL_SPEED)
        & (jnp.sqrt(obs.squared_distance[jnp.arange(who.shape[0]), who]) < settings.dark_near)
    )


def _postures(  # noqa: PLR0917 - the pieces of one call
    tables: StockTables,
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    mode: Any,
    area: Any,
    key: jax.Array,
    *,
    target: Any,
    settled: Any,
    recognise: Any,
    settings: StockSettings,
) -> _Posture:
    """The posture of each bot on its way to `area` (P, -1 for none). An attack on the `target` it recognised (P, -1 for
    none), a reload and the crouch at a hiding spot (`settled`) end a sprint and a low posture. `recognise`: the seconds
    until a bot recognises an enemy."""
    now, aware = obs.time, target >= 0
    reloads = jnp.zeros_like(settled) if obs.reloading is None else obs.reloading
    stops = aware | settled | reloads
    goal, at = _row(tables, area), obs.positions[obs.players]
    far = jnp.linalg.norm(tables.centers[goal] - at, axis=1) > HURRY_OVER
    same = (area == state.area) & (mode == state.mode)
    if facts.path_left is not None:
        # The path is that of the last decision's goal.
        known = (mode == LOOK) & same & ~jnp.isnan(facts.path_left)
        looks = (facts.path_left > HURRY_PATH) | (far & (facts.path_left >= CALM_PATH))
        far = jnp.where(known, looks, far)
    here = _row(tables, obs.nav_area)
    asks = (area >= 0) & (far | ((mode == RETAKE) & ~_bit(tables.sees, here, goal)))
    requested = (area >= 0) & ((mode == LOOK) | (mode == RETAKE) | (mode == COMBAT))
    # Each bot's own phase of the timer: the golden ratio spreads them.
    last, slot = (jnp.floor(t / RUN_AGAIN + obs.players * 0.618034) for t in (state.time, now))
    ends = requested & (~same | (slot > last))
    if facts.leaps is not None:
        # The path follower sets the run posture on the way to a ledge or a gap (`CINSPathFollower::Update`).
        ends |= (area >= 0) & facts.leaps
    # The low posture of an excited bot on its way to a place to investigate.
    level = jnp.floor(state.arousal)
    excited = level > LOW_OVER
    if obs.suppression is not None:
        excited |= obs.suppression > SUPPRESSED
    excited &= (mode == LOOK) & same & (slot > last)
    if facts.leaps is not None:
        excited &= ~facts.leaps
    low = jnp.where(ends, 0, state.low)
    low = jnp.where(excited, jnp.where(level < PRONE_FROM, _CROUCH, _PRONE), low)
    low = jnp.where(asks | stops, 0, low)
    # The posture for a dark silhouette, at the first sight of it. The attack begins later and cannot replace it.
    due = aware & (now >= state.silhouette_at - _SLACK)
    stands = facts.agent_stance[obs.players] == 0
    since = state.known_since[jnp.arange(target.shape[0]), jnp.maximum(state.target, 0)]
    fought = (state.target >= 0) & (state.time - since >= recognise - _SLACK)
    dark = (
        due & ~fought & stands & ~state.sprints & _dark_silhouette(obs, facts, state, settings, jnp.maximum(target, 0))
    )
    prone = idle_draw(obs.players, server_clock(facts.round_key) + now, 1.0) > DARK_PRONE_OVER
    draw = jax.random.uniform(jax.random.fold_in(key, 3), dark.shape)
    seconds = jnp.where(prone, _between(DARK_PRONE, draw), _between(DARK_CROUCH, draw))
    held = (now < state.low_until - _SLACK) & ~reloads
    until = jnp.where(dark & ~held & ~reloads, now + seconds, jnp.where(held, state.low_until, -jnp.inf))
    low = jnp.where(held, state.low, jnp.where(dark & ~reloads, jnp.where(prone, _PRONE, _CROUCH), low))
    return _Posture(
        (asks | (state.sprints & ~ends)) & ~stops & jnp.isneginf(until),
        low.astype(jnp.int8),
        until,
        jnp.where(due, now + SILHOUETTE_EVERY, state.silhouette_at),
    )
