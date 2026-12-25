"""Alerting, target selection, aim tracking, and rocket helpers for the stock-defender policy."""

from __future__ import annotations

import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim import (
    bullet_hits,
    live_classes,
)
from mapgen.sim._jaxstock_tables import (
    _SLACK,
    AIM_FAR,
    AIMS_AT,
    AROUSAL_EVERY,
    AROUSAL_MIDDLE,
    BLOAT,
    BLOAT_FADE,
    BLOAT_RANGE,
    BLOAT_SEEN,
    BONE,
    CLOCK_SEED,
    CLOCK_SPAN,
    COMBAT_FOR,
    DEATH_CHANCE,
    DROP_FACTORS,
    DROP_HIGH,
    DROP_LOW,
    DROPS_FIRE_FROM,
    EYES,
    FIRED_LATELY,
    GUT,
    HEAD_ERROR,
    HEAD_RENEWS,
    HOLDER,
    HULL_MIDDLE,
    HULL_UP,
    IDLE_SLOT,
    IN_COMBAT,
    LOOK_ASKED,
    LOOK_LASTS,
    LOOK_ON,
    LOOK_SETTLES,
    PLACE_APART,
    PLACE_DONE,
    PLACE_FOR,
    POINT_BLANK,
    POSTURES,
    RIFLE_RANGES,
    ROCKET_AFTER,
    ROCKET_AIM,
    ROCKET_GRACE,
    ROCKET_LIMIT,
    ROCKET_NEAREST,
    SCARED_LOOK_LASTS,
    SHOT_CHANCE,
    SHOT_OPEN,
    SHOT_RANGE,
    SHOT_SEEN,
    SHOT_WAIT,
    STEADY,
    STEP_WAIT,
    SUPPRESSED,
    TARGET_WIDTH,
    TOLERANCE,
    Places,
    StockSettings,
    StockState,
    StockTables,
    _bit,
    _row,
)
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import DANGERS, LAUNCHER
from mapgen.sim.guns import BOT_DRAW_RATE
from mapgen.sim.jaxbatch import STAND_EYE_HEIGHT
from mapgen.sim.jaxguns import DRAW_SECONDS
from mapgen.sim.jaxmotor import (
    HEAD_TICKS,
)
from mapgen.sim.level0guns import launcher_values
from mapgen.sim.policy import (
    StockFacts,
    TeamObservations,
)
from mapgen.sim.stepperception import STEP_EVERY, told_steps


@functools.cache
def _holder_class() -> int:
    """The number of the class `HOLDER` in the kits."""
    return live_classes.names(live_classes.load()).index(HOLDER)


def server_clock(key: Any) -> Any:
    """The time on the server's clock, seconds since it loaded the map, when the round with this key begins: any moment
    of `CLOCK_SPAN`. All bots of a round share it, as in the game, so in each round other bots draw a low number.
    0 without a key."""
    if key is None:
        return 0.0
    return jax.random.uniform(jax.random.fold_in(key, CLOCK_SEED), maxval=CLOCK_SPAN)


def idle_draw(agent: Any, now: Any, seconds: float = IDLE_SLOT) -> Any:
    """The number from 0 to 1 the game draws for a bot in each slot of `seconds`; under 0.5, which is a third of
    the slots, an idle bot guards a spawn point (`CINSNextBot::TransientlyConsistentRandomValue`). `now` is the time on
    the server's clock, which runs on from round to round."""
    slot = jnp.floor(now / seconds + _SLACK) + 1.0
    return jnp.abs(jnp.cos((agent + 1) * slot))


def _pick(places: Places, stage: Any, draw: Any) -> Any:
    """A place of the stage for each uniform number of `draw`, -1 when the stage has none."""
    at = (draw[:, None] * places.total[stage] >= places.running[stage][None, :]).sum(axis=1)
    picked = places.areas[stage][jnp.clip(at, 0, places.areas.shape[1] - 1)]
    return jnp.where(places.total[stage] > 0, picked, -1)


def _goes_to(tables: StockTables, stage: Any, area: Any) -> Any:
    """Whether the defenders of the stage can go to each `area` (any shape)."""
    at = jnp.clip(jnp.searchsorted(tables.reach, area, method="scan_unrolled"), 0, tables.reach.shape[0] - 1)
    return (tables.reach[at] == area) | (tables.zone_areas.areas[stage] == area[..., None]).any(axis=-1)


def _between(bounds: tuple[float, float], draw: Any) -> Any:
    return bounds[0] + (bounds[1] - bounds[0]) * draw


def _capturing(tables: StockTables, obs: TeamObservations, stage: Any, foes: Any) -> jax.Array:
    """Whether a living attacker stands inside the active objective's areas."""
    xy = obs.positions[:, :2]
    box = tables.zone[stage]
    inside = (
        (xy[:, None, 0] >= box[None, :, 0])
        & (xy[:, None, 1] >= box[None, :, 1])
        & (xy[:, None, 0] <= box[None, :, 2])
        & (xy[:, None, 1] <= box[None, :, 3])
    ).any(axis=1)
    capturing: jax.Array = (inside & foes).any() & (obs.objective_index >= 0) & obs.active
    return capturing


def _sounds(
    obs: TeamObservations, facts: StockFacts, state: StockState, settings: StockSettings, foes: Any
) -> tuple[jax.Array, jax.Array]:
    """P x A each: the enemies whose shot, and those whose footsteps, each bot hears now."""
    now, before = obs.time, state.time
    away = jnp.sqrt(obs.squared_distance)
    reach = facts.gun_range * jnp.where(facts.gun_silenced, settings.silenced, 1.0)
    shots = (foes & (facts.shot_time > before))[None, :] & (away <= reach[None, :])
    step = jnp.floor(now / STEP_EVERY + _SLACK) != jnp.floor(before / STEP_EVERY + _SLACK)
    speed = jnp.linalg.norm(obs.positions - state.positions, axis=1) / jnp.maximum(now - before, _SLACK)
    told = told_steps(obs.squared_distance, speed, due=step, listens=obs.alive, foes=foes[None, :])
    return shots, told


def _alerted(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations, facts: StockFacts, state: StockState, settings: StockSettings, foes: Any, draws: Any
) -> tuple[jax.Array, jax.Array]:
    """The places that catch the attention of each bot now, by an enemy's footsteps, weapon light and shot and by a
    teammate's death (P x 4, an area or -1 each), and the seconds until another sound or light can. Of these three
    only one counts at a time; which one comes first within a decision is not known, so the highest rank does."""
    now = obs.time
    away = jnp.sqrt(obs.squared_distance)
    loud_enough, walks = _sounds(obs, facts, state, settings, foes)
    combat = now - facts.shot_time[obs.players] < COMBAT_FOR - _SLACK
    # The best chance first; each case that fails leaves the draw to the next one.
    looks = (state.places[:, 0] >= 0)[:, None]
    chances = [
        jnp.where(facts.agent_ahead & facts.agent_open, SHOT_SEEN[0], 0.0),
        jnp.where(facts.agent_open & ~looks, SHOT_OPEN[0], 0.0),
        jnp.where(away <= SHOT_RANGE, SHOT_CHANCE, 0.0),
    ]
    short = 1.0 - (1.0 - chances[0]) * (1.0 - chances[1])
    drawn = short + (1.0 - short) * chances[2]
    heard = jnp.where(loud_enough & (drawn > 0.0) & ~combat[:, None], away, jnp.inf)
    who = jnp.arange(heard.shape[0]), heard.argmin(axis=1)
    # A draw that fails starts no wait, so each further shot of a burst draws again.
    goes = jnp.isfinite(heard.min(axis=1)) & (draws[:, 0] < drawn[who])
    shot_at = jnp.where(goes, facts.agent_area[who[1]], -1)
    shot_wait = jnp.where(draws[:, 0] < short[who], SHOT_SEEN[1], SHOT_WAIT)

    # A bot that is not in combat only turns to footsteps with a clear line (`_look`).
    walks = jnp.where(walks & (combat[:, None] | ~facts.agent_open), away, jnp.inf)
    step_at = jnp.where(jnp.isfinite(walks.min(axis=1)), facts.agent_area[walks.argmin(axis=1)], -1)

    fell = state.was_alive & ~obs.alive
    mates = away[:, obs.players]
    notices = fell[None, :] & (state.saw_mate | (mates <= settings.death_radius))
    where = facts.agent_area[obs.players][jnp.argmax(notices, axis=1)]
    death_at = jnp.where(notices.any(axis=1) & (draws[:, 1] < DEATH_CHANCE), where, -1)

    low, high = STEP_WAIT
    follows = now >= state.look_after - _SLACK
    lit = (facts.lit_user >= 0) & (facts.lit_time >= 0.0) & (facts.lit_time > state.time)
    light_at = jnp.where(lit, facts.agent_area[jnp.maximum(facts.lit_user, 0)], -1)
    step_at = jnp.where(follows, step_at, -1)
    light_at = jnp.where(follows & (step_at < 0), light_at, -1)
    shot_at = jnp.where(follows & (step_at < 0) & (light_at < 0), shot_at, -1)
    wait = jnp.where(shot_at >= 0, shot_wait, low + jnp.floor((high + 1 - low) * draws[:, 2]))
    sound = (step_at >= 0) | (light_at >= 0) | (shot_at >= 0)
    return jnp.stack([step_at, light_at, shot_at, death_at], axis=1), jnp.where(sound, wait, 0.0)


class _Places(NamedTuple):
    """The places each bot is to look at (the `StockState` fields of the same names)."""

    places: Any
    place_ranks: Any
    place_until: Any


def _listed(  # noqa: PLR0917 - the pieces of one call
    tables: StockTables, obs: TeamObservations, kept: _Places, new: Any, ranks: Any, done: Any
) -> _Places:
    """The list of each bot after the places `new` (P x N, -1 for none) of the `ranks` (N) came up, and without its
    first one where it is through with that (`done`)."""
    now, held = obs.time, kept.places.shape[1]
    old = kept.places.at[:, 0].set(jnp.where(done, -1, kept.places[:, 0]))
    tidies = done | (new >= 0).any(axis=1)
    areas = jnp.concatenate([old, new], axis=1)
    rank = jnp.concatenate([kept.place_ranks, jnp.broadcast_to(ranks, new.shape)], axis=1).astype(jnp.int8)
    until = jnp.concatenate([kept.place_until, jnp.full(new.shape, now + PLACE_FOR, jnp.float32)], axis=1)
    at = tables.centers[_row(tables, areas)]
    away = jnp.linalg.norm(at - obs.positions[obs.players][:, None], axis=-1)
    near = jnp.linalg.norm(at[:, held:, None] - at[:, None], axis=-1) < PLACE_APART
    near |= areas[:, held:, None] == areas[:, None]
    earlier = jnp.arange(areas.shape[1])[None, :] < jnp.arange(held, areas.shape[1])[:, None]
    twice = (near & earlier[None] & (areas >= 0)[:, None]).any(axis=2)
    stays = (areas >= 0) & (now <= until + _SLACK) & (away >= PLACE_DONE)
    stays = stays.at[:, held:].set(stays[:, held:] & ~twice)
    order = jnp.lexsort((away, -rank, ~stays), axis=1)[:, :held]

    def taken(values: Any, before: Any) -> Any:
        return jnp.where(tidies[:, None], jnp.take_along_axis(values, order, axis=1), before)

    return _Places(
        taken(jnp.where(stays, areas, -1), kept.places), taken(rank, kept.place_ranks), taken(until, kept.place_until)
    )


def no_facts(obs: TeamObservations) -> StockFacts:
    """The facts of a world that publishes no engine events: nobody fires, and a bot sees no teammate."""
    agents, players = obs.positions.shape[0], obs.players.shape[0]
    areas = jnp.full(agents, -1, jnp.int32).at[obs.players].set(obs.nav_area)
    return StockFacts(
        agent_alive=jnp.ones(agents, jnp.bool_),
        agent_eyes=obs.positions + jnp.asarray([0.0, 0.0, STAND_EYE_HEIGHT], jnp.float32),
        agent_area=areas,
        health=jnp.zeros(players, jnp.float32),
        shot_time=jnp.full(agents, -jnp.inf, jnp.float32),
        shot_target=jnp.full(agents, -1, jnp.int32),
        gun_range=jnp.zeros(agents, jnp.float32),
        gun_silenced=jnp.zeros(agents, jnp.bool_),
        agent_ahead=jnp.zeros((players, agents), jnp.bool_),
        agent_open=jnp.zeros((players, agents), jnp.bool_),
        sees_teammate=jnp.zeros((players, players), jnp.bool_),
        agent_light=jnp.ones(agents, jnp.float32),
        agent_stance=jnp.zeros(agents, jnp.int32),
        agent_body=jnp.full(agents, jnp.nan, jnp.float32),
        lit_time=jnp.full(players, -1.0, jnp.float32),
        lit_user=jnp.full(players, -1, jnp.int32),
        kit_class=jnp.full(players, -1, jnp.int32),
        gun_suppresses=jnp.full(agents, jnp.nan, jnp.float32),
        danger_seen=jnp.zeros((players, DANGERS * agents), jnp.bool_),
        danger_away=jnp.full((players, DANGERS * agents), jnp.inf, jnp.float32),
    )


def aim_offset(settings: StockSettings, distance: Any, light: Any, seen_for: Any, steady_for: Any) -> Any:
    """How many units a stock bot's aim is off at a target `distance` away in a nav area with `light` (0 to 1), after it
    saw that target for `seen_for` seconds in all and held its head still for `steady_for`."""
    share = distance / AIM_FAR
    dark = 1.0 - jnp.clip(light, 0.0, 1.0)
    amount = (settings.aim_near + (settings.aim_far - settings.aim_near) * share) * (
        1.0 + (settings.dark_amount - 1.0) * dark
    )
    settle = (settings.settle_near + (settings.settle_far - settings.settle_near) * share) * (
        1.0 + (settings.dark_time - 1.0) * dark
    )
    return jnp.maximum(
        amount * jnp.clip(1.0 - seen_for / settle, 0.0, 1.0), HEAD_ERROR * jnp.clip(1.0 - steady_for, 0.0, 1.0)
    )


def arousal_factor(level: Any, calm: Any, middle: Any, high: Any) -> Any:
    """What a bot at arousal `level` multiplies a setting with. The game takes the whole part of the level."""
    part = jnp.floor(level) / AROUSAL_MIDDLE
    return jnp.where(
        part <= 1.0, calm + (middle - calm) * part, middle + (high - middle) * jnp.clip(part - 1.0, 0.0, 1.0)
    )


def excite(settings: StockSettings, level: Any, *, suppressed: Any, fired_ago: Any, fights: Any) -> Any:
    """The arousal of each bot after a step from `level`. `fired_ago` is the time since its last shot in seconds."""
    causes = [suppressed, fired_ago < FIRED_LATELY, fights | (fired_ago <= IN_COMBAT)]
    highest = jnp.select(causes, [settings.arousal_suppressed, settings.arousal_fire, settings.arousal_combat])
    own = -settings.falloff_suppressed
    step = jnp.select(causes, [own, own, -settings.falloff_combat])
    rises = causes[0] | causes[1] | causes[2]
    return jnp.where(
        rises,
        level + jnp.where(jnp.floor(level) < highest, step, 0.0),
        jnp.maximum(level - settings.falloff_default, 0.0),
    )


def _aroused(
    obs: TeamObservations, state: StockState, settings: StockSettings, live: Any
) -> tuple[StockSettings, Any, Any]:
    """The settings with the head's tracking and the recognition of each bot, its arousal and when that changes next."""
    now = obs.time
    due = live & (now >= state.aroused_at - _SLACK)
    level = excite(
        settings,
        state.arousal,
        suppressed=jnp.zeros_like(live) if obs.suppression is None else obs.suppression > SUPPRESSED,
        fired_ago=now - state.fired_at,
        fights=state.in_combat,
    )
    level = jnp.where(live, jnp.where(due, level, state.arousal), 0.0)
    s = settings
    own = settings._replace(
        tracking=s.tracking * arousal_factor(level, s.tracking_calm, s.tracking_middle, s.tracking_high),
        recognise=s.recognise * arousal_factor(level, s.recognise_calm, s.recognise_middle, s.recognise_high),
    )
    return own, level, jnp.where(due, now + AROUSAL_EVERY, state.aroused_at)


def first_shot_delay(settings: StockSettings, distance: Any, ranges: Any = RIFLE_RANGES) -> Any:
    """The attack delay: the seconds a target must be in sight before the bot may fire at it. `ranges` (... x 3) are
    those of its gun (`mapgen.sim.fireperception.BOT_ATTACK_RANGES`)."""
    hip, desired, longest = jnp.moveaxis(jnp.asarray(ranges, jnp.float32), -1, 0)
    # The game compares in this order: the hip range of a shotgun, larger than its desired one, only counts within that.
    factor = jnp.select(
        [distance > longest, distance > desired, distance > hip],
        [settings.delay_out, settings.delay_max, settings.delay_desired],
        settings.delay_hip,
    )
    return settings.attack_delay * factor


def steady_seconds(distance: Any) -> Any:
    """The seconds the bot's head must be still to fire at a target `distance` away."""
    (near, short), (far, long) = STEADY
    share = jnp.clip((distance - near) / (far - near), 0.0, 1.0)
    return jnp.where(distance < POINT_BLANK, 0.0, short + (long - short) * share)


def _group_middles() -> tuple[float, ...]:
    """The height of the middle of `GUT` in each stance; the chest's where a stance shows no stomach, as in the hit
    test (`mapgen.sim.jaxbullets.JaxBullets`)."""
    hits = bullet_hits.committed_map()
    return tuple(
        hits.middle(name, "stomach" if (hits.cells[i] == GUT).any() else "chest")
        for i, name in enumerate(bullet_hits.STANCES)
    )


def aim_error(distance: Any, stance: Any, off: Any, turn: Any = 0.0, eye: Any = STAND_EYE_HEIGHT) -> Any:
    """The degrees (yaw and pitch) between `bullet_hits.CENTRE_LINE` of the target and where a bot points, at a
    target `distance` away in `stance` with an aim that is `off` units off. `turn` (radians) is how far the target's
    body is turned to its left from facing the shooter. `eye` is how high the shooter's eye is above the target's
    feet: the bot looks from there to a bone that lies behind or in front of the target's centre line, where the hit
    test meets the bullet."""
    left, behind, up = jnp.moveaxis(jnp.asarray(BONE, jnp.float32)[stance], -1, 0)
    rise = HULL_UP * (up - jnp.asarray(HULL_MIDDLE, jnp.float32)[stance])
    side = left * jnp.cos(turn) - behind * jnp.sin(turn)
    deep = behind * jnp.cos(turn) + left * jnp.sin(turn)
    # The error lies across the line of fire, all of it: in the game it was up to 51 units there.
    more = off / jnp.sqrt(side**2 + rise**2)
    # The left of a target that faces the shooter is on the shooter's right, where the yaw is negative.
    middle = jnp.asarray(_group_middles(), jnp.float32)[stance]
    # The line from the eye to a point `deep` behind the centre line passes that line between the two heights.
    x, y = -side * (1.0 + more), up + rise * more - middle + (eye - middle) * deep / jnp.maximum(distance, 1.0)
    away = jnp.maximum(distance + deep, 1.0)
    return jnp.degrees(jnp.arctan(jnp.stack([x, y], axis=-1) / away[..., None]))


def aim_tolerance(distance: Any, seen_for: Any, steady_for: Any, newthreat: Any = BLOAT_SEEN) -> Any:
    """How many degrees the view of a bot that fires may be off the point it wants to aim at, `distance` away, after it
    saw that target for `seen_for` seconds in all and held its head still for `steady_for`. A target seen for at most
    `newthreat` seconds in all is a new one."""
    by_sight, by_head = BLOAT_FADE
    fresh = jnp.maximum(1.0 - seen_for / by_sight, 1.0 - steady_for / by_head)
    fresh = jnp.where(seen_for <= newthreat, jnp.clip(fresh, 0.0, 1.0), 0.0)
    bloat = 1.0 + (BLOAT - 1.0) * fresh * jnp.minimum(distance / BLOAT_RANGE, 1.0)
    return jnp.degrees(jnp.arctan(TOLERANCE * TARGET_WIDTH * bloat / jnp.maximum(distance, 1.0)))


def drawn_posture(distance: Any, draw: Any) -> Any:
    """The posture (an index into `STANCES`) in which a bot attacks a target `distance` away, by an even `draw`."""
    (near, first), (far, last) = POSTURES
    share = jnp.clip((distance - near) / (far - near), 0.0, 1.0)[..., None]
    steps = jnp.cumsum(jnp.asarray(first) + share * (jnp.asarray(last) - jnp.asarray(first)), axis=-1)[..., :-1]
    return (draw[..., None] >= steps).sum(axis=-1).astype(jnp.int32)


def attack_stance(posture: Any, area: Any, here: Any) -> Any:
    """The stance (an index into `STANCES`) of each bot that sees its enemy. In place it holds its `posture`.
    A bot whose orders take it to another `area` (-1: none) than the one it is in, as to cover, stands and fires on
    the way: 343 of 377 such rounds of the game's bots left standing."""
    return jnp.where((area < 0) | (area == here), posture, 0)


def _eye_over(facts: StockFacts, obs: TeamObservations, line: Any) -> Any:
    """How high the eye of each bot is above the feet of its target, `line` (P x 3) leading from its feet to theirs."""
    return jnp.asarray(EYES, jnp.float32)[facts.agent_stance[obs.players]] - line[:, 2]


class _Aim(NamedTuple):
    """The fields of `StockState` that the bot's gun keeps."""

    target: Any
    since: Any
    burst_end: Any
    still: Any
    off: Any
    drift: Any
    renew_at: Any
    glide_rate: Any
    bearing: Any
    posture: Any
    rise_at: Any
    aware: Any
    tracks_until: Any
    sighted: Any
    aims_until: Any


def bearings(line: Any) -> Any:
    """The yaw and pitch in degrees of each vector of `line` (P x 3)."""
    flat = jnp.hypot(line[:, 0], line[:, 1])
    return jnp.degrees(jnp.stack([jnp.arctan2(line[:, 1], line[:, 0]), jnp.arctan2(line[:, 2], flat)], axis=1))


def _directions(bearing: Any) -> Any:
    """The unit vector along each yaw and pitch in degrees (P x 2)."""
    yaw, pitch = jnp.radians(bearing[:, 0]), jnp.radians(bearing[:, 1])
    return jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)], axis=1)


def _apart(one: Any, other: Any) -> Any:
    """The yaw and pitch in degrees from bearing `other` to `one`, the short way round."""
    return (one - other + 180.0) % 360.0 - 180.0


class _Head(NamedTuple):
    """The fields of `StockState` that say how the head follows its target."""

    off: Any
    drift: Any
    renew_at: Any
    glide_rate: Any


def _follow(  # noqa: PLR0917 - the pieces of one call
    state: StockState,
    settings: StockSettings,
    now: Any,
    passed: Any,
    aware: Any,
    off: Any,
    gap: Any,
    wanted: Any,
    draw: Any,
    times: Any,
) -> tuple[_Head, Any, tuple[Any, Any]]:
    """How the head follows the target of each bot that is `aware` of one, where the point it is on lies from that
    target (P x 3, without the aim error) at the end of this step, up to which the motor turns the view, and how far off
    the aim is and where that point lies at `times` in it (P x T: P x T and P x T x 3).

    `passed` is the time in this step in which the head follows its target at all: none for a bot whose look has ended.
    `gap` is where that point lies now, and `off` how far off the aim is. Both keep their speed up to `renew_at`, within
    a step too, and then get the one that ends them in one tracking time."""
    ends = now + passed
    renews = aware & (state.renew_at < ends - _SLACK) & (passed > 0.0)
    before = jnp.where(renews, jnp.clip(state.renew_at - now, 0.0, passed), passed)
    old_off, old_gap = off, gap
    off, gap = off + state.drift * before, gap + state.glide_rate * before[:, None]
    drift = jnp.where(renews, (wanted - off) / settings.tracking, state.drift)
    rate = jnp.where(renews[:, None], -gap / settings.tracking[..., None], state.glide_rate)
    renew_at = jnp.where(renews, now + before + settings.tracking * _between(HEAD_RENEWS, draw), state.renew_at)
    after = passed - before
    times = jnp.minimum(times, passed[:, None])
    first, then = jnp.minimum(times, before[:, None]), jnp.maximum(times - before[:, None], 0.0)
    on_way = (
        old_off[:, None] + state.drift[:, None] * first + drift[:, None] * then,
        old_gap[:, None] + state.glide_rate[:, None] * first[..., None] + rate[:, None] * then[..., None],
    )
    return _Head(off + drift * after, drift, renew_at, rate), gap + rate * after[:, None], on_way


def _cosine(apart: Any) -> Any:
    """The cosine of the angle between two directions near the horizon that are `apart` (P x 2, yaw and pitch)."""
    return jnp.cos(jnp.radians(apart[:, 0])) * jnp.cos(jnp.radians(apart[:, 1]))


def _look_again(  # noqa: PLR0917 - the pieces of one call
    state: StockState, now: Any, still: Any, begins: Any, on_point: Any, scared: Any = False
) -> tuple[Any, Any, Any]:
    """When the look of each bot at its target ends, whether its head was once on the point it follows, and whether it
    asked for a look in this step. `begins`: the first look at a target, which is never refused; `still`: when the head
    last turned fast; `scared`: whether the bot retreats, with the look of a retreat."""
    lasts = jnp.where(scared, SCARED_LOOK_LASTS, LOOK_LASTS)
    # The last look granted began at `start`. The bot has asked again every `LOOK_ASKED` seconds since.
    start = state.tracks_until - lasts
    asked = jnp.floor((now - start + _SLACK) / LOOK_ASKED)
    asks_at = start + LOOK_ASKED * asked
    asks = (asked >= 1.0) & (asks_at > state.time + _SLACK)
    granted = asks & (asks_at - still >= LOOK_SETTLES - _SLACK)
    until = jnp.where(begins, now + lasts, jnp.where(granted, asks_at + lasts, state.tracks_until))
    return until, on_point | (state.sighted & ~begins), asks | begins


def _turn_head(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    settings: StockSettings,
    who: Any,
    begins: Any,
    aware: Any,
    still: Any,
    wanted: Any,
    goal: Any,
    turn: Any,
    look: Any,
    passed: Any,
    draw: Any,
    scared: Any,
) -> tuple[_Head, tuple[Any, Any], Any, tuple[Any, Any], Any]:
    """How the head of each bot follows its target `who`, how many degrees its order leads off that target (P x 2) and
    how far that is from it in each server tick of the step (`TeamOrders.aim_path`), where the point it is on lies from
    the target (P x 3, without the aim error), and what `_look_again` says.
    `begins`: a first look at the target; `goal`: the aim error of the point the bot wants to aim at."""
    now, line = obs.time, obs.positions[who] - obs.positions[obs.players]
    distance, stance = jnp.linalg.norm(line, axis=1), facts.agent_stance[who]
    eye = _eye_over(facts, obs, line)
    straight, driven = bearings(line), ~jnp.isnan(look[:, 0])
    # The point the head is on moves on with its target. A new target finds it where it was, and there it has the aim
    # error in it already. A bot without a motor has no view that lags.
    old = state.look_at - obs.positions[obs.players]
    first = _directions(bearings(old) - goal) * jnp.linalg.norm(old, axis=1)[:, None] - line
    # The point of a head that stands still does not move on with its target.
    stood = state.sighted & (state.tracks_until <= state.time + _SLACK)
    was_at = jnp.where(stood[:, None], obs.positions[who], state.positions[who])
    gap = jnp.where(begins[:, None], first, state.look_at - was_at)
    gap = jnp.where((aware & driven)[:, None], gap, 0.0)
    state = state._replace(drift=jnp.where(begins, 0.0, state.drift))
    off = jnp.where(begins, wanted, state.off)
    kick = 0.0 if facts.aim_punch is None else facts.aim_punch
    beside = (
        _apart(look, straight) - aim_error(distance, stance, off, turn, eye) - _apart(bearings(line + gap), straight)
    )
    on_point = _cosine(beside.at[:, 1].add(kick)) > LOOK_ON
    tracks_until, sighted, asks = _look_again(state, now, still, begins, on_point, scared)
    # A bot without a motor has no head that stops.
    follows = jnp.where(driven & sighted, jnp.clip(tracks_until - now, 0.0, passed), passed)
    # The point may pass the bot on its way, so the head needs to know where it is in each server tick.
    passed = jnp.broadcast_to(passed, distance.shape)
    times = passed[:, None] * jnp.arange(1, HEAD_TICKS + 1) / HEAD_TICKS
    head, ahead, on_way = _follow(state, settings, now, follows, aware, off, gap, wanted, draw, times)
    ahead = jnp.where((aware & driven)[:, None], ahead, 0.0)
    error = aim_error(distance, stance, head.off, turn, eye) + _apart(bearings(line + ahead), straight)
    stopped = driven & sighted & (follows <= _SLACK) & (passed > 0.0)
    # Nor does a bot whose look has ended turn back what the kicks of its gun turned.
    climb = 0.0 if facts.view_climb is None else facts.view_climb
    error = jnp.where(stopped[:, None], _apart(look, straight).at[:, 1].add(climb), error)
    ways = jax.vmap(
        lambda o, g: aim_error(distance, stance, o, turn, eye) + _apart(bearings(line + g), straight),
        in_axes=1,
        out_axes=1,
    )(*on_way)
    path = (ways - error[:, None] + 180.0) % 360.0 - 180.0
    path = jnp.where((aware & driven & ~stopped & (passed <= TICK + _SLACK))[:, None, None], path, 0.0)
    return head, (error, path), ahead, (tracks_until, sighted), asks


def _keeps_fire(settings: StockSettings, suppression: Any, draw: Any) -> Any:
    """Whether each decision to fire stands under `suppression` (0 to 100), by a `draw` from 0 to 1."""
    share = suppression / 100.0
    low = jnp.where(share <= DROP_LOW[1], DROP_LOW[0] - share, DROP_LOW[2])
    high = jnp.where(share <= DROP_HIGH[1], DROP_HIGH[0] - share, DROP_HIGH[2])
    level = jnp.clip(settings.difficulty, 0.0, len(DROP_FACTORS) - 1.0)
    factor = jnp.interp(level, jnp.arange(len(DROP_FACTORS), dtype=jnp.float32), jnp.asarray(DROP_FACTORS))
    chance = factor * (low + (high - low) * level / (len(DROP_FACTORS) - 1.0))
    return (suppression <= DROPS_FIRE_FROM) | (draw <= chance)


class _Rocket(NamedTuple):
    """The fields of `StockState` that a bot's launcher keeps."""

    alive_since: Any
    rocket_foe: Any
    rocket_area: Any
    rocket_at: Any
    rocket_since: Any
    rocket_up: Any
    rocket_busy: Any


@functools.cache
def _rocket_times() -> tuple[float, float]:
    """The seconds from the start of a try until the RPG-7 can fire, and from its shot until the bot has its gun again:
    the engine's waits, and the measured switches of the launcher where they last longer. A stock bot is on the bot
    team, which takes a weapon out `BOT_DRAW_RATE` times as fast and puts it away no faster."""
    values = launcher_values("weapon_rpg7")
    away = values.get("switch_out_time_after_fire", values["switch_out_time"]) + DRAW_SECONDS / BOT_DRAW_RATE
    return max(ROCKET_AIM, values["switch_time"] / BOT_DRAW_RATE), max(ROCKET_AFTER, away)


def _aims_at_it(obs: TeamObservations, facts: StockFacts, who: Any) -> Any:
    """Whether the agent `who` (P) aims toward each bot (`CINSPlayer::IsThreatAimingTowardMe`), by the way its body
    faces. One without a body of its own faces who aims at it."""
    line = (obs.positions[obs.players] - obs.positions[who])[:, :2]
    body = facts.agent_body[who]
    along = line[:, 0] * jnp.cos(body) + line[:, 1] * jnp.sin(body)
    return jnp.isnan(body) | (along > AIMS_AT * jnp.linalg.norm(line, axis=1))


def _fire_rocket(  # noqa: PLR0917 - the pieces of one call
    tables: StockTables,
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    settings: StockSettings,
    foes: Any,
    threat: Any,
    looks: Any,
) -> tuple[Any, Any, Any, _Rocket]:
    """Whether each bot (P) fires a rocket now, at `rocket_area`, whether it begins a try, whether it is busy with its
    launcher, and what it keeps. `looks`: it looks for a target round its enemy `threat` now. The hook of the explosives
    fires the round and takes it off the kit."""
    now, count = obs.time, obs.alive.shape[0]
    since = jnp.where(facts.agent_alive, jnp.minimum(state.alive_since, now), jnp.inf)
    live = obs.alive & obs.active
    if obs.explosives is None:
        no = jnp.zeros(count, jnp.bool_)
        idle = _Rocket(
            since, state.rocket_foe, state.rocket_area, state.rocket_at, state.rocket_since, no, state.rocket_busy
        )
        return no, no, no, idle
    up_after, away = _rocket_times()
    held = obs.explosives[:, LAUNCHER] > 0
    began = jnp.where(live, state.rocket_since, -jnp.inf)
    busy_until = jnp.where(live, state.rocket_busy, -jnp.inf)
    # A try under way: the shot, or its end. The bot asks for the line to the place and not to the enemy; while the
    # enemy is still there, that is the line to them.
    foe = jnp.maximum(state.rocket_foe, 0)
    seen = jnp.where(
        facts.agent_area[foe] == state.rocket_area,
        facts.agent_open[jnp.arange(count), foe],
        _bit(tables.sees, _row(tables, obs.nav_area), _row(tables, state.rocket_area)),
    )
    up = state.rocket_up & live & held & (now - began <= ROCKET_LIMIT + _SLACK)
    up &= seen | (now - began <= ROCKET_AIM + _SLACK)
    shoots = up & seen & (now - began >= up_after - _SLACK)
    given_up = state.rocket_up & live & held & ~up
    # A new try.
    at = obs.positions[threat]
    near = jnp.linalg.norm(obs.positions[None] - at[:, None], axis=-1) <= settings.rocket_radius
    settled = foes & (now - since > ROCKET_GRACE)
    settled &= True if facts.agent_home is None else ~facts.agent_home
    group = near & settled[None]
    crowd = group.sum(axis=1) >= settings.rocket_cluster
    # The middle of the box round the group.
    low = jnp.where(group[..., None], obs.positions[None], jnp.inf).min(axis=1)
    high = jnp.where(group[..., None], obs.positions[None], -jnp.inf).max(axis=1)
    middle = (low + high) / 2.0 + jnp.asarray([0.0, 0.0, HULL_MIDDLE[0]], jnp.float32)
    away_from = jnp.linalg.norm(at - obs.positions[obs.players], axis=-1)
    far = away_from > jnp.maximum(ROCKET_NEAREST, settings.rocket_from)
    begins = looks & live & held & crowd & far & ~state.rocket_up & (now >= busy_until - _SLACK)
    busy_until = jnp.where(shoots | given_up, now + away, busy_until)
    kept = _Rocket(
        since,
        jnp.where(begins, threat, state.rocket_foe).astype(jnp.int32),
        jnp.where(begins, facts.agent_area[threat], state.rocket_area).astype(jnp.int32),
        jnp.where(begins[:, None], middle, state.rocket_at),
        jnp.where(begins, now, began),
        begins | (up & ~shoots),
        busy_until,
    )
    return shoots, begins, live & (kept.rocket_up | (now < busy_until)), kept
