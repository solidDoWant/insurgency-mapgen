"""What level 1's players recall of the enemies and of each other, as functions on the device: the part of their
observation that reads the memory (`mapgen.sim.level1memory`), and what a tick adds to the events they noticed.

`recall` and `take_in` are compiled for all rounds at once. The rules inside are written for one round.
"""

from __future__ import annotations

import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import areagrid, level1device, level1memory, weaponlights
from mapgen.sim import glare as glare_module
from mapgen.sim.concealment import cover_volumes, depth_through
from mapgen.sim.constants import TICK
from mapgen.sim.level0loadout import ARMOUR_CLASSES
from mapgen.sim.level1glances import WEAPON_STEPS
from mapgen.sim.level1mates import NEVER
from mapgen.sim.settings import HABITS, Concealment, Darkness, PositionNoise

CORE_KEYS = (
    *("alive", "positions", "smoke_center", "smoke_until", "dust", "low_light_strength", "beam_light", "light_shows"),
    *("night_vision_order", "night_vision_gear"),
)


class Rules(NamedTuple):
    """What decides the reading and is compiled in: the same for every round and team."""

    noise: PositionNoise | None
    dark: Darkness | None  # None: darkness is not played
    smoke_radius: float | None
    smoke_life: int
    mark_noise: float
    grenades: bool  # whether "grenade!" is called


class Tables(NamedTuple):
    """What the map and the kits give, the same for every round."""

    lookup: Any  # what finds the area under a point (`JaxBatch.area_tables`)
    light: Any  # areas
    lit: Any  # A: who carries a lit flashlight for the whole play (`Glare.lit`)
    guns: Any  # rows of the gun catalogue x stats; None: not read
    wrong_guns: Any  # `EnemyGlances.wrong_guns`; None: not read


class Seats(NamedTuple):
    """Who reads."""

    players: Any  # P
    enemies: Any  # E
    others: Any  # those that are not of the team
    habits: Any  # A x `HABITS`


class Moment(NamedTuple):
    """The ticks of a reading, each a number."""

    now: Any
    callout: Any  # the tick of the newest round of callouts that arrived, below 0 before the first
    feed: Any  # the tick that the kill feed shows


def _habit(habits: Any, name: str) -> Any:
    return habits[..., HABITS.index(name)]


def _volumes(rules: Rules, cover: Concealment, core: Any, tick: Any) -> dict[str, Any]:
    return cover_volumes(
        jnp,
        cover.foliage,
        smoke_center=core.get("smoke_center"),
        smoke_until=core.get("smoke_until"),
        smoke_radius=rules.smoke_radius,
        smoke_life=rules.smoke_life,
        smoke_density=cover.smoke_density,
        dust=core.get("dust"),
        tick=tick,
    )


def _dark_share(rules: Rules, tables: Tables, core: Any, *, players: Any, where: Any, agent: Any, in_sight: Any) -> Any:
    """P x E: the share (0..1) of missing light at each enemy slot's place, whose agent is `agent`; a lit flashlight on
    that agent adds its light. For an agent in sight, the beams that fall on it add theirs, and none is missing when
    its lamp faces the player (`mapgen.sim.weaponlights`). Night vision takes it all away."""
    assert rules.noise is not None
    assert rules.dark is not None
    glare, full = rules.noise.glare, rules.dark.full_light
    level = tables.light[areagrid.area_at(*tables.lookup, where)]
    if glare is not None and glare.lit:
        level = glare_module.lit_light(glare, level, tables.lit[agent], full, jnp)
    shows = jnp.zeros(agent.shape, bool)
    if "beam_light" in core:
        level = level + jnp.where(in_sight, full * core["beam_light"][players[:, None], agent], 0.0)
        shows = in_sight & core["light_shows"][players[:, None], agent]
    goggles = core["night_vision_order"] & core["night_vision_gear"]
    return weaponlights.dark_share(level, full, shows, goggles[players])


def _enemies(
    rules: Rules, tables: Tables, seats: Seats, m: Any, *, core: Any, sight: Any, errors: Any, now: Any
) -> Any:
    """The enemy slots of each player, newest sighting first (ties by agent number).

    A sighting is the player's own, or the newest one that a teammate's callout told or marked. `enemy_in_sight` is
    true for an enemy the player itself sees now."""
    players, enemies = seats.players, seats.enemies
    pair = players[:, None], enemies[None]
    tick, count = sight["last_tick"][pair], players.shape[0]
    told = m["told.tick"][pair]
    own = jnp.eye(count, dtype=bool)[..., None]
    # P (hearer) x P (teller) x E: the hearer's own sighting, or one that a teammate called out.
    heard = jnp.where(own, tick[:, None], told[None])
    teller = jnp.argmax(heard, axis=1)  # the first teller on a tie
    last = jnp.take_along_axis(heard, teller[:, None], axis=1)[:, 0]
    mine = teller == jnp.arange(count)[:, None]
    slot = jnp.arange(enemies.shape[0])[None]
    where = jnp.where(mine[..., None], sight["last_position"][pair], m["told.position"][pair][teller, slot])
    in_sight = (tick == now) & (last == tick)
    marked = m["mark.tick"][pair]
    by_mark = marked > last
    last = jnp.where(by_mark, marked, last)
    where = jnp.where(by_mark[..., None], m["mark.position"][pair], where)
    by_callout = ~mine & ~by_mark
    order = jnp.argsort(-last, axis=-1, stable=True)

    def sort(value: Any) -> Any:
        return jnp.take_along_axis(value, order.reshape(order.shape + (1,) * (value.ndim - 2)), axis=1)

    off = _habit(seats.habits, "place_error")[players]
    told_error = sort(off[teller])
    where, last, in_sight, by_callout = sort(where), sort(last), sort(in_sight), sort(by_callout)
    known = last != NEVER
    relative = jnp.where(known[..., None], where - core["positions"][players][:, None], 0.0)
    ago = jnp.where(known, (now - last) * TICK, 0.0)
    out = {}
    noise = rules.noise
    if noise is not None:
        # The error is tight in sight and grows with the range and with the seconds since the sighting. It changes
        # slowly, so more looks do not average it away.
        sd = noise.near + noise.per_range * jnp.linalg.norm(relative, axis=-1) + noise.per_second_unseen * ago
        sd = sd * off[:, None]
        cover = noise.concealment
        if cover is not None:
            # Cover between the eye and the remembered place adds error. What it hides altogether is not in the
            # memory: the batch's sight decides that (`mapgen.sim.sight`), as it does for darkness and glare.
            eye = jnp.array([0.0, 0.0, EYE_HEIGHT], jnp.float32)
            volumes = _volumes(rules, cover, core, now)
            depth = jax.vmap(lambda e, w: depth_through(jnp, e[None], w, **volumes)[0])
            sd = sd + cover.per_depth * depth(core["positions"][players] + eye, where + eye)
        if rules.dark is not None:
            # A remembered place in a dark area is as hard to place as a seen one.
            share = _dark_share(
                rules, tables, core, players=players, where=where, agent=enemies[order], in_sight=in_sight
            )
            poor = _habit(seats.habits, "poor_light")[players][:, None]
            sd = sd + core["low_light_strength"] * rules.dark.per_dark * share * poor
        relative = jnp.where(known[..., None], relative + sd[..., None] * sort(errors), 0.0)
        # The error of a called place is already in it; the bot knows how large it can be.
        size = jnp.hypot(sd, jnp.where(by_callout, rules.mark_noise * told_error, 0.0))
        out["enemy_uncertainty"] = jnp.where(known, size, 0.0).astype(jnp.float32)
    return out | {
        "order": order,
        "own_seen": sort(tick != NEVER),
        "enemy_position": relative.astype(jnp.float32),
        "enemy_seen_ago": ago.astype(jnp.float32),
        "enemy_known": known,
        "enemy_in_sight": in_sight & known,
    }


def _gun_read(tables: Tables, m: Any, looker: Any, agent: Any) -> Any:
    """P x E x stats: the gun each player last saw in the hand of each `agent`. A wrong read is a class-kit weapon of
    another weapon class."""
    others, lists, counts = tables.wrong_guns
    shift, held = m["glance.weapon"][looker, agent], m["glance.held"][looker, agent]
    pick = jnp.maximum(shift - 1, 0) * counts[held] // WEAPON_STEPS
    return jnp.where((shift > 0)[..., None], others[lists[held, pick]], tables.guns[held])


def _team(rules: Rules, seats: Seats, m: Any, core: Any, at: Moment) -> dict[str, Any]:
    """What each player knows of its teammates: their places, whom they called out, never the live state."""
    players = seats.players
    rows = players[:, None], players[None]
    ally = ~jnp.eye(players.shape[0], dtype=bool)
    due = m["call.due"]
    told = due[at.now % due.shape[0]][players] == at.now
    tick, place = m["mates.tick"][rows], m["mates.place"][rows]
    known = tick >= 0
    called = level1memory.snapshot(m, at.callout)
    out = {
        "mate_place": place,
        "ally_place_known": known,
        "ally_position": jnp.where(known[..., None], place - core["positions"][players][:, None], 0.0),
        "ally_place_ago": jnp.where(known, (at.now - tick) * TICK, 0.0).astype(jnp.float32),
        "ally_place_error": m["mates.error"][rows],
        "ally_sees_enemy": told[None] & ally,
        "ally_in_sight": m["mates.in_sight"][rows],
        "ally_velocity": m["mates.velocity"][rows],
        "called_places": called["positions"][players],
    }
    if rules.grenades:
        out["ally_saw_grenade"] = level1memory.grenades_called(m, seats.habits, at.now)[players][None] & ally
    return out


@functools.partial(jax.jit, static_argnames=("rules", "team"))
def recall(
    rules: Rules,
    team: int,
    tables: Tables,
    seats: Seats,
    at: Moment,
    *,
    memory: Any,
    core: Any,
    sight: Any,
    errors: Any,
    worn: Any,
) -> dict[str, Any]:
    """Everything the players of `team` (`seats`) recall now, rounds first. `core` holds `CORE_KEYS` of the core state,
    `sight` the sight memory's `last_tick` and `last_position`, `errors` (R x P x E x 3) the slow errors of the places and
    `worn` (R x A) the armour class of each agent, or None when it is not read."""

    def one(m: Any, c: Any, s: Any, e: Any, armour: Any) -> dict[str, Any]:
        found = _enemies(rules, tables, seats, m, core=c, sight=s, errors=e, now=at.now)
        order, seen = found["order"], found["own_seen"]
        looker, agent = seats.players[:, None], seats.enemies[order]
        out = found | _team(rules, seats, m, c, at)
        if tables.guns is not None:
            read = jnp.concatenate([_gun_read(tables, m, looker, agent), jnp.ones((*seen.shape, 1))], axis=-1)
            out["enemy_gun"] = jnp.where(seen[..., None], read, 0.0).astype(jnp.float32)
        if armour is not None:
            kind = (armour[agent] + m["glance.armour"][looker, agent]) % len(ARMOUR_CLASSES)
            out["enemy_armour"] = jax.nn.one_hot(kind, len(ARMOUR_CLASSES), dtype=jnp.float32) * seen[..., None]
        fed = level1memory.snapshot(m, at.feed)
        out["fed_alive"] = (fed["alive"] & seats.others).sum()
        return out

    out = jax.vmap(one, (0, 0, 0, 0, None if worn is None else 0))(memory, core, sight, errors, worn)
    ago, known, count = _events(memory, team, at.now)
    slots = out["order"]
    return out | {
        "enemy_event_ago": jnp.take_along_axis(ago, slots[..., None], axis=2),
        "enemy_event_known": jnp.take_along_axis(known, slots[..., None], axis=2),
        "enemy_shot_count": jnp.take_along_axis(count, slots, axis=2),
    }


def _events(memory: Any, team: int, now: Any) -> Any:
    """`level1device.reading` of `team`'s events."""
    names = {name: memory[f"event.{team}.{name}"] for name in level1device.Tracker._fields}
    return level1device.reading(level1device.Tracker(**names), now)


class Watchers(NamedTuple):
    """The players of one team as watchers of the other's events."""

    observers: Any
    targets: Any
    notice: Any  # P: each one's habit


@functools.partial(jax.jit, static_argnames=("rules", "teams"))
def take_in(
    rules: Rules,
    teams: tuple[int, ...],
    watchers: tuple[Watchers, ...],
    memory: Any,
    core: Any,
    *,
    tick: Any,
    saw: Any,
    last_tick: Any,
    draws: tuple[Any, ...],
    happened: dict[str, Any],
) -> dict[str, Any]:
    """The memory's `event.*` after the players took in one tick. `saw` (R x A x A) is who saw whom before it,
    `last_tick` the sight memory after it, and `happened` the arrays of `level1memory.noticed` that it needs."""
    cover = rules.noise.concealment if rules.noise is not None else None
    eye = jnp.array([0.0, 0.0, EYE_HEIGHT], jnp.float32)
    positions, new = core["positions"], dict(memory)
    for team, who, draw in zip(teams, watchers, draws, strict=True):
        rows = who.observers[:, None], who.targets[None]
        sight = (saw | (last_tick == tick))[:, *rows]
        covered = jnp.zeros(sight.shape, bool)
        if cover is not None:
            covered = jax.vmap(
                lambda c, w=who: (
                    depth_through(
                        jnp,
                        c["positions"][w.observers] + eye,
                        c["positions"][w.targets] + eye,
                        **_volumes(rules, cover, c, tick),
                    )
                    > 0.0
                )
            )(core)
        new = level1memory.noticed(
            new,
            team,
            tick,
            observers=who.observers,
            targets=who.targets,
            sight=sight,
            positions=positions,
            covered=covered,
            draws=draw,
            factor=who.notice,
            **happened,
        )
    return new


@jax.jit
def fed_deaths(memory: Any, tick: Any, others: Any) -> Any:
    """R: the deaths of `others` (A) up to `tick`, as the kill feed shows them."""
    return jax.vmap(lambda m: (level1memory.snapshot(m, tick)["deaths"] * others).sum())(memory)


@jax.jit
def grenades_called(memory: Any, habits: Any, now: Any) -> Any:
    """R x A: `level1memory.grenades_called` of every round."""
    return jax.vmap(lambda m: level1memory.grenades_called(m, habits, now))(memory)


@functools.partial(jax.jit, static_argnames=("skills", "noise"))
def record(
    skills: Any,
    noise: PositionNoise | None,
    seats: tuple[Any, Any, Any],
    misreads: tuple[Any, Any],
    *,
    memory: Any,
    world: level1memory.World,
    last_tick: Any,
    draws: level1memory.Draws,
    at: tuple[Any, Any, Any],
) -> dict[str, Any]:
    """`level1memory.record` for every round. `seats` are the team of each agent, whom each finds on its map and their
    habits, `misreads` the chances of a wrong read of armour and gun, and `at` the tick, the number of the newest round
    of callouts and its tick. `world` comes without what is worked out here: whom each agent sees, by `last_tick`."""
    team, on_map, habits = seats
    rules = level1memory.Rules(team, on_map, skills, noise, *misreads)
    tick, arrives, arrives_of = at
    # The events are no part of it: the tick's own call keeps them.
    held = {k: v for k, v in memory.items() if not k.startswith("event.")}

    def one(m: Any, w: Any, seen: Any, d: Any) -> Any:
        w = w._replace(sees=seen == tick, habits=habits)
        return level1memory.record(rules, m, w, d, tick=tick, arrives=arrives, arrives_of=arrives_of)

    return {**memory, **jax.vmap(one)(held, world, last_tick, draws)}


def lit_agents(noise: PositionNoise | None, agents: int) -> Any:
    """A: who carries a lit flashlight for the whole play."""
    lit = noise.glare.lit if noise is not None and noise.glare is not None else ()
    return np.isin(np.arange(agents), np.asarray(lit, np.int64))


__all__ = [
    "CORE_KEYS",
    "Moment",
    "Rules",
    "Seats",
    "Tables",
    "Watchers",
    "fed_deaths",
    "grenades_called",
    "lit_agents",
    "recall",
    "record",
    "take_in",
]
