"""What level 1's players remember of each other, for one round, as functions on the device.

The state is a flat dict of arrays, each there from the start with its final type and size (`setup` gives it for all
rounds, rounds first; map the functions over them). It holds:

* `past.*`: a ring of the last world snapshots, one for each decision step (`_Snapshot` of `level1env`).
* `call.*` and `told.*`: the callouts of sightings on their way, and what they told each team.
* `mark.*`: the marks of the order menu.
* `mates.*`: where each player believes its teammates are (`mapgen.sim.level1mates`).
* `glance.*`: how each player misreads the enemies it saw (`mapgen.sim.level1glances`).
* `event.TEAM.*`: what each player of a team noticed of each enemy (`mapgen.sim.enemyevents`), after `events_setup`.

The draws of a tick are inputs (`draws`), from the same seeded streams as the NumPy classes take them. The habits of
each agent (`mapgen.sim.habits`) are part of the world a round stands in.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level1device
from mapgen.sim.constants import TICK
from mapgen.sim.level0loadout import ARMOUR_CLASSES, misread_shift
from mapgen.sim.level1glances import GLANCE_STREAM, WEAPON_STEPS
from mapgen.sim.level1mates import LOOK_STREAM, NEVER, SEEN_STREAM
from mapgen.sim.settings import HABITS, PositionNoise
from mapgen.sim.skillknobs import MARK_AGAIN, MARK_RANGE, MARK_WAIT, TeamSkills
from mapgen.sim.teamchannels import CHANNELS

Memory = dict[str, Any]
LONG_AGO: Final = -(10**6)
# The stream of the errors of the places called out (`host_draws`). No other draw of a round has this number.
SPOKEN_STREAM: Final = 14


class Rules(NamedTuple):
    """What the memory follows: the same for all rounds of a batch."""

    team: Any  # A: the team of each agent
    on_map: Any  # A x A: whom each player finds on its tactical map
    skills: TeamSkills
    noise: PositionNoise | None
    armour_most: float  # the chances of a wrong read at the far range, before the habit of the looker
    weapon_most: float


class World(NamedTuple):
    """One round as it stands after a decision step."""

    alive: Any  # A
    positions: Any  # A x 3
    respawns: Any  # A
    deaths: Any  # A
    sees: Any  # A x A: whom each agent sees now, of any team
    sees_mate: Any  # A x A
    held: Any  # A: the catalogue row of the gun in each agent's hand
    sees_grenade: Any  # A
    habits: Any  # A x `HABITS`


class Draws(NamedTuple):
    """The random numbers of one step."""

    call: Any  # 6 x A: `level1env._call_draws`
    spoken: Any  # A x A x 3, normal: the error of the places called out that arrive now
    seen: Any  # A x A x 3, normal: the error of a teammate in sight
    glance: Any  # A x A x 4, uniform


def host_draws(seed: int, tick: int, rounds: int, agents: int) -> Draws:
    """The draws of `tick` for every round, rounds first."""

    def stream(*parts: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([seed, *parts]))

    pair, flat = (rounds, agents, agents), (rounds, agents)
    call = [
        stream(5, tick, k).random(flat) if k in {0, 1, 5} else stream(5, tick, k).standard_normal(flat)
        for k in range(6)
    ]
    out = Draws(
        np.stack(call, axis=1),
        stream(SPOKEN_STREAM, max(arriving_call(tick), 0)).standard_normal((*pair, 3)),
        stream(SEEN_STREAM, tick).standard_normal((*pair, 3)),
        stream(GLANCE_STREAM, tick).random((*pair, 4)),
    )
    call, spoken, seen, glance = (np.asarray(x, np.float32) for x in out)
    # A share just below 1 must not become 1 in 32 bits: it picks a row of a list.
    return Draws(call, spoken, seen, np.minimum(glance, np.nextafter(np.float32(1.0), np.float32(0.0))))


def _habit(habits: Any, name: str) -> Any:
    return habits[..., HABITS.index(name)]


def arriving_call(tick: int) -> int:
    """The number of the newest round of callouts that has reached the team by `tick`; below 0 before the first."""
    return int(np.floor((tick * TICK - CHANNELS.position_delay) / CHANNELS.position_period + 1e-9))


def call_tick(call: int) -> int:
    """The tick whose places the round of callouts `call` tells."""
    return round(call * CHANNELS.position_period / TICK)


def setup(rounds: int, agents: int, *, skills: TeamSkills, seed: int, step: int, habits: Any) -> Memory:
    """The memory of `rounds` rounds before the first record, which comes every `step` ticks. `habits` (A x `HABITS`)
    are those of the agents: the slowest teller sets how long the rings are."""
    flat, pair = (rounds, agents), (rounds, agents, agents)
    habits = np.asarray(habits, np.float32)
    slowest = float(np.max(_habit(habits, "callout_delay")))
    reach = max(
        CHANNELS.position_period + CHANNELS.position_delay,
        CHANNELS.sighting_delay * slowest,
        CHANNELS.kill_feed_delay,
    )
    kept = round((reach + 1.0) / TICK) // step + 2
    longest = round(slowest * (skills.callout_delay + skills.callout_jitter) / TICK) + 1
    past, late = (rounds, kept), (rounds, longest)
    phase = np.random.default_rng(np.random.SeedSequence([seed, LOOK_STREAM])).random(flat)
    return {
        "past.tick": np.full(past, NEVER, np.int32),
        "past.alive": np.zeros((*past, agents), bool),
        "past.positions": np.zeros((*past, agents, 3), np.float32),
        "past.sees": np.zeros((*past, agents), bool),
        "past.sees_grenade": np.zeros((*past, agents), bool),
        "past.deaths": np.zeros((*past, agents), np.int32),
        "past.respawns": np.zeros((*past, agents), np.int32),
        "past.call": np.zeros((*past, 6, agents), np.float32),
        "call.due": np.full((*late, agents), NEVER, np.int32),
        "call.look": np.full((*late, agents), NEVER, np.int32),
        "call.error": np.zeros((*late, agents, 3), np.float32),
        "call.sees": np.zeros((*late, agents, agents), bool),
        "call.places": np.zeros((*late, agents, 3), np.float32),
        "told.tick": np.full(pair, NEVER, np.int32),
        "told.position": np.zeros((*pair, 3), np.float32),
        "mark.tick": np.full(pair, NEVER, np.int32),
        "mark.position": np.zeros((*pair, 3), np.float32),
        "mark.due": np.full(flat, NEVER, np.int32),
        "mark.last": np.full(flat, LONG_AGO, np.int32),  # when each player last marked an enemy
        "mark.of": np.full(flat, LONG_AGO, np.int32),  # when each enemy was last marked
        "mates.place": np.zeros((*pair, 3), np.float32),
        "mates.velocity": np.zeros((*pair, 3), np.float32),
        "mates.error": np.zeros(pair, np.float32),
        "mates.tick": np.full(pair, NEVER, np.int32),
        "mates.in_sight": np.zeros(pair, bool),
        "mates.next_look": np.rint(
            phase * (skills.map_period * _habit(habits, "map_period").astype(np.float64)) / TICK
        ).astype(np.int32),
        "mates.looking": np.full(flat, NEVER, np.int32),
        "mates.last_call": np.full(rounds, NEVER, np.int32),
        "glance.in_sight": np.zeros(pair, bool),
        "glance.held": np.zeros(pair, np.int32),
        "glance.armour": np.zeros(pair, np.int32),
        "glance.weapon": np.zeros(pair, np.int32),
    }


def snapshot(m: Mapping[str, Any], tick: Any) -> Memory:
    """The newest snapshot at or before `tick` (its fields without `past.`), or the oldest kept one when none is so
    old; `found` says which."""
    at = m["past.tick"]
    old = (at != NEVER) & (at <= tick)
    first = jnp.argmin(jnp.where(at == NEVER, jnp.iinfo(jnp.int32).max, at))
    row = jnp.where(old.any(), jnp.argmax(jnp.where(old, at, NEVER)), first)
    return {k.removeprefix("past."): v[row] for k, v in m.items() if k.startswith("past.")} | {"found": old.any()}


def grenades_called(m: Mapping[str, Any], habits: Any, tick: Any) -> Any:
    """A: the "grenade!" of each agent that reaches its team at `tick`, each as late as its caller is."""
    delay = jnp.rint(CHANNELS.sighting_delay * _habit(habits, "callout_delay") / TICK).astype(jnp.int32)
    called = m["past.sees_grenade"] & m["past.alive"]

    def of(agent: Any, when: Any) -> Any:
        return snapshot({"past.tick": m["past.tick"], "past.called": called[:, agent]}, when)["called"]

    return jax.vmap(of)(jnp.arange(delay.shape[0]), tick - delay)


def _velocity(m: Mapping[str, Any], *, tick: Any, alive: Any, positions: Any, respawns: Any) -> Any:
    """A x 3: the motion of each player from the snapshot before `tick`; 0 with none, and across a death."""
    before = snapshot(m, tick - 1)
    same_life = alive & before["alive"] & (respawns == before["respawns"]) & before["found"]
    moved = (positions - before["positions"]) / (jnp.maximum(tick - before["tick"], 1) * TICK)
    return (moved * same_life[:, None]).astype(jnp.float32)


def _glance(rules: Rules, m: Memory, w: World, enemy: Any, draws: Any) -> Memory:
    """`EnemyGlances.watch`."""
    fresh = enemy & ~m["glance.in_sight"]
    other = fresh | (enemy & (m["glance.held"] != w.held[None, :]))
    distance = jnp.linalg.norm(w.positions[:, None] - w.positions[None, :], axis=-1)
    places = 1 + (draws[..., 2] * (len(ARMOUR_CLASSES) - 1)).astype(jnp.int32)
    shares = 1 + (draws[..., 3] * WEAPON_STEPS).astype(jnp.int32)
    habit = _habit(w.habits, "misread")[:, None]  # of the looker
    armour = misread_shift(draws[..., 0], places, distance, jnp.minimum(rules.armour_most * habit, 1.0))
    weapon = misread_shift(draws[..., 1], shares, distance, jnp.minimum(rules.weapon_most * habit, 1.0))
    return {
        **m,
        "glance.in_sight": enemy,
        "glance.held": jnp.where(enemy, w.held[None, :], m["glance.held"]),
        "glance.armour": jnp.where(fresh, armour, m["glance.armour"]),
        "glance.weapon": jnp.where(other, weapon, m["glance.weapon"]),
    }


def _delay(skills: TeamSkills, draw: Any, habits: Any) -> Any:
    """How many ticks a callout or a mark of each agent takes, by its uniform `draw`."""
    seconds = skills.callout_delay + skills.callout_jitter * (2.0 * draw - 1.0)
    seconds = seconds * _habit(habits, "callout_delay")
    return jnp.rint(seconds / TICK).astype(jnp.int32)


def _call_out(rules: Rules, m: Memory, w: World, *, sees: Any, call: Any, tick: Any) -> Memory:
    """What each agent sees now goes into the ring, and each called-out sighting (`sees`, A) gets its arrival."""
    skills, late = rules.skills, m["call.due"].shape[0]
    slot, who = tick % late, jnp.arange(sees.shape[0])
    told = sees & (call[0] < jnp.minimum(skills.callout_chance * _habit(w.habits, "callouts"), 1.0))
    due = tick + _delay(skills, call[1], w.habits)
    at = jnp.where(told, due % late, late)  # out of the ring: nothing is written
    return {
        **m,
        "call.sees": m["call.sees"].at[slot].set(w.sees),
        "call.places": m["call.places"].at[slot].set(w.positions),
        "call.due": m["call.due"].at[at, who].set(due, mode="drop"),
        "call.look": m["call.look"].at[at, who].set(tick, mode="drop"),
        "call.error": m["call.error"]
        .at[at, who]
        .set((skills.mark_noise * _habit(w.habits, "place_error"))[:, None] * call[2:5].T, mode="drop"),
    }


def _mark(rules: Rules, m: Memory, w: World, *, enemy: Any, call: Any, goes_on: Any, tick: Any) -> Memory:
    """The marks of the order menu (`Level1Env._mark_enemies`)."""
    looks = enemy.any(axis=-1) & w.alive
    begins = looks & ~goes_on & (call[5] < jnp.minimum(rules.skills.mark_chance * _habit(w.habits, "callouts"), 1.0))
    due = jnp.where(begins, tick + _delay(rules.skills, call[1], w.habits), jnp.where(looks, m["mark.due"], NEVER))
    now = due == tick
    away = jnp.linalg.norm(w.positions[None] - w.positions[:, None], axis=-1)  # marker x other
    nearest = jnp.argmin(jnp.where(enemy, away, jnp.inf), axis=-1)
    may = (
        now
        & (tick - m["mark.last"] >= round(MARK_WAIT / TICK))
        & (tick - m["mark.of"][nearest] >= round(MARK_AGAIN / TICK))
    )
    # Of several players that would mark one enemy in the same tick, the first does.
    picks = may[:, None] & (nearest[:, None] == jnp.arange(may.shape[0]))  # marker x enemy
    marker, marked = jnp.argmax(picks, axis=0), picks.any(axis=0)
    marks = jnp.zeros_like(may).at[jnp.where(marked, marker, may.shape[0])].set(True, mode="drop")
    hears = w.alive[:, None] & (rules.team[:, None] == rules.team[marker][None]) & (away[marker].T <= MARK_RANGE)
    hears &= marked[None] & (jnp.arange(may.shape[0])[:, None] != marker[None])  # hearer x enemy
    return {
        **m,
        "mark.due": jnp.where(now, NEVER, due),
        "mark.last": jnp.where(marks, tick, m["mark.last"]),
        "mark.of": jnp.where(marked, tick, m["mark.of"]),
        "mark.tick": jnp.where(hears, tick, m["mark.tick"]),
        "mark.position": jnp.where(hears[..., None], w.positions[None], m["mark.position"]),
    }


def _believe(m: Memory, who: Any, tick: Any, *, place: Any, velocity: Any, error: Any) -> Memory:
    who = who & (tick >= m["mates.tick"])
    return {
        **m,
        "mates.place": jnp.where(who[..., None], place, m["mates.place"]),
        "mates.velocity": jnp.where(who[..., None], velocity, m["mates.velocity"]),
        "mates.error": jnp.where(who, error, m["mates.error"]),
        "mates.tick": jnp.where(who, tick, m["mates.tick"]),
    }


def _watch_mates(
    rules: Rules, m: Memory, w: World, *, sees: Any, arrives: Any, arrives_of: Any, draws: Draws, tick: Any
) -> Memory:
    """`MatePlaces.update`. `arrives` is the number of the newest round of callouts and `arrives_of` its tick."""
    skills, noise = rules.skills, rules.noise
    mates = (rules.team[:, None] == rules.team[None]) & ~jnp.eye(rules.team.shape[0], dtype=bool)
    velocity = _velocity(m, tick=tick, alive=w.alive, positions=w.positions, respawns=w.respawns)
    told = snapshot(m, arrives_of)
    comes = (arrives > m["mates.last_call"]) & told["found"]
    ran = _velocity(m, tick=told["tick"], alive=told["alive"], positions=told["positions"], respawns=told["respawns"])
    m = {**m, "mates.last_call": jnp.where(comes, arrives, m["mates.last_call"])}
    off = _habit(w.habits, "place_error")
    place = told["positions"][None] + skills.mark_noise * off[None, :, None] * draws.spoken
    said = skills.mark_noise * off[None]  # of the teller
    m = _believe(m, mates & told["alive"][None] & comes, told["tick"], place=place, velocity=ran[None], error=said)
    if skills.map_period > 0.0:
        free = w.alive & ~sees
        looking = jnp.where(free, m["mates.looking"], NEVER)
        looking = jnp.where(free & (looking == NEVER) & (tick >= m["mates.next_look"]), tick, looking)
        takes = jnp.rint(skills.map_look * _habit(w.habits, "map_look") / TICK).astype(jnp.int32)
        ready = (looking != NEVER) & (tick - looking >= takes)
        period = jnp.rint(skills.map_period * _habit(w.habits, "map_period") / TICK).astype(jnp.int32)
        after = tick + jnp.maximum(period, 1)
        m = {
            **m,
            "mates.looking": jnp.where(ready, NEVER, looking),
            "mates.next_look": jnp.where(ready, after, m["mates.next_look"]),
        }
        read = mates & w.alive[:, None] & w.alive[None] & rules.on_map & ready[:, None]
        m = _believe(m, read, tick, place=w.positions[None], velocity=0.0, error=0.0)
    in_sight = mates & w.alive[:, None] & w.alive[None] & w.sees_mate
    sd = jnp.zeros(in_sight.shape, jnp.float32)
    if noise is not None:
        sd = noise.near + noise.per_range * jnp.linalg.norm(w.positions[None] - w.positions[:, None], axis=-1)
        sd = sd * off[:, None]  # of the reader
    m = _believe(
        m, in_sight, tick, place=w.positions[None] + sd[..., None] * draws.seen, velocity=velocity[None], error=sd
    )
    return {**m, "mates.in_sight": in_sight}


def _hear_callouts(m: Memory, tick: Any) -> Memory:
    """What the callouts that arrive at `tick` tell the team: whom the caller saw at its look, and about where."""
    late = m["call.due"].shape[0]
    slot, who = tick % late, jnp.arange(m["call.due"].shape[1])
    arrives, look = m["call.due"][slot] == tick, m["call.look"][slot]
    newer = arrives[:, None] & m["call.sees"][look % late, who] & (look[:, None] > m["told.tick"])
    places = m["call.places"][look % late] + m["call.error"][slot][:, None]
    return {
        **m,
        "told.tick": jnp.where(newer, look[:, None], m["told.tick"]),
        "told.position": jnp.where(newer[..., None], places, m["told.position"]),
    }


def record(rules: Rules, m: Memory, w: World, draws: Draws, *, tick: Any, arrives: Any, arrives_of: Any) -> Memory:
    """The memory after the players took in the world `w` of `tick` (`Level1Env._record`). `arrives` and `arrives_of`
    are `arriving_call(tick)` and the `call_tick` of it."""
    rules = rules._replace(team=jnp.asarray(rules.team), on_map=jnp.asarray(rules.on_map))
    enemy = w.sees & (rules.team[:, None] != rules.team[None])
    sees = enemy.any(axis=-1)
    m = _glance(rules, m, w, enemy, draws.glance)
    # A sighting keeps the draws of the tick it began on for as long as it lasts.
    last = snapshot(m, tick)
    goes_on = last["sees"] & last["alive"] & last["found"]
    call = jnp.where(goes_on, last["call"], draws.call)
    m = _call_out(rules, m, w, sees=sees & w.alive, call=call, tick=tick)
    if rules.skills.mark_chance > 0.0:
        m = _mark(rules, m, w, enemy=enemy, call=call, goes_on=goes_on, tick=tick)
    m = _watch_mates(rules, m, w, sees=sees, arrives=arrives, arrives_of=arrives_of, draws=draws, tick=tick)
    m = _hear_callouts(m, tick)
    row = jnp.argmin(m["past.tick"])  # the oldest one goes
    now = {
        "tick": tick,
        "alive": w.alive,
        "positions": w.positions,
        "sees": sees,
        "sees_grenade": w.sees_grenade,
        "deaths": w.deaths,
        "respawns": w.respawns,
        "call": call,
    }
    return {**m, **{f"past.{k}": m[f"past.{k}"].at[row].set(v) for k, v in now.items()}}


def events_setup(rounds: int, team: int, observers: int, targets: int) -> Memory:
    """What the `observers` of `team` noticed of its `targets` enemies before the first tick."""
    start = level1device.new_tracker((rounds,), observers, targets)
    return {f"event.{team}.{name}": np.array(value) for name, value in start._asdict().items()}


def noticed(memory: Mapping[str, Any], team: int, tick: Any, **seen: Any) -> Memory:
    """`memory` after `team`'s players took in one tick (`level1device.update_tracker`, which names `seen`)."""
    names = {name: f"event.{team}.{name}" for name in level1device.Tracker._fields}
    tracker = level1device.Tracker(**{name: memory[key] for name, key in names.items()})
    new = level1device.update_tracker(tracker, tick, **seen)
    return {**memory, **{key: getattr(new, name) for name, key in names.items()}}


__all__ = [
    "Draws",
    "Memory",
    "Rules",
    "World",
    "arriving_call",
    "call_tick",
    "events_setup",
    "grenades_called",
    "host_draws",
    "noticed",
    "record",
    "setup",
    "snapshot",
]
