"""What the bots of a commanded side report, worked out in every tick on the device (`mapgen.sim.level2memory`).

A report reaches the commander `report_delay` seconds after the tick it tells of, and the bots have to keep nothing for
that: each tick writes what a commander would know, had it no delay, into its slot of a ring (``report.TEAM.*``, rounds,
then ticks). A decision reads the slot of the tick `report_delay` ago (`delivered`). So nothing here grows with the
number of sightings or of kit reports, and none is left out.

* The statuses of the orders: `goal_status`, `utility_status`, and which items a bot has thrown (`thrown`).
* The sightings: a bot sends an event in each tick in which it first sees an enemy, or sees it again after it lost it,
  with the place of that enemy. Of these the ring holds the newest `KNOWN_ENEMY_SLOTS` (``token_*``) and the tick of
  each bot's last one (``event_tick``). An event is lost with the chance `report_drop`, drawn when it is sent, so a bot
  that dies after it saw an enemy still gets its event through.
* The kit reports: each spawn, each resupply and each pickup that changes a kit sends one, and it too can be lost.
* The loudest areas that the bots hear (`mapgen.sim.soundreport`).

``side.TEAM.*`` holds what goes on from tick to tick, and ``draw2.TEAM.*`` which reports are lost: drawn before the
rounds start, by the number of the event, tick or decision."""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import C4, GONE_OFF, PENDING
from mapgen.sim.jaxbatch import next_power_of_two
from mapgen.sim.jaxexplosives import NO_CHARGE
from mapgen.sim.kitreport import KIT_REPORT_WIDTH, REPORTED_KINDS, kit_stats_of
from mapgen.sim.ordercontract import (
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_NONE,
    GOAL_STATUS_BLOCKED,
    GOAL_STATUS_DONE,
    GOAL_STATUS_IN_PROGRESS,
    GOAL_STATUS_NONE,
    GOAL_TAKE,
    UTILITY_NONE,
    UTILITY_STATUS_DONE,
    UTILITY_STATUS_FAILED,
    UTILITY_STATUS_NONE,
    UTILITY_STATUS_PENDING,
)
from mapgen.sim.sightings import KNOWN_ENEMY_SLOTS
from mapgen.sim.soundreport import LOUDEST, SOUND_KINDS, SOUND_SLOTS
from mapgen.sim.utilityorder import item_went_off
from mapgen.sim.weapon_slots import MAX_GUNS

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import State

# The bit of a bot's thrown items that is not a kind: its own charge lies in the world and has not gone off yet.
CHARGE_LIES: Final = len(REPORTED_KINDS)
# The streams of the loss draws, apart from the other draws of the level-2 environment.
_REPORT_STREAM: Final = 4
_KIT_STREAM: Final = 6
_EVENT_STREAM: Final = 7
_SOUND_STREAM: Final = 9
# Apart from the keys that the rounds of the same seed play with.
_LOSS_STREAM: Final = 0x1055
# The sighting events of a round and side that have a draw of their own; the ones after them use the same draws again.
EVENT_DRAWS: Final = 2048
_NEVER: Final = -1
# The longest that a commander can remember an enemy (`history` of its knobs), and the ticks of it.
_LONGEST_MEMORY: Final = 600.0
_MOST_AGE_TICKS: Final = math.floor((_LONGEST_MEMORY + 1e-6) / TICK)
# The seconds of so many ticks, rounded once.
_SECONDS: Final = (np.arange(_MOST_AGE_TICKS + 1) * TICK).astype(np.float32)
# What of the entries that go on from tick to tick a commander is told.
_RING: Final = ("event_tick", "token_tick", "token_who", "token_place", "kit_told")
# What a report holds of each bot beside its events and its kit (`delivered`), with its type and its size for one bot.
_TOLD: Final = {
    "alive": (np.bool_, ()),
    "area": (np.int32, ()),
    "position": (np.float32, (3,)),
    "goal_status": (np.int32, ()),
    "utility_status": (np.int32, ()),
    "thrown": (np.int32, ()),
}


@dataclass(frozen=True)
class Reporters:
    """The commanded sides and what their bots can report: a part of the program."""

    teams: tuple[tuple[int, tuple[int, ...]], ...]  # each commanded team with its bots, the attackers first
    agents: tuple[int, ...]  # the team of each agent
    slots: int  # the ticks that the ring holds
    explosives: int | None  # the index of the explosives hook; None without a kind of explosive
    engagement: int  # the index of the engagement hook
    sounds: bool
    utility_in_time: int  # the most ticks from a utility order to the blast that does it
    utility_late: int  # the ticks after which a utility order has failed
    charge_in_time: int  # the same two for an order to use a charge
    charge_late: int


class KitClasses(NamedTuple):
    """The engagement class of each gun (-1: none) and the armour class of each kit. Without drawn kits `armour` is
    None and `guns` holds the class of each agent's gun."""

    guns: Any
    armour: Any | None


def ticks_back(seconds: float) -> int:
    """How many ticks lie between a tick and the newest one that is `seconds` old by then."""
    return max(0, math.ceil((seconds - 1e-6) / TICK))


def deadline_ticks(seconds: float) -> tuple[int, int]:
    """The ticks of a deadline: the most that are in time, and the fewest that are late."""
    return math.floor((seconds + 1e-6) / TICK), math.ceil((seconds - 1e-6) / TICK)


def empty_reports(who: Reporters, rounds: int, armour: np.ndarray[Any, Any] | None) -> State:
    """The entries of `who` before the first tick. `armour` is R x A, the armour class of each agent without drawn
    kits."""
    count = len(who.agents)
    state: State = {
        "kit.respawns": np.zeros((rounds, count), np.int32),
        "kit.started": np.zeros(rounds, bool),
        "kit.armour": np.zeros((rounds, count), np.int32) if armour is None else np.asarray(armour, np.int32),
        "cache.stage": np.zeros(rounds, np.int32),
    }
    for team, players in who.teams:
        bots = (rounds, len(players))
        held: State = {
            "goal_kind": np.full(bots, GOAL_NONE, np.int32),
            "goal_area": np.full(bots, -1, np.int32),
            "known_area": np.full((*bots, count), -1, np.int32),
            "blocked": np.zeros(bots, bool),
            "utility_status": np.full(bots, UTILITY_STATUS_NONE, np.int32),
            "utility_kind": np.full(bots, UTILITY_NONE, np.int32),
            "utility_area": np.full(bots, -1, np.int32),
            "utility_since": np.zeros(bots, np.int32),
            "thrown": np.zeros(bots, np.int32),
            "full_since": np.zeros(bots, np.int32),
            "seen": np.zeros((*bots, count), bool),
            "events": np.zeros(rounds, np.int32),
            "event_tick": np.full(bots, _NEVER, np.int32),
            "token_tick": np.full((rounds, KNOWN_ENEMY_SLOTS), _NEVER, np.int32),
            "token_who": np.zeros((rounds, KNOWN_ENEMY_SLOTS), np.int32),
            "token_place": np.zeros((rounds, KNOWN_ENEMY_SLOTS, 3), np.float32),
            "kit": np.zeros((*bots, KIT_REPORT_WIDTH), np.float32),
            "kit_told": np.zeros((*bots, KIT_REPORT_WIDTH), np.float32),
            "cache_seen": np.zeros(rounds, np.float32),
        }
        told: State = {name: np.zeros((*bots, *shape), dtype) for name, (dtype, shape) in _TOLD.items()}
        told["area"] = np.full(bots, -1, np.int32)
        ring = {name: held[name] for name in _RING} | told
        ring["cache_seen"] = np.zeros(rounds, np.float32)
        if who.sounds:
            ring["loud_place"] = np.zeros((rounds, SOUND_SLOTS, 3), np.float32)
            ring["loud_amount"] = np.zeros((rounds, SOUND_SLOTS, len(SOUND_KINDS)), np.float32)
        state |= {f"side.{team}.{name}": value for name, value in held.items()}
        # What the commander got last, and the tick of its last decision.
        state |= {f"side.{team}.told.{name}": value for name, value in told.items()}
        state[f"side.{team}.decided"] = np.full(rounds, _NEVER, np.int32)
        state |= {f"report.{team}.{name}": np.repeat(v[:, None], who.slots, axis=1) for name, v in ring.items()}
    return state


def loss_draws(
    who: Reporters, rounds: int, ticks: int, *, seed: int, delay: float, drop: float, memory: float
) -> State:
    """How late the reports of these rounds are, how long their commanders remember an enemy (`memory` seconds), and
    which reports are lost, each with the chance `drop`. The rounds have `ticks` ticks."""
    if memory > _LONGEST_MEMORY:
        raise ValueError(f"a commander remembers an enemy for at most {_LONGEST_MEMORY} s, not {memory}")
    state: State = {}
    decisions = next_power_of_two(round(ticks * TICK) + 2)
    for side, (team, players) in enumerate(who.teams):
        bots, sends = len(players), next_power_of_two(ticks + 2)
        lost = _lost(seed, side, drop, (rounds, sends, decisions, bots))
        state |= {f"draw2.{team}.{name}": value for name, value in lost.items()}
        state[f"side.{team}.delay"] = np.full(rounds, ticks_back(delay), np.int32)
        state[f"side.{team}.memory"] = np.full(rounds, math.floor((memory + 1e-6) / TICK), np.int32)
    return state


@functools.partial(jax.jit, static_argnames=("size",))
def _lost(seed: Any, side: Any, drop: Any, size: tuple[int, int, int, int]) -> State:
    """Which reports of a side are lost, drawn on the device; `size`: rounds, sends of a kit, decisions, bots."""
    rounds, sends, decisions, bots = size
    base = jax.random.fold_in(jax.random.fold_in(jax.random.key(seed), _LOSS_STREAM), side)
    shapes = {
        "event": (_EVENT_STREAM, (rounds, EVENT_DRAWS)),
        "kit": (_KIT_STREAM, (rounds, sends, bots)),
        "report": (_REPORT_STREAM, (rounds, decisions, bots)),
        "sound": (_SOUND_STREAM, (rounds, decisions, SOUND_SLOTS)),
    }
    return {
        n: jax.random.uniform(jax.random.fold_in(base, stream), shape) < drop for n, (stream, shape) in shapes.items()
    }


def recorded(  # noqa: PLR0917 - one tick of the rounds
    who: Reporters,
    ids: Any,
    kits: KitClasses,
    own: State,
    core: Mapping[str, Any],
    owns: Any,
    sight: Any,
    tick: Any,
    cache: tuple[Any, Any] | None = None,
) -> State:
    """The entries of `own` that the reports of one tick of one round change. `core` and `owns` are the core state and
    the hooks' states (by index) after the tick, `ids` the nav area of each area row, `sight` (A x A) who sees whom.
    With `cache`, the health that the objective's cache lost in the tick and who perceived that (A, the living who saw
    the cache or did the damage)."""
    here = ids[core["area_index"]].astype(jnp.int32)
    spawned = core["respawns"] > own["kit.respawns"]
    full = spawned | core["resupplied"] if "resupplied" in core else spawned
    guns, armour = _classes(who, kits, own, core, owns)
    fresh: Any = None
    if cache is not None:
        # A new objective has a new cache, and a destroyed one gets its health back for the counterattack.
        fresh = (core["stage"] != own["cache.stage"]) | core["counterattack"]
    new: State = {
        "kit.respawns": core["respawns"].astype(jnp.int32),
        "kit.started": jnp.ones_like(own["kit.started"]),
        **({} if cache is None else {"cache.stage": core["stage"].astype(jnp.int32)}),
    }
    slot = tick % who.slots
    for team, players in who.teams:
        me = np.asarray(players)
        foes = np.asarray(who.agents) != team
        old = {name: own[f"side.{team}.{name}"] for name in _KEPT}
        held = {"known_area": _known(sight[me] & foes, core["alive"], here, old["known_area"])}
        throws = {} if who.explosives is None else owns[who.explosives]
        held["utility_status"] = _utility_status(who, ids, throws, old, me, here[me], tick)
        held["thrown"] = _thrown(who, throws, old, me)
        told = {
            "alive": core["alive"][me],
            "area": here[me],
            "position": core["positions"][me].astype(jnp.float32),
            "goal_status": _goal_status(old, held["known_area"], here[me]),
            "utility_status": held["utility_status"],
            "thrown": held["thrown"],
        }
        if "charge_state" in throws:
            lies = (throws["charge_state"][me] != NO_CHARGE).astype(jnp.int32)
            told["thrown"] = told["thrown"] | (lies << CHARGE_LIES)
        # A new kit: what the bot used up before no longer counts.
        held["thrown"] = jnp.where(full[me], 0, held["thrown"])
        held["full_since"] = jnp.where(full[me], tick, old["full_since"]).astype(jnp.int32)
        held |= _sightings(own[f"draw2.{team}.event"], old, sight[me] & foes, core["positions"], tick)
        counts = throws["count"][me] if throws else jnp.zeros((len(players), 1), jnp.int32)
        stats = kit_stats_of(counts, guns[me], armour[me], core["night_vision_gear"][me])
        sent = _sends(old["kit"], stats) | full[me] | ~own["kit.started"]
        lost = own[f"draw2.{team}.kit"]
        lost = lost[tick % lost.shape[0]]
        held["kit"] = stats
        held["kit_told"] = jnp.where((sent & ~lost)[:, None], stats, old["kit_told"])
        ring: State = {name: held[name] for name in _RING}
        if who.sounds:
            ring |= {name: owns[0][f"{name}.{team}"] for name in LOUDEST}
        if cache is not None:
            lost, perceived = cache
            gained = jnp.where(perceived[me].any(), lost, 0.0)
            held["cache_seen"] = jnp.where(fresh, 0.0, old["cache_seen"] + gained).astype(jnp.float32)
            entry = f"report.{team}.cache_seen"
            # What the ring still holds of the old cache is not news of the new one.
            new[entry] = jnp.where(fresh, 0.0, own[entry]).at[slot].set(held["cache_seen"])
        new |= {f"side.{team}.{name}": value for name, value in held.items()}
        for name, value in (ring | told).items():
            entry = f"report.{team}.{name}"
            new[entry] = own[entry].at[slot].set(value)
        # Before its first report a commander knows with which bots the rounds began.
        first = f"side.{team}.told.alive"
        new[first] = jnp.where(own["kit.started"], own[first], told["alive"])
    return new


_KEPT: Final = (
    *("goal_kind", "goal_area", "known_area", "blocked", "utility_status", "utility_kind", "utility_area"),
    *("utility_since", "thrown", "full_since", "seen", "events", "event_tick", "token_tick", "token_who"),
    *("token_place", "kit", "kit_told", "cache_seen"),
)


def _classes(who: Reporters, kits: KitClasses, own: State, core: Mapping[str, Any], owns: Any) -> tuple[Any, Any]:
    """The engagement class and the armour class of each agent (A), as its kit report tells them. The gun is the first
    one of its list, so a switch of guns changes no kit."""
    if kits.armour is None:
        return kits.guns, own["kit.armour"]
    gun = owns[who.engagement]
    rows = gun["gun_list_kit"][:, :MAX_GUNS] if "gun_list_kit" in gun else gun["gun_kit"][:, None]
    first = jnp.take_along_axis(rows, (rows >= 0).argmax(axis=1)[:, None], axis=1)[:, 0]
    worn = core["kit_armour_class"] if "kit_armour_class" in core else kits.armour[core["kit_row"]]
    return jnp.where(first < 0, -1, kits.guns[jnp.maximum(first, 0)]), worn


def _known(seen: Any, alive: Any, here: Any, known: Any) -> Any:
    """P x A: where each bot knows enemies to be. It knows of an enemy in the area where it last saw it alive, and
    forgets it once it sees it die (seen in this tick and dead after it)."""
    return jnp.where(seen & ~alive, -1, jnp.where(seen, here, known)).astype(jnp.int32)


def _goal_status(old: State, known: Any, here: Any) -> Any:
    """Each bot's goal status now (`level-contract.md`, status up). It is the bot's callout: move is done in X, take in
    X when the bot knows of no living enemy in X, leave out of X; hold is never done; blocked (no nav path to X when the
    order came) stays until another order."""
    kind, goal = old["goal_kind"], old["goal_area"]
    in_x = here == goal
    enemy_in_x = ((known == goal[:, None]) & (known >= 0)).any(axis=1)
    done = ((kind == GOAL_MOVE) & in_x) | ((kind == GOAL_TAKE) & in_x & ~enemy_in_x) | ((kind == GOAL_LEAVE) & ~in_x)
    status = jnp.where(done, GOAL_STATUS_DONE, GOAL_STATUS_IN_PROGRESS)
    status = jnp.where(old["blocked"], GOAL_STATUS_BLOCKED, status)
    return jnp.where(kind == GOAL_NONE, GOAL_STATUS_NONE, status).astype(jnp.int32)


def _utility_status(  # noqa: PLR0917 - the pieces of one side
    who: Reporters,
    ids: Any,
    throws: Mapping[str, Any],
    old: State,
    me: Any,
    here: Any,
    tick: Any,
) -> Any:
    """Each bot's utility status now. A pending order is done when an item of the ordered kind that the bot threw after
    the order went off in nav area Y (a charge: exploded near Y) in time, and failed once the deadline
    passes without it. The item's own blast tick decides."""
    status, since = old["utility_status"], old["utility_since"]
    if throws:
        kind = old["utility_kind"] - 1
        went_off, blast = item_went_off(throws, ids, len(who.agents), me, here, since, kind, old["utility_area"])
        in_time = jnp.where(kind == C4, who.charge_in_time, who.utility_in_time)
        done = went_off & (blast - since <= in_time)
        status = jnp.where((status == UTILITY_STATUS_PENDING) & done, UTILITY_STATUS_DONE, status)
    late = tick - since >= jnp.where(old["utility_kind"] - 1 == C4, who.charge_late, who.utility_late)
    status = jnp.where((status == UTILITY_STATUS_PENDING) & late, UTILITY_STATUS_FAILED, status)
    return status.astype(jnp.int32)


def _thrown(who: Reporters, throws: Mapping[str, Any], old: State, me: Any) -> Any:
    """The kinds each bot called out as thrown since its last full kit, one bit for each. It calls out the item of its
    last utility order when it throws it."""
    if not throws:
        return old["thrown"]
    slots = throws["command_state"].shape[0] - len(who.agents) + me
    state, kind = throws["command_state"][slots], throws["command_kind"][slots]
    since = jnp.maximum(old["utility_since"], old["full_since"])
    now = ((state == PENDING) | (state == GONE_OFF)) & (throws["command_tick"][slots] >= since)
    now &= kind == old["utility_kind"] - 1
    return jnp.where(now, old["thrown"] | (1 << jnp.maximum(kind, 0)), old["thrown"]).astype(jnp.int32)


def _sightings(lost: Any, old: State, seen: Any, positions: Any, tick: Any) -> State:
    """The sighting events of this tick, added to the newest ones that got through. `seen` is P x A."""
    bots, agents = seen.shape
    new = (seen & ~old["seen"]).reshape(-1)
    number = old["events"] + jnp.cumsum(new) - 1
    kept = new & ~lost[number % lost.shape[0]]
    count = kept.sum()
    # The newest come first: of one tick those of the last bot, and of these the one of the last enemy.
    after = count - jnp.cumsum(kept)
    place = jnp.where(kept, after, KNOWN_ENEMY_SLOTS)
    at = jnp.arange(KNOWN_ENEMY_SLOTS) - count
    who, foe = np.divmod(np.arange(bots * agents), agents)

    def joined(values: Any, held: Any) -> Any:
        moved = jnp.where((at >= 0).reshape((-1,) + (1,) * (held.ndim - 1)), held[jnp.maximum(at, 0)], held)
        return moved.at[place].set(values.astype(held.dtype), mode="drop")

    return {
        "seen": seen,
        "events": (old["events"] + new.sum()).astype(jnp.int32),
        "event_tick": jnp.where(kept.reshape(bots, agents).any(axis=1), tick, old["event_tick"]).astype(jnp.int32),
        "token_tick": joined(jnp.full(len(who), tick), old["token_tick"]),
        "token_who": joined(jnp.asarray(who), old["token_who"]),
        "token_place": joined(positions[foe], old["token_place"]),
    }


def _sends(before: Any, now: Any) -> Any:
    """Which bots picked something up: a count of their kit grew, or it has another gun class, armour or goggles. An
    item that was used up is no report."""
    counts = len(REPORTED_KINDS)
    return (now[:, :counts] > before[:, :counts]).any(axis=1) | (now[:, counts:] != before[:, counts:]).any(axis=1)


class Delivered(NamedTuple):
    """What a commander has got of its bots by now, for one round: the fields of `CommanderObs` with these names."""

    alive: Any
    area: Any
    position: Any
    goal_status: Any
    utility_status: Any
    thrown: Any
    sees_enemy: Any
    known_enemy: Any
    known_enemy_reporter: Any
    known_enemy_position: Any
    known_enemy_age: Any
    kit_report: Any
    sound_place: Any | None
    sound_amount: Any | None
    cache_seen: Any


def delivered(own: State, team: int, tick: Any, decision: Any) -> tuple[Delivered, State]:
    """What the commander of `team` has got at `tick`, its `decision`-th decision, and the entries of `own` (one round)
    that keep it: a bot whose report is lost stays as the commander last had it."""
    ring = {k[len(f"report.{team}.") :]: v for k, v in own.items() if k.startswith(f"report.{team}.")}
    mine, draws = f"side.{team}.", f"draw2.{team}."
    at = tick - own[f"{mine}delay"]
    slot = jnp.maximum(at, 0) % ring["alive"].shape[0]
    there = {name: value[slot] for name, value in ring.items()}
    lost = _nth(own[f"{draws}report"], decision)
    told = {}
    for name in _TOLD:
        last = own[f"{mine}told.{name}"]
        told[name] = jnp.where(lost.reshape((-1,) + (1,) * (last.ndim - 1)), last, there[name])
    decided = own[f"{mine}decided"]
    fresh = (decided < 0) | (there["event_tick"] > decided - own[f"{mine}delay"])
    age = tick - there["token_tick"]
    known = (at >= 0) & (there["token_tick"] >= 0) & (age <= own[f"{mine}memory"])
    heard = (None, None)
    if "loud_place" in ring:
        called = (at >= 0) & ~_nth(own[f"{draws}sound"], decision)[:, None]
        heard = tuple(jnp.where(called, there[name], 0.0) for name in LOUDEST)
    return Delivered(
        **told,
        sees_enemy=(at >= 0) & (there["event_tick"] >= 0) & fresh,
        known_enemy=known,
        known_enemy_reporter=jnp.where(known, there["token_who"], 0),
        known_enemy_position=jnp.where(known[:, None], there["token_place"], 0.0),
        known_enemy_age=jnp.where(known, jnp.asarray(_SECONDS)[jnp.clip(age, 0, _MOST_AGE_TICKS)], 0.0),
        kit_report=jnp.where(at >= 0, there["kit_told"], 0.0),
        sound_place=heard[0],
        sound_amount=heard[1],
        cache_seen=jnp.where(at >= 0, there["cache_seen"], 0.0),
    ), {f"{mine}told.{name}": value for name, value in told.items()}


def _nth(draws: Any, n: Any) -> Any:
    return draws[n % draws.shape[0]]


__all__ = [
    "CHARGE_LIES",
    "EVENT_DRAWS",
    "Delivered",
    "KitClasses",
    "Reporters",
    "deadline_ticks",
    "delivered",
    "empty_reports",
    "loss_draws",
    "recorded",
    "ticks_back",
]
