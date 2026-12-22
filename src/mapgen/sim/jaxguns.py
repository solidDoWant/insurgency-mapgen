"""Fire cycles, magazines and reloads on the JAX engagement model, one round at a time.

`GunTables` holds the per-agent numbers of `mapgen.sim.guns.Gun` as device arrays; `gun_state` is each
agent's ammunition at the start of a round and `gun_tick` advances it by one tick. The state of one agent:

* ``clip``: the rounds in the gun, the chambered one included;
* ``mags``: the rounds in each carried magazine, in the order the agent carries them. A round-by-round
  weapon keeps its loose rounds in the first slot;
* ``wait``: seconds from the start of the tick until the gun may fire again (the cycle, the end of a
  reload, or an interrupted round-by-round reload);
* ``kind`` and ``reload``: the reload under way (`NONE`, `TACTICAL`, `EMPTY`, or a phase of a round-by-round load:
  `START`, `START_UP`, `ROUNDS`, `TOP_UP`, `FINISH`) and the seconds left until it ends, or until the phase or the
  round under way does;
* ``trigger`` and ``load_stop``: the trigger was held at the last tick, and a fire press has ended the round-by-round
  load under way (the round under way still goes in);
* ``shots`` and ``shot_at``: the rounds fired this tick and the time of the first (-1 with none);
* ``kit`` and ``pending``: the agent's gun, as an index into the batch's gun catalogue (`GunTables`), and the
  gun it has asked for (-1 for none). A pending gun is held until the agent respawns or resupplies, and then
  replaces the old one with a full kit;
* ``estimate`` and ``burst``: the rounds the agent believes are in its gun, and the rounds it fired in
  its current burst. Policies see the estimate, never ``clip`` (`gun_tick`);
* ``racked``: the gun has been drawn since it was given (a spawn or a resupply);
* ``queue`` and ``held`` (only a state made with them): the rounds left in the burst under way and whether the trigger
  has been held since a burst started.

Burst fire (a state with ``queue``; `gun_tick` gets ``burst``, the fire mode each agent asks for). A weapon fires
bursts when its only mode is burst (`GunTables.burst_only`), or when it has a burst mode and its agent asks for it.
A trigger pull starts a burst: the first round leaves at once, and the burst fires ``burst_rounds`` rounds a fire
cycle apart, whether or not the trigger stays held. Then the gun waits ``burst_delay`` seconds from the last round
(not a fire cycle: the delay replaces it). A held trigger starts no second burst: the next one starts at the first
tick after a release. A burst ends early when the magazine runs dry or a reload starts. Semi-automatic fire (a state
with ``queue``; `gun_tick` gets ``semi``): one round per press. ``fire`` means "keep firing", and the bot taps the
trigger as the gun is ready again, so such a gun fires at its cycle too, which is at least the two ticks of a press and
a release (`_PRESS_SECONDS`). This is how the server plays it
(``CINSWeaponBallistic::PrimaryAttack`` at ``0x2ee770`` queues the ``bursts`` rounds after the first, and
``ItemPostFrame`` at ``0x2f0550`` fires them and then waits the burst delay).

Racking (on only when `gun_state` and `gun_tick` get ``racking=True``). A spawn, a respawn and a resupply
draw the gun unracked, and the draw racks it: the gun fires no sooner than its ``rack`` seconds after that
start. Holding fire does not start the rack sooner or make it shorter. A gun racks once: the end of that draw, or a
switch that breaks it off, marks it racked (static read of ``CINSWeapon::DefaultDeploy``: the first draw clears the
flag, and nothing sets it again on an existing gun). A gun of the secondary slot that is first drawn outside a spawn
zone does not rack.

The fire cycle and the burst delay are whole server ticks (`mapgen.sim.guns.whole_ticks`), except a measured cycle.

The rules. A shooter fires while it has a target, its gun holds rounds, it is not reloading and its cycle
has passed; with a cycle shorter than a tick it fires several rounds in one tick. A gun that runs dry
starts an empty reload (unless `gun_tick` gets ``dry_reload`` off: then only a reload request starts it). With no
enemy in sight, a gun that is not full starts a tactical reload when a
carried magazine (or a loose round) can add rounds. A magazine reload takes the magazine the weapon's
choice rule picks (the fullest, or the first with rounds) and puts the old one at the end of the list
with its rounds (a gun with `Gun.drop_partial` loses it); a tactical reload on a closed-bolt
weapon keeps the chambered round. An
empty reload takes the empty time and keeps no round: the gun chambers one round of the new magazine. So a gun
that spawned or reloaded empty holds one round less than its `capacity`, and a request may top it up. A
round-by-round load has three phases. The start (`START`, or `START_UP` with a round in the gun) loads nothing, except
the first round of an empty tube on a gun with `Gun.start_loads`. Then one round goes in per step until the gun is full
or no loose round is left. Full is the capacity when a round was in the chamber at the start (`TOP_UP`) or the start
chambers one (`Gun.start_loads`), and the magazine size on another gun that was empty (`ROUNDS`), because it chambers
one of the loaded rounds at the end. Last comes the end phase (`FINISH`); the gun is ready `Gun.interrupt` seconds after
the last round went in. A shooter with a target and a round in the gun ends the load: the round under way goes in and
the end phase plays. On an empty gun only a new press does, not a trigger held since before the load. A bolt rifle
without `Gun.start_loads` whose load is ended in its start stays empty, and no shot follows (engine check of the m40a1).

Reloads start at the end of a tick and end inside one. A magazine is in before the reload's animation ends: the gun
fires no sooner than its gap after the reload (`Gun.reload_fire_gap`, `Gun.empty_fire_gap`), whether or not the trigger
is held. A reload request counts only when no reload was under way at the start of the tick: one press is one reload.

Where a round goes besides the target (`stray_chances`). Each round flies along the line from the shooter
to its target, in a cone of the gun's spread. Another agent's closeness to that line is 1 on the line and
falls to 0 at the edge of the cone (half-width `BODY_RADIUS` plus the spread's width at the agent's
distance), so a wider spread reaches agents further off the line. Only agents in front of the shooter, no
further than the target and within the gun's cutoff count. A round of a gun with more than one pellet
hits another enemy in sight with `1 - exp(-rate * exposure * closeness)`, the target's kill chance scaled
by the closeness, so one shot can hit several enemies; a single bullet hits only its target. A round hits
a teammate with `1 - exp(-friendly * pellets * closeness)`, so the chance grows with the spread, the
closeness to the line and the pellet count.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.guns import DRAW_SECONDS, TICK_RATE, Gun, takes_magazines_of
from mapgen.sim.settings import DEFAULT_AMMO_NOISE, AmmoNoise

NONE: Final = 0
TACTICAL: Final = 1
EMPTY: Final = 2
ROUNDS: Final = 3
# A round-by-round load that started with a round in the chamber: it ends one round above the magazine size.
TOP_UP: Final = 4
# The start phase of a round-by-round load, of an empty gun and of one with a round in the chamber, and its end phase.
START: Final = 5
START_UP: Final = 6
FINISH: Final = 7
# A press and a release of the trigger take a server tick each.
_PRESS_SECONDS: Final = 2 / TICK_RATE

# Float32 slack when a time is compared with a tick boundary.
_SLACK: Final = 1e-5
# Half the width of a player's hull (32 units in the Source engine): a round this close to an agent hits it.
BODY_RADIUS: Final = 16.0


class GunTables(NamedTuple):
    cycle: Any
    magazine: Any
    chamber: Any
    start_rounds: Any  # the rounds in the gun after a spawn or a resupply
    tactical: Any
    empty: Any
    by_round: Any
    first_round: Any
    per_round: Any
    chamber_time: Any
    interrupt: Any  # from the last round of a load until the gun can fire
    finish: Any  # the end phase of a round-by-round load
    start_loads: Any  # the start phase loads the first round of an empty tube
    next_rule: Any
    start_mags: Any  # A x M
    spread_tan: Any
    spread_pitch: Any  # the pitch share of the spread (`mapgen.sim.guns.Gun.spread_pitch`)
    pellets: Any
    cutoff: Any  # inf without a cutoff
    friendly: Any
    rack: Any
    rack_in_zone: Any  # the gun racks only when it is first drawn in a spawn zone
    draw: Any  # 0 where not measured
    holster: Any  # the draw time where not measured
    reload_fire_gap: Any  # from the magazine in the gun until it can fire, after a tactical reload
    empty_fire_gap: Any  # and after an empty one
    drop_partial: Any
    burst_rounds: Any  # rounds of a burst; 0 without a burst mode
    burst_delay: Any
    burst_only: Any
    no_interrupt: Any  # a fire press does not stop a round-by-round load
    has_semi: Any  # the weapon has a semi-automatic mode
    semi_only: Any  # semi is the weapon's only mode: it fires one round per press whatever the order says
    next_draw_rate: Any  # what this gun's upgrades divide the draw of the gun taken after it by
    previous_holster_rate: Any  # what they divide the holster of the gun put away for it by
    silenced: Any  # a silencer is on: its shots are heard less far
    flashlight: Any  # a weapon light is fitted
    laser: Any  # a laser sight is fitted
    length: Any  # what its upgrades add to the reach that a near wall blocks
    # G x 2: each gun's melee reach and damage (0 for a firearm); None without a melee gun, so a batch of
    # firearms compiles the bullet path only.
    melee: Any = None
    fits: Any = None  # G x G: whether the spares carried for the second gun load into the first


def gun_tables(guns: Sequence[Gun]) -> GunTables:
    """Device tables for one gun per row, for a catalogue of guns or one gun per agent; raises ValueError for a
    gun with a value not measured yet."""
    for gun in guns:
        missing = gun.missing()
        if missing:
            raise ValueError(f"a gun has no value for {', '.join(missing)}")
    slots = max([1] + [int(g.spares or 0) for g in guns if not g.round_by_round])
    mags = np.zeros((len(guns), slots), dtype=np.int32)
    for a, g in enumerate(guns):
        if g.round_by_round:
            mags[a, 0] = int(g.spares or 0)
        else:
            mags[a, : int(g.spares or 0)] = int(g.magazine or 0)

    def floats(name: str) -> Any:
        return jnp.asarray([float(getattr(g, name) or 0.0) for g in guns], jnp.float32)

    return GunTables(
        cycle=floats("played_cycle"),
        magazine=jnp.asarray([int(g.magazine or 0) for g in guns], jnp.int32),
        chamber=jnp.asarray([bool(g.chamber) for g in guns]),
        start_rounds=jnp.asarray([g.start_rounds for g in guns], jnp.int32),
        tactical=floats("tactical"),
        empty=floats("empty"),
        by_round=jnp.asarray([g.round_by_round for g in guns]),
        first_round=floats("first_round"),
        per_round=floats("per_round"),
        chamber_time=floats("chamber_time"),
        interrupt=floats("interrupt"),
        finish=floats("finish"),
        start_loads=jnp.asarray([g.start_loads for g in guns]),
        next_rule=jnp.asarray([g.choice == "next" for g in guns]),
        start_mags=jnp.asarray(mags),
        spread_tan=jnp.asarray([np.tan(g.spread) for g in guns], jnp.float32),
        spread_pitch=floats("spread_pitch"),
        pellets=jnp.asarray([g.pellets for g in guns], jnp.float32),
        cutoff=jnp.asarray([np.inf if g.cutoff is None else g.cutoff for g in guns], jnp.float32),
        friendly=floats("friendly"),
        rack=floats("rack"),
        rack_in_zone=jnp.asarray([g.rack_in_zone for g in guns]),
        draw=floats("draw"),
        holster=jnp.asarray([float((g.draw if g.holster is None else g.holster) or 0.0) for g in guns], jnp.float32),
        reload_fire_gap=floats("reload_fire_gap"),
        empty_fire_gap=floats("empty_fire_gap"),
        drop_partial=jnp.asarray([g.drop_partial for g in guns]),
        burst_rounds=jnp.asarray([g.burst_rounds for g in guns], jnp.int32),
        burst_delay=floats("played_burst_delay"),
        burst_only=jnp.asarray([g.burst_only for g in guns]),
        no_interrupt=jnp.asarray([g.no_interrupt for g in guns]),
        has_semi=jnp.asarray([g.has_semi for g in guns]),
        semi_only=jnp.asarray([g.semi_only for g in guns]),
        next_draw_rate=floats("next_draw_rate"),
        previous_holster_rate=floats("previous_holster_rate"),
        fits=jnp.asarray([[takes_magazines_of(g, other) for other in guns] for g in guns]),
        silenced=jnp.asarray([g.silenced for g in guns]),
        flashlight=jnp.asarray([g.flashlight for g in guns]),
        laser=jnp.asarray([g.laser for g in guns]),
        length=floats("length"),
        melee=jnp.asarray(
            [(g.melee_range or 0.0, g.melee_damage or 0.0, g.melee_behind or 0.0) for g in guns], jnp.float32
        )
        if any(g.melee_range is not None for g in guns)
        else None,
    )


def agent_tables(catalogue: GunTables, kit: Any) -> GunTables:
    """The tables of each agent's gun: the rows of `catalogue` its index in `kit` picks."""
    return GunTables(*(None if field is None else field[kit] for field in catalogue))


def capacity(t: GunTables) -> Any:
    """The most rounds each gun of `t` can hold: its magazine, and the round in the chamber of a closed-bolt gun."""
    return t.magazine + t.chamber


def cone_closeness(positions: Any, target: Any, reach: Any, spread_tan: Any) -> Any:
    """A x A: how close agent j stands to the line from shooter s to its target `target[s]`, from 1 on the
    line to 0 at the edge of the cone; 0 behind the shooter, beyond `reach[s]` units along the line, for
    the shooter itself and for its target."""
    delta = positions[None, :, :] - positions[:, None, :]
    aim = jnp.take_along_axis(delta, target[:, None, None], axis=1)[:, 0, :]
    length = jnp.sqrt((aim**2).sum(axis=1))
    unit = aim / jnp.maximum(length, 1e-6)[:, None]
    along = (delta * unit[:, None, :]).sum(axis=2)
    off = jnp.sqrt(jnp.maximum((delta**2).sum(axis=2) - along**2, 0.0))
    width = BODY_RADIUS + jnp.maximum(along, 0.0) * spread_tan[:, None]
    count = positions.shape[0]
    others = ~jnp.eye(count, dtype=bool) & (jnp.arange(count)[None, :] != target[:, None])
    inside = others & (along > 0) & (along <= reach[:, None]) & (length[:, None] > 0)
    return jnp.where(inside, jnp.clip(1 - off / width, 0.0, 1.0), 0.0)


def stray_chances(
    t: GunTables, *, closeness: Any, rate: Any, exposure: Any, rounds: Any, enemy: Any, team: Any
) -> tuple[Any, Any]:
    """A x A each: the chance that shooter s's rounds this tick hit agent j besides its target, for an
    enemy (`enemy[s, j]`: an enemy in s's sight) and for a teammate. `rate[s, j]` is s's kill rate on j and
    `exposure[s]` the seconds of fire of its target's kill chance; `rounds[s]` the rounds it fired."""
    spray = (t.pellets > 1)[:, None] & enemy
    hit_enemy = jnp.where(spray, 1 - jnp.exp(-rate * exposure[:, None] * closeness), 0.0)
    mates = team[:, None] == team[None, :]
    friendly = (t.friendly * t.pellets * rounds.astype(jnp.float32))[:, None] * closeness
    hit_mate = jnp.where(mates, 1 - jnp.exp(-friendly), 0.0)
    return hit_enemy, hit_mate


def gun_state(
    guns: Sequence[Gun], tables: GunTables, rounds: int, *, racking: bool = False, bursting: bool = False
) -> dict[str, np.ndarray[Any, Any]]:
    """Every agent's ammunition at the start of each of `rounds` rounds: a full gun and its spares. `tables`
    is the catalogue whose first rows are the agents' `guns`, in order. With `racking`, every gun starts
    unracked and waits its rack time, as after a spawn. With `bursting`, the state also holds the burst fields."""
    count = len(guns)
    own = agent_tables(tables, np.arange(count))
    mags = np.asarray(own.start_mags)
    burst = {"queue": np.zeros((rounds, count), np.int32), "held": np.zeros((rounds, count), bool)} if bursting else {}
    return {
        **burst,
        "clip": np.tile(np.asarray(own.start_rounds), (rounds, 1)),
        "mags": np.tile(mags, (rounds, 1, 1)),
        "wait": np.tile(np.asarray(own.rack if racking else np.zeros(count), np.float32), (rounds, 1)),
        "kind": np.zeros((rounds, count), np.int32),
        "reload": np.zeros((rounds, count), np.float32),
        "shots": np.zeros((rounds, count), np.int32),
        "shot_at": np.full((rounds, count), -1.0, np.float32),
        "estimate": np.tile(np.asarray(own.start_rounds, np.float32), (rounds, 1)),
        "burst": np.zeros((rounds, count), np.int32),
        "kit": np.tile(np.arange(count, dtype=np.int32), (rounds, 1)),
        "pending": np.full((rounds, count), -1, np.int32),
        "racked": np.full((rounds, count), not racking, bool),
        "trigger": np.zeros((rounds, count), bool),
        "load_stop": np.zeros((rounds, count), bool),
    }


def switch_seconds(out: GunTables, new: GunTables, *, racked: Any, racking: bool, in_zone: Any = False) -> Any:
    """Seconds from a weapon switch until the new gun can fire: the holster time of the gun put away plus the draw
    time of the gun taken. A gun with no measured holster holsters for its own draw time.
    A gun not yet racked (`racking` on) takes its rack time as the draw; one that racks only in a spawn zone does so
    where `in_zone`. The upgrades of each gun (a sling) also divide the other gun's part."""
    draw = jnp.where(racking & ~racked & (~new.rack_in_zone | in_zone), new.rack, new.draw)
    return out.holster / new.previous_holster_rate + draw / out.next_draw_rate


def restock_secondary(
    catalogue: GunTables, g: dict[str, Any], fresh: Any, secondary: Any, *, racking: bool
) -> dict[str, Any]:
    """Gives the agents in `fresh` (a spawn, a respawn or a resupply) their primary in hand and a full secondary.
    `secondary`: each agent's catalogue row of it, -1 for none."""
    in_hand = (g["kit"] == secondary) & (secondary >= 0)
    stash = agent_tables(catalogue, jnp.maximum(secondary, 0))
    refill = fresh & (secondary >= 0)
    return {
        **g,
        "kit": jnp.where(refill & in_hand, g["stash_kit"], g["kit"]),
        "stash_kit": jnp.where(refill, secondary, g["stash_kit"]),
        "stash_clip": jnp.where(refill, stash.start_rounds, g["stash_clip"]),
        "stash_mags": jnp.where(refill[:, None], stash.start_mags, g["stash_mags"]),
        "stash_estimate": jnp.where(refill, stash.start_rounds.astype(jnp.float32), g["stash_estimate"]),
        "stash_racked": jnp.where(refill, not racking, g["stash_racked"]),
    }


def switch_guns(
    catalogue: GunTables, g: dict[str, Any], request: Any, *, racking: bool, in_zone: Any = False
) -> dict[str, Any]:
    """Swaps the gun in hand with the stashed one for each agent in `request`. The ammunition of each gun stays with
    it, a reload under way stops (the magazines are untouched until a reload ends), and the new gun waits
    `switch_seconds` before it fires. The gun put away has had its first draw, so it racks no more. `in_zone`: the
    agent stands in its spawn zone."""
    out = agent_tables(catalogue, g["kit"])
    new = agent_tables(catalogue, jnp.maximum(g["stash_kit"], 0))
    seconds = switch_seconds(out, new, racked=g["stash_racked"], racking=racking, in_zone=in_zone)
    pick = request[:, None]
    return {
        **g,
        "kit": jnp.where(request, g["stash_kit"], g["kit"]),
        "stash_kit": jnp.where(request, g["kit"], g["stash_kit"]),
        "clip": jnp.where(request, g["stash_clip"], g["clip"]),
        "stash_clip": jnp.where(request, g["clip"], g["stash_clip"]),
        "mags": jnp.where(pick, g["stash_mags"], g["mags"]),
        "stash_mags": jnp.where(pick, g["mags"], g["stash_mags"]),
        "estimate": jnp.where(request, g["stash_estimate"], g["estimate"]),
        "stash_estimate": jnp.where(request, g["estimate"], g["stash_estimate"]),
        "racked": jnp.where(request, g["stash_racked"], g["racked"]),
        "stash_racked": g["stash_racked"] | request,
        "burst": jnp.where(request, 0, g["burst"]),
        "kind": jnp.where(request, NONE, g["kind"]),
        "reload": jnp.where(request, 0.0, g["reload"]),
        "wait": jnp.where(request, seconds, g["wait"]),
        # A burst under way ends with the switch.
        **({"queue": jnp.where(request, 0, g["queue"]), "held": g["held"] & ~request} if "queue" in g else {}),
    }


def gun_list(catalogue: GunTables, rows: Any, *, racking: bool) -> dict[str, Any]:
    """The list of the guns that each agent carries (`rows`: ... x G catalogue rows, -1 for an empty place), every gun
    full, and the gun in hand: the first one of the list. The kit gives the order: the slots in the engine's order, so
    a kit with no primary starts with its first secondary in hand.

    ``list_kit`` holds the row of each gun, also of the one in hand. The other ``list_`` fields are the ammunition of
    the guns that are put away; those of the gun in hand are ``clip``, ``mags``, ``estimate`` and ``racked``, and its
    place is ``hand``."""
    rows = jnp.asarray(rows, jnp.int32)
    t = agent_tables(catalogue, jnp.maximum(rows, 0))
    return {
        "list_kit": rows,
        "list_clip": t.start_rounds,
        "list_mags": t.start_mags,
        "list_estimate": t.start_rounds.astype(jnp.float32),
        "list_racked": jnp.full(rows.shape, not racking),
        "hand": jnp.argmax(rows >= 0, axis=-1).astype(jnp.int32),
    }


def _at(values: Any, place: Any) -> Any:
    """The entry `place` (A) of each agent's list `values` (A x G x ...)."""
    return jax.vmap(lambda row, k: row[k])(values, place)


def _put(values: Any, place: Any, new: Any, who: Any) -> Any:
    """`values` (A x G x ...) with `new` (A x ...) at the entry `place` of the agents in `who`."""
    return jax.vmap(lambda row, k, v, on: row.at[k].set(jnp.where(on, v, row[k])))(values, place, new, who)


_STOWED: Final = ("clip", "mags", "estimate", "racked")


def put_away(g: dict[str, Any], who: Any) -> dict[str, Any]:
    """The gun state with the gun in hand of the agents in `who` written back to its place in the list.
    A gun put away has had its first draw, so it racks no more."""
    held = {**g, "racked": g["racked"] | who} if "racked" in g else g
    return {**g, **{f"list_{n}": _put(g[f"list_{n}"], g["hand"], held[n], who) for n in _STOWED if n in g}}


def _take_magazine(t: GunTables, g: dict[str, Any], done: Any) -> dict[str, Any]:
    """Finish the magazine reloads in `done`: the chosen magazine goes in, the old one to the end of the list."""
    mags, clip = g["mags"], g["clip"]
    slots = mags.shape[1]
    first = jnp.argmax(mags > 0, axis=1)
    fullest = jnp.argmax(mags, axis=1)
    chosen = jnp.where(t.next_rule, first, fullest)
    taken = jnp.take_along_axis(mags, chosen[:, None], axis=1)[:, 0]
    kept = ((g["kind"] == TACTICAL) & t.chamber & (clip > 0)).astype(jnp.int32)
    j = jnp.arange(slots)[None, :]
    rest = jnp.take_along_axis(mags, jnp.minimum(j + (j >= chosen[:, None]), slots - 1), axis=1)
    returned = jnp.where(t.drop_partial, 0, clip - kept)
    shifted = jnp.where(j == slots - 1, returned[:, None], rest)
    return {
        **g,
        "clip": jnp.where(done, taken + kept, clip),
        "mags": jnp.where(done[:, None], shifted, mags),
        "kind": jnp.where(done, NONE, g["kind"]),
    }


def _loads_by_round(g: dict[str, Any]) -> Any:
    """Who is in the start or the rounds of a round-by-round load, where a fire press can end it."""
    return (g["kind"] >= ROUNDS) & (g["kind"] <= START_UP)


def _start_phase(g: dict[str, Any]) -> Any:
    return (g["kind"] == START) | (g["kind"] == START_UP)


def _burst_trigger(t: GunTables, g: dict[str, Any], aiming: Any, burst: Any, semi: Any) -> tuple[Any, Any, Any, Any]:
    """Per agent: whether it fires bursts, whether it fires one round per press, whether its trigger works this tick,
    and the most rounds it may fire. A burst under way goes on without the trigger; a new one needs the trigger after
    a release."""
    ones = jnp.ones_like(aiming)
    mode = (t.burst_only | (jnp.asarray(burst) & (t.burst_rounds > 0))) & ones
    single = ((t.semi_only | (jnp.asarray(semi) & t.has_semi)) & ones) & ~mode
    under_way = g["queue"] > 0
    trigger = jnp.where(mode, under_way | (aiming & ~g["held"]), aiming)
    left = jnp.where(under_way, g["queue"], t.burst_rounds)
    limit = jnp.where(mode, jnp.minimum(g["clip"], left), g["clip"])
    return mode, single, trigger, limit


def _burst_after(
    t: GunTables,
    g: dict[str, Any],
    fired: tuple[Any, Any, Any, Any],
    after: Any,
    *,
    aiming: Any,
    alive: Any,
) -> tuple[Any, dict[str, Any]]:
    """The wait after this tick's rounds and the burst fields: the last round of a burst waits the burst delay
    instead of the fire cycle, and a burst that the magazine or a reload cuts short ends there. `fired`: the burst
    mode, the most rounds allowed, the rounds fired and the magazine after them."""
    mode, limit, shots, clip = fired
    under_way = g["queue"] > 0
    remaining = jnp.where(mode & (shots > 0), limit - shots, jnp.where(under_way, g["queue"], 0))
    finished = mode & (shots > 0) & (remaining <= 0)
    started = mode & (shots > 0) & ~under_way
    keep = mode & (clip > 0) & alive & (g["kind"] == NONE)
    state = {
        "queue": jnp.where(keep, jnp.maximum(remaining, 0), 0).astype(jnp.int32),
        "held": mode & aiming & (g["held"] | started),
    }
    return after + jnp.where(finished, t.burst_delay - t.cycle, 0.0), state


def _estimate_after(g: dict[str, Any], shots: Any, target: Any, key: Any, noise: AmmoNoise, *, present: Any) -> Any:
    """The agent's count of its rounds after this tick's `shots`: one off for each round plus an error that grows
    when an enemy fires at it and with the length of the burst, and a drift with time when `noise` has one. No agent
    believes that it has fewer than no rounds."""
    f = jnp.float32
    sigma = noise.shot + noise.under_fire * targeted_by(shots, target) + noise.per_burst_round * g["burst"].astype(f)
    error = jax.random.normal(key, shots.shape, f) * sigma * jnp.sqrt(shots.astype(f))
    estimate = g["estimate"] - shots.astype(f) + error
    if noise.per_second > 0.0:
        # The error also grows with time, whether or not the agent fires.
        drift = jax.random.normal(jax.random.fold_in(key, 1), shots.shape, f) * (noise.per_second * TICK**0.5)
        estimate = estimate + jnp.where(present, drift, 0.0)
    return jnp.maximum(estimate, 0.0)


def _load_tick(t: GunTables, g: dict[str, Any], *, aiming: Any, live: Any) -> tuple[dict[str, Any], Any]:
    """One tick of the reload under way, and who put rounds in the gun. The gun can fire from a moment inside the tick:
    a gap after the magazine went in, or `Gun.interrupt` after the last round of a round-by-round load."""
    loading, starting = _loads_by_round(g), _start_phase(g)
    # A trigger held since before the load is no press, but with a round in the gun the bot taps the trigger again.
    stop = g["load_stop"] | (loading & aiming & ((g["clip"] > 0) | ~g["trigger"]) & ~t.no_interrupt)
    busy = (g["kind"] != NONE) & live
    left = jnp.where(busy, g["reload"] - TICK, g["reload"])
    done = busy & (left <= _SLACK)
    magazine = done & ((g["kind"] == TACTICAL) | (g["kind"] == EMPTY))
    gap = jnp.where(g["kind"] == EMPTY, t.empty_fire_gap, t.reload_fire_gap)
    wait = jnp.where(magazine, jnp.maximum(g["wait"], TICK + left + gap), g["wait"])
    from_dry = (g["kind"] == START) | (g["kind"] == ROUNDS)
    full = jnp.where(from_dry & ~t.start_loads, t.magazine, capacity(t))
    # The tube of a chambered gun is empty at one round.
    first = t.start_loads & (g["clip"] <= t.chamber) & (g["mags"][:, 0] > 0)
    round_in = done & loading & (~starting | first)
    g = _take_magazine(t, g, magazine)
    clip = g["clip"] + round_in
    mags = g["mags"].at[:, 0].add(-round_in.astype(jnp.int32))
    more = done & loading & (clip < full) & (mags[:, 0] > 0) & ~stop
    last = done & loading & ~more
    kind = jnp.where(more, jnp.where(from_dry, ROUNDS, TOP_UP), jnp.where(last, FINISH, g["kind"]))
    return {
        **g,
        "clip": clip,
        "mags": mags,
        "kind": jnp.where(done & (g["kind"] == FINISH), NONE, kind),
        "reload": left + jnp.where(more, t.per_round, 0.0) + jnp.where(last, t.finish, 0.0),
        "wait": jnp.where(last, jnp.maximum(wait, TICK + left + t.interrupt), wait),
        "load_stop": stop & ~last,
    }, magazine | round_in


def _start_reloads(
    t: GunTables, g: dict[str, Any], asks: tuple[Any, Any, Any], *, ready: Any, sees: Any
) -> dict[str, Any]:
    """The state after the reloads that start at the end of a tick. `asks`: the ``reload_request``, ``auto_reload`` and
    ``dry_reload`` of `gun_tick`; `ready`: the agent lives and the round is not over."""
    reload_request, auto_reload, dry_reload = asks
    # Start reloads: an empty gun always (with `dry_reload`), a gun that is not full when no enemy is in sight.
    loose = g["mags"][:, 0]
    best = g["mags"].max(axis=1)
    has_spare = jnp.where(t.by_round, loose > 0, best > 0)
    believed = jnp.round(g["estimate"]).astype(jnp.int32)
    adds = jnp.where(t.by_round, loose > 0, best > believed)
    idle = ready & (g["kind"] == NONE)
    gives_up = (g["clip"] == 0) & has_spare & (believed <= 0)
    # An agent reloads on its own when that adds rounds. A request needs only a spare, as in the game: it may top up
    # a chambered gun, or load a magazine with fewer rounds. Neither works on a gun that holds all it can.
    wants = (believed < t.magazine) & adds & (g["clip"] < capacity(t))
    asked = has_spare & (g["clip"] < capacity(t))
    start = idle & ((jnp.asarray(dry_reload) & gives_up) | (auto_reload & ~sees & wants) | (reload_request & asked))
    dry = g["clip"] == 0
    by_round = jnp.where(t.chamber & ~dry, START_UP, START)
    kind = jnp.where(t.by_round, by_round, jnp.where(dry, EMPTY, TACTICAL))
    begin = t.first_round - t.per_round + jnp.where(dry, t.chamber_time, 0.0)
    seconds = jnp.where(t.by_round, begin, jnp.where(dry, t.empty, t.tactical))
    return {
        **g,
        "kind": jnp.where(start, kind, g["kind"]),
        "reload": jnp.where(start, seconds, g["reload"]),
        "load_stop": g["load_stop"] & ~start,
    }


def gun_tick(
    catalogue: GunTables,
    g: dict[str, Any],
    *,
    alive: Any,
    respawned: Any = False,
    resupplied: Any = False,
    aiming: Any,
    sees: Any,
    live: Any,
    tick: Any,
    target: Any,
    key: Any,
    noise: AmmoNoise = DEFAULT_AMMO_NOISE,
    reload_request: Any = False,
    auto_reload: Any = True,
    dry_reload: Any = True,
    racking: bool = False,
    burst: Any = False,
    cancel_reload: Any = False,
    semi: Any = False,
    hands_free_at: Any = None,
) -> dict[str, Any]:
    """One tick of every agent's gun in one round. `catalogue` holds the guns the agents' ``kit`` and
    ``pending`` indices pick. `respawned`: the agent began a new life since the last tick, also when it died in that
    tick (``respawned`` of `mapgen.sim.jaxbatch.JaxBatch`), and `resupplied`: it resupplies at the start of this tick
    (`mapgen.sim.jaxresupply`). Both give it the pending gun and a full kit. `aiming`: the agent has a
    target it may shoot now;
    `sees`: an enemy is in sight; `live`: the round is not over; `target`: the agent each one aims at.
    `key` draws the errors of the ammo estimate. Returns the new state; its ``shots`` are the rounds fired
    this tick.

    The agent's decisions to reload read its estimate of the rounds in the gun, never the true count. Each
    round fired takes one off the estimate plus a random error that grows when an enemy fires at the agent
    and with the length of the burst. A finished reload or a respawn sets the estimate to the true count. A
    gun that is empty when the agent tries to fire clicks, which sets the estimate to 0; the empty reload
    starts when the estimate is 0.

    `reload_request` (per agent) asks for a reload, a press of the key: it starts when the gun was idle before this
    tick too, holds less than its `capacity` and a spare magazine (or a loose round) holds rounds, whatever the agent
    believes, and it takes the gun's tactical or empty time. `auto_reload` (per agent) lets the agent start a tactical
    reload on its own when no enemy is in sight, as the scripted policies do; a learned policy asks with
    `reload_request` instead. With `dry_reload` (per agent, the default) a gun that runs dry reloads either way.
    Without it a dry gun stays dry until a `reload_request`, which then starts the empty reload whenever a spare can
    load, whatever the estimate says: the game reloads only when the player presses reload (level 0 plays it so,
    `mapgen.sim.level0guns`).

    `racking` (one switch for the batch): a spawn or a resupply leaves the gun unracked, and it waits its
    rack time from the start of that tick before it can fire.

    `burst` (per agent, with a state that holds ``queue``): the agent asks for burst mode; it applies to a weapon that
    has one, and a burst-only weapon fires bursts either way. `semi` (the same): the agent asks for one round per
    press; it applies to a weapon that has a semi mode, and a semi-only weapon fires so either way.

    `hands_free_at` (per agent, seconds; None: nobody throws): when the grenade of the agent's last throw leaves its
    hand. Until then the gun is put away, which stops a reload and a first draw. Then the agent draws the gun again: it
    fires no round and starts no reload before its draw time has passed."""
    f = jnp.float32
    bursting = "queue" in g
    # A press during a reload does nothing, also when that reload ends in this tick.
    reload_request = jnp.asarray(reload_request) & (g["kind"] == NONE)
    # A respawned or resupplied agent takes its pending gun and has a full kit; a dead one stops reloading.
    fresh = alive & (jnp.asarray(respawned) | resupplied)
    swap = fresh & (g["pending"] >= 0)
    kit = jnp.where(swap, g["pending"], g["kit"])
    t = agent_tables(catalogue, kit)
    g = {
        **g,
        "kit": kit,
        "pending": jnp.where(swap, -1, g["pending"]),
    }
    g = {
        **g,
        "clip": jnp.where(fresh, t.start_rounds, g["clip"]),
        "estimate": jnp.where(fresh, t.start_rounds.astype(f), g["estimate"]),
        "burst": jnp.where(fresh, 0, g["burst"]),
        **({"queue": jnp.where(fresh, 0, g["queue"]), "held": g["held"] & ~fresh} if bursting else {}),
        "mags": jnp.where(fresh[:, None], t.start_mags, g["mags"]),
        "wait": jnp.where(fresh, t.rack if racking else 0.0, g["wait"]),
        "racked": jnp.where(fresh, not racking, g["racked"]),
        # A cancelled reload (a switch to a grenade) stops at once and loads nothing: the clip keeps its count.
        "kind": jnp.where(fresh | ~alive | cancel_reload, NONE, g["kind"]),
        "reload": jnp.where(fresh | ~alive | cancel_reload, 0.0, g["reload"]),
        "trigger": g["trigger"] & ~fresh,
        "load_stop": g["load_stop"] & ~(fresh | ~alive | cancel_reload),
    }
    drawing: Any = jnp.bool_(False)
    if hands_free_at is not None:
        free_in = jnp.where(fresh, -jnp.inf, hands_free_at - (jnp.asarray(tick) - 1).astype(f) * TICK)
        ready_in = free_in + jnp.where(t.draw > 0, t.draw, DRAW_SECONDS)
        away, drawing = free_in > _SLACK, ready_in > _SLACK
        g = {
            **g,
            "wait": jnp.where(drawing, jnp.maximum(jnp.where(away, 0.0, g["wait"]), ready_in), g["wait"]),
            "racked": g["racked"] | away,
            "kind": jnp.where(away, NONE, g["kind"]),
            "reload": jnp.where(away, 0.0, g["reload"]),
            "load_stop": g["load_stop"] & ~away,
        }
    g, loaded = _load_tick(t, g, aiming=aiming, live=live)
    # Fire: every cycle that starts inside this tick, while rounds last.
    wait = g["wait"]
    mode, single, trigger, limit = (
        _burst_trigger(t, g, aiming, burst, semi)
        if bursting
        else (jnp.zeros_like(aiming), jnp.zeros_like(aiming), aiming, g["clip"])
    )
    can = trigger & alive & live & (g["kind"] == NONE) & (g["clip"] > 0) & (wait < TICK - _SLACK)
    cycle = jnp.where(single, jnp.maximum(t.cycle, _PRESS_SECONDS), t.cycle)
    cycles = jnp.floor((TICK - _SLACK - wait) / cycle).astype(jnp.int32) + 1
    shots = jnp.where(can, jnp.minimum(cycles, limit), 0)
    clip = g["clip"] - shots
    # The agent's count: one off for each round fired plus an error, 0 when the gun clicks empty, and the
    # true count after a reload.
    click = aiming & alive & live & (g["kind"] == NONE) & (g["clip"] == 0)
    estimate = _estimate_after(g, shots, target, key, noise, present=alive & live)
    estimate = jnp.where(loaded, clip.astype(f), jnp.where(click, 0.0, estimate))
    burst = jnp.where(shots > 0, g["burst"] + shots, 0)
    after = wait + shots.astype(f) * cycle - TICK
    burst_state: dict[str, Any] = {}
    if bursting:
        after, burst_state = _burst_after(t, g, (mode, limit, shots, clip), after, aiming=aiming, alive=alive)
    wait = jnp.where(shots > 0, after, wait - TICK)
    shot_at = jnp.where(shots > 0, (jnp.asarray(tick) - 1).astype(f) * TICK + g["wait"], -1.0)
    g = {
        **g,
        "clip": clip,
        "wait": jnp.maximum(wait, 0.0),
        "shots": shots,
        "shot_at": shot_at,
        "estimate": estimate,
        "burst": burst,
        # The first draw has ended.
        "racked": g["racked"] | (shots > 0) | (wait <= _SLACK),
        "trigger": aiming,
        **burst_state,
    }
    asks = (reload_request, auto_reload, dry_reload)
    return _start_reloads(t, g, asks, ready=alive & live & ~drawing, sees=sees)


def targeted_by(shots: Any, target: Any) -> Any:
    """1.0 for each agent that an agent firing this tick aims at, else 0.0."""
    return jnp.zeros(shots.shape[0], jnp.float32).at[target].max((shots > 0).astype(jnp.float32))


def racking_now(g: dict[str, Any]) -> Any:
    """Who is waiting for its gun's rack: unracked and not able to fire yet."""
    return ~g["racked"] & (g["wait"] > _SLACK)


def magazines_carried(t: GunTables, g: dict[str, Any]) -> Any:
    """What a player can feel of its spares: the carried magazines that hold rounds, or the loose rounds of
    a round-by-round weapon."""
    return jnp.where(t.by_round, g["mags"][:, 0], (g["mags"] > 0).sum(axis=1)).astype(jnp.int32)


def spare_loads(t: GunTables, g: dict[str, Any]) -> Any:
    """`magazines_carried` in full loads of the gun, so that one scale fits every gun: the magazines that hold rounds,
    or the loose rounds of a round-by-round weapon as a share of its tube (24 shells for a tube of 8 are 3)."""
    carried = magazines_carried(t, g).astype(jnp.float32)
    return jnp.where(t.by_round, carried / jnp.maximum(t.magazine, 1), carried)


__all__ = [
    "BODY_RADIUS",
    "EMPTY",
    "FINISH",
    "NONE",
    "ROUNDS",
    "START",
    "START_UP",
    "TACTICAL",
    "TOP_UP",
    "GunTables",
    "agent_tables",
    "capacity",
    "cone_closeness",
    "gun_list",
    "gun_state",
    "gun_tables",
    "gun_tick",
    "magazines_carried",
    "put_away",
    "racking_now",
    "restock_secondary",
    "spare_loads",
    "stray_chances",
    "switch_guns",
    "switch_seconds",
]
