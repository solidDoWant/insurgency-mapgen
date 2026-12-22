"""Fire cycles, magazines and reloads on the JAX engagement model, one round at a time.

`GunTables` holds the per-agent numbers of `mapgen.sim.guns.Gun` as device arrays; `gun_state` is each
agent's ammunition at the start of a round and `gun_tick` advances it by one tick. The state of one agent:

* ``clip``: the rounds in the gun, the chambered one included;
* ``mags``: the rounds in each carried magazine, in the order the agent carries them. A round-by-round
  weapon keeps its loose rounds in the first slot;
* ``wait``: seconds from the start of the tick until the gun may fire again (the cycle, the end of a
  reload, or an interrupted round-by-round reload);
* ``kind`` and ``reload``: the reload under way (`NONE`, `TACTICAL`, `EMPTY`, `ROUNDS`, `TOP_UP`) and the seconds
  left until it ends, or until the next round goes in;
* ``shots`` and ``shot_at``: the rounds fired this tick and the time of the first (-1 with none);
* ``alive``: who was alive after the last tick, so a respawned agent gets a full kit;
* ``kit`` and ``pending``: the agent's gun, as an index into the batch's gun catalogue (`GunTables`), and the
  gun it has asked for (-1 for none). A pending gun is held until the agent respawns or resupplies, and then
  replaces the old one with a full kit;
* ``estimate`` and ``burst``: the rounds the agent believes are in its gun, and the rounds it fired in
  its current burst. Policies see the estimate, never ``clip`` (`gun_tick`);
* ``racked``: the gun has fired since the last spawn or resupply;
* ``queue`` and ``held`` (only a state made with them): the rounds left in the burst under way and whether the trigger
  has been held since a burst started.

Burst fire (a state with ``queue``; `gun_tick` gets ``burst``, the fire mode each agent asks for). A weapon fires
bursts when its only mode is burst (`GunTables.burst_only`), or when it has a burst mode and its agent asks for it.
A trigger pull starts a burst: the first round leaves at once, and the burst fires ``burst_rounds`` rounds a fire
cycle apart, whether or not the trigger stays held. Then the gun waits ``burst_delay`` seconds from the last round
(not a fire cycle: the delay replaces it). A held trigger starts no second burst: the next one starts at the first
tick after a release. A burst ends early when the magazine runs dry or a reload starts. Semi-automatic fire (a state
with ``queue``; `gun_tick` gets ``semi``): a weapon whose only mode is semi (`GunTables.semi_only`), or that has a
semi mode and its agent asks for it, fires one round per press: the trigger must have been clear at the tick before
(``held`` records it). This is how the server plays it
(``CINSWeaponBallistic::PrimaryAttack`` at ``0x2ee770`` queues the ``bursts`` rounds after the first, and
``ItemPostFrame`` at ``0x2f0550`` fires them and then waits the burst delay).

Racking (on only when `gun_state` and `gun_tick` get ``racking=True``). A spawn, a respawn and a resupply
draw the gun unracked, and the draw racks it: the gun fires no sooner than its ``rack`` seconds after that
start. Holding fire does not start the rack sooner or make it shorter. The first shot marks the gun racked.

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
round-by-round reload loads one round per step until the gun is full or no loose round is left. Full is the capacity
when a round was in the chamber at the start (`TOP_UP`), and the magazine size when the gun was empty (`ROUNDS`),
because the first round loaded goes to the chamber at the end; a shooter with a target and a round in the gun stops it
and fires `interrupt` seconds later. Reloads start at the end of a tick and end inside one, and the gun
fires no sooner than that end.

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
from mapgen.sim.guns import Gun
from mapgen.sim.settings import DEFAULT_AMMO_NOISE, AmmoNoise

NONE: Final = 0
TACTICAL: Final = 1
EMPTY: Final = 2
ROUNDS: Final = 3
# A round-by-round load that started with a round in the chamber: it ends one round above the magazine size.
TOP_UP: Final = 4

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
    interrupt: Any
    next_rule: Any
    start_mags: Any  # A x M
    spread_tan: Any
    pellets: Any
    cutoff: Any  # inf without a cutoff
    friendly: Any
    rack: Any
    draw: Any  # 0 where not measured
    holster: Any  # the draw time where not measured
    reload_fire_gap: Any  # 0 where not measured
    drop_partial: Any
    burst_rounds: Any  # rounds of a burst; 0 without a burst mode
    burst_delay: Any
    burst_only: Any
    no_interrupt: Any  # a fire press does not stop a round-by-round load
    has_semi: Any  # the weapon has a semi-automatic mode
    semi_only: Any  # semi is the weapon's only mode: it fires one round per press whatever the order says
    # G x 2: each gun's melee reach and damage (0 for a firearm); None without a melee gun, so a batch of
    # firearms compiles the bullet path only.
    melee: Any = None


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
        next_rule=jnp.asarray([g.choice == "next" for g in guns]),
        start_mags=jnp.asarray(mags),
        spread_tan=jnp.asarray([np.tan(g.spread) for g in guns], jnp.float32),
        pellets=jnp.asarray([g.pellets for g in guns], jnp.float32),
        cutoff=jnp.asarray([np.inf if g.cutoff is None else g.cutoff for g in guns], jnp.float32),
        friendly=floats("friendly"),
        rack=floats("rack"),
        draw=floats("draw"),
        holster=jnp.asarray([float((g.draw if g.holster is None else g.holster) or 0.0) for g in guns], jnp.float32),
        reload_fire_gap=floats("reload_fire_gap"),
        drop_partial=jnp.asarray([g.drop_partial for g in guns]),
        burst_rounds=jnp.asarray([g.burst_rounds for g in guns], jnp.int32),
        burst_delay=floats("played_burst_delay"),
        burst_only=jnp.asarray([g.burst_only for g in guns]),
        no_interrupt=jnp.asarray([g.no_interrupt for g in guns]),
        has_semi=jnp.asarray([g.has_semi for g in guns]),
        semi_only=jnp.asarray([g.semi_only for g in guns]),
        melee=jnp.asarray([(g.melee_range or 0.0, g.melee_damage or 0.0) for g in guns], jnp.float32)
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
        "alive": np.ones((rounds, count), bool),
        "estimate": np.tile(np.asarray(own.start_rounds, np.float32), (rounds, 1)),
        "burst": np.zeros((rounds, count), np.int32),
        "kit": np.tile(np.arange(count, dtype=np.int32), (rounds, 1)),
        "pending": np.full((rounds, count), -1, np.int32),
        "racked": np.full((rounds, count), not racking, bool),
    }


def switch_seconds(out: GunTables, new: GunTables, *, racked: Any, racking: bool) -> Any:
    """Seconds from a weapon switch until the new gun can fire: the holster time of the gun put away plus the draw
    time of the gun taken. A gun with no measured holster holsters for its own draw time.
    A gun not yet racked (`racking` on) takes its rack time as the draw."""
    draw = jnp.where(racking & ~racked, new.rack, new.draw)
    return out.holster + draw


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


def switch_guns(catalogue: GunTables, g: dict[str, Any], request: Any, *, racking: bool) -> dict[str, Any]:
    """Swaps the gun in hand with the stashed one for each agent in `request`. The ammunition of each gun stays with
    it, a reload under way stops (the magazines are untouched until a reload ends), and the new gun waits
    `switch_seconds` before it fires."""
    out = agent_tables(catalogue, g["kit"])
    new = agent_tables(catalogue, jnp.maximum(g["stash_kit"], 0))
    seconds = switch_seconds(out, new, racked=g["stash_racked"], racking=racking)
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
        "stash_racked": jnp.where(request, g["racked"], g["stash_racked"]),
        "burst": jnp.where(request, 0, g["burst"]),
        "kind": jnp.where(request, NONE, g["kind"]),
        "reload": jnp.where(request, 0.0, g["reload"]),
        "wait": jnp.where(request, seconds, g["wait"]),
        # A burst under way ends with the switch.
        **({"queue": jnp.where(request, 0, g["queue"]), "held": g["held"] & ~request} if "queue" in g else {}),
    }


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


def _by_round_load(g: dict[str, Any]) -> Any:
    """Who loads round by round now."""
    return (g["kind"] == ROUNDS) | (g["kind"] == TOP_UP)


def _burst_trigger(t: GunTables, g: dict[str, Any], aiming: Any, burst: Any, semi: Any) -> tuple[Any, Any, Any, Any]:
    """Per agent: whether it fires bursts, whether it fires one round per press, whether its trigger works this tick,
    and the most rounds it may fire. A burst under way goes on without the trigger; a new one needs the trigger after
    a release, and so does each round of a semi-automatic weapon."""
    ones = jnp.ones_like(aiming)
    mode = (t.burst_only | (jnp.asarray(burst) & (t.burst_rounds > 0))) & ones
    single = ((t.semi_only | (jnp.asarray(semi) & t.has_semi)) & ones) & ~mode
    under_way = g["queue"] > 0
    pressed = aiming & ~g["held"]
    trigger = jnp.where(mode, under_way | pressed, jnp.where(single, pressed, aiming))
    left = jnp.where(under_way, g["queue"], t.burst_rounds)
    limit = jnp.where(mode, jnp.minimum(g["clip"], left), jnp.where(single, jnp.minimum(g["clip"], 1), g["clip"]))
    return mode, single, trigger, limit


def _burst_after(
    t: GunTables,
    g: dict[str, Any],
    fired: tuple[Any, Any, Any, Any],
    after: Any,
    *,
    aiming: Any,
    alive: Any,
    single: Any,
) -> tuple[Any, dict[str, Any]]:
    """The wait after this tick's rounds and the burst fields: the last round of a burst waits the burst delay
    instead of the fire cycle, and a burst that the magazine or a reload cuts short ends there. `fired`: the burst
    mode, the most rounds allowed, the rounds fired and the magazine after them. `single`: the weapon fires one
    round per press, so ``held`` follows the trigger."""
    mode, limit, shots, clip = fired
    under_way = g["queue"] > 0
    remaining = jnp.where(mode & (shots > 0), limit - shots, jnp.where(under_way, g["queue"], 0))
    finished = mode & (shots > 0) & (remaining <= 0)
    started = mode & (shots > 0) & ~under_way
    keep = mode & (clip > 0) & alive & (g["kind"] == NONE)
    state = {
        "queue": jnp.where(keep, jnp.maximum(remaining, 0), 0).astype(jnp.int32),
        "held": (mode & aiming & (g["held"] | started)) | (single & aiming),
    }
    return after + jnp.where(finished, t.burst_delay - t.cycle, 0.0), state


def _estimate_after(g: dict[str, Any], shots: Any, target: Any, key: Any, noise: AmmoNoise, *, present: Any) -> Any:
    """The agent's count of its rounds after this tick's `shots`: one off for each round plus an error that grows
    when an enemy fires at it and with the length of the burst, and a drift with time when `noise` has one."""
    f = jnp.float32
    sigma = noise.shot + noise.under_fire * targeted_by(shots, target) + noise.per_burst_round * g["burst"].astype(f)
    error = jax.random.normal(key, shots.shape, f) * sigma * jnp.sqrt(shots.astype(f))
    estimate = g["estimate"] - shots.astype(f) + error
    if noise.per_second > 0.0:
        # The error also grows with time, whether or not the agent fires.
        drift = jax.random.normal(jax.random.fold_in(key, 1), shots.shape, f) * (noise.per_second * TICK**0.5)
        estimate = estimate + jnp.where(present, drift, 0.0)
    return estimate


def _ready_after(t: GunTables, g: dict[str, Any], aiming: Any, reload: Any) -> Any:
    """The wait of a gun whose reload ends this tick (`reload`: the seconds left, at most 0): it can fire from the
    moment inside the tick that the reload ended, and a magazine reload ended under a held trigger fires
    `reload_fire_gap` later."""
    gap = jnp.where(aiming & ~t.by_round, t.reload_fire_gap, 0.0)
    return jnp.maximum(g["wait"], TICK + reload + gap)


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
    asked = (believed < capacity(t)) & has_spare & (g["clip"] < capacity(t))
    # Without `dry_reload` a request on a dry gun starts the empty reload whenever a spare can load it.
    start = idle & (
        (jnp.asarray(dry_reload) & gives_up)
        | (auto_reload & ~sees & wants)
        | (reload_request & (asked | (~jnp.asarray(dry_reload) & (g["clip"] == 0) & has_spare)))
    )
    dry = g["clip"] == 0
    by_round = jnp.where(t.chamber & ~dry, TOP_UP, ROUNDS)
    kind = jnp.where(t.by_round, by_round, jnp.where(dry, EMPTY, TACTICAL))
    seconds = jnp.where(
        t.by_round, t.first_round + jnp.where(dry, t.chamber_time, 0.0), jnp.where(dry, t.empty, t.tactical)
    )
    return {
        **g,
        "kind": jnp.where(start, kind, g["kind"]),
        "reload": jnp.where(start, seconds, g["reload"]),
    }


def gun_tick(
    catalogue: GunTables,
    g: dict[str, Any],
    *,
    alive: Any,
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
) -> dict[str, Any]:
    """One tick of every agent's gun in one round. `catalogue` holds the guns the agents' ``kit`` and
    ``pending`` indices pick. `resupplied`: the agent resupplies at the start of this tick, which, like a
    respawn, gives it the pending gun and a full kit (`mapgen.sim.jaxresupply`). `aiming`: the agent has a
    target it may shoot now;
    `sees`: an enemy is in sight; `live`: the round is not over; `target`: the agent each one aims at.
    `key` draws the errors of the ammo estimate. Returns the new state; its ``shots`` are the rounds fired
    this tick.

    The agent's decisions to reload read its estimate of the rounds in the gun, never the true count. Each
    round fired takes one off the estimate plus a random error that grows when an enemy fires at the agent
    and with the length of the burst. A finished reload or a respawn sets the estimate to the true count. A
    gun that is empty when the agent tries to fire clicks, which sets the estimate to 0; the empty reload
    starts when the estimate is 0.

    `reload_request` (per agent) asks for a reload: it starts when the gun is idle, neither the agent's estimate nor
    the true count is at the gun's `capacity` and a spare magazine (or a loose round) holds rounds, and it takes the
    gun's tactical or empty time. `auto_reload` (per agent) lets the agent start a tactical reload on its own when no
    enemy is in sight, as the scripted policies do; a learned policy asks with `reload_request` instead. With
    `dry_reload` (per agent, the default) a gun that runs dry reloads either way. Without it a dry gun stays dry until a
    `reload_request`, which then starts the empty reload whenever a spare can load, whatever the estimate says: the
    game reloads only when the player presses reload (level 0 plays it so, `mapgen.sim.level0guns`).

    `racking` (one switch for the batch): a spawn or a resupply leaves the gun unracked, and it waits its
    rack time from the start of that tick before it can fire.

    `burst` (per agent, with a state that holds ``queue``): the agent asks for burst mode; it applies to a weapon that
    has one, and a burst-only weapon fires bursts either way. `semi` (the same): the agent asks for one round per
    press; it applies to a weapon that has a semi mode, and a semi-only weapon fires so either way."""
    f = jnp.float32
    bursting = "queue" in g
    # A respawned or resupplied agent takes its pending gun and has a full kit; a dead one stops reloading.
    fresh = (alive & ~g["alive"]) | (alive & resupplied)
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
    }
    # A target stops a round-by-round reload when a round is in the gun.
    stop = _by_round_load(g) & aiming & (g["clip"] > 0) & ~t.no_interrupt
    g = {
        **g,
        "kind": jnp.where(stop, NONE, g["kind"]),
        "reload": jnp.where(stop, 0.0, g["reload"]),
        "wait": jnp.where(stop, jnp.maximum(g["wait"], t.interrupt), g["wait"]),
    }
    busy = (g["kind"] != NONE) & live
    reload = jnp.where(busy, g["reload"] - TICK, g["reload"])
    done = busy & (reload <= _SLACK)
    # The gun can fire from the moment inside this tick that the reload (or this round's loading) ended.
    g = {**g, "reload": reload, "wait": jnp.where(done, _ready_after(t, g, aiming, reload), g["wait"])}
    loaded = done & _by_round_load(g)
    full = jnp.where(g["kind"] == TOP_UP, capacity(t), t.magazine)
    g = _take_magazine(t, g, done & ~loaded)
    clip = g["clip"] + loaded.astype(jnp.int32)
    mags = g["mags"].at[:, 0].add(-loaded.astype(jnp.int32))
    more = loaded & (clip < full) & (mags[:, 0] > 0)
    g = {
        **g,
        "clip": clip,
        "mags": mags,
        "reload": jnp.where(more, g["reload"] + t.per_round, g["reload"]),
        "kind": jnp.where(loaded & ~more, NONE, g["kind"]),
    }
    # Fire: every cycle that starts inside this tick, while rounds last.
    wait = g["wait"]
    mode, single, trigger, limit = (
        _burst_trigger(t, g, aiming, burst, semi)
        if bursting
        else (jnp.zeros_like(aiming), jnp.zeros_like(aiming), aiming, g["clip"])
    )
    can = trigger & alive & live & (g["kind"] == NONE) & (g["clip"] > 0) & (wait < TICK - _SLACK)
    cycles = jnp.floor((TICK - _SLACK - wait) / t.cycle).astype(jnp.int32) + 1
    shots = jnp.where(can, jnp.minimum(cycles, limit), 0)
    clip = g["clip"] - shots
    # The agent's count: one off for each round fired plus an error, 0 when the gun clicks empty, and the
    # true count after a reload.
    click = aiming & alive & live & (g["kind"] == NONE) & (g["clip"] == 0)
    estimate = _estimate_after(g, shots, target, key, noise, present=alive & live)
    estimate = jnp.where(done, clip.astype(f), jnp.where(click, 0.0, estimate))
    burst = jnp.where(shots > 0, g["burst"] + shots, 0)
    after = wait + shots.astype(f) * t.cycle - TICK
    burst_state: dict[str, Any] = {}
    if bursting:
        after, burst_state = _burst_after(
            t, g, (mode, limit, shots, clip), after, aiming=aiming, alive=alive, single=single
        )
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
        "racked": g["racked"] | (shots > 0),
        **burst_state,
    }
    asks = (reload_request, auto_reload, dry_reload)
    return {**_start_reloads(t, g, asks, ready=alive & live, sees=sees), "alive": alive}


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


__all__ = [
    "BODY_RADIUS",
    "EMPTY",
    "NONE",
    "ROUNDS",
    "TACTICAL",
    "TOP_UP",
    "GunTables",
    "agent_tables",
    "capacity",
    "cone_closeness",
    "gun_state",
    "gun_tables",
    "gun_tick",
    "magazines_carried",
    "racking_now",
    "restock_secondary",
    "stray_chances",
    "switch_guns",
    "switch_seconds",
]
