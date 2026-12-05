"""Fire cycles, magazines and reloads on the JAX engagement model, one round at a time.

`GunTables` holds the per-agent numbers of `mapgen.sim.guns.Gun` as device arrays; `gun_state` is each
agent's ammunition at the start of a round and `gun_tick` advances it by one tick. The state of one agent:

* ``clip``: the rounds in the gun, the chambered one included;
* ``mags``: the rounds in each carried magazine, in the order the agent carries them. A round-by-round
  weapon keeps its loose rounds in the first slot;
* ``wait``: seconds from the start of the tick until the gun may fire again (the cycle, the end of a
  reload, or an interrupted round-by-round reload);
* ``kind`` and ``reload``: the reload under way (`NONE`, `TACTICAL`, `EMPTY`, `ROUNDS`) and the seconds
  left until it ends, or until the next round goes in;
* ``shots`` and ``shot_at``: the rounds fired this tick and the time of the first (-1 with none);
* ``alive``: who was alive after the last tick, so a respawned agent gets a full kit.

The rules. A shooter fires while it has a target, its gun holds rounds, it is not reloading and its cycle
has passed; with a cycle shorter than a tick it fires several rounds in one tick. A gun that runs dry
starts an empty reload. With no enemy in sight, a gun that is not full starts a tactical reload when a
carried magazine (or a loose round) can add rounds. A magazine reload takes the magazine the weapon's
choice rule picks (the fullest, or the first with rounds) and puts the old one at the end of the list
with its rounds; a tactical reload on a closed-bolt weapon keeps the chambered round (magazine + 1). An
empty reload takes the empty time and keeps no round. A round-by-round reload loads one round per step
until the gun is full or no loose round is left; a shooter with a target and a round in the gun stops it
and fires `interrupt` seconds later. Reloads start at the end of a tick and end inside one, and the gun
fires no sooner than that end.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final, NamedTuple

import jax.numpy as jnp
import numpy as np

from mapgen.sim.core import TICK
from mapgen.sim.guns import Gun

NONE: Final = 0
TACTICAL: Final = 1
EMPTY: Final = 2
ROUNDS: Final = 3

# Float32 slack when a time is compared with a tick boundary.
_SLACK: Final = 1e-5


class GunTables(NamedTuple):
    cycle: Any
    magazine: Any
    chamber: Any
    tactical: Any
    empty: Any
    by_round: Any
    first_round: Any
    per_round: Any
    chamber_time: Any
    interrupt: Any
    next_rule: Any
    start_mags: Any  # A x M


def gun_tables(guns: Sequence[Gun]) -> GunTables:
    """Device tables for one gun per agent; raises ValueError for a gun with a value not measured yet."""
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
        cycle=floats("cycle"),
        magazine=jnp.asarray([int(g.magazine or 0) for g in guns], jnp.int32),
        chamber=jnp.asarray([bool(g.chamber) for g in guns]),
        tactical=floats("tactical"),
        empty=floats("empty"),
        by_round=jnp.asarray([g.round_by_round for g in guns]),
        first_round=floats("first_round"),
        per_round=floats("per_round"),
        chamber_time=floats("chamber_time"),
        interrupt=floats("interrupt"),
        next_rule=jnp.asarray([g.choice == "next" for g in guns]),
        start_mags=jnp.asarray(mags),
    )


def gun_state(guns: Sequence[Gun], tables: GunTables, rounds: int) -> dict[str, np.ndarray[Any, Any]]:
    """Every agent's ammunition at the start of each of `rounds` rounds: a full gun and its spares."""
    count = len(guns)
    mags = np.asarray(tables.start_mags)
    return {
        "clip": np.tile(np.asarray(tables.magazine), (rounds, 1)),
        "mags": np.tile(mags, (rounds, 1, 1)),
        "wait": np.zeros((rounds, count), np.float32),
        "kind": np.zeros((rounds, count), np.int32),
        "reload": np.zeros((rounds, count), np.float32),
        "shots": np.zeros((rounds, count), np.int32),
        "shot_at": np.full((rounds, count), -1.0, np.float32),
        "alive": np.ones((rounds, count), bool),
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
    shifted = jnp.where(j == slots - 1, (clip - kept)[:, None], rest)
    return {
        **g,
        "clip": jnp.where(done, taken + kept, clip),
        "mags": jnp.where(done[:, None], shifted, mags),
        "kind": jnp.where(done, NONE, g["kind"]),
    }


def gun_tick(
    t: GunTables, g: dict[str, Any], *, alive: Any, aiming: Any, sees: Any, live: Any, tick: Any
) -> dict[str, Any]:
    """One tick of every agent's gun in one round. `aiming`: the agent has a target it may shoot now;
    `sees`: an enemy is in sight; `live`: the round is not over. Returns the new state; its ``shots``
    are the rounds fired this tick."""
    f = jnp.float32
    # A respawned agent has a full kit; a dead one stops reloading.
    fresh = alive & ~g["alive"]
    g = {
        **g,
        "clip": jnp.where(fresh, t.magazine, g["clip"]),
        "mags": jnp.where(fresh[:, None], t.start_mags, g["mags"]),
        "wait": jnp.where(fresh, 0.0, g["wait"]),
        "kind": jnp.where(fresh | ~alive, NONE, g["kind"]),
        "reload": jnp.where(fresh | ~alive, 0.0, g["reload"]),
    }
    # A target stops a round-by-round reload when a round is in the gun.
    stop = (g["kind"] == ROUNDS) & aiming & (g["clip"] > 0)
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
    g = {**g, "reload": reload, "wait": jnp.where(done, jnp.maximum(g["wait"], TICK + reload), g["wait"])}
    g = _take_magazine(t, g, done & (g["kind"] != ROUNDS))
    loaded = done & (g["kind"] == ROUNDS)
    clip = g["clip"] + loaded.astype(jnp.int32)
    mags = g["mags"].at[:, 0].add(-loaded.astype(jnp.int32))
    more = loaded & (clip < t.magazine) & (mags[:, 0] > 0)
    g = {
        **g,
        "clip": clip,
        "mags": mags,
        "reload": jnp.where(more, g["reload"] + t.per_round, g["reload"]),
        "kind": jnp.where(loaded & ~more, NONE, g["kind"]),
    }
    # Fire: every cycle that starts inside this tick, while rounds last.
    wait = g["wait"]
    can = aiming & alive & live & (g["kind"] == NONE) & (g["clip"] > 0) & (wait < TICK - _SLACK)
    cycles = jnp.floor((TICK - _SLACK - wait) / t.cycle).astype(jnp.int32) + 1
    shots = jnp.where(can, jnp.minimum(cycles, g["clip"]), 0)
    clip = g["clip"] - shots
    wait = jnp.where(shots > 0, wait + shots.astype(f) * t.cycle - TICK, wait - TICK)
    shot_at = jnp.where(shots > 0, (jnp.asarray(tick) - 1).astype(f) * TICK + g["wait"], -1.0)
    g = {**g, "clip": clip, "wait": jnp.maximum(wait, 0.0), "shots": shots, "shot_at": shot_at}
    # Start reloads: an empty gun always, a gun that is not full when no enemy is in sight.
    loose = g["mags"][:, 0]
    best = g["mags"].max(axis=1)
    has_spare = jnp.where(t.by_round, loose > 0, best > 0)
    adds = jnp.where(t.by_round, loose > 0, best > clip)
    idle = alive & live & (g["kind"] == NONE)
    start = idle & (((clip == 0) & has_spare) | (~sees & (clip < t.magazine) & adds))
    dry = clip == 0
    kind = jnp.where(t.by_round, ROUNDS, jnp.where(dry, EMPTY, TACTICAL))
    seconds = jnp.where(
        t.by_round, t.first_round + jnp.where(dry, t.chamber_time, 0.0), jnp.where(dry, t.empty, t.tactical)
    )
    return {
        **g,
        "kind": jnp.where(start, kind, g["kind"]),
        "reload": jnp.where(start, seconds, g["reload"]),
        "alive": alive,
    }


__all__ = ["EMPTY", "NONE", "ROUNDS", "TACTICAL", "GunTables", "gun_state", "gun_tables", "gun_tick"]
