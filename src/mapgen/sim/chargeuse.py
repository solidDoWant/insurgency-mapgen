"""The walk out of a charge's blast and the trigger, for a bot whose charge (C4, IED) lies. One compiled function for
one round of one team: the scripted level-1 policy (`mapgen.sim.level1policy.ChargeUse`) and the bots that level 2
leads with their scripted level 1 (`mapgen.sim.level2env`) both call it.

The bot goes to the nearest area that the blast does not get to (far from the charge, or behind cover by the map's table
of blasts), of its team-mates' lying charges too where there is such an area, and sets the charge off when neither it
nor a living teammate is in the blast. With no area out of its own charge's blast there is nothing to wait for: it
presses at once, and `charge_hold` decides whether the trigger is held. The table goes by areas and the game by eyes, so
the trigger can stay held behind cover (`charge_hold`): after `CHARGE_COVER_WAIT` seconds there the bot goes by the
distance alone."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.cacheattack import SHELTER_MARGIN
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.jaxstock import COVER_FOR
from mapgen.sim.map import SimMap

# After this long with the trigger pressed and the charge still lying, the bot stops trusting cover.
CHARGE_COVER_WAIT: Final = 4.0


class ChargeTables(NamedTuple):
    """What the map tells of a charge's blast; the N areas in the order of their ids."""

    ids: Any  # N
    centers: Any  # N x 3
    reached: Any  # N x N: the blast of a charge in area i gets to area j
    radius: Any  # the damage radius of the blast
    goes: Any  # N: a bot can be sent to that area


def charge_tables(
    sim: SimMap, tables: ExplosiveTables | None, radius: float, goes: Collection[int] | None = None
) -> ChargeTables:
    """The `ChargeTables` of `sim`. With no table of this radius, the blast gets everywhere. `goes`: the ids of the
    areas that a bot can be sent to; None: all."""
    order = np.argsort([a.id for a in sim.areas], kind="stable")
    n = len(sim.areas)
    reached = np.ones((n, n), bool)
    if tables is not None and radius in tables.radii:
        bits = np.asarray(tables.blast[tables.radii.index(radius)], np.uint8)
        reached = np.unpackbits(bits, axis=1, count=n).astype(bool)
        np.fill_diagonal(reached, True)
    return ChargeTables(
        jnp.asarray(np.asarray([a.id for a in sim.areas])[order], jnp.int32),
        jnp.asarray(np.asarray([a.center for a in sim.areas], np.float32)[order]),
        jnp.asarray(reached[order][:, order]),
        jnp.float32(radius),
        jnp.asarray([goes is None or sim.areas[i].id in goes for i in order], jnp.bool_),
    )


class LeaveAndTrigger(NamedTuple):
    """For each of P bots of a team."""

    detonate: Any  # it presses the trigger
    flee: Any  # the id of the area it goes to, or -1: its charge does not lie, or no area is out of the blast
    asked: Any  # since when it has pressed the trigger of the charge that still lies (game seconds; NaN: it has not)


def nearest_row(tables: ChargeTables, points: Any) -> Any:
    """The row of the area whose centre is nearest each point (... x 3)."""
    return jnp.argmin(jnp.linalg.norm(tables.centers - points[..., None, :], axis=-1), axis=-1)


def leave_and_trigger(  # noqa: PLR0917
    tables: ChargeTables, laid: Any, alive: Any, positions: Any, charges: Any, time: Any, asked: Any
) -> LeaveAndTrigger:
    """What the P bots of one team do with their charges. `laid`: the bot lives and its charge lies, at `charges`
    (P x 3); `positions` (P x 3) and `alive` are those of the team, `time` the game seconds and `asked` what the last
    call gave."""
    at = nearest_row(tables, charges)
    close = jnp.linalg.norm(positions[None, :, :] - charges[:, None, :], axis=-1) < tables.radius
    exposed = close & alive[None, :] & tables.reached[at][:, nearest_row(tables, positions)]
    far = jnp.linalg.norm(tables.centers[None, :, :] - charges[:, None, :], axis=-1)
    clear = far >= tables.radius + SHELTER_MARGIN
    nowhere = ~((clear | ~tables.reached[at]) & tables.goes).any(axis=-1)
    sets_off = laid & (~exposed.any(axis=-1) | nowhere)
    asked = jnp.where(laid, asked, jnp.nan)
    asked = jnp.where(sets_off & jnp.isnan(asked), time, asked)
    held = time - asked > CHARGE_COVER_WAIT
    out = clear | (~tables.reached[at] & ~held[:, None])  # P x N: out of the blast of each bot's charge
    safe = out & tables.goes
    # Out of the team-mates' lying charges too, or two bots wait in each other's blast and neither sets its charge off.
    all_out = jnp.all(out[None, :, :] | ~laid[None, :, None], axis=1) & tables.goes
    safe = jnp.where((safe & all_out).any(axis=-1, keepdims=True), safe & all_out, safe)
    way = jnp.linalg.norm(tables.centers[None, :, :] - positions[:, None, :], axis=-1)
    best = tables.ids[jnp.argmin(jnp.where(safe, way, jnp.inf), axis=-1)]
    return LeaveAndTrigger(sets_off, jnp.where(laid & safe.any(axis=-1), best, -1), asked)


class Flight(NamedTuple):
    """What each of P bots of a team keeps of its run from a lying charge that is not its own."""

    seen: Any  # P x K x 3: where the charges lie that it saw at the last decision, NaN for none
    to: Any  # P: the id of the area it runs to, -1: it does not run
    until: Any  # P: until when it keeps that goal (game seconds)


def no_flight(rounds: int, players: int, rows: int) -> Flight:
    """The `Flight` of bots that have seen no charge."""
    return Flight(
        jnp.full((rounds, players, rows, 3), jnp.nan, jnp.float32),
        jnp.full((rounds, players), -1, jnp.int32),
        jnp.zeros((rounds, players), jnp.float32),
    )


def charge_flight(  # noqa: PLR0917
    ids: Any,
    centers: Any,
    within: Any,
    last: Flight,
    seen: Any,
    relative: Any,
    positions: Any,
    alive: Any,
    time: Any,
    stays: Any,
) -> Flight:
    """Which way the P bots of one team run from the lying charges that they see (`seen`, P x K, at `relative`, P x K
    x 3, from `positions`, nearest first). A bot decides once each time a charge comes into its view: within `within`
    of it the bot goes to the nearest area that far from it (the farthest from the charge when there is none) and keeps
    that goal for `COVER_FOR` seconds, so that it does not walk back into the blast when it gets there (an area begins
    nearer the charge than its middle). A bot that `stays` (P) does not run from what comes into its view now. `ids`
    and `centers` are those of `ChargeTables`."""
    world = jnp.where(seen[..., None], positions[:, None] + relative, jnp.nan)
    new = seen & ~(jnp.linalg.norm(world[:, :, None] - last.seen[:, None], axis=-1) < 1.0).any(axis=-1)
    near = new & (alive & ~stays)[:, None] & (jnp.linalg.norm(relative, axis=-1) < within)
    flees = near.any(axis=-1)
    charge = jnp.take_along_axis(world, jnp.argmax(near, axis=-1)[:, None, None], axis=1)
    clear = jnp.linalg.norm(centers - charge, axis=-1)
    out = clear >= within
    way = jnp.linalg.norm(centers - positions[:, None], axis=-1)
    best = jnp.where(out.any(axis=-1), jnp.argmin(jnp.where(out, way, jnp.inf), axis=-1), jnp.argmax(clear, axis=-1))
    to = jnp.where(alive & (time < last.until), last.to, -1)
    to = jnp.where(flees, ids[best], to)
    return Flight(world, to, jnp.where(flees, time + COVER_FOR, last.until))


# The rounds of a batch at once.
charge_flight_rounds: Final = jax.jit(jax.vmap(charge_flight, in_axes=(None, None, None, 0, 0, 0, 0, 0, 0, 0)))
leave_and_trigger_rounds: Final = jax.jit(jax.vmap(leave_and_trigger, in_axes=(None, 0, 0, 0, 0, 0, 0)))


__all__ = [
    "CHARGE_COVER_WAIT",
    "ChargeTables",
    "Flight",
    "LeaveAndTrigger",
    "charge_flight",
    "charge_flight_rounds",
    "charge_tables",
    "leave_and_trigger",
    "leave_and_trigger_rounds",
    "nearest_row",
    "no_flight",
]
