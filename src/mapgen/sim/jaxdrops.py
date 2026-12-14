"""Dropped weapons and grenades as world items, and the pickup of them, on the JAX engagement model.

Switched on by `Features.drops`; with it off nothing here runs and a run is the run it was before. All
values are the engine measurements in `docs/design/game-mechanics.md` ("Drops and pickups").

`ItemTables` is one round's world items, `capacity` slots (a slot with ``kind`` `FREE` holds nothing):

* ``kind``: `FREE`, `FIREARM` or `GRENADE`;
* ``pos``: where the item lies (the death position, or where the agent stood when it swapped);
* ``gun``: for a firearm, its index in the batch's gun catalogue; ``rounds``: the rounds loaded in it. A
  dropped firearm has no reserve, so there is nothing else to keep;
* ``count``: for a grenade item, the grenades in it;
* ``grenade_kind``: for a grenade item, its kind (a column of the agents' grenade counts), else 0. An agent that
  holds several kinds drops one item per kind held.

`grenades` is the agents' counts: A rows of one count each (all of kind 0) or A x K counts, one column per kind.
The functions return it in the shape they got it.
Drop and pickup must see the same column count K: a pickup adds to column ``grenade_kind`` of the counts, and JAX
silently drops an update whose column is out of range, so an item dropped with more columns than the pickup's
counts have would vanish on pickup without an error.

The rules:

* On death an agent's held firearm (with its loaded clip) and its grenades become items at its position.
* An agent whose pickup intent is set takes an item within `PICKUP_RANGE` units (a use at 64 units picked
  up, at 96 it missed; the range between is not measured, and the value used is the measured 64) that it is
  aiming at: the angle between the view direction and the line from the eye to the item is at most
  `PICKUP_CONE_DEGREES`. With several such items it takes the one nearest the aim, as the game's use trace
  hits the item it points at, not the closest one. An item behind the agent, or off to the side beyond the
  cone, is not taken, however near. The measurement puppet always aimed at the item, so the cone is a
  placeholder (see `PICKUP_CONE_DEGREES`). Walls between the eye and the item do not block yet. A tie goes to
  the lower agent index, and one item goes to one agent per tick.
* A firearm pickup puts the item's gun in slot 0 and drops the held firearm in its place, loaded rounds
  only. The agent has the rounds loaded in the item and no reserve of the new weapon, and loses the magazines
  of the weapon it dropped. Magazines it carries stay and load only when the picked-up weapon is the same
  weapon (the same catalogue index); a magazine of another weapon with the same ammo type does not load,
  so those magazines are lost to it. The pickup takes `PICKUP_SECONDS`, during which the gun cannot fire and
  any reload stops.
* A grenade pickup gives one grenade and no swap.
* Items never leave the world and the world has no limit up to `MIN_ITEM_LIMIT` items: the measurement gives
  only lower bounds (a dropped item stayed more than 120 s, and 20 drops all stayed). The simulator uses the
  bounds as given: no lifetime, and a capacity chosen by the caller of at least `MIN_ITEM_LIMIT`. A drop
  that finds no free slot is lost.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxguns import NONE

FREE: Final = 0
FIREARM: Final = 1
GRENADE: Final = 2

# Measured: picked up at 64 units, missed at 96.
PICKUP_RANGE: Final = 64.0
# Placeholder, not measured: the half angle of the cone around the view direction in which an item can be
# picked up. The game needs the agent to aim at the item; how far off-aim a use still works is open. Any change
# to it changes the hash of the simulator source, which is what makes a checkpoint notice.
PICKUP_CONE_DEGREES: Final = 10.0
# Measured: two ticks of the engine, 0.0312 s.
PICKUP_SECONDS: Final = 0.0312
# Measured lower bounds on the item limit (all 20 drops stayed) and on the item life (120 s).
MIN_ITEM_LIMIT: Final = 20
MIN_ITEM_LIFE: Final = 120.0


class ItemTables(NamedTuple):
    kind: Any
    pos: Any
    gun: Any
    rounds: Any
    count: Any
    grenade_kind: Any


def no_items(capacity: int = MIN_ITEM_LIMIT) -> ItemTables:
    """An empty world with `capacity` slots; refuses a capacity below the measured lower bound."""
    if capacity < MIN_ITEM_LIMIT:
        raise ValueError(f"capacity must be at least {MIN_ITEM_LIMIT}, the measured lower bound of the item limit")
    return ItemTables(
        kind=jnp.zeros(capacity, jnp.int32),
        pos=jnp.zeros((capacity, 3), jnp.float32),
        gun=jnp.zeros(capacity, jnp.int32),
        rounds=jnp.zeros(capacity, jnp.int32),
        count=jnp.zeros(capacity, jnp.int32),
        grenade_kind=jnp.zeros(capacity, jnp.int32),
    )


def _put(
    items: ItemTables, kind: int, pos: Any, *, gun: Any, rounds: Any, count: Any, when: Any, grenade_kind: Any = 0
) -> ItemTables:
    """Put one item in the first free slot when `when` holds; with no free slot, nothing."""
    free = items.kind == FREE
    slot = jnp.argmax(free)
    ok = when & free.any()
    hit = (jnp.arange(free.shape[0]) == slot) & ok
    return ItemTables(
        kind=jnp.where(hit, kind, items.kind),
        pos=jnp.where(hit[:, None], pos[None, :], items.pos),
        gun=jnp.where(hit, gun, items.gun),
        rounds=jnp.where(hit, rounds, items.rounds),
        count=jnp.where(hit, count, items.count),
        grenade_kind=jnp.where(hit, grenade_kind, items.grenade_kind),
    )


def drop_on_death(
    items: ItemTables, g: dict[str, Any], grenades: Any, positions: Any, died: Any
) -> tuple[ItemTables, dict[str, Any], Any]:
    """The agents in `died` drop their firearm (loaded clip only) and their grenades at their positions.
    Returns the items, the gun state with the dead agents' guns emptied, and their grenade counts (0)."""
    flat = grenades.ndim == 1
    held = grenades[:, None] if flat else grenades
    for a in range(positions.shape[0]):
        has_gun = died[a]
        items = _put(items, FIREARM, positions[a], gun=g["kit"][a], rounds=g["clip"][a], count=0, when=has_gun)
        for k in range(held.shape[1]):
            items = _put(
                items,
                GRENADE,
                positions[a],
                gun=0,
                rounds=0,
                count=held[a, k],
                when=died[a] & (held[a, k] > 0),
                grenade_kind=k,
            )
    g = {
        **g,
        "clip": jnp.where(died, 0, g["clip"]),
        "mags": jnp.where(died[:, None], 0, g["mags"]),
    }
    kept = jnp.where(died if flat else died[:, None], 0, grenades)
    return items, g, kept


def pickup_tick(
    items: ItemTables,
    g: dict[str, Any],
    grenades: Any,
    positions: Any,
    *,
    eyes: Any,
    views: Any,
    alive: Any,
    want: Any,
) -> tuple[ItemTables, dict[str, Any], Any]:
    """One tick of pickups for the agents in `want` (the pickup intent) that are alive. `eyes` are the eye
    positions and `views` the unit view directions, one row per agent. Returns the items, the gun state and
    the grenade counts."""
    flat = grenades.ndim == 1
    if flat:
        grenades = grenades[:, None]
    cos_cone = float(np.cos(np.radians(PICKUP_CONE_DEGREES)))
    for a in range(positions.shape[0]):
        dist = jnp.sqrt(((items.pos - positions[a][None, :]) ** 2).sum(axis=1))
        to_item = items.pos - eyes[a][None, :]
        norm = jnp.sqrt((to_item**2).sum(axis=1))
        cos = (to_item * views[a][None, :]).sum(axis=1) / jnp.maximum(norm, 1e-6)
        # An item at the eye itself is under the aim whatever the view.
        aimed = (cos >= cos_cone) | (norm < 1e-3)
        near = (items.kind != FREE) & (dist <= PICKUP_RANGE) & aimed & want[a] & alive[a]
        slot = jnp.argmax(jnp.where(near, cos, -jnp.inf))
        take = near.any()
        slot_hot = jnp.arange(near.shape[0]) == slot
        is_gun = take & (items.kind[slot] == FIREARM)
        is_nade = take & (items.kind[slot] == GRENADE)
        # A grenade pickup: one grenade out of the item.
        grenades = grenades.at[a, items.grenade_kind[slot]].add(is_nade.astype(grenades.dtype))
        left = items.count - (slot_hot & is_nade).astype(jnp.int32)
        emptied = slot_hot & is_nade & (left <= 0)
        # A firearm pickup: swap the held firearm into the item's slot.
        held_gun, held_clip = g["kit"][a], g["clip"][a]
        new_gun, new_clip = items.gun[slot], items.rounds[slot]
        same = new_gun == held_gun
        swap_hot = slot_hot & is_gun
        items = ItemTables(
            kind=jnp.where(emptied, FREE, items.kind),
            pos=jnp.where(swap_hot[:, None], positions[a][None, :], items.pos),
            gun=jnp.where(swap_hot, held_gun, items.gun),
            rounds=jnp.where(swap_hot, held_clip, items.rounds),
            count=left,
            grenade_kind=items.grenade_kind,
        )
        row = jnp.arange(g["kit"].shape[0]) == a
        mine = row & is_gun
        keep = mine[:, None] & ~same
        g = {
            **g,
            "kit": jnp.where(mine, new_gun, g["kit"]),
            "clip": jnp.where(mine, new_clip, g["clip"]),
            "mags": jnp.where(keep, 0, g["mags"]),
            "estimate": jnp.where(mine, new_clip.astype(jnp.float32), g["estimate"]),
            "burst": jnp.where(mine, 0, g["burst"]),
            "kind": jnp.where(mine, NONE, g["kind"]),
            "reload": jnp.where(mine, 0.0, g["reload"]),
            "wait": jnp.where(mine, PICKUP_SECONDS, g["wait"]),
        }
    return items, g, grenades[:, 0] if flat else grenades


__all__ = [
    "FIREARM",
    "FREE",
    "GRENADE",
    "MIN_ITEM_LIFE",
    "MIN_ITEM_LIMIT",
    "PICKUP_CONE_DEGREES",
    "PICKUP_RANGE",
    "PICKUP_SECONDS",
    "ItemTables",
    "drop_on_death",
    "no_items",
    "pickup_tick",
]
