"""When a utility order is carried out: an item of the ordered kind that the bot threw went off in nav area Y. For a
charge (`c4`) it is carried out when a charge of the bot explodes near Y: it would kill an unarmoured player who stands
in Y, by the theater's damage and with a line that the blast gets through (`JaxExplosives._order_near`), or it destroys
the weapon cache in Y. A charge that is laid or thrown and has not exploded counts for nothing.

Level 2's `utility_status` report and level 1's `utility_done` reward and exam read this one rule, so the two levels
never disagree on when an order is done. It reads the explosives hook's state (`mapgen.sim.jaxexplosives`): each
bot's own command slot holds its last throw, with the tick it was thrown, its kind, its target area and the tick it
went off.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim.explosive_use import C4, GONE_OFF
from mapgen.sim.jaxbatch import peek


def area_boxes(rects: Any, heights: Any) -> np.ndarray[Any, Any]:
    """n x 6 from the areas' rectangles (n x 4: x0, y0, x1, y1) and the floor heights of their corners (n x 4)."""
    rects, heights = np.asarray(rects, np.float32), np.asarray(heights, np.float32)
    return np.concatenate([rects[:, :2], heights.min(axis=1)[:, None], rects[:, 2:], heights.max(axis=1)[:, None]], 1)


def ordered_item_went_off(  # noqa: PLR0917
    own: Any,
    ids: Any,
    players: int,
    bots: Any,
    bot_areas: Any,
    since: Any,
    kind: Any,
    area: Any,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """R x B each, for the B bots `bots` (player indexes): whether the item in each bot's command slot is of `kind`
    (an `explosive_use.KINDS` index), was thrown at or after the tick `since`, and went off in the nav area `area`
    (an id); and the tick it went off (-1 where it did not).

    `own` is the explosives hook's state, `ids` the nav area id of each area row, `players` the number of players
    (the hook puts one command slot per player after the scripted commands), and `bot_areas` (R x B) the area id
    each bot stands in now: a cooked grenade that goes off in the hand lands where its holder stands, and one that a
    dead holder dropped lies where they fell.

    A charge is different: what counts is the bot's last charge that exploded, and whether that was near Y."""
    slots = peek(own, "command_state").shape[1] - players + np.asarray(bots)
    went_off = peek(own, "command_state")[:, slots] == GONE_OFF
    thrown_since = peek(own, "command_tick")[:, slots] >= np.asarray(since)
    same_kind = peek(own, "command_kind")[:, slots] == np.asarray(kind)
    landed = np.asarray(ids)[peek(own, "command_target")[:, slots]]
    if "local" in own:
        fell = np.asarray(ids)[peek(own, "drop_area")[:, slots]]
        here = np.where(peek(own, "drop_tick")[:, slots] >= 0, fell, np.asarray(bot_areas))
        landed = np.where(peek(own, "local")[:, slots], here, landed)
    done = went_off & thrown_since & same_kind & (landed == np.asarray(area))
    tick = np.where(done, peek(own, "blast_tick")[:, slots], -1).astype(np.int64)
    charge = np.broadcast_to(np.asarray(kind) == C4, done.shape)
    if charge.any():
        done, tick = done & ~charge, np.where(charge, -1, tick)
    if charge.any() and "charge_blast_tick" in own:
        blast = peek(own, "charge_blast_tick")[:, np.asarray(bots)]
        exploded = charge & (blast >= 0) & (blast >= np.asarray(since)) & peek(own, "charge_near")[:, np.asarray(bots)]
        done, tick = done | exploded, np.where(exploded, blast, tick).astype(np.int64)
    return done, tick


def item_went_off(  # noqa: PLR0917
    own: Any,
    ids: Any,
    players: int,
    bots: Any,
    bot_areas: Any,
    since: Any,
    kind: Any,
    area: Any,
) -> tuple[Any, Any]:
    """`ordered_item_went_off` for one round on the device: every array without its axis of rounds."""
    slots = own["command_state"].shape[0] - players + bots
    landed = ids[own["command_target"][slots]]
    if "local" in own:
        here = jnp.where(own["drop_tick"][slots] >= 0, ids[own["drop_area"][slots]], bot_areas)
        landed = jnp.where(own["local"][slots], here, landed)
    done = (own["command_state"][slots] == GONE_OFF) & (own["command_tick"][slots] >= since)
    done &= (own["command_kind"][slots] == kind) & (landed == area) & (kind != C4)
    tick = jnp.where(done, own["blast_tick"][slots], -1)
    if "charge_blast_tick" in own:
        blast = own["charge_blast_tick"][bots]
        exploded = (kind == C4) & (blast >= 0) & (blast >= since) & own["charge_near"][bots]
        done, tick = done | exploded, jnp.where(exploded, blast, tick)
    return done, tick


__all__ = ["area_boxes", "item_went_off", "ordered_item_went_off"]
