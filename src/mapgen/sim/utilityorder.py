"""When a utility order is carried out: an item of the ordered kind that the bot threw went off in nav area Y.

Level 2's `utility_status` report and level 1's `utility_done` reward and exam read this one rule, so the two levels
never disagree on when an order is done. It reads the explosives hook's state (`mapgen.sim.jaxexplosives`): each
bot's own command slot holds its last throw, with the tick it was thrown, its kind, its target area and the tick it
went off.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.sim.explosive_use import GONE_OFF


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
    dead holder dropped lies where they fell."""
    slots = np.asarray(own["command_state"]).shape[1] - players + np.asarray(bots)
    went_off = np.asarray(own["command_state"])[:, slots] == GONE_OFF
    thrown_since = np.asarray(own["command_tick"])[:, slots] >= np.asarray(since)
    same_kind = np.asarray(own["command_kind"])[:, slots] == np.asarray(kind)
    landed = np.asarray(ids)[np.asarray(own["command_target"])[:, slots]]
    if "local" in own:
        fell = np.asarray(ids)[np.asarray(own["drop_area"])[:, slots]]
        here = np.where(np.asarray(own["drop_tick"])[:, slots] >= 0, fell, np.asarray(bot_areas))
        landed = np.where(np.asarray(own["local"])[:, slots], here, landed)
    done = went_off & thrown_since & same_kind & (landed == np.asarray(area))
    tick = np.where(done, np.asarray(own["blast_tick"])[:, slots], -1).astype(np.int64)
    return done, tick


__all__ = ["ordered_item_went_off"]
