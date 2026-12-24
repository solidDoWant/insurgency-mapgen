"""The guns a level-1 bot sees: a row for each gun it carries, one for its knife, and the gun it saw in an enemy's hand.

A row holds the played stats of the gun (`mapgen.sim.weapon_stats.played_vector`), the rounds the bot believes are in
it, its magazines, its draw time and whether it is in hand. No row says which slot the gun is in, and the order of the
rows means nothing: each bot gets another order in each of its lives (`row_order`). The network reads all rows with the
same weights (`mapgen.sim.level1areanet`), so another order gives the same choice of gun.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

import jax.numpy as jnp
import numpy as np

from mapgen.sim import weapon_stats
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import peek
from mapgen.sim.weapon_slots import LIST_PLACES, MAX_GUNS

ROWS: Final = LIST_PLACES
FIELDS: Final = (*weapon_stats.LAYOUT, "loaded", "magazines", "draw", "in_hand")
# What a player reads off the gun in an enemy's hand: `known` is 0, with every other field, before it has seen it.
ENEMY_FIELDS: Final = (*weapon_stats.LAYOUT, "known")
MAGAZINE_SCALE: Final = 10.0
DRAW_SCALE: Final = 2.0  # seconds
# The width of the rows and their mask at the end of the network's flat input (`tail`).
TAIL: Final = ROWS * (len(FIELDS) + 1)
# Part of the fingerprint of a checkpoint, which is compared with the one read back from its file: lists, as JSON gives.
LAYOUT: Final = {
    "rows": ROWS,
    "fields": list(FIELDS),
    "enemy_fields": list(ENEMY_FIELDS),
    "magazine_scale": MAGAZINE_SCALE,
    "draw_scale": DRAW_SCALE,
    "version": 2,
}
ORDER_STREAM: Final = 12
_LIVES: Final = 8  # a bot that lives more often starts again at its first order


def vectors(weapons: Sequence[str], guns: Sequence[Gun]) -> np.ndarray[Any, Any]:
    """C x len(`weapon_stats.LAYOUT`): the played stats of each row of a gun catalogue."""
    doc = weapon_stats.load()
    return np.stack(
        [
            weapon_stats.played_vector(doc, weapon, gun, bullet_damage=True)
            for weapon, gun in zip(weapons, guns, strict=True)
        ]
    )


def row_order(seed: int, rounds: int, agents: int) -> np.ndarray[Any, Any]:
    """R x A x lives x `ROWS`: the place in the gun list that each row shows."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, ORDER_STREAM]))
    return rng.random((rounds, agents, _LIVES, ROWS)).argsort(axis=-1).astype(np.int32)


def places(order: np.ndarray[Any, Any], respawns: np.ndarray[Any, Any], xp: Any = np) -> np.ndarray[Any, Any]:
    """R x A x `ROWS`: the order of each agent's rows in its life now (`respawns`, R x A)."""
    life = (respawns % order.shape[2])[..., None, None]
    return xp.take_along_axis(order, life.astype(np.int32), axis=2)[:, :, 0]


def carried(gun: Mapping[str, Any], xp: Any = np) -> dict[str, np.ndarray[Any, Any]]:
    """The list of each agent (R x A x `ROWS`) in the engagement's state `gun`: the catalogue row (-1 for none), the
    believed rounds, the magazines (R x A x `ROWS` x slots) and whether the gun is in hand."""
    kit = xp.asarray(gun["gun_kit"])
    estimate, mags = xp.asarray(gun["gun_estimate"]), xp.asarray(gun["gun_mags"])
    if "gun_list_kit" in gun:
        rows, hand = xp.asarray(gun["gun_list_kit"]), xp.asarray(gun["gun_hand"])
        in_hand = xp.arange(rows.shape[-1]) == hand[..., None]
        loaded = xp.where(in_hand, estimate[..., None], xp.asarray(gun["gun_list_estimate"]))
        spare = xp.where(in_hand[..., None], mags[..., None, :], xp.asarray(gun["gun_list_mags"]))
        return {"row": rows, "loaded": loaded, "mags": spare, "in_hand": in_hand & (rows >= 0)}
    first = xp.arange(ROWS) == 0
    return {
        "row": xp.where(first, kit[..., None], -1),
        "loaded": xp.where(first, estimate[..., None], 0.0),
        "mags": xp.where(first[:, None], mags[..., None, :], 0),
        "in_hand": xp.broadcast_to(first, (*kit.shape, ROWS)),
    }


def first_gun(gun: Mapping[str, Any]) -> np.ndarray[Any, Any]:
    """R x A: the catalogue row of the first gun in each agent's list, which its kit report names; -1 for no gun, also
    for an agent with a knife alone."""
    # It is read in every tick, so only the rows come to the host, not the magazines, and nothing goes back.
    rows = peek(gun, "gun_list_kit")[..., :MAX_GUNS] if "gun_list_kit" in gun else peek(gun, "gun_kit")[..., None]
    return np.asarray(np.take_along_axis(rows, (rows >= 0).argmax(axis=-1)[..., None], axis=-1)[..., 0])


def gun_rows(
    gun: Mapping[str, Any], tables: Any, stats: np.ndarray[Any, Any], place: np.ndarray[Any, Any], xp: Any = np
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The rows (R x A x `ROWS` x `FIELDS`) and their mask. `tables` is the gun catalogue
    (`mapgen.sim.jaxguns.GunTables`), `stats` its `vectors` and `place` the order of the rows (`places`)."""
    have = carried(gun, xp)
    row = xp.maximum(have["row"], 0)
    magazine = xp.asarray(tables.magazine)[row]
    # A catalogue may hold an empty hand, which is no gun.
    mask = (have["row"] >= 0) & (magazine > 0)
    size = xp.maximum(magazine, 1)
    # A gun that loads round by round has loose rounds: they count as full magazines.
    spare = xp.where(
        xp.asarray(tables.by_round)[row], have["mags"].sum(axis=-1) / size, (have["mags"] > 0).sum(axis=-1)
    ).astype(xp.float32)  # a float64 chain rounds otherwise than the device
    # A knife has no rounds.
    swings = xp.zeros(row.shape, bool) if tables.melee is None else xp.asarray(tables.melee)[row, 0] > 0
    numbers = xp.stack(
        [
            xp.where(swings, 0.0, have["loaded"] / size),
            # XLA divides by a constant as a product with its float32 reciprocal: the host does the same.
            spare * xp.float32(1.0 / MAGAZINE_SCALE),
            xp.asarray(tables.draw)[row] / DRAW_SCALE,
            have["in_hand"].astype(xp.float32),
        ],
        axis=-1,
    )
    full = xp.where(mask[..., None], xp.concatenate([stats[row], numbers], axis=-1), 0.0).astype(xp.float32)
    return xp.take_along_axis(full, place[..., None], axis=2), xp.take_along_axis(mask, place, axis=2)


def tail(rows: Any, mask: Any) -> Any:
    """R x L x `TAIL`: the rows and their mask as the end of the flat input."""
    lead = jnp.shape(mask)[:-1]
    return jnp.concatenate([jnp.reshape(rows, (*lead, -1)), jnp.asarray(mask, jnp.float32)], axis=-1)


def split_tail(flat: Any) -> tuple[Any, Any, Any]:
    """The flat input without its gun rows, the rows (... x `ROWS` x `FIELDS`) and their mask: the inverse of `tail`."""
    rest, end = flat[..., :-TAIL], flat[..., -TAIL:]
    rows = jnp.reshape(end[..., :-ROWS], (*flat.shape[:-1], ROWS, len(FIELDS)))
    return rest, rows, end[..., -ROWS:] > 0.5


__all__ = [
    "ENEMY_FIELDS",
    "FIELDS",
    "LAYOUT",
    "ROWS",
    "TAIL",
    "carried",
    "first_gun",
    "gun_rows",
    "places",
    "row_order",
    "split_tail",
    "tail",
    "vectors",
]
