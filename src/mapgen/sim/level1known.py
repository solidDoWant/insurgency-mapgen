"""What each level-1 bot remembers of the explosives that lie somewhere: thrown grenades, launcher duds, charges and
dropped grenades. All are one kind of row: a place, a kind as seen, when this bot first and last saw it. Nothing in a
row says whether the thing is live, a dud, armed or set off, who it belonged to or how long its fuse is.

A row ends only by what a player can know: it hears the thing's blast at that place, it sees the place with nothing of
that kind there, or it has not seen it for `FORGET_SECONDS`.

Everything is a function of arrays, rounds first: C columns of things that lie in the world (`lying`: `where` R x C x 3,
`area`, `kind` and `there` R x C) and the rows `known.*` of the memory, R x A x `KEPT`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ALL_KINDS, FIRE_KINDS

# The rows a bot keeps, and the rows of the observation (the nearest of those kept). A death drops one grenade of each
# kind carried, so several dead players leave a pile that must not push a live grenade out.
KEPT: Final = 16
ROWS: Final = 8
# A grenade goes off within 4 s of the throw: a minute without sight of a thing is far past every fuse.
FORGET_SECONDS: Final = 60.0
FORGET_TICKS: Final = round(FORGET_SECONDS / TICK)
# Units within which a thing is at a remembered place. A lying thing does not move.
SAME_PLACE: Final = 8.0
# What a model reads of a thing it recognises, in this order: it is recognised at all, it goes off on contact, it is set
# off by its owner, its fuse, the radius and the damage of its blast (each on a fixed scale), and whether it makes
# smoke, a flash or fire. A thing that is not recognised reads as all 0.
VALUES: Final = ("recognised", "contact", "remote", "fuse", "radius", "damage", "smoke", "flash", "fire")
_FUSE_SCALE: Final = 5.0  # seconds
_RADIUS_SCALE: Final = 1000.0  # units
_DAMAGE_SCALE: Final = 500.0
# The tick before the first update.
_NONE: Final = -(2**30)


def explosive_values(  # noqa: PLR0917
    kinds: tuple[str, ...],
    fuse: tuple[float, ...],
    radius: tuple[float, ...],
    damage: tuple[float, ...],
    items: Any = None,
    item_kinds: tuple[str, ...] = (),
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """(`ALL_KINDS` + the items) x `VALUES`: the one place where the values of an explosive come from. The first rows
    are those of the kinds (`kinds` with their `fuse`, `radius` and `damage`, as the explosives of the stage hold
    them). `items` (`jaxexplosives.ItemValues` of the thrown items, in the order of `thrown.thrown_names`, each of the
    kind `item_kinds`) gives a row for each item after them: a thing with an item reads as its item."""

    def row(name: str, seconds: float, reach: float, hurt: float) -> tuple[float, ...]:
        remote = name in ("c4", "bundle")
        return (
            1.0,
            float(seconds <= 0.0 and not remote),
            float(remote),
            seconds / _FUSE_SCALE,
            reach / _RADIUS_SCALE,
            hurt / _DAMAGE_SCALE,
            float(name == "smoke"),
            float(name == "flash"),
            float(name in FIRE_KINDS),
        )

    out = np.zeros((len(ALL_KINDS), len(VALUES)), np.float32)
    for name, seconds, reach, hurt in zip(kinds, fuse, radius, damage, strict=True):
        out[ALL_KINDS.index(name)] = row(name, seconds, reach, hurt)
    if items is None:
        return out
    seconds_of = np.asarray(items.fuse_ticks) * TICK
    rows = [
        row(name, float(s), float(reach), float(hurt))
        for name, s, reach, hurt in zip(item_kinds, seconds_of, items.radius, items.damage, strict=True)
    ]
    return np.concatenate([out, np.asarray(rows, np.float32).reshape(-1, len(VALUES))])


def setup(rounds: int, agents: int) -> dict[str, Any]:
    """The entries before the first tick."""
    rows = (rounds, agents, KEPT)
    return {
        "known.used": jnp.zeros(rows, jnp.bool_),
        "known.place": jnp.zeros((*rows, 3), jnp.float32),
        "known.area": jnp.zeros(rows, jnp.int32),
        "known.kind": jnp.full(rows, -1, jnp.int32),
        # The row of the thrown item (`thrown.thrown_names`); -1 where the thing has only its kind.
        "known.item": jnp.full(rows, -1, jnp.int32),
        "known.first": jnp.full(rows, _NONE, jnp.int32),
        "known.seen": jnp.full(rows, _NONE, jnp.int32),
        "known.tick": jnp.full((rounds,), _NONE, jnp.int32),
    }


def _same(where: Any, other: Any) -> Any:
    return jnp.sum((where - other) ** 2, axis=-1) <= SAME_PLACE**2


def present(memory: Mapping[str, Any], lying: Mapping[str, Any]) -> Any:
    """R x A x K: a thing of the row's kind lies at its place now."""
    there = lying["there"][:, None, None, :] & (memory["known.kind"][..., None] == lying["kind"][:, None, None, :])
    there &= memory["known.item"][..., None] == lying["item"][:, None, None, :]
    return (there & _same(memory["known.place"][:, :, :, None], lying["where"][:, None, None])).any(axis=-1)


def blasted(memory: Mapping[str, Any], blasts: Mapping[str, Any], positions: Any) -> Any:
    """R x A x K: the agent hears a blast of the row's kind at its place. `blasts` are R x B: `made`, `where`,
    `kind` and the `reach` of the sound."""
    distance = jnp.linalg.norm(blasts["where"][:, None] - positions[:, :, None], axis=-1)
    heard = blasts["made"][:, None] & (distance <= blasts["reach"][:, None])
    at = _same(memory["known.place"][:, :, :, None], blasts["where"][:, None, None])
    of_kind = memory["known.kind"][..., None] == blasts["kind"][:, None, None]
    return (heard[:, :, None] & at & of_kind).any(axis=-1)


def take_in(
    memory: Mapping[str, Any], lying: Mapping[str, Any], seen: Any, gone: Any, *, positions: Any, tick: Any
) -> dict[str, Any]:
    """The memory after one tick: the rows in `gone` (R x A x K) and those not seen for `FORGET_TICKS` end, then
    what each agent sees now (`seen`, R x A x C) renews its row or makes one. Things of one kind and item at one place
    are one row. With more than `KEPT`, the longest unseen, then the farthest, is forgotten."""
    where, kind, item = lying["where"].astype(jnp.float32), lying["kind"], lying["item"]
    columns = kind.shape[1]
    alike = lying["there"][:, :, None] & lying["there"][:, None, :] & (kind[:, :, None] == kind[:, None, :])
    alike &= (item[:, :, None] == item[:, None, :]) & _same(where[:, :, None], where[:, None, :])
    first_alike = jnp.argmax(alike | jnp.eye(columns, dtype=bool)[None], axis=-1)
    r = jnp.arange(kind.shape[0])[:, None, None]
    a = jnp.arange(seen.shape[1])[None, :, None]
    seen = jnp.zeros_like(seen).at[r, a, first_alike[:, None, :]].max(seen)

    used = memory["known.used"] & ~gone & (tick - memory["known.seen"] < FORGET_TICKS)
    match = used[..., None] & seen[:, :, None, :] & (memory["known.kind"][..., None] == kind[:, None, None, :])
    match &= memory["known.item"][..., None] == item[:, None, None, :]
    match &= _same(memory["known.place"][:, :, :, None], where[:, None, None])
    last = jnp.where(match.any(axis=-1), tick, memory["known.seen"])
    fresh = seen & ~match.any(axis=2)

    def joined(old: Any, new: Any) -> Any:
        shape = (*fresh.shape, *old.shape[3:])
        new = new[:, None] if new.ndim == old.ndim - 1 else new
        return jnp.concatenate([old, jnp.broadcast_to(new, shape).astype(old.dtype)], axis=2)

    now = jnp.full(fresh.shape, tick, jnp.int32)
    rows = {
        "known.used": jnp.concatenate([used, fresh], axis=2),
        "known.place": joined(memory["known.place"], where),
        "known.area": joined(memory["known.area"], lying["area"]),
        "known.kind": joined(memory["known.kind"], kind),
        "known.item": joined(memory["known.item"], item),
        "known.first": joined(memory["known.first"], now),
        "known.seen": joined(last, now),
    }
    distance = jnp.linalg.norm(rows["known.place"] - positions[:, :, None], axis=-1)
    order = jnp.lexsort((distance, -rows["known.seen"], ~rows["known.used"]), axis=-1)[..., :KEPT]
    out = {
        name: jnp.take_along_axis(value, order[..., None] if value.ndim == 4 else order, axis=2)
        for name, value in rows.items()
    }
    return {**memory, **out, "known.tick": jnp.broadcast_to(tick, memory["known.tick"].shape).astype(jnp.int32)}


def rows(
    memory: Mapping[str, Any],
    players: Any,
    *,
    positions: Any,
    alive: Any,
    passing: Mapping[str, Any] | None,
    values: Any,
    tick: Any,
) -> dict[str, Any]:
    """The `Observation.grenade_*` fields of the rows of `players` (P), the nearest `ROWS`. `passing` are things that
    are only seen, never remembered (a launcher round in flight and its blast): `seen` R x A x T, `where`, `kind` and
    `made` (the tick) R x T."""
    memory_tick = memory["known.tick"][:, None, None]
    known = memory["known.used"][:, players] & alive[:, players, None]
    where = memory["known.place"][:, players]
    kind = memory["known.kind"][:, players]
    item = memory["known.item"][:, players]
    first = memory["known.first"][:, players]
    last = memory["known.seen"][:, players]
    in_view = last == memory_tick
    if passing is not None:
        seen = passing["seen"][:, players]
        made = jnp.broadcast_to(passing["made"][:, None], seen.shape)
        known = jnp.concatenate([known, seen], axis=-1)
        place = jnp.broadcast_to(passing["where"][:, None], (*seen.shape, 3))
        where = jnp.concatenate([where, place.astype(where.dtype)], axis=2)
        kind = jnp.concatenate([kind, jnp.broadcast_to(passing["kind"][:, None], seen.shape)], axis=-1)
        item = jnp.concatenate([item, jnp.full(seen.shape, -1, jnp.int32)], axis=-1)
        first = jnp.concatenate([first, made], axis=-1)
        last = jnp.concatenate([last, jnp.full(seen.shape, tick, jnp.int32)], axis=-1)
        in_view = jnp.concatenate([in_view, seen], axis=-1)
    gap = where - positions[:, players, None]
    distance = jnp.where(known, jnp.linalg.norm(gap, axis=-1), jnp.inf)
    picked = jnp.argsort(distance, axis=-1, stable=True)[..., :ROWS]

    def take(value: Any) -> Any:
        return jnp.take_along_axis(value, picked, axis=-1)

    known = take(known)

    def since(at: Any) -> Any:
        return jnp.where(known, jnp.maximum(tick - take(at), 0) * TICK, 0.0).astype(jnp.float32)

    return {
        "grenade_known": known,
        "grenade_position": jnp.where(
            known[..., None], jnp.take_along_axis(gap, picked[..., None], axis=2), 0.0
        ).astype(jnp.float32),
        "grenade_first_ago": since(first),
        "grenade_seen_ago": since(last),
        "grenade_in_view": known & take(in_view),
        "grenade_kind": jnp.where(known, take(kind), -1).astype(jnp.int32),
        "grenade_values": jnp.where(
            known[..., None],
            values[jnp.where(take(item) >= 0, len(ALL_KINDS) + take(item), jnp.clip(take(kind), 0))],
            0.0,
        ).astype(jnp.float32),
    }


__all__ = [
    "FORGET_SECONDS",
    "FORGET_TICKS",
    "KEPT",
    "ROWS",
    "SAME_PLACE",
    "VALUES",
    "blasted",
    "explosive_values",
    "present",
    "rows",
    "setup",
    "take_in",
]
