"""Every gun that a chosen kit can hold, built once from the theater: one row for each different gun, for ever.

A gun is a weapon, a set of upgrades and the extra magazines of the worn vest. The sets are too many for a row each, so
they are split by upgrade slot: the played gun (`kit_table._played`) depends on the slots of `ROW_SLOTS` only, and the
stat vector (`weapon_stats.vector`) is that of the row with the columns of the recoil (`RECOIL_SLOTS`) and of the optics
(`OPTICS_SLOTS`) laid over it. `differences` proves both for a set, by bytes.

An underbarrel changes the played gun only through the reload and cocking sequences that the gun's model has for it
(its activity suffix) and through its bipod, and most change nothing. A row has a digit for each underbarrel of a gun
only as far as they play differently: `Guns.row_part` puts one of them for all that play alike, and none for those that
play as the bare gun. No number of supply points limits the
sets: the points are a setting.

Building takes minutes, so `live` keeps the catalogue in the simulator's cache directory
(`mapgen.sim.map.sim_cache_dir`) under the hash of the theater and of the code that builds it. A file of another hash is
not read.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import itertools
import json
import math
import os
import pickle
import tempfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Final

import numpy as np

from mapgen.sim import guns as gun_module
from mapgen.sim import kit_items, kit_table, kits, weapon_slots, weapon_stats
from mapgen.sim.guns import Gun
from mapgen.sim.kit_draw import DrawnGun, Pool
from mapgen.sim.kit_items import Shop
from mapgen.sim.kits import with_extra
from mapgen.sim.map import sim_cache_dir

ROW_SLOTS: Final = ("aesthetic", "stock", "barrel", "underbarrel", "magazine", "ammo", "siderail")
# The slot of `ROW_SLOTS` whose upgrades that play alike share their rows.
SHARED_SLOT: Final = "underbarrel"
RECOIL_SLOTS: Final = ("aesthetic", "stock", "barrel", "underbarrel")
OPTICS_SLOTS: Final = ("optics",)


def theater_hash(pool: Pool) -> str:
    """What the catalogue is built from: another theater has another hash."""
    text = json.dumps([pool.stats, pool.slots, pool.classes], sort_keys=True, default=repr)
    return hashlib.sha256(text.encode()).hexdigest()


def _independent(cands: Sequence[int], clash: np.ndarray[Any, Any]) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = [()]
    for u in cands:
        out += [(*s, u) for s in out if not any(clash[u, v] for v in s)]
    return out


class Guns:
    """The guns of a shop and the upgrade sets that a class may put on each."""

    def __init__(self, shop: Shop) -> None:
        self.shop, self.pool = shop, shop.pool
        items = shop.items
        self.clash = np.asarray(items.upgrade_clash)
        self.slot = tuple(self.pool.stats["upgrades"][u]["upgrade_slot"] for u in shop.upgrades)
        legal, fits = np.asarray(items.legal), np.asarray(items.upgrade_fits)
        may, gun = np.asarray(items.upgrade_legal), np.asarray(items.gun)
        self.names: list[str] = []
        self.candidates: list[list[tuple[int, ...]]] = []  # by gun, the upgrades that one class may fit
        for item in np.nonzero(gun >= 0)[0]:
            g = int(gun[item])
            self.names.append(shop.names[int(item)])
            by_class = {tuple(np.nonzero(fits[g] & may[c])[0].tolist()) for c in np.nonzero(legal[:, item])[0]}
            self.candidates.append(sorted(by_class))
        self._alike: dict[int, dict[int, tuple[int, ...]]] = {}

    def sets(self, g: int, slots: Sequence[str] | None = None) -> list[tuple[int, ...]]:
        """The legal upgrade sets of gun `g`, or their parts in `slots`: each pair of upgrades of a legal set fits
        together, so a part of one is legal too. Upgrades in the order of `Shop.upgrades`."""
        out: set[tuple[int, ...]] = set()
        for cands in self.candidates[g]:
            kept = [u for u in cands if slots is None or self.slot[u] in slots]
            out.update(_independent(kept, self.clash))
        return sorted(out)

    def alike(self, g: int) -> dict[int, tuple[int, ...]]:
        """For each upgrade of `SHARED_SLOT` that gun `g` may get: what stands for it in a row, an upgrade that gives
        the same played gun with every magazine, or nothing when the gun without one is that gun."""
        if g not in self._alike:
            usable = sorted({u for c in self.candidates[g] for u in c})
            magazines = [(), *((u,) for u in usable if self.slot[u] == "magazine")]

            def plays(shared: tuple[int, ...]) -> tuple[str, ...]:
                fitted = (self.part((*m, *shared), ROW_SLOTS) for m in magazines)
                return tuple(repr(kit_table._played(self.pool, DrawnGun(self.names[g], f), 0)) for f in fitted)

            first: dict[tuple[str, ...], tuple[int, ...]] = {plays(()): ()}
            self._alike[g] = {u: first.setdefault(plays((u,)), (u,)) for u in usable if self.slot[u] == SHARED_SLOT}
        return self._alike[g]

    def row_part(self, g: int, upgrades: Sequence[int]) -> tuple[str, ...]:
        """The part of a set of gun `g` that names its row: the upgrades in `ROW_SLOTS`, those of `SHARED_SLOT` by what
        stands for them."""
        alike = self.alike(g)
        return self.part([v for u in upgrades for v in alike.get(u, (u,))], ROW_SLOTS)

    def part(self, upgrades: Sequence[int], slots: Sequence[str]) -> tuple[str, ...]:
        return tuple(self.shop.upgrades[u] for u in sorted(upgrades) if self.slot[u] in slots)

    def extras(self, g: int) -> list[int]:
        """The counts of extra magazines that a vest, or none, gives the gun at one of its places."""
        gear = [n for n, kind in zip(self.shop.names, self.shop.kinds, strict=True) if kind == "gear"]
        worn = [(), *((n,) for n in gear)]
        name = self.names[g]
        places = range(weapon_slots.MAX_GUNS)
        return sorted({weapon_slots.extra_ammo(self.pool.slots, w, name, p) for w in worn for p in places})


@dataclass(frozen=True)
class Catalogue:
    """``rows`` holds each different played gun once, with its ammunition and the names of one set that gives it.
    ``at[(gun, part, extra)]`` is the row of a set, by its `Guns.row_part`."""

    theater: str
    rows: tuple[tuple[Gun, str, DrawnGun], ...]
    at: dict[tuple[str, tuple[str, ...], int], int]


def build(shop: Shop) -> Catalogue:
    guns, pool = Guns(shop), shop.pool
    rows: list[tuple[Gun, str, DrawnGun]] = []
    found: dict[tuple[str, str, str], int] = {}
    at: dict[tuple[str, tuple[str, ...], int], int] = {}
    for g, name in enumerate(guns.names):
        extras = guns.extras(g)
        for part in dict.fromkeys(guns.row_part(g, s) for s in guns.sets(g, ROW_SLOTS)):
            played, ammo = kit_table._played(pool, DrawnGun(name, part), 0)
            for extra in extras:
                gun = with_extra(played, extra)
                key = (name, repr(gun), ammo)
                if key not in found:
                    found[key] = len(rows)
                    rows.append((gun, ammo, DrawnGun(name, part)))
                at[name, part, extra] = found[key]
    return Catalogue(theater_hash(pool), tuple(rows), at)


def stored_at(shop: Shop) -> Path:
    """Where the catalogue of `shop` is kept."""
    code = "".join(inspect.getsource(m) for m in (kit_table, weapon_slots, weapon_stats, gun_module, kits))
    built_by = code + inspect.getsource(build) + inspect.getsource(Guns)
    key = hashlib.sha256((theater_hash(shop.pool) + built_by).encode()).hexdigest()[:24]
    return sim_cache_dir() / f"kit-catalogue-{key}.pickle"


def kept[Kept](path: Path, make: Callable[[], Kept]) -> Kept:
    """What `make` gives, read from `path` when a process put it there before."""
    if path.is_file():
        found: Kept = pickle.loads(path.read_bytes())  # a file that this function wrote
        return found
    made = make()
    # A directory that nobody can write keeps nothing: the next process builds again.
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, part = tempfile.mkstemp(dir=path.parent, suffix=".part")
        with os.fdopen(handle, "wb") as out:
            pickle.dump(made, out, protocol=pickle.HIGHEST_PROTOCOL)
        Path(part).replace(path)
    return made


def load_or_build(shop: Shop) -> Catalogue:
    """The catalogue of `shop` from the cache directory, built and put there when it is not."""
    path = stored_at(shop)
    found = kept(path, lambda: build(shop))
    if found.theater != theater_hash(shop.pool):
        raise ValueError(f"{path} holds the gun catalogue of another theater")
    return found


@cache
def live() -> Catalogue:
    return load_or_build(kit_items.live())


class Proof:
    """Whether a set splits, by bytes. Each part is worked out once."""

    def __init__(self, shop: Shop) -> None:
        self.guns = Guns(shop)
        stats = self.guns.pool.stats
        self.stats = stats
        self.recoil = [i for i, n in enumerate(weapon_stats.LAYOUT) if n.startswith("recoil_")]
        self.zoom = [i for i, n in enumerate(weapon_stats.LAYOUT) if n == "aimed_zoom"]
        self._played: dict[tuple[str, tuple[str, ...]], str] = {}
        self._vector: dict[tuple[str, tuple[str, ...]], np.ndarray[Any, Any]] = {}

    def played(self, name: str, upgrades: tuple[str, ...]) -> str:
        gun, ammo = kit_table._played(self.guns.pool, DrawnGun(name, upgrades), 0)
        return repr((gun, ammo))

    def vector(self, name: str, upgrades: tuple[str, ...]) -> np.ndarray[Any, Any]:
        return weapon_stats.vector(self.stats, name, upgrades)

    def order_matters(self, name: str, upgrades: Sequence[str]) -> bool:
        """A player buys upgrades in any order, and `weapon_stats.configure` applies them in that order. True when two
        of them set one thing to two values, or another order gives other bytes of the gun or of its stats. In the live
        theater no two set one thing to two values, and the sums and products of floats that round differently in
        another order leave the bytes as they are."""
        seen: dict[str, str] = {}
        rates: dict[str, list[float]] = {}
        for u in upgrades:
            row = self.stats["upgrades"][u]
            own, mod = row["values"], row["mods"].get(name, {"values": {}})
            sets = {f"mod.{k}": v for k, v in mod["values"].items()}
            sets |= {k: row[k] for k in ("ammo_type_override", "attach_weapon") if row[k]}
            sets |= {k: own[k] for k in ("magsize_override", "optics_fov_override/fov_wpn_scope") if k in own}
            if name in row["scope_by_weapon"]:
                sets["optics_fov_override/fov_wpn_scope"] = row["scope_by_weapon"][name]
            for k, v in sets.items():
                if seen.setdefault(k, repr(v)) != repr(v):
                    return True
            for k in weapon_stats._RATE_KEYS:
                if float(own.get(k, 1.0)) != 1.0:
                    rates.setdefault(k, []).append(float(own[k]))
            # Sums of floats round by their order too.
            for k in ("weight", "length"):
                if own.get(k):
                    rates.setdefault(f"sum.{k}", []).append(float(own[k]))
        for k, values in rates.items():
            if len(values) > 2:
                fold = sum if k.startswith("sum.") else math.prod
                if len({fold(p) for p in itertools.permutations(values)}) > 1:
                    return self._other_bytes(name, tuple(upgrades))
        return False

    def _other_bytes(self, name: str, upgrades: tuple[str, ...]) -> bool:
        """Whether the reverse or a rotation of `upgrades` plays another gun than `upgrades` do."""
        orders = {upgrades[::-1], *(upgrades[i:] + upgrades[:i] for i in range(1, len(upgrades)))}
        first = self.played(name, upgrades), self.vector(name, upgrades).tobytes()
        return any((self.played(name, o), self.vector(name, o).tobytes()) != first for o in orders)

    def differences(self, g: int, s: Sequence[int]) -> list[str]:
        """What of set `s` of gun `g` its parts don't give; empty when it splits."""
        guns, name = self.guns, self.guns.names[g]
        every = tuple(guns.shop.upgrades[u] for u in s)
        row = guns.row_part(g, s)
        recoil, optics = (guns.part(s, slots) for slots in (RECOIL_SLOTS, OPTICS_SLOTS))
        out = ["order"] if self.order_matters(name, every) else []
        if (name, row) not in self._played:
            self._played[name, row] = self.played(name, row)
        if self.played(name, every) != self._played[name, row]:
            out.append("played")
        for part in (row, recoil, optics):
            if (name, part) not in self._vector:
                self._vector[name, part] = self.vector(name, part)
        composed = self._vector[name, row].copy()
        composed[self.recoil] = self._vector[name, recoil][self.recoil]
        composed[self.zoom] = self._vector[name, optics][self.zoom]
        whole = self.vector(name, every)
        if whole.tobytes() != composed.tobytes():
            out += [weapon_stats.LAYOUT[i] for i in np.nonzero(whole != composed)[0]] or ["vector bytes"]
        return out

    def every(self) -> Iterator[tuple[int, tuple[int, ...]]]:
        for g in range(len(self.guns.names)):
            for s in self.guns.sets(g):
                yield g, s


__all__ = [
    "OPTICS_SLOTS",
    "RECOIL_SLOTS",
    "ROW_SLOTS",
    "Catalogue",
    "Guns",
    "Proof",
    "build",
    "kept",
    "live",
    "load_or_build",
    "stored_at",
    "theater_hash",
]
