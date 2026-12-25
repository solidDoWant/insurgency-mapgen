"""Device arrays of a map that every environment on the map shares.

An environment uploads the walls, the sight field and the throw table of its map. Environments that play side by side
need one copy, and the loop that plays them together (`mapgen.sim.jaxbatch.FramesTogether`) takes an array that all of
them hold as one input, not one for each. For environments on several maps, `join_maps` puts the grids of the maps into
one array for each kind (`mapgen.sim.joined`)."""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Hashable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import sightfield
from mapgen.sim.doors import DoorGates, _gates
from mapgen.sim.hullfield import HullField
from mapgen.sim.joined import join_tables, line_samples
from mapgen.sim.map import SimDoor, SimMap


class _Kept(NamedTuple):
    """What was built from `sources`. The arrays live as long as an environment holds them."""

    sources: list[weakref.ref[Any]]
    leaves: list[weakref.ref[jax.Array]]
    tree: Any


_lock = threading.Lock()
_kept: dict[tuple[tuple[int, ...], Hashable], _Kept] = {}


# What `by_map` keeps of each map, for as long as the map is in use.
_BY_MAP: weakref.WeakKeyDictionary[SimMap, dict[Hashable, Any]] = weakref.WeakKeyDictionary()


def by_map[Made](sim: SimMap, name: Hashable, make: Callable[[], Made]) -> Made:
    """`make()`, worked out once for each map and `name`. It may read nothing but the map and what `name` tells, and
    nobody may change it: every environment on the map gets the same object. Not in `mapgen.sim.map`: that module builds
    the map files, and any change to its code makes every exported map stale (`mapgen.sim.builderhash`)."""
    kept = _BY_MAP.setdefault(sim, {})
    if name not in kept:
        kept[name] = make()
    found: Made = kept[name]
    return found


def shared_arrays[Built](sources: Sequence[object], name: Hashable, build: Callable[[], Built]) -> Built:
    """`build()`, a pytree of device arrays made from `sources` alone and from what `name` says. It is built once while
    its arrays are in use anywhere. `sources` are objects of the map that nothing changes; without any, nothing is
    shared."""
    if not sources:
        return build()
    key = (tuple(id(source) for source in sources), name)
    with _lock:
        kept = _kept.get(key)
        if kept is not None and all(ref() is source for ref, source in zip(kept.sources, sources, strict=True)):
            leaves = [ref() for ref in kept.leaves]
            if all(leaf is not None and not leaf.is_deleted() for leaf in leaves):
                found: Built = jax.tree_util.tree_unflatten(kept.tree, leaves)
                return found
        built = build()
        arrays, tree = jax.tree_util.tree_flatten(built)
        for old in [k for k, v in _kept.items() if any(ref() is None for ref in (*v.sources, *v.leaves))]:
            del _kept[old]
        _kept[key] = _Kept([weakref.ref(s) for s in sources], [weakref.ref(a) for a in arrays], tree)
        return built


def shared_ids() -> set[int]:
    """The ids of the arrays that `shared_arrays` holds and that are in use."""
    with _lock:
        ids = {id(leaf) for kept in _kept.values() for ref in kept.leaves if (leaf := ref()) is not None}
    for group in set(_groups.values()):
        ids |= group.shared_ids()
    return ids


# Makes the arrays of each map of a group from the hull fields of all.
type OfAll = Callable[[Sequence[HullField]], Sequence[Any]]


class MapGroup:
    """Maps whose grids are joined (`join_maps`). The arrays live as long as the group."""

    def __init__(self, fields: Sequence[HullField], throws: Sequence[Any], rooms: Mapping[str, int]) -> None:
        self.fields, self.throws, self.rooms = list(fields), list(throws), dict(rooms)
        self._kept: dict[Hashable, list[Any]] = {}
        self._lock = threading.Lock()

    def arrays(self, field: HullField, name: Hashable, build: Callable[[HullField], Any], of_all: OfAll | None) -> Any:
        """`build(field)` with each grid joined to those of the other maps, or what `of_all` makes of all the fields."""
        with self._lock:
            if name not in self._kept:
                joined = of_all(self.fields) if of_all else _join([_on_host(build, f) for f in self.fields])
                self._kept[name] = list(joined)
            return self._kept[name][self._number(field)]

    def throw_tables(self, field: HullField, name: Hashable, build: Callable[[Any], np.ndarray[Any, Any]]) -> Any:
        """`build(tables)` of the throws of the map with this hull field, joined to those of the other maps on its
        first four axes: stance, area, target and kind."""
        with self._lock:
            if name not in self._kept:
                self._kept[name] = list(join_tables([build(tables) for tables in self.throws], 4))
            return self._kept[name][self._number(field)]

    def joins_throws(self, field: HullField, tables: Any) -> bool:
        """Whether `tables` are the throws that the group joins for the map with this hull field."""
        return bool(self.throws) and self.throws[self._number(field)] is tables

    def shared_ids(self) -> set[int]:
        """The ids of the arrays that every map of the group reads: the joined grids, but not where each map's own
        part of them begins."""
        with self._lock:
            maps = [[{id(leaf) for leaf in jax.tree.leaves(tree)} for tree in kept] for kept in self._kept.values()]
        return {leaf for of_each in maps for leaf in set.intersection(*of_each)}

    def _number(self, field: HullField) -> int:
        return next(k for k, f in enumerate(self.fields) if f is field)


_groups: weakref.WeakValueDictionary[int, MapGroup] = weakref.WeakValueDictionary()


def join_maps(
    fields: Sequence[HullField], throws: Sequence[Any] = (), rooms: Mapping[str, int] = MappingProxyType({})
) -> MapGroup:
    """Join the grids of the maps with these hull fields from now on, for as long as the result is held. `throws` are
    the `mapgen.sim.explosives.ExplosiveTables` of the maps, whose throw tables are joined too, and
    `rooms` what `room` gives them."""
    group = MapGroup(fields, throws, rooms)
    for field in fields:
        _groups[id(field)] = group
    return group


def map_group(field: HullField | None) -> MapGroup | None:
    """The group that joins the grids of the map with this hull field, or None."""
    group = _groups.get(id(field))
    return group if group is not None and any(f is field for f in group.fields) else None


def fields_with(field: HullField | None) -> list[HullField]:
    """The hull fields of the maps that share programs with the map of `field`: those of its group, or it alone."""
    group = map_group(field)
    if group is not None:
        return group.fields
    return [] if field is None else [field]


def room(field: HullField | None, name: str, count: int) -> int:
    """How many rows the map of `field` gets for its `count` things of the kind `name` (areas, ladders, jumps): as many
    as the map of its group with the most, for a state, which cannot be joined, and for a table that is read whole."""
    group = map_group(field)
    return count if group is None else max(count, group.rooms.get(name, 0))


def filled_up(size: int, table: Any, fill: float, axes: Sequence[int]) -> np.ndarray[Any, Any]:
    """`table` with each axis of `axes` padded at its end with `fill` to `size`."""
    more = [(0, size - n if k in axes else 0) for k, n in enumerate(np.shape(table))]
    return np.pad(np.asarray(table), more, constant_values=fill)


def map_arrays(
    field: HullField | None, name: Hashable, build: Callable[[HullField], Any], of_all: OfAll | None = None
) -> Any:
    """`build(field)`, a pytree of device arrays made from the hull field of a map alone and from what `name` says; None
    without a field. Every caller of the map gets the same arrays, and the maps of a group (`join_maps`) joined ones.
    `of_all` makes those of a group from all its fields, for tables that are read whole and so need one size."""
    if field is None:
        return None
    group = map_group(field)
    if group is None:
        return shared_arrays([field], name, lambda: build(field))
    return group.arrays(field, name, build, of_all)


def hull_grid_of(field: HullField) -> tuple[Any, Any, Any]:
    """The arrays of a hull field that a body moves against, on the device."""
    return jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin)


# A table of no more entries than this is no grid of the map: each map has its own, and all have one shape.
_SMALL: Final = 64


def _on_host(build: Callable[[Any], Any], field: Any) -> Any:
    """`build(field)` as host arrays, so that the grids of all maps are on the device only once."""
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        return jax.tree.map(np.asarray, build(field))


def _join(trees: list[Any]) -> list[Any]:
    """`trees`, one of each map and all of one structure, with their grids joined."""
    flat = [jax.tree_util.tree_flatten(tree, is_leaf=_is_view) for tree in trees]
    if any(tree != flat[0][1] for _, tree in flat):
        # One of the maps has a thing that another lacks. They share no program, so nothing is gained by joining.
        return [jax.tree.map(jnp.asarray, tree) for tree in trees]
    if not flat[0][0]:
        return trees
    columns = [_join_column(column) for column in zip(*(leaves for leaves, _ in flat), strict=True)]
    return [jax.tree_util.tree_unflatten(flat[0][1], leaves) for leaves in zip(*columns, strict=True)]


def _is_view(value: Any) -> bool:
    return isinstance(value, sightfield.ViewGrid)


def _join_column(column: tuple[Any, ...]) -> list[Any]:
    if _is_view(column[0]):
        solids = join_tables([grid[0] for grid in column], 3, [grid.samples for grid in column])
        return [(solid, jnp.asarray(grid[1])) for solid, grid in zip(solids, column, strict=True)]
    if max(np.size(a) for a in column) <= _SMALL:
        return [jnp.asarray(a) for a in column]
    if column[0].dtype == np.uint32:
        return join_tables(column, 3, [sightfield._samples(a.shape, sightfield.CELL) for a in column])
    return join_tables(column, 2, [line_samples(*a.shape[:2]) for a in column])


def gates_of_one_size(gates: Sequence[DoorGates | None]) -> list[DoorGates | None]:
    """`gates` of several maps, each padded to the most of one map with doors that nobody touches; all None when no map
    has one."""
    width = max((len(g.opens) for g in gates if g is not None), default=0)
    if width == 0:
        return [None] * len(gates)
    # A door that nobody touches, as in `mapgen.sim.doors.all_gates`.
    nowhere = _gates([SimDoor(-1, "door", (np.inf,) * 3, (-np.inf,) * 3, "touch", False, True, ())])  # ty: ignore[invalid-argument-type]
    return [
        DoorGates(
            *(
                np.concatenate([*([] if g is None else [np.asarray(own)]), np.repeat(pad, width - held, axis=0)])
                for own, pad in zip(nowhere if g is None else g, nowhere, strict=True)
            )
        )
        for g, held in ((g, 0 if g is None else len(g.opens)) for g in gates)
    ]


__all__ = [
    "MapGroup",
    "by_map",
    "fields_with",
    "filled_up",
    "gates_of_one_size",
    "hull_grid_of",
    "join_maps",
    "map_arrays",
    "map_group",
    "room",
    "shared_arrays",
    "shared_ids",
]
