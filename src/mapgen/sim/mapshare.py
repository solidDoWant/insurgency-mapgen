"""Device arrays of a map that every environment on the map shares.

An environment uploads the walls, the sight field and the throw table of its map. Environments that play side by side
need one copy, and the loop that plays them together (`mapgen.sim.jaxbatch.FramesTogether`) takes an array that all of
them hold as one input, not one for each."""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Hashable, Sequence
from typing import Any, NamedTuple

import jax


class _Kept(NamedTuple):
    """What was built from `sources`. The arrays live as long as an environment holds them."""

    sources: list[weakref.ref[Any]]
    leaves: list[weakref.ref[jax.Array]]
    tree: Any


_lock = threading.Lock()
_kept: dict[tuple[tuple[int, ...], Hashable], _Kept] = {}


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
        return {id(leaf) for kept in _kept.values() for ref in kept.leaves if (leaf := ref()) is not None}


__all__ = ["shared_arrays", "shared_ids"]
