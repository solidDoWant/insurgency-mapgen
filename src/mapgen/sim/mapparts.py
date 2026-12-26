"""Work on one map cut into parts, in this process or shared among several.

The memory of a whole map's step is that of its largest part times the processes: each process holds the mesh and one
part. `MAPGEN_MAP_WORKERS` sets how many processes one map takes (default 1, this process alone)."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any, Final

from mapgen.geometry.collision import CollisionMesh
from mapgen.workerpool import worker_pool

WORKERS_ENV: Final = "MAPGEN_MAP_WORKERS"

_held: Any = None


def map_workers() -> int:
    """The processes that share the work on one map: `MAPGEN_MAP_WORKERS`, or 1 when it holds no number."""
    text = os.environ.get(WORKERS_ENV, "")
    return max(1, int(text)) if text.isdigit() else 1


def bare(mesh: CollisionMesh) -> CollisionMesh:
    """`mesh` without the ray scenes it has built so far, which no other process can take."""
    out = CollisionMesh(
        mesh.vertices,
        mesh.faces,
        mesh.prop_faces,
        mesh.clip_faces,
        mesh.sheet_faces,
        no_floor_faces=mesh.no_floor_faces,
        glass_faces=mesh.glass_faces,
        grate_faces=mesh.grate_faces,
        pane_faces=mesh.pane_faces,
        face_materials=mesh.face_materials,
    )
    out.openings, out.walked, out.face_sources = mesh.openings, mesh.walked, mesh.face_sources
    return out


def _bared(value: Any) -> Any:
    """`value` as another process can take it: a mesh, or the triangles of one, without the scenes built so far."""
    if isinstance(value, CollisionMesh):
        return bare(value)
    # Not by its class: the module of `MeshTriangles` builds on this one.
    if getattr(value, "mesh", None) is None:
        return value
    mesh, sight = bare(value.mesh), value.sight
    return replace(value, mesh=mesh, sight=None if sight is None else replace(sight, mesh=mesh))


def _hold(prepare: Callable[..., Any], given: tuple[Any, ...]) -> None:
    global _held  # noqa: PLW0603 - what this worker process works on
    _held = prepare(*given)


def _on_held(work: Callable[[Any, Any], Any], part: Any) -> Any:
    return work(_held, part)


def in_parts(
    work: Callable[[Any, Any], Any],
    parts: Sequence[Any],
    prepare: Callable[..., Any],
    given: tuple[Any, ...],
    workers: int | None = None,
) -> list[Any]:
    """`work(prepare(*given), part)` of each of `parts`, in their order. With several `workers` (`map_workers`) each
    process prepares its own, so `work` and `prepare` are functions of a module and `given` can be sent."""
    count = min(map_workers() if workers is None else workers, len(parts))
    if count <= 1:
        held = prepare(*given)
        return [work(held, part) for part in parts]
    from mapgen.sim.hullroutes import pool_environment  # noqa: PLC0415 - builds on this module

    sent = tuple(_bared(value) for value in given)
    # Workers start fresh: a forked process would carry this one's device state.
    spawn = multiprocessing.get_context("spawn")
    with (
        pool_environment(None, count),
        worker_pool(ProcessPoolExecutor, count, mp_context=spawn, initializer=_hold, initargs=(prepare, sent)) as pool,
    ):
        return list(pool.map(_on_held, [work] * len(parts), parts))
