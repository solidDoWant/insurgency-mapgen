"""The nav links a player's hull can pass, for every route of the simulator.

A route walks nav links; a bot that walks a link it cannot pass in the game ends a tick inside solid space
or above empty space. A standing hull walks each link on a hull field (`mapgen.sim.hullfield.link_passable`:
it fits at the start and after every stride, climbs at most a stair step and survives every drop).

Level 0 runs `passable_links` on each region's field and keeps a link only inside a strongly connected
part of the passed links, so its route walks never enter a part they cannot leave. `with_hull_links` walks
every link of a whole map, on fields over tiles of the map, each over the heights of its links only, and
gives the map the links that fail (`mapgen.sim.map.SimMap.blocked_links`), so the level-1 and level-2
batches and the puppets' routes walk only the links the hull passes. Those routes are shortest walks to a
target, so the strongly connected rule is not applied there; only a dead end without an objective is shut
(`dead_end_links`). The result is kept beside the map files
(`hull_links_path`), stamped with the hashes of the nav, the edges and the mesh, so it is built once per map.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import gc
import hashlib
import json
import logging
import math
import multiprocessing
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any, Final, cast

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import numpy.typing as npt

from mapgen.analyze.output import FLOAT_PLACES, dumps
from mapgen.geometry.collision import OPENING_CELL, CollisionMesh, Openings, Solid, map_solids, openings_among
from mapgen.sim import boxwalk, hullfield, jaxcache, setuptiming
from mapgen.sim.doors import player_can_open
from mapgen.sim.gpu_raytrace import JAX_DEVICE_LOCK
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.map import SimArea, SimMap, SimMapError
from mapgen.sim.mapparts import in_parts
from mapgen.sim.startup import Ticker
from mapgen.sim.xlaflags import EXPORT_AUTOTUNE_FLAG, ensure_xla_flag
from mapgen.workerpool import trim_heap, worker_pool

jaxcache.configure()

logger = logging.getLogger(__name__)

SCHEMA_NAME: Final = "mapgen.sim.hull-links"
SCHEMA_VERSION: Final = 13
_SUFFIX: Final = ".simhull.json"
# How far outside a door's box a face may reach and still count as the door's own (units).
_DOOR_BOX_SLACK: Final = 0.5
# Environment variable that caps the pool's process count.
WORKERS_CAP_ENV: Final = "MAPGEN_HULL_LINK_WORKERS"
# Memory (bytes) one process that builds a map's links is planned for, by the map's collision-mesh face count: a
# fixed part plus a part for each face (`build_bytes`). Measured peaks on the CPU: 7.3 GB for a map of 340k faces, and
# about 10 GB for the three biggest maps, so the per-face figure is set above the 340k-face point (the fit is
# 18 KiB a face over 1.25 GiB), and the plan is never below the 2.75 GiB the small stock maps were planned for.
_WORKER_FIXED_BYTES: Final = 5 * 1024**3 // 4
_WORKER_BYTES_PER_FACE: Final = 18 * 1024
_WORKER_BYTES: Final = 11 * 1024**3 // 4
# On an accelerator the pool's workers share the device: each may hold this much of its memory, and all of them
# together no more than the total, so the build fits beside a training run. One process keeps a single host thread
# busy and leaves the device mostly idle, because each map's build is mostly host work.
_DEVICE_WORKER_BYTES: Final = 1024**3
_DEVICE_BUILD_BYTES: Final = 6 * 1024**3
# Device memory each process holds outside JAX's share (the driver's context).
_DEVICE_CONTEXT_BYTES: Final = 512 * 1024**2
_DEVICE_PROCESS_BYTES: Final = _DEVICE_WORKER_BYTES + _DEVICE_CONTEXT_BYTES
# The export's own figures. A process that exports a map holds the map, its collision mesh with the static props,
# the BSP read for the export check and then the hull-link build, so it peaks above the build alone. Measured on
# the GPU host (28 GB memory cap, 13 stock maps): ten workers peaked at 3.3-4.3 GB, one at 6.7 GB. The pool plans for
# the largest, 6.7 GB (6.25 GiB), rounded up. A worker's share of the device is 1.5 GiB: the 1 GiB of the build
# pool was too little for the biggest stock map, whose worker ran out of device memory and was exported again alone
# (the card itself was far from full). Three such processes fit in `_DEVICE_BUILD_BYTES`.
_EXPORT_WORKER_BYTES: Final = 13 * 1024**3 // 2
_EXPORT_DEVICE_WORKER_BYTES: Final = 3 * 1024**3 // 2
_EXPORT_DEVICE_PROCESS_BYTES: Final = _EXPORT_DEVICE_WORKER_BYTES + _DEVICE_CONTEXT_BYTES
# The share of the device's memory a JAX process takes when `XLA_PYTHON_CLIENT_MEM_FRACTION` is not set.
_JAX_DEFAULT_FRACTION: Final = 0.75
# Strides a link walk gets per stride of its straight length.
_SLACK: Final = 4
# Links walked in one jitted call: bounds the memory of the batch.
_CHUNK: Final = 4096
# Fewest links a walk call is padded to, and the multiple the field's sides are padded up to: a call then
# compiles for few shapes, however many fields and groups of links a map has.
_MIN_BATCH: Final = 64
_GRID_BUCKET: Final = 256
# Batch size for building hull fields on GPU (`_fields_for_requests` and `_build_box_tiles`).
_GPU_FIELD_BATCH: Final = 32
# Cell-budgeted GPU batch limits for `_grids_for_requests`: keep total cells per `build_gpu_field_batch`
# call inside the 1M scan ladder while matching the 256-box GPU dedup ladder.
_GPU_BATCH_MAX_CELLS: Final = 512_000
_GPU_BATCH_MAX_BOXES: Final = 256
# Minimum link batch size and step bucket on GPU (power-of-4 ladders cut XLA recompiles by 4-6x).
_GPU_MIN_LINKS: Final = 256
_GPU_MIN_STEPS: Final = 64
# Field data (bytes) filled and walked in one batch (`_stack_bytes`), on the CPU and on an accelerator: the
# accelerator cap keeps a worker within its share of the device (`_DEVICE_WORKER_BYTES`).
_STACK_BYTES_CPU: Final = 64 * 1024**2
_STACK_BYTES_DEVICE: Final = 128 * 1024**2
# Hits whose fields an accelerator fills in one batch (`_fill_hits`): the sort and the layer scan of these
# fit in a worker's share of the device.
_FILL_HITS_DEVICE: Final = 1 << 22
# Areas further apart than this (units) share no border to walk through.
TILE_LINK_GAP: Final = 64.0
# The whole map's links are walked on fields over tiles of this side (units) and height bands of this
# height (units), by the start of each link.
TILE: Final = 1024.0
BAND: Final = 64.0


@functools.partial(jax.jit, static_argnames="strides")
def _walk_links(  # noqa: PLR0917
    floors: jax.Array,
    free: jax.Array,
    origin: jax.Array,
    starts: jax.Array,
    ends: jax.Array,
    walk: jax.Array | None = None,
    *,
    strides: int,
) -> jax.Array:
    """`hullfield.link_passable` of each link. `strides` is the compiled length of the walk; `walk` (traced, at most
    `strides`) is how many of those moves are made, so walks of different lengths share one program."""

    def one(start: jax.Array, end: jax.Array) -> jax.Array:
        return hullfield.link_passable(
            (floors, free, origin), start, end, hullfield.STANCE_HEIGHTS[0], strides, moves=walk
        )

    result: jax.Array = jax.vmap(one)(starts, ends)
    return result


@functools.partial(jax.jit, static_argnames=("ticks",))
def _mover_walk_links(  # noqa: PLR0917
    floors: jax.Array,
    free: jax.Array,
    origin: jax.Array,
    starts: jax.Array,
    ends: jax.Array,
    step: jax.Array,
    reach: jax.Array,
    most_fall: jax.Array,
    *,
    ticks: int,
) -> jax.Array:
    def one(start: jax.Array, end: jax.Array, reach: jax.Array) -> jax.Array:
        grid = (floors, free, origin)

        def tick(here: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
            offset = end[:2] - here[:2]
            move = offset * jnp.minimum(1.0, step / jnp.maximum(jnp.linalg.norm(offset), 1e-6))
            target = here.at[:2].add(move)
            moved = hullfield.hull_move_substeps(grid, here, target, hullfield.STANCE_HEIGHTS[0])
            return moved, here[2] - moved[2]

        there, falls = jax.lax.scan(tick, start, None, length=ticks)
        close: jax.Array = (jnp.linalg.norm((there - end)[:2]) <= reach) & (jnp.abs(there[2] - end[2]) < reach)
        return close & (falls.max() <= most_fall)

    result: jax.Array = jax.vmap(one)(starts, ends, reach)
    return result


def mover_passes(
    grid: tuple[Any, ...],
    starts: npt.NDArray[np.float32],
    ends: npt.NDArray[np.float32],
    *,
    step: float,
    reach: float | npt.NDArray[np.float32],
    least: int = _MIN_BATCH,
    most_fall: float = math.inf,
) -> npt.NDArray[np.bool_]:
    """Whether the step mover (`hullfield.hull_move_substeps`, moving `step` units a tick straight at the end,
    as a bot does) gets from each of `starts` to within `reach` of `ends` on the field `grid`, with no tick that takes
    it down by more than `most_fall`. The walk of `hullfield.link_passable` takes moves of `hullfield.STRIDE`, so it
    can pass a corner the mover cannot. A call walks at least `least` rows, empty ones included."""
    if len(starts) == 0:
        return np.zeros(0, np.bool_)
    longest = float(np.linalg.norm((ends - starts)[:, :2], axis=1).max())
    ticks = _SLACK * math.ceil(longest / step) + 2
    ticks = 1 << (ticks - 1).bit_length()
    reaches = np.broadcast_to(np.asarray(reach, np.float32), len(starts))
    out = np.zeros(len(starts), np.bool_)
    with JAX_DEVICE_LOCK:
        floors, free, origin = _bucketed(grid)
        for first in range(0, len(starts), _CHUNK):
            count = min(_CHUNK, len(starts) - first)
            size = max(least, 1 << max(count - 1, 0).bit_length())
            pad = ((0, size - count), (0, 0))
            part = slice(first, first + count)
            result = _mover_walk_links(
                floors,
                free,
                origin,
                jax.device_put(np.pad(starts[part], pad)),
                jax.device_put(np.pad(ends[part], pad)),
                np.float32(step),
                jax.device_put(np.pad(reaches[part], (0, size - count))),
                np.float32(most_fall),
                ticks=ticks,
            )
            out[part] = np.asarray(result)[:count]
    return out


@functools.partial(jax.jit, static_argnames=("ticks",))
def _mover_walk_stacked(  # noqa: PLR0917
    floors: jax.Array,
    free: jax.Array,
    origins: jax.Array,
    fields: jax.Array,
    starts: jax.Array,
    ends: jax.Array,
    step: jax.Array,
    reach: jax.Array,
    most_fall: jax.Array,
    *,
    ticks: int,
) -> jax.Array:
    """`_mover_walk_links` of links on several fields of one shape stacked field first: link k is walked on field
    `fields[k]`, whose origin is `origins[k]`."""

    def one(origin: jax.Array, field: jax.Array, start: jax.Array, end: jax.Array, reach_i: jax.Array) -> jax.Array:
        grid = (floors, free, origin, field)

        def tick(here: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
            offset = end[:2] - here[:2]
            move = offset * jnp.minimum(1.0, step / jnp.maximum(jnp.linalg.norm(offset), 1e-6))
            target = here.at[:2].add(move)
            moved = hullfield.hull_move_substeps(grid, here, target, hullfield.STANCE_HEIGHTS[0])
            return moved, here[2] - moved[2]

        there, falls = jax.lax.scan(tick, start, None, length=ticks)
        close: jax.Array = (jnp.linalg.norm((there - end)[:2]) <= reach_i) & (jnp.abs(there[2] - end[2]) < reach_i)
        return close & (falls.max() <= most_fall)

    result: jax.Array = jax.vmap(one)(origins, fields, starts, ends, reach)
    return result


@functools.partial(jax.jit, static_argnames=("px", "py"))
def _pad_grid_pair_gpu(floors: jax.Array, free: jax.Array, *, px: int, py: int) -> tuple[jax.Array, jax.Array]:
    """Pad a `(nx, ny, LAYERS)` device grid pair by `(px, py)` in a single compiled op."""
    pad = ((0, px), (0, py), (0, 0))
    return (
        jnp.pad(floors, pad, constant_values=jnp.float32(-jnp.inf)),
        jnp.pad(free, pad, constant_values=jnp.float32(0.0)),
    )


@functools.partial(jax.jit, static_argnames=("shape",))
def _empty_padded_tile_gpu(*, shape: tuple[int, ...]) -> tuple[jax.Array, jax.Array]:
    """Allocate one empty padded `(floors, free)` tile on device for power-of-two batch stacking."""
    return (
        jnp.full(shape, jnp.float32(-jnp.inf), dtype=jnp.float32),
        jnp.zeros(shape, dtype=jnp.float32),
    )


@jax.jit
def _stack_grid_pairs_gpu(
    floors_tiles: tuple[jax.Array, ...], free_tiles: tuple[jax.Array, ...]
) -> tuple[jax.Array, jax.Array]:
    """Stack a power-of-two tuple of same-shape `(floors, free)` device tiles in one compiled op."""
    return jnp.stack(floors_tiles), jnp.stack(free_tiles)


def _pad_grid_for_stack(grid: tuple[Any, ...]) -> tuple[Any, Any, npt.NDArray[np.float32]]:
    """Pad `(floors, free)` to multiples of `_GRID_BUCKET` on device if already `jax.Array`, else on host."""
    raw_floors, raw_free, raw_origin = grid[:3]
    origin = np.asarray(raw_origin, dtype=np.float32)
    if isinstance(raw_floors, jax.Array) and isinstance(raw_free, jax.Array):
        nx, ny = raw_floors.shape[:2]
        px, py = -nx % _GRID_BUCKET, -ny % _GRID_BUCKET
        if px == 0 and py == 0:
            return raw_floors, raw_free, origin
        with JAX_DEVICE_LOCK:
            fl_p, fr_p = _pad_grid_pair_gpu(raw_floors, raw_free, px=px, py=py)
        return fl_p, fr_p, origin
    floors, free = np.asarray(raw_floors), np.asarray(raw_free)
    nx, ny = floors.shape[:2]
    pad = ((0, -nx % _GRID_BUCKET), (0, -ny % _GRID_BUCKET), (0, 0))
    return np.pad(floors, pad, constant_values=-np.inf), np.pad(free, pad), origin


def _stack_padded_grids(
    padded: Mapping[int, tuple[Any, Any, npt.NDArray[np.float32]]],
    stack: Sequence[int],
    shape: tuple[int, ...],
) -> tuple[jax.Array, jax.Array]:
    """Stack `stack` padded grids to a power-of-two batch on device (zero host copy when already on device)."""
    count = 1 << (len(stack) - 1).bit_length()
    pad_count = count - len(stack)
    if all(isinstance(padded[j][0], jax.Array) and isinstance(padded[j][1], jax.Array) for j in stack):
        fl_items = [padded[j][0] for j in stack]
        fr_items = [padded[j][1] for j in stack]
        if pad_count > 0:
            empty_fl, empty_fr = _empty_padded_tile_gpu(shape=shape)
            fl_items.extend([empty_fl] * pad_count)
            fr_items.extend([empty_fr] * pad_count)
        return _stack_grid_pairs_gpu(tuple(fl_items), tuple(fr_items))
    empty = (np.full(shape, -np.inf, np.float32), np.zeros(shape, np.float32))
    stacked_floors = np.stack([np.asarray(padded[j][0]) for j in stack] + [empty[0]] * pad_count)
    stacked_free = np.stack([np.asarray(padded[j][1]) for j in stack] + [empty[1]] * pad_count)
    fl_d, fr_d = jax.device_put((stacked_floors, stacked_free))
    return fl_d, fr_d


def _batch_links(n: int, least: int, *, on_gpu: bool) -> int:
    """Padded link count for one walk/fit chunk: power-of-4 ladder (`>= 256`) on GPU to minimize XLA
    compilations, power-of-2 (`>= least`) on CPU to avoid redundant work."""
    if on_gpu:
        target = max(_GPU_MIN_LINKS, least, n)
        cap = _GPU_MIN_LINKS
        while cap < target:
            cap <<= 2
        return min(cap, _CHUNK)
    return max(least, 1 << max(n - 1, 0).bit_length())


def _step_bucket(steps: int, *, on_gpu: bool) -> int:
    """Compiled stride/tick bucket: power-of-4 ladder (`64, 256, 1024, ...`) on GPU, exact power-of-2 on CPU."""
    if not on_gpu:
        return steps
    cap = _GPU_MIN_STEPS
    while cap < steps:
        cap <<= 2
    return cap


@functools.partial(jax.jit, static_argnames=("ticks",))
def _mover_walk_stacked_flat(  # noqa: PLR0917
    flat_floors: jax.Array,
    flat_free: jax.Array,
    origins: jax.Array,
    offsets: jax.Array,
    nxs: jax.Array,
    nys: jax.Array,
    starts: jax.Array,
    ends: jax.Array,
    step: jax.Array,
    reach: jax.Array,
    most_fall: jax.Array,
    moves: jax.Array,
    require_standing: jax.Array,
    *,
    ticks: int,
) -> jax.Array:
    """`_mover_walk_links` over flat-indexed `(cells_pad, LAYERS)` buffers: link k reads its field at
    `offsets[k]` with shape `(nxs[k], nys[k])`, origin `origins[k]`, and takes `moves[k]` ticks."""

    def one(  # noqa: PLR0917
        origin: jax.Array,
        offset: jax.Array,
        nx: jax.Array,
        ny: jax.Array,
        start: jax.Array,
        end: jax.Array,
        reach_i: jax.Array,
        move_i: jax.Array,
    ) -> jax.Array:
        grid = (flat_floors, flat_free, origin, offset, nx, ny)
        stood, _ = hullfield._fits(grid, start[2], start[:2], hullfield.STANCE_HEIGHTS[0], hullfield.STEP_HEIGHT)

        def tick(here: jax.Array, idx: jax.Array) -> tuple[jax.Array, jax.Array]:
            offset_xy = end[:2] - here[:2]
            move = offset_xy * jnp.minimum(1.0, step / jnp.maximum(jnp.linalg.norm(offset_xy), 1e-6))
            target = here.at[:2].add(move)
            moved = hullfield.hull_move_substeps(grid, here, target, hullfield.STANCE_HEIGHTS[0])
            made = idx < move_i
            return jnp.where(made, moved, here), jnp.where(made, here[2] - moved[2], jnp.float32(-jnp.inf))

        there, falls = jax.lax.scan(tick, start, jnp.arange(ticks, dtype=jnp.int32), length=ticks)
        close: jax.Array = (jnp.linalg.norm((there - end)[:2]) <= reach_i) & (jnp.abs(there[2] - end[2]) < reach_i)
        return close & (falls.max() <= most_fall) & (stood | ~require_standing)

    result: jax.Array = jax.vmap(one)(origins, offsets, nxs, nys, starts, ends, reach, moves)
    return result


def _is_flat_grid(grid: tuple[Any, ...]) -> bool:
    """Return ``True`` when `grid` is a flat-indexed 6-tuple `(flat_floors, flat_free, origin, offset, nx, ny)`."""
    return len(grid) == 6


def _grid_bytes(grid: tuple[Any, ...]) -> int:
    """Byte size of a grid's `(floors, free)` cell storage for either 3D or flat-indexed grids."""
    if _is_flat_grid(grid):
        return 2 * int(grid[4]) * int(grid[5]) * hullfield.LAYERS * np.dtype(np.float32).itemsize
    floors = grid[0]
    return 2 * int(floors.shape[0]) * int(floors.shape[1]) * hullfield.LAYERS * np.dtype(np.float32).itemsize


def _pack_flat_meta(
    grids: Sequence[tuple[Any, ...]],
    counts: Sequence[int],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Build per-row `(origins, offsets, nxs, nys)` arrays for a group of flat-indexed jobs."""
    repeats = np.asarray(counts, dtype=np.intp)
    origins = np.repeat(np.stack([np.asarray(g[2], np.float32) for g in grids]), repeats, axis=0).astype(
        np.float32, copy=False
    )
    offsets = np.repeat(np.array([int(g[3]) for g in grids], np.int32), repeats)
    nxs = np.repeat(np.array([int(g[4]) for g in grids], np.int32), repeats)
    nys = np.repeat(np.array([int(g[5]) for g in grids], np.int32), repeats)
    return origins, offsets, nxs, nys


def _pad_rows(a: npt.NDArray[Any], part: slice, links: int, n: int, *, fill: int | float = 0) -> npt.NDArray[Any]:
    return np.pad(a[part], ((0, links - n),) + ((0, 0),) * (a.ndim - 1), constant_values=fill)


def _mover_passes_flat_groups(
    jobs: Sequence[
        tuple[tuple[Any, ...], npt.NDArray[np.float32], npt.NDArray[np.float32], float | npt.NDArray[np.float32]]
    ],
    reaches_list: Sequence[npt.NDArray[np.float32]],
    flat_groups: Mapping[tuple[int, int], Sequence[tuple[int, int]]],
    *,
    step_f32: np.float32,
    fall_f32: np.float32,
    require_standing: bool,
    least: int,
    on_gpu: bool,
    out: list[npt.NDArray[np.bool_]],
) -> None:
    """Execute all flat-buffer groups of `mover_passes_jobs` with pipelined launches and a single D2H sync."""
    if not flat_groups:
        return
    req_stand_b = np.bool_(require_standing)
    pending: list[tuple[jax.Array, int, npt.NDArray[np.bool_], slice]] = []
    scatter: list[tuple[Sequence[tuple[int, int]], npt.NDArray[np.bool_]]] = []
    with JAX_DEVICE_LOCK:
        for (compiled_ticks, _), members in flat_groups.items():
            flat_floors, flat_free = jobs[members[0][0]][0][0], jobs[members[0][0]][0][1]
            counts = [len(jobs[j][1]) for j, _ in members]
            origins, offsets, nxs, nys = _pack_flat_meta([jobs[j][0] for j, _ in members], counts)
            starts = np.concatenate([jobs[j][1] for j, _ in members]).astype(np.float32)
            ends = np.concatenate([jobs[j][2] for j, _ in members]).astype(np.float32)
            reaches = np.concatenate([reaches_list[j] for j, _ in members]).astype(np.float32)
            moves = np.repeat(np.array([t for _, t in members], np.int32), counts)
            passes = np.zeros(len(starts), np.bool_)
            scatter.append((members, passes))
            for begin in range(0, len(starts), _CHUNK):
                n = min(_CHUNK, len(starts) - begin)
                links = _batch_links(n, least, on_gpu=on_gpu)
                part = slice(begin, begin + n)
                put = jax.device_put(
                    (
                        _pad_rows(origins, part, links, n),
                        _pad_rows(offsets, part, links, n),
                        _pad_rows(nxs, part, links, n, fill=1),
                        _pad_rows(nys, part, links, n, fill=1),
                        _pad_rows(starts, part, links, n),
                        _pad_rows(ends, part, links, n),
                        _pad_rows(reaches, part, links, n),
                        _pad_rows(moves, part, links, n, fill=1),
                    )
                )
                result = _mover_walk_stacked_flat(
                    flat_floors,
                    flat_free,
                    *put[:6],
                    step_f32,
                    put[6],
                    fall_f32,
                    put[7],
                    req_stand_b,
                    ticks=compiled_ticks,
                )
                pending.append((result, n, passes, part))
        if pending:
            host_results = jax.device_get([item[0] for item in pending])
            for (_, n, passes, part), arr in zip(pending, host_results, strict=True):
                passes[part] = np.asarray(arr)[:n]
    for members, passes in scatter:
        at = 0
        for j, _ in members:
            out[j] = passes[at : at + len(jobs[j][1])]
            at += len(jobs[j][1])


def mover_passes_jobs(
    jobs: Sequence[
        tuple[tuple[Any, ...], npt.NDArray[np.float32], npt.NDArray[np.float32], float | npt.NDArray[np.float32]]
    ],
    *,
    step: float,
    least: int = _MIN_BATCH,
    most_fall: float = math.inf,
    min_ticks: int = 0,
    require_standing: bool = False,
) -> list[npt.NDArray[np.bool_]]:
    """`mover_passes` of each job ``(grid, starts, ends, reach)``, with flat-indexed fields walked directly in place
    and 3D fields of one padded shape and the same compiled tick bucket stacked into few device calls. When
    `require_standing` is set, each link also requires a standing hull to fit at its start."""
    out = [np.zeros(len(job[1]), np.bool_) for job in jobs]
    padded: dict[int, tuple[Any, Any, npt.NDArray[np.float32]]] = {}
    reaches_list: list[npt.NDArray[np.float32]] = []
    on_gpu = jax.default_backend() == "gpu"
    flat_groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    groups: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for j, (grid, starts, ends, reach) in enumerate(jobs):
        reaches_list.append(np.broadcast_to(np.asarray(reach, np.float32), len(starts)).copy())
        if not len(starts):
            continue
        longest = float(np.linalg.norm((ends - starts)[:, :2], axis=1).max())
        ticks = _SLACK * math.ceil(longest / step) + 2
        ticks = max(min_ticks, 1 << (ticks - 1).bit_length())
        if _is_flat_grid(grid):
            flat_groups.setdefault((_step_bucket(ticks, on_gpu=on_gpu), id(grid[0])), []).append((j, ticks))
        else:
            padded[j] = _pad_grid_for_stack(grid)
            groups.setdefault((ticks, tuple(padded[j][0].shape)), []).append(j)
    step_f32 = np.float32(step)
    fall_f32 = np.float32(most_fall)
    _mover_passes_flat_groups(
        jobs,
        reaches_list,
        flat_groups,
        step_f32=step_f32,
        fall_f32=fall_f32,
        require_standing=require_standing,
        least=least,
        on_gpu=on_gpu,
        out=out,
    )
    if require_standing and groups:
        stand_indices = [j for members in groups.values() for j in members]
        stood_3d = dict(
            zip(stand_indices, _standing_jobs([(jobs[j][0], jobs[j][1]) for j in stand_indices]), strict=True)
        )
    else:
        stood_3d = {}
    for (ticks, shape), members in sorted(groups.items()):
        size = 2 * int(np.prod(shape)) * 4
        most = 1 << max(0, (max(1, _stack_bytes() // size)).bit_length() - 1)
        for first in range(0, len(members), most):
            stack = members[first : first + most]
            which = np.concatenate([np.full(len(jobs[j][1]), k, np.int32) for k, j in enumerate(stack)])
            origins = np.concatenate([np.repeat(padded[j][2][None], len(jobs[j][1]), axis=0) for j in stack])
            starts = np.concatenate([jobs[j][1] for j in stack]).astype(np.float32)
            ends = np.concatenate([jobs[j][2] for j in stack]).astype(np.float32)
            reaches = np.concatenate([reaches_list[j] for j in stack]).astype(np.float32)
            passes = np.zeros(len(starts), np.bool_)
            with JAX_DEVICE_LOCK:
                floors, free = _stack_padded_grids(padded, stack, shape)
                for begin in range(0, len(starts), _CHUNK):
                    n = min(_CHUNK, len(starts) - begin)
                    links = max(least, 1 << max(n - 1, 0).bit_length())
                    part = slice(begin, begin + n)
                    put = jax.device_put(
                        (
                            _pad_rows(origins, part, links, n),
                            _pad_rows(which, part, links, n),
                            _pad_rows(starts, part, links, n),
                            _pad_rows(ends, part, links, n),
                            _pad_rows(reaches, part, links, n),
                        )
                    )
                    result = _mover_walk_stacked(floors, free, *put[:4], step_f32, put[4], fall_f32, ticks=ticks)
                    passes[part] = np.asarray(result)[:n]
            at = 0
            for j in stack:
                res = passes[at : at + len(jobs[j][1])]
                out[j] = res & stood_3d[j] if require_standing else res
                at += len(jobs[j][1])
    return out


def _bucketed(grid: tuple[Any, ...]) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The field `grid` with its sides padded up to a multiple of `_GRID_BUCKET` cells. Padding cells hold no
    floor, which a hull cannot stand on, as it cannot beyond the field's edge. A field that was padded here before
    is given back as it is."""
    if isinstance(grid[0], jax.Array) and not any(side % _GRID_BUCKET for side in grid[0].shape[:2]):
        return cast(tuple[jax.Array, jax.Array, jax.Array], grid[:3])
    floors, free, origin = (np.asarray(g) for g in grid)
    nx, ny = floors.shape[:2]
    pad = ((0, -nx % _GRID_BUCKET), (0, -ny % _GRID_BUCKET), (0, 0))
    with JAX_DEVICE_LOCK:
        moved: tuple[jax.Array, jax.Array, jax.Array] = jax.device_put(
            (np.pad(floors, pad, constant_values=-np.inf), np.pad(free, pad), origin)
        )
    return moved


def _walked(
    grid: tuple[Any, ...], starts: npt.NDArray[np.float32], ends: npt.NDArray[np.float32], strides: int
) -> npt.NDArray[np.bool_]:
    """Whether a standing hull passes each link from `starts` to `ends` on the field `grid`, walking exactly
    `strides` moves. The walk compiles for `strides` rounded up to a power of two and makes only `strides` of
    those moves, so the result is that of a walk of `strides` moves."""
    compiled = 1 << (strides - 1).bit_length()
    moves = np.int32(strides)
    passes = np.zeros(len(starts), np.bool_)
    with JAX_DEVICE_LOCK:
        floors, free, origin = _bucketed(grid)
        for first in range(0, len(starts), _CHUNK):
            count = min(_CHUNK, len(starts) - first)
            # Batches are padded to a power of two, so the walk compiles for few sizes.
            size = max(_MIN_BATCH, 1 << max(count - 1, 0).bit_length())
            pad = ((0, size - count), (0, 0))
            part = slice(first, first + count)
            here, there = jax.device_put((np.pad(starts[part], pad), np.pad(ends[part], pad)))
            out = _walk_links(floors, free, origin, here, there, moves, strides=compiled)
            passes[first : first + count] = np.asarray(out)[:count]
    return passes


@functools.partial(jax.jit, static_argnames="strides")
def _walk_stacked(  # noqa: PLR0917
    floors: jax.Array,
    free: jax.Array,
    origins: jax.Array,
    fields: jax.Array,
    starts: jax.Array,
    ends: jax.Array,
    *,
    strides: int,
) -> jax.Array:
    """`_walk_links` of links on several fields of one shape stacked field first: link k is walked on field
    `fields[k]`, whose origin is `origins[k]`. The fields are read in place (`hullfield._fits`)."""

    def one(origin: jax.Array, field: jax.Array, start: jax.Array, end: jax.Array) -> jax.Array:
        grid = (floors, free, origin, field)
        return hullfield.link_passable(grid, start, end, hullfield.STANCE_HEIGHTS[0], strides)

    result: jax.Array = jax.vmap(one)(origins, fields, starts, ends)
    return result


def _stack_bytes() -> int:
    """The field data (bytes) one stacked walk call may hold: little on the CPU, where a call per field costs
    nothing more and a worker's memory is budgeted, and more on an accelerator, where each call has a fixed cost
    and the batch must still fit beside a training run."""
    return _STACK_BYTES_CPU if jax.default_backend() == "cpu" else _STACK_BYTES_DEVICE


def _fill_hits() -> int:
    """The most hits whose fields are filled in one batch (`_fields`): one field at a time on the CPU, where a
    call per field costs nothing more and a worker's memory is budgeted, and many on an accelerator."""
    return 0 if jax.default_backend() == "cpu" else _FILL_HITS_DEVICE


def _fields(parts: Sequence[hullfield.FieldHits]) -> list[hullfield.HullField]:
    """The field of each of `parts`, filled in batches of up to `_fill_hits` hits."""
    out: list[hullfield.HullField] = []
    first, count = 0, 0
    for k, part in enumerate(parts):
        count += len(part.rays)
        if count >= _fill_hits() or k == len(parts) - 1:
            out += hullfield.fields_from_hits(parts[first : k + 1])
            first, count = k + 1, 0
    return out


@functools.partial(jax.jit, static_argnames="strides")
def _walk_stacked_flat(  # noqa: PLR0917
    flat_floors: jax.Array,
    flat_free: jax.Array,
    origins: jax.Array,
    offsets: jax.Array,
    nxs: jax.Array,
    nys: jax.Array,
    starts: jax.Array,
    ends: jax.Array,
    moves: jax.Array,
    *,
    strides: int,
) -> jax.Array:
    """`_walk_links` over flat-indexed `(cells_pad, LAYERS)` buffers: link k reads its field at `offsets[k]`
    with shape `(nxs[k], nys[k])`, origin `origins[k]`, and makes `moves[k]` moves inside `strides`."""

    def one(  # noqa: PLR0917
        origin: jax.Array,
        offset: jax.Array,
        nx: jax.Array,
        ny: jax.Array,
        start: jax.Array,
        end: jax.Array,
        move: jax.Array,
    ) -> jax.Array:
        grid = (flat_floors, flat_free, origin, offset, nx, ny)
        return hullfield.link_passable(grid, start, end, hullfield.STANCE_HEIGHTS[0], strides, moves=move)

    result: jax.Array = jax.vmap(one)(origins, offsets, nxs, nys, starts, ends, moves)
    return result


def _walk_flat_groups(
    jobs: Sequence[tuple[tuple[Any, ...], npt.NDArray[np.float32], npt.NDArray[np.float32], int]],
    flat_groups: Mapping[tuple[int, int], Sequence[int]],
    *,
    on_gpu: bool,
    out: list[npt.NDArray[np.bool_]],
) -> None:
    """Execute all flat-buffer groups of `_walk_jobs` with pipelined launches and a single D2H sync."""
    if not flat_groups:
        return
    pending: list[tuple[jax.Array, int, npt.NDArray[np.bool_], slice]] = []
    scatter: list[tuple[Sequence[int], npt.NDArray[np.bool_]]] = []
    with JAX_DEVICE_LOCK:
        for (compiled_strides, _), members in flat_groups.items():
            flat_floors, flat_free = jobs[members[0]][0][0], jobs[members[0]][0][1]
            counts = [len(jobs[j][1]) for j in members]
            origins, offsets, nxs, nys = _pack_flat_meta([jobs[j][0] for j in members], counts)
            starts = np.concatenate([jobs[j][1] for j in members]).astype(np.float32)
            ends = np.concatenate([jobs[j][2] for j in members]).astype(np.float32)
            moves = np.concatenate([np.full(c, jobs[j][3], np.int32) for j, c in zip(members, counts, strict=True)])
            passes = np.zeros(len(starts), np.bool_)
            scatter.append((members, passes))
            for begin in range(0, len(starts), _CHUNK):
                n = min(_CHUNK, len(starts) - begin)
                links = _batch_links(n, _MIN_BATCH, on_gpu=on_gpu)
                part = slice(begin, begin + n)
                put = jax.device_put(
                    (
                        _pad_rows(origins, part, links, n),
                        _pad_rows(offsets, part, links, n),
                        _pad_rows(nxs, part, links, n, fill=1),
                        _pad_rows(nys, part, links, n, fill=1),
                        _pad_rows(starts, part, links, n),
                        _pad_rows(ends, part, links, n),
                        _pad_rows(moves, part, links, n, fill=1),
                    )
                )
                result = _walk_stacked_flat(flat_floors, flat_free, *put, strides=compiled_strides)
                pending.append((result, n, passes, part))
        if pending:
            host_results = jax.device_get([item[0] for item in pending])
            for (_, n, passes, part), arr in zip(pending, host_results, strict=True):
                passes[part] = np.asarray(arr)[:n]
    for members, passes in scatter:
        at = 0
        for j in members:
            out[j] = passes[at : at + len(jobs[j][1])]
            at += len(jobs[j][1])


def _walk_jobs(
    jobs: Sequence[tuple[tuple[Any, ...], npt.NDArray[np.float32], npt.NDArray[np.float32], int]],
) -> list[npt.NDArray[np.bool_]]:
    """`_walked` of each job (field, starts, ends, strides), walking flat-indexed fields directly in place and
    stacking 3D fields of one padded shape and the same strides into few device calls."""
    out = [np.zeros(len(job[1]), np.bool_) for job in jobs]
    padded: dict[int, tuple[Any, Any, npt.NDArray[np.float32]]] = {}
    on_gpu = jax.default_backend() == "gpu"
    flat_groups: dict[tuple[int, int], list[int]] = {}
    groups: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for j, (grid, starts, _, strides) in enumerate(jobs):
        if not len(starts):
            continue
        if _is_flat_grid(grid):
            flat_groups.setdefault((_step_bucket(strides, on_gpu=on_gpu), id(grid[0])), []).append(j)
        else:
            padded[j] = _pad_grid_for_stack(grid)
            groups.setdefault((strides, tuple(padded[j][0].shape)), []).append(j)
    _walk_flat_groups(jobs, flat_groups, on_gpu=on_gpu, out=out)
    for (strides, shape), members in sorted(groups.items()):
        size = 2 * int(np.prod(shape)) * 4
        # Whole stacks of a power of two fields, so the call compiles for few shapes.
        most = 1 << max(0, (max(1, _stack_bytes() // size)).bit_length() - 1)
        for first in range(0, len(members), most):
            stack = members[first : first + most]
            which = np.concatenate([np.full(len(jobs[j][1]), k, np.int32) for k, j in enumerate(stack)])
            origins = np.concatenate([np.repeat(padded[j][2][None], len(jobs[j][1]), axis=0) for j in stack])
            starts = np.concatenate([jobs[j][1] for j in stack]).astype(np.float32)
            ends = np.concatenate([jobs[j][2] for j in stack]).astype(np.float32)
            passes = np.zeros(len(starts), np.bool_)
            with JAX_DEVICE_LOCK:
                floors, free = _stack_padded_grids(padded, stack, shape)
                for begin in range(0, len(starts), _CHUNK):
                    n = min(_CHUNK, len(starts) - begin)
                    links = max(_MIN_BATCH, 1 << max(n - 1, 0).bit_length())
                    part = slice(begin, begin + n)
                    # One transfer for the four arrays of a call.
                    put = jax.device_put(
                        (
                            _pad_rows(origins, part, links, n),
                            _pad_rows(which, part, links, n),
                            _pad_rows(starts, part, links, n),
                            _pad_rows(ends, part, links, n),
                        )
                    )
                    result = _walk_stacked(floors, free, *put, strides=strides)
                    passes[part] = np.asarray(result)[:n]
            at = 0
            for j in stack:
                out[j] = passes[at : at + len(jobs[j][1])]
                at += len(jobs[j][1])
    return out


@jax.jit
def _fit_at(floors: jax.Array, free: jax.Array, origin: jax.Array, feet: jax.Array) -> jax.Array:
    def one(foot: jax.Array) -> jax.Array:
        fits, _ = hullfield._fits(
            (floors, free, origin), foot[2], foot[:2], hullfield.STANCE_HEIGHTS[0], hullfield.STEP_HEIGHT
        )
        return jnp.asarray(fits)

    out: jax.Array = jax.vmap(one)(feet)
    return out


def _standing(grid: tuple[Any, ...], feet: npt.NDArray[np.float32]) -> npt.NDArray[np.bool_]:
    """Whether a standing hull fits with its feet at each of `feet` on the field `grid`."""
    size = max(_MIN_BATCH, 1 << max(len(feet) - 1, 0).bit_length())
    padded = np.pad(feet, ((0, size - len(feet)), (0, 0)))
    with JAX_DEVICE_LOCK:
        floors, free, origin = _bucketed(grid)
        return np.asarray(_fit_at(floors, free, origin, jax.device_put(padded)))[: len(feet)]


@jax.jit
def _fit_stacked(
    floors: jax.Array, free: jax.Array, origins: jax.Array, fields: jax.Array, feet: jax.Array
) -> jax.Array:
    """`_fit_at` of feet on several fields of one shape stacked field first: foot k is on field `fields[k]`."""

    def one(origin: jax.Array, field: jax.Array, foot: jax.Array) -> jax.Array:
        fits, _ = hullfield._fits(
            (floors, free, origin, field),
            foot[2],
            foot[:2],
            hullfield.STANCE_HEIGHTS[0],
            hullfield.STEP_HEIGHT,
        )
        return jnp.asarray(fits)

    out: jax.Array = jax.vmap(one)(origins, fields, feet)
    return out


@jax.jit
def _fit_stacked_flat(  # noqa: PLR0917
    flat_floors: jax.Array,
    flat_free: jax.Array,
    origins: jax.Array,
    offsets: jax.Array,
    nxs: jax.Array,
    nys: jax.Array,
    feet: jax.Array,
) -> jax.Array:
    """`_fit_at` over flat-indexed `(cells_pad, LAYERS)` buffers: foot k reads its field at `offsets[k]`."""

    def one(origin: jax.Array, offset: jax.Array, nx: jax.Array, ny: jax.Array, foot: jax.Array) -> jax.Array:
        fits, _ = hullfield._fits(
            (flat_floors, flat_free, origin, offset, nx, ny),
            foot[2],
            foot[:2],
            hullfield.STANCE_HEIGHTS[0],
            hullfield.STEP_HEIGHT,
        )
        return jnp.asarray(fits)

    out: jax.Array = jax.vmap(one)(origins, offsets, nxs, nys, feet)
    return out


def _standing_flat_groups(
    jobs: Sequence[tuple[tuple[Any, ...], npt.NDArray[np.float32]]],
    flat_groups: Mapping[int, Sequence[int]],
    *,
    on_gpu: bool,
    out: list[npt.NDArray[np.bool_]],
) -> None:
    """Execute all flat-buffer groups of `_standing_jobs` with pipelined launches and a single D2H sync."""
    if not flat_groups:
        return
    pending: list[tuple[jax.Array, int, npt.NDArray[np.bool_], slice]] = []
    scatter: list[tuple[Sequence[int], npt.NDArray[np.bool_]]] = []
    with JAX_DEVICE_LOCK:
        for members in flat_groups.values():
            flat_floors, flat_free = jobs[members[0]][0][0], jobs[members[0]][0][1]
            counts = [len(jobs[j][1]) for j in members]
            origins, offsets, nxs, nys = _pack_flat_meta([jobs[j][0] for j in members], counts)
            feet = np.concatenate([jobs[j][1] for j in members]).astype(np.float32)
            fits = np.zeros(len(feet), np.bool_)
            scatter.append((members, fits))
            for begin in range(0, len(feet), _CHUNK):
                n = min(_CHUNK, len(feet) - begin)
                links = _batch_links(n, _MIN_BATCH, on_gpu=on_gpu)
                part = slice(begin, begin + n)
                put = jax.device_put(
                    (
                        _pad_rows(origins, part, links, n),
                        _pad_rows(offsets, part, links, n),
                        _pad_rows(nxs, part, links, n, fill=1),
                        _pad_rows(nys, part, links, n, fill=1),
                        _pad_rows(feet, part, links, n),
                    )
                )
                pending.append((_fit_stacked_flat(flat_floors, flat_free, *put), n, fits, part))
        if pending:
            host_results = jax.device_get([item[0] for item in pending])
            for (_, n, fits, part), arr in zip(pending, host_results, strict=True):
                fits[part] = np.asarray(arr)[:n]
    for members, fits in scatter:
        at = 0
        for j in members:
            out[j] = fits[at : at + len(jobs[j][1])]
            at += len(jobs[j][1])


def _standing_jobs(jobs: Sequence[tuple[tuple[Any, ...], npt.NDArray[np.float32]]]) -> list[npt.NDArray[np.bool_]]:
    """`_standing` of each job (field, feet), evaluating flat-indexed fields directly in place and stacking 3D
    fields of one padded shape into few device calls."""
    out = [np.zeros(len(feet), np.bool_) for _, feet in jobs]
    padded: dict[int, tuple[Any, Any, npt.NDArray[np.float32]]] = {}
    on_gpu = jax.default_backend() == "gpu"
    flat_groups: dict[int, list[int]] = {}
    groups: dict[tuple[int, ...], list[int]] = {}
    for j, (grid, feet) in enumerate(jobs):
        if not len(feet):
            continue
        if _is_flat_grid(grid):
            flat_groups.setdefault(id(grid[0]), []).append(j)
        else:
            padded[j] = _pad_grid_for_stack(grid)
            groups.setdefault(tuple(padded[j][0].shape), []).append(j)
    _standing_flat_groups(jobs, flat_groups, on_gpu=on_gpu, out=out)
    for shape, members in sorted(groups.items()):
        size = 2 * int(np.prod(shape)) * 4
        most = 1 << max(0, (max(1, _stack_bytes() // size)).bit_length() - 1)
        for first in range(0, len(members), most):
            stack = members[first : first + most]
            which = np.concatenate([np.full(len(jobs[j][1]), k, np.int32) for k, j in enumerate(stack)])
            origins = np.concatenate([np.repeat(padded[j][2][None], len(jobs[j][1]), axis=0) for j in stack])
            feet = np.concatenate([jobs[j][1] for j in stack]).astype(np.float32)
            fits = np.zeros(len(feet), np.bool_)
            with JAX_DEVICE_LOCK:
                floors, free = _stack_padded_grids(padded, stack, shape)
                for begin in range(0, len(feet), _CHUNK):
                    n = min(_CHUNK, len(feet) - begin)
                    links = max(_MIN_BATCH, 1 << max(n - 1, 0).bit_length())
                    part = slice(begin, begin + n)
                    put = jax.device_put(
                        (
                            _pad_rows(origins, part, links, n),
                            _pad_rows(which, part, links, n),
                            _pad_rows(feet, part, links, n),
                        )
                    )
                    fits[part] = np.asarray(_fit_stacked(floors, free, *put))[:n]
            at = 0
            for j in stack:
                out[j] = fits[at : at + len(jobs[j][1])]
                at += len(jobs[j][1])
    return out


def _strides(starts: npt.NDArray[np.float32], ends: npt.NDArray[np.float32]) -> int:
    longest = float(np.linalg.norm((ends - starts)[:, :2], axis=1).max()) if len(starts) else 0.0
    # A walk that slides along a wall or takes part of a stride covers less than a stride per move, so the
    # straight-line count is not enough; a walk that has arrived stays put, so spare strides change nothing.
    return _SLACK * math.ceil(longest / hullfield.STRIDE) + 2


# Where a bot may begin a leg: it turns to its next waypoint once it is within `MOVER_REACH` of the last, so
# it starts from anywhere inside the area, not from its centre. A leg is checked from the points this share of
# the way from the centre to each corner of the area's rectangle.
START_SHARE: Final = 0.8
# The reach (units) and the tick length (seconds) the bot's mover is walked with: `level0env.REACH_RADIUS` and
# the default tick of `Level0Config`.
MOVER_REACH: Final = 64.0
MOVER_DT: Final = 0.1


def _offcentre_starts(
    centers: npt.NDArray[np.float32], bounds: npt.NDArray[np.float32], index: npt.NDArray[np.int64]
) -> list[npt.NDArray[np.float32]]:
    """For each corner of the rectangle of each link's first area, the point `START_SHARE` of the way there from
    the centre (at the centre's height)."""
    first = index[:, 0]
    half = np.stack([bounds[first, 2] - bounds[first, 0], bounds[first, 3] - bounds[first, 1]], axis=1) / 2
    out = []
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            start = centers[first].copy()
            start[:, :2] += START_SHARE * half * np.array([sx, sy], np.float32)
            out.append(start)
    return out


def passable_links(
    grid: tuple[Any, ...],
    centers: npt.NDArray[np.float32],
    pairs: Sequence[tuple[int, int]],
    bounds: npt.NDArray[np.float32] | None = None,
) -> npt.NDArray[np.bool_]:
    """For each link (`pairs`: indices into `centers`, feet positions), whether a route may take it on the
    field `grid` (floors, free heights, origin): a standing hull passes it and it lies inside a strongly
    connected part of the passed links. With `bounds` (the areas' rectangles, N x 4), the step mover must also
    walk the link to within `MOVER_REACH` of the far centre from each place a hull stands that is `START_SHARE`
    of the way from the near centre to a corner of its rectangle: a bot starts a leg where it turned from the
    last waypoint, not at the centre, and a wall off the centre-to-centre line can stop it."""
    if not pairs:
        return np.zeros(0, np.bool_)
    index = np.asarray(pairs, np.int64)
    starts, ends = centers[index[:, 0]], centers[index[:, 1]]
    passes = _walked(grid, starts, ends, _strides(starts, ends))
    if bounds is not None:
        for start in _offcentre_starts(centers, bounds, index):
            moved = mover_passes(grid, start, ends, step=RUN_SPEED * MOVER_DT, reach=MOVER_REACH)
            passes &= moved | ~_standing(grid, start)
    graph: nx.DiGraph[int] = nx.DiGraph()
    graph.add_edges_from((int(a), int(b)) for (a, b), good in zip(index, passes, strict=True) if good)
    # A walk that enters a part of the graph it cannot leave stops there: keep only the links inside a part
    # where every area leads back to every other (a strongly connected component of more than one area).
    part_of = {area: k for k, areas in enumerate(nx.strongly_connected_components(graph)) for area in areas}
    return np.array(
        [bool(good) and part_of[int(a)] == part_of[int(b)] for (a, b), good in zip(index, passes, strict=True)],
        np.bool_,
    )


def hull_links_path(folder: Path, map_name: str) -> Path:
    """The file in `folder` that keeps the links of `map_name` the hull cannot pass."""
    if not map_name or Path(map_name).name != map_name or map_name in {".", ".."}:
        raise SimMapError(f"map name {map_name!r} cannot name a file")
    return folder / f"{map_name}{_SUFFIX}"


def _stamp(sim: SimMap, mesh: CollisionMesh) -> dict[str, object]:
    edges = hashlib.sha256()
    for area in sim.areas:
        edges.update(repr((area.id, [float(x) for x in area.center])).encode())
    for e in sim.edges:
        edges.update(repr((e.source, e.target)).encode())
    faces = hashlib.sha256()
    faces.update(np.ascontiguousarray(mesh.vertices, dtype="<f8").tobytes())
    faces.update(np.ascontiguousarray(mesh.faces, dtype="<i8").tobytes())
    faces.update(np.ascontiguousarray(mesh.sheet_faces, dtype=np.bool_).tobytes())
    faces.update(np.ascontiguousarray(mesh.no_floor_faces, dtype=np.bool_).tobytes())
    return {
        "schema": SCHEMA_NAME,
        "version": SCHEMA_VERSION,
        "map": sim.map_name,
        "nav_sha256": sim.nav_sha256,
        "edges_sha256": edges.hexdigest(),
        "mesh_sha256": faces.hexdigest(),
    }


# Shifts of the field grid (units) a failed link is walked on again.
_GRID_SHIFTS: Final = ((0.0, hullfield.CELL / 2), (hullfield.CELL / 2, 0.0), (hullfield.CELL / 2, hullfield.CELL / 2))
# Where along the border two areas share a link is tried, as fractions of the shared stretch.
_PORTAL_FRACTIONS: Final = (0.5, 0.2, 0.8)


def _fit_plane(corners: npt.NDArray[np.float64]) -> tuple[float, float, float, float, float]:
    """Fit ``z = mz + a * (x - mx) + b * (y - my)`` to ``corners`` (N x 3) via closed-form 2x2 normal
    equations, falling back to `np.linalg.lstsq` for degenerate or rank-deficient corner sets."""
    x = corners[:, 0]
    y = corners[:, 1]
    z = corners[:, 2]
    mx = float(x.mean())
    my = float(y.mean())
    mz = float(z.mean())
    dx = x - mx
    dy = y - my
    dz = z - mz
    sxx = float(np.dot(dx, dx))
    sxy = float(np.dot(dx, dy))
    syy = float(np.dot(dy, dy))
    det = sxx * syy - sxy * sxy
    trace = sxx + syy
    if trace > 0.0 and det > 1e-12 * trace * trace:
        sxz = float(np.dot(dx, dz))
        syz = float(np.dot(dy, dz))
        a = (syy * sxz - sxy * syz) / det
        b = (sxx * syz - sxy * sxz) / det
        return a, b, mx, my, mz
    design = np.column_stack([x, y, np.ones(len(corners))])
    coef, *_ = np.linalg.lstsq(design, z, rcond=None)
    return float(coef[0]), float(coef[1]), 0.0, 0.0, float(coef[2])


def _plane_height(corners: npt.NDArray[np.float64], x: float, y: float) -> float:
    """The height at (x, y) of the plane that fits the four `corners` of an area (their mean when the area is
    too thin to fit one)."""
    a, b, mx, my, mz = _fit_plane(corners)
    height = mz + a * (x - mx) + b * (y - my)
    return height if math.isfinite(height) else float(corners[:, 2].mean())


def _portals(source: SimArea, target: SimArea) -> list[tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]]:
    """Feet positions on the border between two areas, each as (on the source's floor, on the target's floor).
    The straight line between two centres may cross a pillar or a wall end the areas' boxes overlap, while a
    player walks round it through the border. Empty when the areas share no stretch of border."""
    a = np.asarray(source.corners, np.float64)
    b = np.asarray(target.corners, np.float64)
    lo_a, hi_a, lo_b, hi_b = a[:, :2].min(0), a[:, :2].max(0), b[:, :2].min(0), b[:, :2].max(0)
    # The axis the areas are apart along; the other axis holds the shared stretch.
    gap = np.maximum(lo_b - hi_a, lo_a - hi_b)
    axis = int(np.argmax(gap))
    other = 1 - axis
    start, stop = max(lo_a[other], lo_b[other]), min(hi_a[other], hi_b[other])
    if gap[axis] > TILE_LINK_GAP or stop <= start:
        return []
    pa = _fit_plane(a)
    pb = _fit_plane(b)
    mean_za = float(a[:, 2].mean())
    mean_zb = float(b[:, 2].mean())
    # Stand just inside each area, at the border between them.
    border_coord = (hi_a[axis] + lo_b[axis]) / 2 if lo_b[axis] >= hi_a[axis] else (lo_a[axis] + hi_b[axis]) / 2
    out = []
    for fraction in _PORTAL_FRACTIONS:
        point = np.empty(2)
        point[other] = start + (stop - start) * fraction
        point[axis] = border_coord
        px, py = float(point[0]), float(point[1])
        ha = pa[4] + pa[0] * (px - pa[2]) + pa[1] * (py - pa[3])
        hb = pb[4] + pb[0] * (px - pb[2]) + pb[1] * (py - pb[3])
        here = np.array([px, py, ha if math.isfinite(ha) else mean_za], np.float32)
        there = np.array([px, py, hb if math.isfinite(hb) else mean_zb], np.float32)
        out.append((here, there))
    return out


_DEFAULT_PORTALS: Final = _portals


@dataclass(frozen=True)
class _Tile:
    """The links (indices) walked from one tile, their strides, how far the field reaches past the tile, and
    the field."""

    members: list[int]
    strides: int
    reach: float
    grid: tuple[Any, ...]


def _box_key(box: npt.NDArray[np.float64]) -> tuple[float, float, float, float]:
    return (float(box[0]), float(box[1]), float(box[2]), float(box[3]))


def _fields_for_requests(
    triangles: hullfield.MeshTriangles,
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    cell: float = hullfield.CELL,
) -> list[hullfield.HullField]:
    """Build a `HullField` for each `(box, z_span)` in small batches so `FieldHits` never accumulate across all
    requests."""
    if not requests:
        return []
    batch_size = _GPU_FIELD_BATCH if jax.default_backend() == "gpu" else max(1, hullfield._tile_field_workers())
    out: list[hullfield.HullField] = []
    for start in range(0, len(requests), batch_size):
        parts = hullfield.field_hits_many(triangles, requests[start : start + batch_size], cell)
        out.extend(hullfield.fields_from_hits(parts))
        del parts
    if len(requests) > batch_size:
        gc.collect()
        trim_heap()
    return out


def _batch_requests_by_cells(
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    cell: float = hullfield.CELL,
    *,
    max_cells: int = _GPU_BATCH_MAX_CELLS,
    max_boxes: int = _GPU_BATCH_MAX_BOXES,
) -> list[list[tuple[npt.NDArray[np.float64], tuple[float, float]]]]:
    """Group `(box, z_span)` requests into order-preserving batches bounded by `max_cells` total grid cells and
    `max_boxes` requests (always allowing at least one request per batch when a single box exceeds `max_cells`)."""
    batches: list[list[tuple[npt.NDArray[np.float64], tuple[float, float]]]] = []
    current: list[tuple[npt.NDArray[np.float64], tuple[float, float]]] = []
    cells = 0
    for req in requests:
        _, nx, ny = hullfield._grid(req[0], cell)
        req_cells = nx * ny
        if current and (cells + req_cells > max_cells or len(current) >= max_boxes):
            batches.append(current)
            current = []
            cells = 0
        current.append(req)
        cells += req_cells
    if current:
        batches.append(current)
    return batches


def _grids_for_requests(
    triangles: hullfield.MeshTriangles,
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    cell: float = hullfield.CELL,
) -> list[tuple[Any, ...]]:
    """Build grid tuples for each `(box, z_span)`, deduplicating exact requests and keeping flat-indexed buffers
    device-resident on GPU."""
    if not requests:
        return []
    unique_requests: list[tuple[npt.NDArray[np.float64], tuple[float, float]]] = []
    key_to_idx: dict[tuple[tuple[float, float, float, float], float, float], int] = {}
    remap: list[int] = []
    for box, span in requests:
        req_key = (_box_key(box), float(span[0]), float(span[1]))
        idx = key_to_idx.get(req_key)
        if idx is None:
            idx = len(unique_requests)
            key_to_idx[req_key] = idx
            unique_requests.append((box, span))
        remap.append(idx)
    on_gpu = jax.default_backend() == "gpu"
    use_vram = on_gpu and hullfield.gpu_hullfield_available()
    if on_gpu:
        batches = _batch_requests_by_cells(unique_requests, cell)
    else:
        batch_size = max(1, hullfield._tile_field_workers())
        batches = [
            list(unique_requests[start : start + batch_size]) for start in range(0, len(unique_requests), batch_size)
        ]
    unique_out: list[tuple[Any, ...]] = []
    for batch in batches:
        parts = (
            hullfield.field_hits_many(triangles, batch, cell, device_resident=True)
            if use_vram
            else hullfield.field_hits_many(triangles, batch, cell)
        )
        unique_out.extend(hullfield.device_grids_from_hits(parts, flat=on_gpu, pad_bucket=_GRID_BUCKET))
        del parts
    if not on_gpu and len(batches) > 1:
        gc.collect()
        trim_heap()
    return [unique_out[i] for i in remap]


def _portals_from_cached(
    source: SimArea,
    target: SimArea,
    cache: dict[
        int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], tuple[float, float, float, float, float], float]
    ],
) -> npt.NDArray[np.float32] | None:
    """`_portals(source, target)` packed as `(len(_PORTAL_FRACTIONS), 2, 3)` float32, caching per-area bounds and
    plane fits across links that share an area."""

    def info(
        area: SimArea,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], tuple[float, float, float, float, float], float]:
        cached = cache.get(area.id)
        if cached is not None:
            return cached
        corners = np.asarray(area.corners, np.float64)
        res = (corners[:, :2].min(0), corners[:, :2].max(0), _fit_plane(corners), float(corners[:, 2].mean()))
        cache[area.id] = res
        return res

    lo_a, hi_a, pa, mean_za = info(source)
    lo_b, hi_b, pb, mean_zb = info(target)
    gap = np.maximum(lo_b - hi_a, lo_a - hi_b)
    axis = int(np.argmax(gap))
    other = 1 - axis
    start, stop = max(float(lo_a[other]), float(lo_b[other])), min(float(hi_a[other]), float(hi_b[other]))
    if float(gap[axis]) > TILE_LINK_GAP or stop <= start:
        return None
    border_coord = (
        float(hi_a[axis] + lo_b[axis]) / 2 if lo_b[axis] >= hi_a[axis] else float(lo_a[axis] + hi_b[axis]) / 2
    )
    out = np.empty((len(_PORTAL_FRACTIONS), 2, 3), np.float32)
    for f_idx, fraction in enumerate(_PORTAL_FRACTIONS):
        px = border_coord if axis == 0 else start + (stop - start) * fraction
        py = border_coord if axis == 1 else start + (stop - start) * fraction
        ha = pa[4] + pa[0] * (px - pa[2]) + pa[1] * (py - pa[3])
        hb = pb[4] + pb[0] * (px - pb[2]) + pb[1] * (py - pb[3])
        out[f_idx, 0] = (px, py, ha if math.isfinite(ha) else mean_za)
        out[f_idx, 1] = (px, py, hb if math.isfinite(hb) else mean_zb)
    return out


def _collect_portals(
    failed: Sequence[Sequence[int]],
    sources: Sequence[SimArea],
    targets: Sequence[SimArea],
) -> dict[int, npt.NDArray[np.float32]]:
    """Compute packed portal endpoints for each distinct link in `failed`, caching per-area plane fits."""
    use_cached = globals().get("_portals") is _DEFAULT_PORTALS
    area_cache: dict[
        int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], tuple[float, float, float, float, float], float]
    ] = {}
    portals_by_link: dict[int, npt.NDArray[np.float32]] = {}
    for missed in failed:
        for k in missed:
            if k in portals_by_link:
                continue
            if use_cached:
                p = _portals_from_cached(sources[k], targets[k], area_cache)
                if p is not None:
                    portals_by_link[k] = p
            elif raw := _portals(sources[k], targets[k]):
                portals_by_link[k] = np.asarray(raw, np.float32)
    return portals_by_link


@functools.partial(jax.jit, static_argnames="strides")
def _walk_portals_stacked_flat(  # noqa: PLR0917
    flat_floors: jax.Array,
    flat_free: jax.Array,
    origins: jax.Array,
    offsets: jax.Array,
    nxs: jax.Array,
    nys: jax.Array,
    starts: jax.Array,
    ends: jax.Array,
    portals: jax.Array,
    moves: jax.Array,
    *,
    strides: int,
) -> jax.Array:
    """Fused standing check + all-portal-fraction walk over flat-indexed `(cells_pad, LAYERS)` buffers: checks
    standing at `starts[k]` once and walks every portal fraction `(starts[k] -> portals[k, f, 0],
    portals[k, f, 1] -> ends[k])` on device, returning one boolean per link."""

    def one(  # noqa: PLR0917
        origin: jax.Array,
        offset: jax.Array,
        nx: jax.Array,
        ny: jax.Array,
        start: jax.Array,
        end: jax.Array,
        link_portals: jax.Array,
        move: jax.Array,
    ) -> jax.Array:
        grid = (flat_floors, flat_free, origin, offset, nx, ny)
        stood, _ = hullfield._fits(grid, start[2], start[:2], hullfield.STANCE_HEIGHTS[0], hullfield.STEP_HEIGHT)
        first_ok = jax.vmap(
            lambda pt: hullfield.link_passable(grid, start, pt, hullfield.STANCE_HEIGHTS[0], strides, moves=move)
        )(link_portals[:, 0])
        second_ok = jax.vmap(
            lambda pt: hullfield.link_passable(grid, pt, end, hullfield.STANCE_HEIGHTS[0], strides, moves=move)
        )(link_portals[:, 1])
        return jnp.any((first_ok | ~stood) & second_ok)

    result: jax.Array = jax.vmap(one)(origins, offsets, nxs, nys, starts, ends, portals, moves)
    return result


def _walk_portals_flat_groups(
    active: Sequence[tuple[_Tile, list[int]]],
    portals_by_link: Mapping[int, npt.NDArray[np.float32]],
    *,
    starts: npt.NDArray[np.float32],
    ends: npt.NDArray[np.float32],
    passes: npt.NDArray[np.bool_],
) -> None:
    """Execute fused standing + all-fraction portal walks across flat-indexed tiles with a single D2H sync."""
    on_gpu = jax.default_backend() == "gpu"
    flat_groups: dict[tuple[int, int], list[tuple[_Tile, list[int]]]] = {}
    for tile, ids in active:
        flat_groups.setdefault((_step_bucket(tile.strides, on_gpu=on_gpu), id(tile.grid[0])), []).append((tile, ids))
    pending: list[tuple[jax.Array, int, list[int], slice]] = []
    with JAX_DEVICE_LOCK:
        for (compiled_strides, _), members in flat_groups.items():
            flat_floors, flat_free = members[0][0].grid[0], members[0][0].grid[1]
            counts = [len(ids) for _, ids in members]
            origins, offsets, nxs, nys = _pack_flat_meta([tile.grid for tile, _ in members], counts)
            all_ids = [k for _, ids in members for k in ids]
            link_starts = starts[all_ids].astype(np.float32)
            link_ends = ends[all_ids].astype(np.float32)
            link_portals = np.stack([portals_by_link[k] for k in all_ids]).astype(np.float32)
            moves = np.repeat(np.array([tile.strides for tile, _ in members], np.int32), counts)
            for begin in range(0, len(all_ids), _CHUNK):
                n = min(_CHUNK, len(all_ids) - begin)
                links = _batch_links(n, _MIN_BATCH, on_gpu=on_gpu)
                part = slice(begin, begin + n)
                put = jax.device_put(
                    (
                        _pad_rows(origins, part, links, n),
                        _pad_rows(offsets, part, links, n),
                        _pad_rows(nxs, part, links, n, fill=1),
                        _pad_rows(nys, part, links, n, fill=1),
                        _pad_rows(link_starts, part, links, n),
                        _pad_rows(link_ends, part, links, n),
                        _pad_rows(link_portals, part, links, n),
                        _pad_rows(moves, part, links, n, fill=1),
                    )
                )
                result = _walk_portals_stacked_flat(flat_floors, flat_free, *put, strides=compiled_strides)
                pending.append((result, n, all_ids, part))
        if pending:
            host_results = jax.device_get([item[0] for item in pending])
            for (_, n, all_ids, part), arr in zip(pending, host_results, strict=True):
                passes[all_ids[part]] |= np.asarray(arr)[:n]


def _walk_portals(
    tiles: Sequence[_Tile],
    failed: list[list[int]],
    *,
    starts: npt.NDArray[np.float32],
    ends: npt.NDArray[np.float32],
    sources: Sequence[SimArea],
    targets: Sequence[SimArea],
    passes: npt.NDArray[np.bool_],
) -> None:
    """Retry links in `failed` through the shared border of their two areas, caching per-area plane fits and
    fusing start standing checks with all portal fractions into one device pass on flat-indexed fields."""
    portals_by_link = _collect_portals(failed, sources, targets)
    if not portals_by_link:
        return
    active = [
        (tile, ids)
        for tile, missed in zip(tiles, failed, strict=True)
        if (ids := [k for k in missed if k in portals_by_link])
    ]
    if not active:
        return
    n_fracs = len(_PORTAL_FRACTIONS)
    if all(_is_flat_grid(tile.grid) for tile, _ in active) and all(
        portals_by_link[k].shape == (n_fracs, 2, 3) for _, ids in active for k in ids
    ):
        _walk_portals_flat_groups(active, portals_by_link, starts=starts, ends=ends, passes=passes)
        return
    # Compute standing at `starts[k]` on `tile.grid` once before iterating `_PORTAL_FRACTIONS`.
    stand_jobs = [(tile.grid, starts[ids]) for tile, ids in active]
    stand_ids = [ids for _, ids in active]
    stands_by_link: dict[int, bool] = {}
    for ids, stood in zip(stand_ids, _standing_jobs(stand_jobs), strict=True):
        for k, ok in zip(ids, stood.tolist(), strict=True):
            stands_by_link[k] = ok
    for fraction in range(n_fracs):
        jobs: list[tuple[tuple[Any, ...], npt.NDArray[np.float32], npt.NDArray[np.float32], int]] = []
        portal: list[tuple[_Tile, list[int]]] = []
        for tile, missed in zip(tiles, failed, strict=True):
            tries = [(k, portals_by_link[k]) for k in missed if k in portals_by_link]
            if not tries:
                continue
            ids = [k for k, _ in tries]
            first = np.stack([p[fraction, 0] for _, p in tries])
            second = np.stack([p[fraction, 1] for _, p in tries])
            jobs.append((tile.grid, starts[ids], first, tile.strides))
            jobs.append((tile.grid, second, ends[ids], tile.strides))
            portal.append((tile, ids))
        if not jobs:
            break
        walked = _walk_jobs(jobs)
        for n, (_, ids) in enumerate(portal):
            # An area whose centre a hull does not fit at (at the foot of a stair, under a low edge) has no walk
            # from the centre to its border; it is walked from the border.
            stood_arr = np.array([stands_by_link[k] for k in ids], np.bool_)
            out = walked[2 * n] | ~stood_arr
            passes[ids] |= out & walked[2 * n + 1]
        failed = [[k for k in missed if not passes[k]] for missed in failed]


def _walk_tiles_pass(
    tiles: list[_Tile],
    *,
    starts: npt.NDArray[np.float32],
    ends: npt.NDArray[np.float32],
    sources: Sequence[SimArea],
    targets: Sequence[SimArea],
    passes: npt.NDArray[np.bool_],
) -> list[tuple[list[int], int]]:
    """Run straight and portal walks on `tiles`, clear `tiles` to release tile memory immediately, and return
    unresolved quarter-tile `(ids, strides)` groups for the shifted-grid pass."""
    for tile, result in zip(
        tiles, _walk_jobs([(t.grid, starts[t.members], ends[t.members], t.strides) for t in tiles]), strict=True
    ):
        passes[tile.members] = result
    straight_failed = [[k for k in t.members if not passes[k]] for t in tiles]
    # Try portals first on the already-resident tile fields: any quarter-tile group whose links all pass through
    # their border skips all three shifted-grid rasterizations with bit-exact parity.
    _walk_portals(tiles, straight_failed, starts=starts, ends=ends, sources=sources, targets=targets, passes=passes)
    # Build quarter-tile groups from `straight_failed` (preserving exact group boxes/z-spans for any group that
    # still has an unresolved link), and drop groups already fully resolved by `_walk_portals`.
    shift_groups: list[tuple[list[int], int]] = []
    for tile, missed in zip(tiles, straight_failed, strict=True):
        groups: dict[tuple[int, int, int, int], list[int]] = {}
        for k in missed:
            x, y, z = starts[k]
            key = (
                math.floor(x / (TILE / 4)),
                math.floor(y / (TILE / 4)),
                math.floor(z / BAND),
                math.floor(ends[k][2] / BAND),
            )
            groups.setdefault(key, []).append(k)
        for _, ids in sorted(groups.items()):
            if any(not passes[k] for k in ids):
                shift_groups.append((ids, tile.strides))
    tiles.clear()
    return shift_groups


def _walk_shift_chunk(
    chunk_groups: Sequence[tuple[list[int], int]],
    chunk_requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    triangles: hullfield.MeshTriangles,
    *,
    starts: npt.NDArray[np.float32],
    ends: npt.NDArray[np.float32],
    passes: npt.NDArray[np.bool_],
    next_groups: list[tuple[list[int], int]],
) -> None:
    """Build shifted grids for one memory-bounded chunk, walk its links, and append remaining unresolved groups."""
    if not chunk_groups:
        return
    moved_grids = _grids_for_requests(triangles, chunk_requests)
    shifted = [
        (grid, starts[ids], ends[ids], strides) for grid, (ids, strides) in zip(moved_grids, chunk_groups, strict=True)
    ]
    del moved_grids
    for (ids, strides), result in zip(chunk_groups, _walk_jobs(shifted), strict=True):
        passes[ids] |= result
        still = [k for k, ok in zip(ids, result.tolist(), strict=True) if not ok]
        if any(not passes[k] for k in still):
            next_groups.append((still, strides))
    del shifted


def _walk_shift_groups(
    shift_groups: list[tuple[list[int], int]],
    triangles: hullfield.MeshTriangles,
    *,
    starts: npt.NDArray[np.float32],
    ends: npt.NDArray[np.float32],
    passes: npt.NDArray[np.bool_],
) -> None:
    """Walk unresolved quarter-tile groups on the three half-cell shifted grids, bounded by `_stack_bytes` per wave."""
    # A stair about as wide as the hull passes or fails by where the grid falls on its edges, so remaining
    # failed links are walked again on grids shifted by half a cell.
    cell_bytes = 2 * hullfield.LAYERS * np.dtype(np.float32).itemsize
    budget = _stack_bytes()
    for shift in _GRID_SHIFTS:
        if not shift_groups:
            break
        shift_vec = np.array([shift[0], shift[1], shift[0], shift[1]])
        next_groups: list[tuple[list[int], int]] = []
        chunk_groups: list[tuple[list[int], int]] = []
        chunk_requests: list[tuple[npt.NDArray[np.float64], tuple[float, float]]] = []
        chunk_bytes = 0
        for ids, strides in shift_groups:
            around = np.concatenate([starts[ids, :2], ends[ids, :2]])
            near = (
                np.concatenate([around.min(axis=0), around.max(axis=0)])
                + np.array([-1.0, -1.0, 1.0, 1.0]) * hullfield.PAD
            )
            level = np.concatenate([starts[ids, 2], ends[ids, 2]])
            local = (float(level.min()) - hullfield.PAD * 4, float(level.max()) + hullfield.PAD * 1.5)
            req_box = near + shift_vec
            _, nx, ny = hullfield._grid(req_box, hullfield.CELL)
            req_bytes = nx * ny * cell_bytes
            if chunk_groups and chunk_bytes + req_bytes > budget:
                _walk_shift_chunk(
                    chunk_groups,
                    chunk_requests,
                    triangles,
                    starts=starts,
                    ends=ends,
                    passes=passes,
                    next_groups=next_groups,
                )
                chunk_groups.clear()
                chunk_requests.clear()
                chunk_bytes = 0
            chunk_groups.append((ids, strides))
            chunk_requests.append((req_box, local))
            chunk_bytes += req_bytes
        _walk_shift_chunk(
            chunk_groups,
            chunk_requests,
            triangles,
            starts=starts,
            ends=ends,
            passes=passes,
            next_groups=next_groups,
        )
        shift_groups = next_groups
    if jax.default_backend() != "gpu":
        gc.collect()
        trim_heap()  # else the freed fields and compiler memory of the groups add up to gigabytes


def _walk_tiles(
    tiles: list[_Tile],
    triangles: hullfield.MeshTriangles,
    *,
    starts: npt.NDArray[np.float32],
    ends: npt.NDArray[np.float32],
    sources: Sequence[SimArea],
    targets: Sequence[SimArea],
    passes: npt.NDArray[np.bool_],
    deferred_shift_groups: list[tuple[list[int], int]] | None = None,
) -> None:
    """Set `passes` of the links of `tiles`: walked straight on each tile's field, then through the borders of
    their areas (on the already-built tile fields), then only groups with remaining failures on shifted grids,
    each round over all tiles at once. Empties `tiles` before shifted grids to release tile memory early. When
    `deferred_shift_groups` is provided, unresolved quarter-tile groups are appended there instead of walking
    shifted grids immediately."""
    shift_groups = _walk_tiles_pass(tiles, starts=starts, ends=ends, sources=sources, targets=targets, passes=passes)
    if deferred_shift_groups is not None:
        deferred_shift_groups.extend(shift_groups)
    elif shift_groups:
        _walk_shift_groups(shift_groups, triangles, starts=starts, ends=ends, passes=passes)


def _tile_plan(
    starts: npt.NDArray[np.float32],
    ends: npt.NDArray[np.float32],
    tiles: dict[tuple[int, int, int, int], list[int]],
    *,
    sources: Sequence[SimArea] | None = None,
    targets: Sequence[SimArea] | None = None,
) -> list[tuple[list[int], int, float, npt.NDArray[np.float64], tuple[float, float]]]:
    """For each tile, in order: its links, strides, how far its field reaches past it, the box of the field and
    the heights it spans."""
    plan = []
    cell = hullfield.CELL
    for _, members in sorted(tiles.items()):
        # Strides for the tile's longest link, rounded up to a power of two so the walk compiles for few
        # shapes; the field tightly bounds the tile's link endpoints and area corners padded by `PAD` and snapped
        # to exact `CELL` multiples so grid phase matches the un-tightened tile grid bit-for-bit.
        strides = 1 << (_strides(starts[members], ends[members]) - 1).bit_length()
        reach = hullfield.PAD + strides * hullfield.STRIDE
        heights = np.concatenate([starts[members, 2], ends[members, 2]])
        pts = [starts[members, :2].astype(np.float64), ends[members, :2].astype(np.float64)]
        if sources is not None and targets is not None:
            pts.append(
                np.asarray([pt[:2] for k in members for pt in (*sources[k].corners, *targets[k].corners)], np.float64)
            )
        around = np.concatenate(pts, axis=0)
        lo = np.floor((around.min(axis=0) - hullfield.PAD) / cell) * cell
        hi = np.ceil((around.max(axis=0) + hullfield.PAD) / cell) * cell
        box = np.array([lo[0], lo[1], hi[0], hi[1]], dtype=np.float64)
        # The heights around the links only, as for a level-0 region: the mesh is not closed everywhere (the
        # sky sides of brushes are left out), so a surface far above would make the floor under it solid. Room
        # above is one and a half times the padding: more than a standing hull and a step, and a roof or a
        # high floor over the links stays out of the field.
        span = (float(heights.min()) - hullfield.PAD * 4, float(heights.max()) + hullfield.PAD * 1.5)
        plan.append((members, strides, reach, box, span))
    return plan


def _run_of_tiles(
    plan: Sequence[tuple[list[int], int, float, npt.NDArray[np.float64], tuple[float, float]]], at: int
) -> tuple[int, dict[tuple[float, float, float, float], int]]:
    """The end of the run of tiles of `plan` from `at` whose fields hold about `_stack_bytes` (at least one
    tile), and the distinct boxes of the run, numbered."""
    run: dict[tuple[float, float, float, float], int] = {}
    size = 0
    end = at
    while end < len(plan) and (size < _stack_bytes() or not run):
        box = plan[end][3]
        key = _box_key(box)
        if key not in run:
            _, nx, ny = hullfield._grid(box, hullfield.CELL)
            run[key] = len(run)
            size += 2 * nx * ny * hullfield.LAYERS * np.dtype(np.float32).itemsize
        end += 1
    return end, run


def _build_tile_field(
    triangles: hullfield.MeshTriangles,
    tile: hullfield.TileHits,
    span: tuple[float, float],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Build one tile's `(floors, free, origin)` from its `TileHits` and immediately drop `FieldHits`."""
    hits = hullfield._hits_over_with_inside(triangles, tile, span)
    try:
        field = hullfield._field_from_hits_one(hits)
        return field.floors, field.free, field.origin
    finally:
        del hits


_TILE_FIELD_CACHE_BYTES: Final = 64 * 1024**2
_TILE_FIELD_CACHE_LOCK: Final = threading.Lock()
type _TileGrid = tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]
type _TileCacheStore = OrderedDict[tuple[tuple[float, float, float, float], tuple[float, float]], tuple[int, _TileGrid]]
type _PlanItem = tuple[list[int], int, float, npt.NDArray[np.float64], tuple[float, float]]


def _tile_cache_get(
    triangles: hullfield.MeshTriangles,
    key: tuple[tuple[float, float, float, float], tuple[float, float]],
) -> _TileGrid | None:
    with _TILE_FIELD_CACHE_LOCK:
        store: _TileCacheStore | None = triangles._field_cache.get("tiles")
        if store is None or key not in store:
            return None
        store.move_to_end(key)
        return store[key][1]


def _tile_cache_put(
    triangles: hullfield.MeshTriangles,
    key: tuple[tuple[float, float, float, float], tuple[float, float]],
    grid: _TileGrid,
) -> None:
    nbytes = int(grid[0].nbytes + grid[1].nbytes + grid[2].nbytes)
    if nbytes > _TILE_FIELD_CACHE_BYTES:
        return
    with _TILE_FIELD_CACHE_LOCK:
        store: _TileCacheStore = triangles._field_cache.setdefault("tiles", OrderedDict())
        held: int = triangles._field_cache.get("tiles_bytes", 0)
        if key in store:
            old_bytes, _ = store.pop(key)
            held -= old_bytes
        while store and held + nbytes > _TILE_FIELD_CACHE_BYTES:
            _, (evicted_bytes, _) = store.popitem(last=False)
            held -= evicted_bytes
        store[key] = (nbytes, grid)
        triangles._field_cache["tiles_bytes"] = held + nbytes


def _whole_map_field(triangles: hullfield.MeshTriangles, sim: SimMap) -> tuple[Any, ...]:
    """Whole-map movement grid `(floors, free, origin)` (or flat device 6-tuple on GPU) for `sim`, cached once
    per `(triangles, box, span)` so `_walked_on_map` and `inferlinks._walked_out` share it without building an
    unused `SightField` or rasterizing the full map twice."""
    box, span = map_extent(sim)
    key = ("whole_map_grid", _box_key(box), (float(span[0]), float(span[1])))
    with _TILE_FIELD_CACHE_LOCK:
        cached = triangles._field_cache.get("whole_map_entry")
        if cached is not None and cached[0] == key:
            return cast(tuple[Any, ...], cached[1])
    grid = _grids_for_requests(triangles, [(box, span)])[0]
    with _TILE_FIELD_CACHE_LOCK:
        triangles._field_cache["whole_map_entry"] = (key, grid)
    return grid


def _build_box_tiles(
    triangles: hullfield.MeshTriangles,
    box_key: tuple[float, float, float, float],
    missing_items: Sequence[_PlanItem],
    *,
    on_gpu: bool,
    pool: ThreadPoolExecutor | None,
    max_workers: int,
) -> list[_Tile]:
    """Rasterize one distinct XY box and build `_Tile` entries for `missing_items`, then free `box_hits`."""
    box_hits = hullfield.with_thin_walls(triangles, hullfield.tile_hits(triangles, np.array(box_key)))
    built: list[_Tile] = []
    if on_gpu:
        for start in range(0, len(missing_items), _GPU_FIELD_BATCH):
            batch = missing_items[start : start + _GPU_FIELD_BATCH]
            hits_list = hullfield.hits_over_many(triangles, [(box_hits, item[4]) for item in batch])
            grids_list = hullfield.device_grids_from_hits(hits_list, flat=True)
            del hits_list
            built.extend(
                _Tile(members, strides, reach, grid)
                for (members, strides, reach, _, _), grid in zip(batch, grids_list, strict=True)
            )
    elif pool is not None and len(missing_items) > 1:
        for start in range(0, len(missing_items), max_workers):
            batch = missing_items[start : start + max_workers]
            grids = list(pool.map(lambda item, bh=box_hits: _build_tile_field(triangles, bh, item[4]), batch))
            for (members, strides, reach, _, span), grid in zip(batch, grids, strict=True):
                _tile_cache_put(triangles, (box_key, (float(span[0]), float(span[1]))), grid)
                built.append(_Tile(members, strides, reach, grid))
    else:
        for members, strides, reach, _, span in missing_items:
            grid = _build_tile_field(triangles, box_hits, span)
            _tile_cache_put(triangles, (box_key, (float(span[0]), float(span[1]))), grid)
            built.append(_Tile(members, strides, reach, grid))
    del box_hits
    gc.collect()
    trim_heap()
    return built


def _iter_run_fields(
    triangles: hullfield.MeshTriangles,
    plan_slice: Sequence[_PlanItem],
) -> Generator[_Tile]:
    """Build `_Tile` fields for `plan_slice` with bounded memory.

    On GPU with Pallas-Triton available, uses the full-VRAM `_grids_for_requests` path (`field_hits_many(...,
    device_resident=True)` -> `device_grids_from_hits`) so tiles stay strictly device-resident with zero host
    `TileHits`/`FieldHits` copies. On CPU, rasterizes one distinct box at a time, reusing exact-matching
    `(box, span)` tiles from the bounded per-mesh cache across passes.
    """
    if not plan_slice:
        return
    if triangles.mesh is not None:
        triangles.mesh.warm_inside_casters(clip=triangles.clip)
    on_gpu = jax.default_backend() == "gpu"
    if on_gpu and hullfield.gpu_hullfield_available():
        grids_list = _grids_for_requests(triangles, [(item[3], item[4]) for item in plan_slice])
        for (members, strides, reach, _, _), grid in zip(plan_slice, grids_list, strict=True):
            yield _Tile(members, strides, reach, grid)
        return
    by_box: dict[tuple[float, float, float, float], list[_PlanItem]] = {}
    for item in plan_slice:
        by_box.setdefault(_box_key(item[3]), []).append(item)
    max_workers = hullfield._tile_field_workers()
    need_pool = (not on_gpu) and max_workers > 1 and any(len(items) > 1 for items in by_box.values())
    with contextlib.ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=max_workers)) if need_pool else None
        for box_key, box_items in by_box.items():
            cached_tiles: list[_Tile | None] = [None] * len(box_items)
            missing_idx: list[int] = []
            for i, (members, strides, reach, _, span) in enumerate(box_items):
                hit = _tile_cache_get(triangles, (box_key, (float(span[0]), float(span[1]))))
                if hit is not None:
                    cached_tiles[i] = _Tile(members, strides, reach, hit)
                else:
                    missing_idx.append(i)
            if missing_idx:
                built = _build_box_tiles(
                    triangles,
                    box_key,
                    [box_items[i] for i in missing_idx],
                    on_gpu=on_gpu,
                    pool=pool,
                    max_workers=max_workers,
                )
                for idx_pos, tile in zip(missing_idx, built, strict=True):
                    cached_tiles[idx_pos] = tile
            for tile in cached_tiles:
                assert tile is not None
                yield tile


def blocked_links(
    sim: SimMap, mesh: CollisionMesh, *, exact: bool = True, _top_level: bool = True
) -> frozenset[tuple[int, int]]:
    """The links (source, target area ids) of `sim` a standing hull does not pass (`hullfield.link_passable`),
    on fields over tiles of the map. With `exact`, a link that fails on the field is walked again with the player's
    exact box (`_walked_exactly`), which takes about half a second for each."""
    # A ladder is climbed, not walked: the hull walk would always fail it, so its cost stays the measured
    # climb time on the edge and only the walk, jump and drop links are checked. A way out was walked when it was added.
    pairs = sorted({(e.source, e.target) for e in sim.edges if e.kind != "ladder" and not e.way_out})
    if not pairs:
        return frozenset()
    try:
        index = {area.id: i for i, area in enumerate(sim.areas)}
        unknown = sorted({a for pair in pairs for a in pair if a not in index})
        if unknown:
            raise SimMapError(f"simulator map {sim.map_name!r}: links name areas {unknown[:5]} it does not have")
        areas = {area.id: area for area in sim.areas}
        centers = np.array([area.center for area in sim.areas], np.float32)
        starts = centers[[index[a] for a, _ in pairs]]
        ends = centers[[index[b] for _, b in pairs]]
        tiles: dict[tuple[int, int, int, int], list[int]] = {}
        for k, start in enumerate(starts):
            x, y, z = cast(Any, start)
            # By the height of both ends: a field over a tall span keeps only its top floors in each cell, so a
            # link up a high stair must not share a field with the floors far above or below it.
            key = (math.floor(x / TILE), math.floor(y / TILE), math.floor(z / BAND), math.floor(ends[k][2] / BAND))
            tiles.setdefault(key, []).append(k)
        passes = np.zeros(len(pairs), np.bool_)
        sources, targets = [areas[a] for a, _ in pairs], [areas[b] for _, b in pairs]
        triangles = hullfield.mesh_triangles(mesh)
        pending: list[_Tile] = []
        shift_groups: list[tuple[list[int], int]] = []
        held = 0
        plan = _tile_plan(starts, ends, tiles, sources=sources, targets=targets)
        at = 0
        progress = Ticker(f"hull links of {sim.map_name}, tiles")
        while at < len(plan):
            progress(at, len(plan))
            # Tiles of one xy cell with several height bands share a box, so the mesh is rasterised once per box
            # and each box's `TileHits` is freed before yielding its compact fields.
            end, _ = _run_of_tiles(plan, at)
            for tile in _iter_run_fields(triangles, plan[at:end]):
                pending.append(tile)
                held += _grid_bytes(tile.grid)
                # The links of several tiles are walked together, so the device gets few large calls.
                if held >= _stack_bytes():
                    _walk_tiles(
                        pending,
                        triangles,
                        starts=starts,
                        ends=ends,
                        sources=sources,
                        targets=targets,
                        passes=passes,
                        deferred_shift_groups=shift_groups,
                    )
                    held = 0
            at = end
        if pending:
            _walk_tiles(
                pending,
                triangles,
                starts=starts,
                ends=ends,
                sources=sources,
                targets=targets,
                passes=passes,
                deferred_shift_groups=shift_groups,
            )
        if shift_groups:
            _walk_shift_groups(shift_groups, triangles, starts=starts, ends=ends, passes=passes)
        # Routes on a whole map are shortest walks to a target, so a walk enters a part it cannot leave only when
        # its target is there: an objective down a drop the hull cannot climb back up stays reachable. So no
        # strongly connected rule here; `dead_end_links` shuts only the parts without an objective.
        blocked = frozenset(pair for pair, good in zip(pairs, passes, strict=True) if not good)
        if exact:
            blocked -= _walked_on_map(triangles, sim, _walked_exactly(triangles, areas, sorted(blocked)))
        blocked = _passable_through_doors(sim, mesh, blocked, exact=exact)
        return blocked | _through_shut_doors(sim, pairs) if exact else blocked
    finally:
        if _top_level:
            with JAX_DEVICE_LOCK:
                jax.clear_caches()
            trim_heap()


# How near (units) the mover must come to the centre of the far area on the second try of a blocked link. A bot turns
# to its next waypoint from `MOVER_REACH` away, but many areas are smaller than that.
_EXACT_REACH: Final = 16.0


# The points of an area tried for a place to stand when no hull fits at its centre: this far apart, units.
_STAND_STEP: Final = 4.0
# The most walks of one link: from the centre and from each corner, at the centre and at a point beside it (10),
# rounded up to a power of two.
_LINK_ROWS: Final = 16


def _init_stand_offsets() -> tuple[npt.NDArray[np.float64], int]:
    """Precompute `(dx, dy)` off-centre standing offsets sorted by distance from origin."""
    most = MOVER_REACH - _EXACT_REACH
    steps = np.arange(-most, most + 1.0, _STAND_STEP)
    offset = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1).reshape(-1, 2).astype(np.float64)
    away = np.linalg.norm(offset, axis=1)
    valid = (away > 0) & (away <= most)
    order = np.flatnonzero(valid)[np.argsort(away[valid], kind="stable")]
    return offset[order], len(offset)


_STAND_OFFSETS: Final[npt.NDArray[np.float64]]
_STAND_OFFSET_TOTAL: Final[int]
_STAND_OFFSETS, _STAND_OFFSET_TOTAL = _init_stand_offsets()
_STAND_OFFSETS_F32: Final[npt.NDArray[np.float32]] = _STAND_OFFSETS.astype(np.float32)


def _standing_points_candidates(area: SimArea) -> tuple[npt.NDArray[np.float32], int]:
    """Candidate feet points inside `area` ordered by distance from its centre, and the full offset count."""
    centre = np.asarray(area.center, np.float64)
    corners = np.asarray(area.corners, np.float64)[:, :2]
    at = centre[:2] + _STAND_OFFSETS
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    inside = ((at >= lo) & (at <= hi)).all(axis=1)
    if not inside.any():
        return np.zeros((0, 3), np.float32), _STAND_OFFSET_TOTAL
    sel = at[inside]
    points = np.column_stack([sel, np.full(len(sel), centre[2])]).astype(np.float32)
    return points, _STAND_OFFSET_TOTAL


def _standing_points(grid: tuple[Any, ...], area: SimArea) -> npt.NDArray[np.float32] | None:
    """The point of `area` nearest its centre where a standing hull fits on the field `grid`, at the centre's height, or
    None. It is at most `MOVER_REACH - _EXACT_REACH` from the centre, so a bot that comes within `_EXACT_REACH` of it
    has reached the area's waypoint."""
    points, size = _standing_points_candidates(area)
    if len(points) == 0:
        return None
    # One shape for every area, so the test is compiled once.
    stands = _standing(grid, np.pad(points, ((0, size - len(points)), (0, 0)), mode="edge"))[: len(points)]
    return points[np.argmax(stands)] if stands.any() else None


def _leg_starts(area: SimArea) -> npt.NDArray[np.float32]:
    """Where a bot begins a leg out of `area`: its centre and `START_SHARE` of the way from there to each corner."""
    centre = np.array([area.center], np.float32)
    return np.concatenate([centre, centre + START_SHARE * (np.array(area.corners, np.float32) - centre)])


def _room_points_for_grid(
    grid: tuple[Any, ...],
    known: Mapping[int, SimArea],
    stands: Mapping[int, npt.NDArray[np.bool_]],
) -> dict[int, npt.NDArray[np.float32]]:
    """Find the nearest standing off-centre point on `grid` for every area in `known` whose centre does not stand,
    evaluating all candidate points across all such areas in a single batched `_standing_jobs` call."""
    room_names: list[int] = []
    room_points: list[npt.NDArray[np.float32]] = []
    for name, area in known.items():
        if not stands[name][0]:
            pts, _ = _standing_points_candidates(area)
            if len(pts):
                room_names.append(name)
                room_points.append(pts)
    if not room_points:
        return {}
    all_stood = _standing_jobs([(grid, np.concatenate(room_points))])[0]
    room: dict[int, npt.NDArray[np.float32]] = {}
    offset = 0
    for name, pts in zip(room_names, room_points, strict=True):
        area_stood = all_stood[offset : offset + len(pts)]
        offset += len(pts)
        if area_stood.any():
            room[name] = pts[np.argmax(area_stood)]
    return room


def _arrive(grid: tuple[Any, ...], links: Sequence[tuple[SimArea, SimArea]]) -> npt.NDArray[np.bool_]:
    """For each of `links`, whether the step mover gets from each start in its first area where a hull stands to the
    centre of the second on the field `grid` (`_walked_exactly` says how a centre without room counts). An area of
    several links is looked at once, and all standing checks and walks are batched."""
    if not links:
        return np.zeros(0, np.bool_)
    if not _is_flat_grid(grid):
        grid = _bucketed(grid)
    known = {area.id: area for link in links for area in link}
    leg_pts = np.concatenate([_leg_starts(area) for area in known.values()])
    stood = _standing_jobs([(grid, leg_pts)])[0].reshape(len(known), -1)
    stands = dict(zip(known, stood, strict=True))
    room = _room_points_for_grid(grid, known, stands)
    starts, ends, reach, of = [], [], [], []
    good = np.zeros(len(links), np.bool_)
    for k, (near, far) in enumerate(links):
        own, on = _leg_starts(near), stands[near.id].copy()
        if (point := room.get(near.id)) is not None:
            own[0], on[0] = point, True
        good[k] = on.any()
        beside = room.get(far.id)
        goals = [(far.center, _EXACT_REACH)] if beside is None else [(beside, _EXACT_REACH), (far.center, MOVER_REACH)]
        for goal, close in goals:
            starts.append(own[on])
            ends.append(np.tile(np.asarray(goal, np.float32), (int(on.sum()), 1)))
            reach.append(np.full(int(on.sum()), close, np.float32))
            of.append(np.full(int(on.sum()), k))
    if not starts:
        return good
    cat_starts = np.concatenate(starts)
    if len(cat_starts) == 0:
        return good
    moved = mover_passes_jobs(
        [(grid, cat_starts, np.concatenate(ends), np.concatenate(reach))],
        step=RUN_SPEED * MOVER_DT,
        least=_LINK_ROWS,
    )[0]
    good[np.concatenate(of)[~moved]] = False
    return good


def _room_points_jobs(
    grids: Sequence[tuple[Any, ...]],
    links: Sequence[tuple[SimArea, SimArea]],
    leg_stood: Sequence[npt.NDArray[np.bool_]],
    n_starts: int,
) -> dict[tuple[int, int], npt.NDArray[np.float32]]:
    """Find nearest standing off-centre point for every link endpoint whose centre does not stand."""
    room_jobs: list[tuple[tuple[Any, ...], npt.NDArray[np.float32]]] = []
    room_keys: list[tuple[int, int]] = []
    room_points: list[npt.NDArray[np.float32]] = []
    for k, (grid, (near, far)) in enumerate(zip(grids, links, strict=True)):
        for side, area, stands in ((0, near, leg_stood[k][:n_starts]), (1, far, leg_stood[k][n_starts:])):
            if not stands[0]:
                pts, _ = _standing_points_candidates(area)
                if len(pts):
                    room_jobs.append((grid, pts))
                    room_keys.append((k, side))
                    room_points.append(pts)
    if not room_jobs:
        return {}
    room_stood = _standing_jobs(room_jobs)
    return {
        key: pts[np.argmax(stands)]
        for key, pts, stands in zip(room_keys, room_points, room_stood, strict=True)
        if stands.any()
    }


@functools.partial(jax.jit, static_argnames=("ticks",))
def _arrive_stacked_flat(  # noqa: PLR0917
    flat_floors: jax.Array,
    flat_free: jax.Array,
    origins: jax.Array,
    offsets: jax.Array,
    nxs: jax.Array,
    nys: jax.Array,
    near_starts: jax.Array,
    near_center_lo: jax.Array,
    far_centers: jax.Array,
    far_center_lo: jax.Array,
    near_inside: jax.Array,
    far_inside: jax.Array,
    stand_offsets: jax.Array,
    step: jax.Array,
    *,
    ticks: int,
) -> jax.Array:
    """Fused standing + off-centre room-point search + step-mover walks for `_arrive_jobs` on flat-indexed
    buffers, executing all three stages on device with a single boolean result per link."""
    n_offsets = stand_offsets.shape[0]
    exact_reach = jnp.float32(_EXACT_REACH)
    mover_reach = jnp.float32(MOVER_REACH)

    def find_room(
        grid: tuple[jax.Array, ...],
        center_hi: jax.Array,
        center_lo: jax.Array,
        inside: jax.Array,
        center_stood: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        def cond(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
            idx, found, _ = state
            return (~center_stood) & (~found) & (idx < n_offsets)

        def body(state: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
            idx, found, pt = state
            xy = (center_hi[:2] + stand_offsets[idx]) + center_lo
            fits, _ = hullfield._fits(grid, center_hi[2], xy, hullfield.STANCE_HEIGHTS[0], hullfield.STEP_HEIGHT)
            hit = inside[idx] & fits
            cand = jnp.array([xy[0], xy[1], center_hi[2]], dtype=jnp.float32)
            return idx + 1, found | hit, jnp.where(hit, cand, pt)

        _, found, pt = jax.lax.while_loop(cond, body, (jnp.int32(0), jnp.bool_(False), center_hi))
        return found, pt

    def one(  # noqa: PLR0917
        origin: jax.Array,
        offset: jax.Array,
        nx: jax.Array,
        ny: jax.Array,
        own: jax.Array,
        near_lo: jax.Array,
        far_c: jax.Array,
        far_lo: jax.Array,
        n_in: jax.Array,
        f_in: jax.Array,
    ) -> jax.Array:
        grid = (flat_floors, flat_free, origin, offset, nx, ny)
        on = jax.vmap(
            lambda foot: hullfield._fits(grid, foot[2], foot[:2], hullfield.STANCE_HEIGHTS[0], hullfield.STEP_HEIGHT)[0]
        )(own)
        far_stood, _ = hullfield._fits(grid, far_c[2], far_c[:2], hullfield.STANCE_HEIGHTS[0], hullfield.STEP_HEIGHT)

        near_found, near_room = find_room(grid, own[0], near_lo, n_in, on[0])
        far_found, far_room = find_room(grid, far_c, far_lo, f_in, far_stood)

        own = own.at[0].set(jnp.where(near_found, near_room, own[0]))
        on = on.at[0].set(on[0] | near_found)
        any_on = jnp.any(on)

        goals = jnp.stack([jnp.where(far_found, far_room, far_c), far_c])
        reaches = jnp.array([exact_reach, mover_reach], dtype=jnp.float32)
        goal_active = jnp.array([True, far_found])
        active = on[:, None] & goal_active[None, :]

        dists = jnp.linalg.norm(goals[None, :, :2] - own[:, None, :2], axis=-1)
        longest = jnp.max(jnp.where(active, dists, jnp.float32(0.0)))
        raw_ticks = jnp.int32(_SLACK) * jnp.ceil(longest / step).astype(jnp.int32) + jnp.int32(2)
        move_i = jnp.left_shift(jnp.int32(1), jnp.int32(32) - jax.lax.clz(raw_ticks - jnp.int32(1)))

        def walk_pair(start: jax.Array, end: jax.Array, reach_i: jax.Array, is_active: jax.Array) -> jax.Array:
            def tick(here: jax.Array, idx: jax.Array) -> tuple[jax.Array, None]:
                offset_xy = end[:2] - here[:2]
                move = offset_xy * jnp.minimum(1.0, step / jnp.maximum(jnp.linalg.norm(offset_xy), 1e-6))
                target = here.at[:2].add(move)
                moved = hullfield.hull_move_substeps(grid, here, target, hullfield.STANCE_HEIGHTS[0])
                made = is_active & (idx < move_i)
                return jnp.where(made, moved, here), None

            there, _ = jax.lax.scan(tick, start, jnp.arange(ticks, dtype=jnp.int32), length=ticks)
            close: jax.Array = (jnp.linalg.norm((there - end)[:2]) <= reach_i) & (jnp.abs(there[2] - end[2]) < reach_i)
            return jnp.where(is_active, close, jnp.bool_(True))

        passed = jax.vmap(
            lambda start, act_row: jax.vmap(lambda goal, reach_i, is_act: walk_pair(start, goal, reach_i, is_act))(
                goals, reaches, act_row
            )
        )(own, active)
        return any_on & jnp.all(passed)

    result: jax.Array = jax.vmap(one)(
        origins,
        offsets,
        nxs,
        nys,
        near_starts,
        near_center_lo,
        far_centers,
        far_center_lo,
        near_inside,
        far_inside,
    )
    return result


def _arrive_flat_groups(
    grids: Sequence[tuple[Any, ...]],
    links: Sequence[tuple[SimArea, SimArea]],
) -> npt.NDArray[np.bool_]:
    """Execute fused standing + room-point + step-mover arrival checks across flat-indexed grids with one D2H sync."""
    on_gpu = jax.default_backend() == "gpu"
    step = RUN_SPEED * MOVER_DT
    step_f32 = np.float32(step)
    near_starts = np.stack([_leg_starts(near) for near, _ in links]).astype(np.float32)
    near_centers_f64 = np.array([near.center for near, _ in links], np.float64)
    far_centers_f64 = np.array([far.center for _, far in links], np.float64)
    far_centers = far_centers_f64.astype(np.float32)
    near_center_lo = (near_centers_f64[:, :2] - near_starts[:, 0, :2].astype(np.float64)).astype(np.float32)
    far_center_lo = (far_centers_f64[:, :2] - far_centers[:, :2].astype(np.float64)).astype(np.float32)

    near_corners_xy = np.array([near.corners for near, _ in links], np.float64)[:, :, :2]
    far_corners_xy = np.array([far.corners for _, far in links], np.float64)[:, :, :2]
    n_box_lo, n_box_hi = near_corners_xy.min(axis=1), near_corners_xy.max(axis=1)
    f_box_lo, f_box_hi = far_corners_xy.min(axis=1), far_corners_xy.max(axis=1)
    near_at = near_centers_f64[:, None, :2] + _STAND_OFFSETS[None, :, :]
    near_inside = ((near_at >= n_box_lo[:, None, :]) & (near_at <= n_box_hi[:, None, :])).all(axis=2)
    far_at = far_centers_f64[:, None, :2] + _STAND_OFFSETS[None, :, :]
    far_inside = ((far_at >= f_box_lo[:, None, :]) & (far_at <= f_box_hi[:, None, :])).all(axis=2)

    raw_dists = np.linalg.norm(far_centers[:, None, :2] - near_starts[:, :, :2], axis=-1).max(axis=1)
    max_dists = raw_dists + np.float32(2.0 * (MOVER_REACH - _EXACT_REACH))
    flat_groups: dict[tuple[int, int], list[int]] = {}
    for k, grid in enumerate(grids):
        upper_raw = _SLACK * math.ceil(float(max_dists[k]) / step) + 2
        upper_ticks = 1 << (upper_raw - 1).bit_length()
        flat_groups.setdefault((_step_bucket(upper_ticks, on_gpu=on_gpu), id(grid[0])), []).append(k)

    good = np.zeros(len(links), np.bool_)
    pending: list[tuple[jax.Array, int, npt.NDArray[np.intp], slice]] = []
    with JAX_DEVICE_LOCK:
        stand_offsets_d = jax.device_put(_STAND_OFFSETS_F32)
        for (compiled_ticks, _), members in flat_groups.items():
            flat_floors, flat_free = grids[members[0]][0], grids[members[0]][1]
            idx = np.asarray(members, dtype=np.intp)
            origins, offsets, nxs, nys = _pack_flat_meta([grids[k] for k in members], [1] * len(members))
            g_near_starts = near_starts[idx]
            g_near_lo = near_center_lo[idx]
            g_far_centers = far_centers[idx]
            g_far_lo = far_center_lo[idx]
            g_near_in = near_inside[idx]
            g_far_in = far_inside[idx]
            for begin in range(0, len(members), _CHUNK):
                n = min(_CHUNK, len(members) - begin)
                batch = _batch_links(n, _LINK_ROWS, on_gpu=on_gpu)
                part = slice(begin, begin + n)
                put = jax.device_put(
                    (
                        _pad_rows(origins, part, batch, n),
                        _pad_rows(offsets, part, batch, n),
                        _pad_rows(nxs, part, batch, n, fill=1),
                        _pad_rows(nys, part, batch, n, fill=1),
                        _pad_rows(g_near_starts, part, batch, n),
                        _pad_rows(g_near_lo, part, batch, n),
                        _pad_rows(g_far_centers, part, batch, n),
                        _pad_rows(g_far_lo, part, batch, n),
                        _pad_rows(g_near_in, part, batch, n),
                        _pad_rows(g_far_in, part, batch, n),
                    )
                )
                result = _arrive_stacked_flat(
                    flat_floors, flat_free, *put, stand_offsets_d, step_f32, ticks=compiled_ticks
                )
                pending.append((result, n, idx, part))
        if pending:
            host_results = jax.device_get([item[0] for item in pending])
            for (_, n, idx, part), arr in zip(pending, host_results, strict=True):
                good[idx[part]] = np.asarray(arr)[:n]
    return good


def _arrive_jobs(
    grids: Sequence[tuple[Any, ...]],
    links: Sequence[tuple[SimArea, SimArea]],
    *,
    shared_ticks: bool = False,
) -> npt.NDArray[np.bool_]:
    """Batched `_arrive` for one link per field: fuses standing, off-centre room-point search, and step-mover walks
    into a single device pass on flat-indexed grids (when `not shared_ticks`), or stacks 3D fields into shared
    `_standing_jobs` and `mover_passes_jobs` calls. With `shared_ticks`, uses the global max tick count across all
    jobs to match a single-field `_arrive` call bit-for-bit."""
    if not links:
        return np.zeros(0, np.bool_)
    if not shared_ticks and all(_is_flat_grid(grid) for grid in grids):
        return _arrive_flat_groups(grids, links)
    near_starts = [_leg_starts(near) for near, _ in links]
    leg_jobs = [
        (grid, np.concatenate([own, np.array([far.center], np.float32)]))
        for grid, own, (_, far) in zip(grids, near_starts, links, strict=True)
    ]
    leg_stood = _standing_jobs(leg_jobs)
    n_starts = len(near_starts[0])
    rooms = _room_points_jobs(grids, links, leg_stood, n_starts)

    good = np.zeros(len(links), np.bool_)
    mover_jobs: list[
        tuple[tuple[Any, ...], npt.NDArray[np.float32], npt.NDArray[np.float32], float | npt.NDArray[np.float32]]
    ] = []
    mover_owner: list[int] = []
    for k, (grid, own_raw, (_, far)) in enumerate(zip(grids, near_starts, links, strict=True)):
        own = own_raw.copy()
        on = leg_stood[k][:n_starts].copy()
        if (point := rooms.get((k, 0))) is not None:
            own[0], on[0] = point, True
        good[k] = bool(on.any())
        if not good[k]:
            continue
        beside = rooms.get((k, 1))
        goals = [(far.center, _EXACT_REACH)] if beside is None else [(beside, _EXACT_REACH), (far.center, MOVER_REACH)]
        n_on = int(on.sum())
        starts_k = [own[on] for _ in goals]
        ends_k = [np.tile(np.asarray(goal, np.float32), (n_on, 1)) for goal, _ in goals]
        reach_k = [np.full(n_on, close, np.float32) for _, close in goals]
        mover_jobs.append((grid, np.concatenate(starts_k), np.concatenate(ends_k), np.concatenate(reach_k)))
        mover_owner.append(k)

    if mover_jobs:
        step = RUN_SPEED * MOVER_DT
        min_ticks = 0
        if shared_ticks:
            longest = max(float(np.linalg.norm((e - s)[:, :2], axis=1).max()) for _, s, e, _ in mover_jobs)
            raw_ticks = _SLACK * math.ceil(longest / step) + 2
            min_ticks = 1 << (raw_ticks - 1).bit_length()
        moved_list = mover_passes_jobs(mover_jobs, step=step, least=_LINK_ROWS, min_ticks=min_ticks)
        for k, moved in zip(mover_owner, moved_list, strict=True):
            good[k] = bool(moved.all())
    return good


class HullLinksError(ValueError):
    """A map whose fields hold solids that the map does not have."""


def map_extent(sim: SimMap) -> tuple[npt.NDArray[np.float64], tuple[float, float]]:
    """The box (min x, min y, max x, max y) and the heights that a field of the whole map `sim` covers."""
    corners = np.array([a.corners for a in (*sim.areas, *sim.climb_areas)], np.float64).reshape(-1, 3)
    pad = hullfield.PAD
    box = np.concatenate([corners[:, :2].min(axis=0) - pad, corners[:, :2].max(axis=0) + pad])
    return box, (float(corners[:, 2].min()) - pad * 4, float(corners[:, 2].max()) + pad * 4)


def serialized_map_extent(sim: SimMap) -> tuple[npt.NDArray[np.float64], tuple[float, float]]:
    """`map_extent(sim)` after the `FLOAT_PLACES` rounding `write_sim_map` applies, so `build_sim_map` and a
    subsequent `read_sim_map` produce the exact same `(box, heights)` for `with_openings` caching."""
    corners = np.array([a.corners for a in (*sim.areas, *sim.climb_areas)], np.float64).reshape(-1, 3)
    lo = np.array([round(float(v), FLOAT_PLACES) for v in corners.min(axis=0)], np.float64)
    hi = np.array([round(float(v), FLOAT_PLACES) for v in corners.max(axis=0)], np.float64)
    pad = hullfield.PAD
    box = np.concatenate([lo[:2] - pad, hi[:2] + pad])
    return box, (float(lo[2]) - pad * 4, float(hi[2]) + pad * 4)


def walked_areas(sim: SimMap) -> npt.NDArray[np.float64]:
    """`CollisionMesh.walked` of the mesh of `sim`: the corners of its areas, those that only a jump reaches too."""
    return np.array([a.corners for a in (*sim.areas, *sim.climb_areas)], np.float64).reshape(-1, 4, 3)


def _shared_out(work: Callable[[Any, Any], Any], parts: Sequence[Any], given: tuple[Any, ...]) -> list[Any]:
    """`collision.openings_among`'s parts across `map_workers` processes, or CPU threads when single-process."""
    from mapgen.sim.mapparts import map_workers  # noqa: PLC0415

    if map_workers() <= 1:
        n_workers = min(hullfield._raster_workers(), len(parts))
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                return list(pool.map(lambda part: work(given, part), parts))
        return [work(given, part) for part in parts]
    return in_parts(work, parts, _as_given, (given,))


def _as_given(given: Any) -> Any:
    return given


_OPENINGS_CACHE_LOCK: Final = threading.Lock()
_OPENINGS_CACHE_MAX: Final = 4
_OPENINGS_CACHE: OrderedDict[tuple[Any, ...], Openings] = OrderedDict()
_SOLIDS_CACHE_MAX: Final = 2
_SOLIDS_CACHE: OrderedDict[tuple[Any, ...], tuple[list[Solid], list[Solid]]] = OrderedDict()


def _bsp_cache_token(bsp: Path, models_root: Path | None) -> tuple[str, int, int, str | None] | None:
    """Stable file-identity token `(resolved_path, mtime_ns, size, models_root)` for in-process opening reuse."""
    try:
        st = bsp.stat()
    except OSError:
        return None
    root_key = None if models_root is None else str(models_root.resolve())
    return str(bsp.resolve()), st.st_mtime_ns, st.st_size, root_key


def _cached_map_solids(
    bsp: Path, models_root: Path | None, *, bsp_obj: Any | None = None
) -> tuple[list[Solid], list[Solid]]:
    """`map_solids` with a tiny bounded in-process LRU so back-to-back calls on the same BSP skip re-parsing."""
    from mapgen.model.bsp_file import open_bsp  # noqa: PLC0415 - only the export reads the BSP

    token = _bsp_cache_token(bsp, models_root)
    if token is not None:
        with _OPENINGS_CACHE_LOCK:
            cached = _SOLIDS_CACHE.get(token)
            if cached is not None:
                _SOLIDS_CACHE.move_to_end(token)
                return cached
    loaded = open_bsp(bsp) if bsp_obj is None else bsp_obj
    solids = map_solids(loaded, models_root)
    if token is not None:
        with _OPENINGS_CACHE_LOCK:
            _SOLIDS_CACHE[token] = solids
            _SOLIDS_CACHE.move_to_end(token)
            while len(_SOLIDS_CACHE) > _SOLIDS_CACHE_MAX:
                _SOLIDS_CACHE.popitem(last=False)
    return solids


def with_openings(
    sim: SimMap,
    mesh: CollisionMesh,
    bsp: Path,
    models_root: Path | None,
    *,
    bsp_obj: Any | None = None,
    extent: tuple[npt.NDArray[np.float64], tuple[float, float]] | None = None,
) -> CollisionMesh:
    """`mesh` of the map at `bsp` with the empty intervals that its fields may open, from the map's brushes and prop
    pieces (`collision.Openings`). A field that still holds a solid that nothing ends is a fault of the build."""
    from mapgen.sim.sightfield import top_of  # noqa: PLC0415 - builds on the hull field

    if extent is None:
        box, heights = map_extent(sim)
    else:
        box, heights = np.array(extent[0], np.float64, copy=True), (float(extent[1][0]), float(extent[1][1]))
    box += np.array([-1, -1, 1, 1]) * OPENING_CELL
    windows = heights, (heights[0], top_of(heights))
    token = _bsp_cache_token(bsp, models_root)
    cache_key: tuple[Any, ...] | None = None
    if token is not None:
        cache_key = (
            token,
            tuple(round(float(v), FLOAT_PLACES) for v in box),
            tuple((round(float(lo), FLOAT_PLACES), round(float(hi), FLOAT_PLACES)) for lo, hi in windows),
            len(mesh.faces),
            len(mesh.vertices),
            int(mesh.prop_faces.sum()),
            int(mesh.clip_faces.sum()),
            int(mesh.sheet_faces.sum()),
            int(mesh.see_through_faces.sum()),
            int(mesh.no_floor_faces.sum()),
        )
        with _OPENINGS_CACHE_LOCK:
            cached_openings = _OPENINGS_CACHE.get(cache_key)
            if cached_openings is not None:
                _OPENINGS_CACHE.move_to_end(cache_key)
                opened = copy.copy(mesh)
                opened.walked = walked_areas(sim)
                opened.openings = cached_openings
                return opened

    solids = _cached_map_solids(bsp, models_root, bsp_obj=bsp_obj)
    from mapgen.geometry._openings_fast import SolidIndex  # noqa: PLC0415

    indexed_solids = (SolidIndex(solids[0]), SolidIndex(solids[1]))
    opened = copy.copy(mesh)
    opened.walked = walked_areas(sim)
    triangles = hullfield.mesh_triangles(mesh)
    part_cache: dict[int, Any] = {}
    cells, active_parts = hullfield.opening_cells_with_parts(
        mesh,
        box,
        windows,
        solids,
        triangles=triangles,
        indexed_solids=indexed_solids,
        part_cache=part_cache,
    )
    opened.openings = openings_among(*solids, cells, each=_shared_out, indexed=indexed_solids)
    opened_triangles = hullfield.mesh_triangles(opened)
    left = hullfield.unended_columns(
        opened,
        box,
        windows,
        solids,
        triangles=opened_triangles,
        active_parts=active_parts,
        opening_cell_coords=cells,
        indexed_solids=indexed_solids,
        part_cache=part_cache,
    )
    if len(left):
        raise HullLinksError(
            f"{sim.map_name}: nothing ends a solid of a field in {len(left)} columns, the first {left[:3].tolist()}"
        )
    if cache_key is not None:
        with _OPENINGS_CACHE_LOCK:
            _OPENINGS_CACHE[cache_key] = opened.openings
            _OPENINGS_CACHE.move_to_end(cache_key)
            while len(_OPENINGS_CACHE) > _OPENINGS_CACHE_MAX:
                _OPENINGS_CACHE.popitem(last=False)
    return opened


def _map_sub_box(
    map_box: npt.NDArray[np.float64],
    map_grid: tuple[npt.NDArray[np.float64], int, int],
    near: SimArea,
    far: SimArea,
) -> npt.NDArray[np.float64]:
    """Tight XY sub-box around `near` and `far` aligned to the exact cell grid of `map_box`."""
    map_corner, map_nx, map_ny = map_grid
    cell = hullfield.CELL
    pts = np.asarray([*near.corners, *far.corners], np.float64)[:, :2]
    lo = pts.min(axis=0) - hullfield.PAD
    hi = pts.max(axis=0) + hullfield.PAD
    i0 = max(0, math.floor((lo[0] - map_corner[0]) / cell))
    j0 = max(0, math.floor((lo[1] - map_corner[1]) / cell))
    i1 = min(map_nx - 1, math.ceil((hi[0] - map_corner[0]) / cell))
    j1 = min(map_ny - 1, math.ceil((hi[1] - map_corner[1]) / cell))
    x0 = float(map_box[0]) if i0 == 0 else float(map_corner[0] + i0 * cell + 0.5)
    y0 = float(map_box[1]) if j0 == 0 else float(map_corner[1] + j0 * cell + 0.5)
    x1 = float(map_box[2]) if i1 == map_nx - 1 else float(map_corner[0] + i1 * cell)
    y1 = float(map_box[3]) if j1 == map_ny - 1 else float(map_corner[1] + j1 * cell)
    return np.array([x0, y0, x1, y1], dtype=np.float64)


def _walked_on_map(
    triangles: hullfield.MeshTriangles, sim: SimMap, links: frozenset[tuple[int, int]]
) -> frozenset[tuple[int, int]]:
    """The `links` that the step mover also walks on the field of the whole map, which level 2 plays. Its cells lie
    otherwise than those of the small fields of `_walked_exactly`, and it keeps fewer of the floors in a tall column.

    Reuses a cached whole-map field when already present; otherwise builds grid-phase-aligned tight sub-boxes around
    `links` whenever their total cells are smaller than the whole map (exact 0-diff parity without rasterizing the
    entire map)."""
    if not links:
        return links
    areas = {area.id: area for area in sim.areas}
    pairs = sorted(links)
    link_areas = [(areas[a], areas[b]) for a, b in pairs]
    map_box, map_span = map_extent(sim)
    cache_key = ("whole_map_grid", _box_key(map_box), (float(map_span[0]), float(map_span[1])))
    with _TILE_FIELD_CACHE_LOCK:
        cached = triangles._field_cache.get("whole_map_entry")
    if cached is not None and cached[0] == cache_key:
        good = _arrive(cast(tuple[Any, ...], cached[1]), link_areas)
        return frozenset(pair for pair, walked in zip(pairs, good, strict=True) if walked)
    map_grid = hullfield._grid(map_box, hullfield.CELL)
    _, map_nx, map_ny = map_grid
    sub_boxes = [_map_sub_box(map_box, map_grid, near, far) for near, far in link_areas]
    seen_boxes: set[tuple[float, float, float, float]] = set()
    sub_cells = 0
    for sb in sub_boxes:
        bk = _box_key(sb)
        if bk not in seen_boxes:
            seen_boxes.add(bk)
            _, snx, sny = hullfield._grid(sb, hullfield.CELL)
            sub_cells += snx * sny
    if sub_cells >= map_nx * map_ny:
        grid = _whole_map_field(triangles, sim)
        good = _arrive(grid, link_areas)
    else:
        grids = _grids_for_requests(triangles, [(sb, map_span) for sb in sub_boxes])
        good = _arrive_jobs(grids, link_areas, shared_ticks=True)
    return frozenset(pair for pair, walked in zip(pairs, good, strict=True) if walked)


def _fields_about(
    triangles: hullfield.MeshTriangles, points: npt.NDArray[np.float64], shift: tuple[float, float]
) -> list[hullfield.HullField]:
    """For each row of `points` (walks x points x 3) the field around these points, its grid moved by `shift`."""
    low, high = points.min(axis=1), points.max(axis=1)
    around = np.concatenate([low[:, :2] - hullfield.PAD, high[:, :2] + hullfield.PAD], axis=1) + np.tile(shift, 2)
    spans = np.stack([low[:, 2] - hullfield.PAD * 4, high[:, 2] + hullfield.PAD * 1.5], axis=1)
    requests = [(box, (float(a), float(b))) for box, (a, b) in zip(around, spans.tolist(), strict=True)]
    return _fields_for_requests(triangles, requests)


def _grids_about(
    triangles: hullfield.MeshTriangles, points: npt.NDArray[np.float64], shift: tuple[float, float]
) -> list[tuple[Any, ...]]:
    """Device-resident grid tuples around each row of `points` shifted by `shift`."""
    low, high = points.min(axis=1), points.max(axis=1)
    around = np.concatenate([low[:, :2] - hullfield.PAD, high[:, :2] + hullfield.PAD], axis=1) + np.tile(shift, 2)
    spans = np.stack([low[:, 2] - hullfield.PAD * 4, high[:, 2] + hullfield.PAD * 1.5], axis=1)
    requests = [(box, (float(a), float(b))) for box, (a, b) in zip(around, spans.tolist(), strict=True)]
    return _grids_for_requests(triangles, requests)


def _walked_exactly(
    triangles: hullfield.MeshTriangles, areas: Mapping[int, SimArea], blocked: Sequence[tuple[int, int]]
) -> frozenset[tuple[int, int]]:
    """The links of `blocked` that a player walks after all: the player's exact box does (`boxwalk.box_walks`), and so
    does the step mover, straight at the far centre, on the field at each place of its grid. The mover starts from the
    near centre and from `START_SHARE` of the way to each corner of the area, and must get there from each of them
    where a hull stands, for a bot begins a leg at any of them. Where no hull fits at a centre, the point of its area
    nearest it where one does (`_standing_points`) is a start too, or the goal; a bot still walks at the centre, so
    that walk must come within `MOVER_REACH` of it. A link that only the box walks stays blocked: a bot sent over it
    would stand still. The links are walked `_EXACT_PART` at a time, each by itself, so the processes of
    `mapparts.map_workers` can share them."""
    from mapgen.sim.mapparts import map_workers  # noqa: PLC0415

    part_size = (
        max(_EXACT_PART, _EXACT_PART_GPU) if (map_workers() <= 1 and jax.default_backend() == "gpu") else _EXACT_PART
    )
    parts = [blocked[k : k + part_size] for k in range(0, len(blocked), part_size)]
    return frozenset().union(*in_parts(_part_walked_exactly, parts, _exact_ground, (triangles, dict(areas))))


# The links that `_walked_exactly` walks together: the fields about all of them are in memory at once.
_EXACT_PART: Final = 256
_EXACT_PART_GPU: Final = 1024


def _exact_ground(
    triangles: hullfield.MeshTriangles, areas: Mapping[int, SimArea]
) -> tuple[hullfield.MeshTriangles, Mapping[int, SimArea]]:
    return triangles, areas


def _part_walked_exactly(
    ground: tuple[hullfield.MeshTriangles, Mapping[int, SimArea]], blocked: Sequence[tuple[int, int]]
) -> frozenset[tuple[int, int]]:
    """`_walked_exactly` of some links."""
    triangles, areas = ground
    centers = np.array([[areas[a].center, areas[b].center] for a, b in blocked], np.float32)
    starts = np.stack([_leg_starts(areas[a]) for a, _ in blocked])
    good = np.ones(len(blocked), np.bool_)
    for shift in ((0.0, 0.0), *_GRID_SHIFTS):
        left = np.flatnonzero(good)
        if len(left) == 0:
            break
        ends = np.concatenate([starts[left], centers[left, 1:]], axis=1).astype(np.float64)
        grids = _grids_about(triangles, ends, shift)
        links = [(areas[blocked[int(k)][0]], areas[blocked[int(k)][1]]) for k in left]
        good[left] = _arrive_jobs(grids, links)
    survivors = [(a, b) for (a, b), moved in zip(blocked, good, strict=True) if moved]
    if not survivors:
        return frozenset()
    from mapgen.sim.mapparts import map_workers  # noqa: PLC0415

    n_workers = min(hullfield._raster_workers(), len(survivors)) if map_workers() <= 1 else 1
    src_corners = np.array([areas[a].corners for a, _ in survivors], np.float64)
    dst_corners = np.array([areas[b].corners for _, b in survivors], np.float64)
    passed = boxwalk.box_walks_many(triangles, src_corners, dst_corners, workers=n_workers)
    return frozenset(pair for pair, ok in zip(survivors, passed.tolist(), strict=True) if ok)


def _stored_links(
    sim: SimMap, mesh: CollisionMesh, path: Path | None, stamp: dict[str, object]
) -> frozenset[tuple[int, int]] | None:
    """The links kept in `path` when its stamp matches `stamp`; None, with one log line saying why, otherwise."""
    if path is None:
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning("hull links of %s: no %s; building them", sim.map_name, path)
        return None
    except (OSError, ValueError) as error:
        logger.warning("hull links of %s: cannot read %s (%s); building them", sim.map_name, path, error)
        return None
    try:
        if not isinstance(document, dict):
            raise TypeError("not an object")
        stale = sorted(k for k in stamp if document.get(k) != stamp[k])
        if stale:
            logger.warning(
                "hull links of %s: %s is stale (%s differ); building them", sim.map_name, path, ", ".join(stale)
            )
            return None
        return frozenset((int(a), int(b)) for a, b in document["blocked"])
    except (KeyError, ValueError, TypeError) as error:
        logger.warning("hull links of %s: %s is malformed (%s); building them", sim.map_name, path, error)
        return None


def _store_links(sim: SimMap, path: Path | None, stamp: dict[str, object], blocked: frozenset[tuple[int, int]]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(dumps({**stamp, "blocked": [list(pair) for pair in sorted(blocked)]}))
    except OSError as error:
        logger.warning("cannot keep the hull links of %s in %s: %s", sim.map_name, path, error)


def _door_links(sim: SimMap) -> frozenset[tuple[int, int]]:
    """The links, both ways, that cross a door a player opens or a glass or thin breakable. The collision mesh holds
    them as solid, so the hull walk fails there; `mapgen.sim.doors` decides what they do to a route instead."""
    return frozenset(
        pair
        for door in sim.doors
        if door.kind != "door" or player_can_open(door)
        for a, b in door.crossings
        for pair in ((a, b), (b, a))
    )


def _through_shut_doors(sim: SimMap, pairs: Sequence[tuple[int, int]]) -> frozenset[tuple[int, int]]:
    """The links of `pairs` whose straight way leads a standing player into a closed door that no player opens. The
    walk of the hull misses one whose first area lies under the door: it starts inside the door and is let out."""
    areas = {area.id: area.center for area in sim.areas}
    ways = np.array([[areas[a], areas[b]] for a, b in pairs], np.float64)
    start, run = ways[:, 0], ways[:, 1] - ways[:, 0]
    out: set[tuple[int, int]] = set()
    for door in sim.doors:
        if door.kind != "door" or not door.closed or player_can_open(door):
            continue
        # The share of the way at which it enters the door's box along x and y, and the one at which it leaves it.
        first, last = np.zeros(len(pairs)), np.ones(len(pairs))
        for axis in (0, 1):
            level = np.abs(run[:, axis]) < 1e-9
            step = np.where(level, 1.0, run[:, axis])
            ends = np.stack([(side[axis] - start[:, axis]) / step for side in (door.mins, door.maxs)])
            inside = (start[:, axis] >= door.mins[axis]) & (start[:, axis] <= door.maxs[axis])
            first = np.maximum(first, np.where(level, np.where(inside, 0.0, np.inf), ends.min(axis=0)))
            last = np.minimum(last, np.where(level, np.where(inside, 1.0, -np.inf), ends.max(axis=0)))
        meets = np.flatnonzero(first <= last)
        feet = start[meets, 2] + run[meets, 2] * (first[meets] + last[meets]) / 2
        meets = meets[
            (feet < door.maxs[2]) & (feet + hullfield.STANCE_HEIGHTS[0] > door.mins[2] + hullfield.STEP_HEIGHT)
        ]
        out |= {pairs[k] for k in meets.tolist()}
    return frozenset(out)


def without_doors(sim: SimMap, mesh: CollisionMesh, *, breakables: bool = False) -> CollisionMesh:
    """`mesh` without the faces that lie wholly inside the box of a door a player opens or, with `breakables`, of a
    breakable."""
    boxes = [(d.mins, d.maxs) for d in sim.doors if (breakables and d.kind != "door") or player_can_open(d)]
    inside = np.zeros(len(mesh.faces), np.bool_)
    if not boxes or not len(mesh.faces):
        return with_faces(mesh, ~inside)
    corners = mesh.vertices[mesh.faces]
    tri_lo = corners.min(axis=1)
    tri_hi = corners.max(axis=1)
    lows = np.asarray([low for low, _ in boxes])
    highs = np.asarray([high for _, high in boxes])
    union_lo = lows.min(axis=0) - _DOOR_BOX_SLACK
    union_hi = highs.max(axis=0) + _DOOR_BOX_SLACK
    cand = np.flatnonzero(((tri_lo >= union_lo) & (tri_hi <= union_hi)).all(axis=1))
    if cand.size:
        c_lo = tri_lo[cand]
        c_hi = tri_hi[cand]
        for low, high in boxes:
            a, b = np.array(low), np.array(high)
            hit = np.flatnonzero(((c_lo >= a - _DOOR_BOX_SLACK) & (c_hi <= b + _DOOR_BOX_SLACK)).all(axis=1))
            if not hit.size:
                continue
            face_idx = cand[hit]
            fc = corners[face_idx]
            normals = np.cross(fc[:, 1] - fc[:, 0], fc[:, 2] - fc[:, 0])
            # A face of the frame can lie on the box too: it faces the door, and the door's own faces look out.
            on_low = (np.abs(fc - a) <= _DOOR_BOX_SLACK).all(axis=1) & (normals > 0)
            on_high = (np.abs(fc - b) <= _DOOR_BOX_SLACK).all(axis=1) & (normals < 0)
            flat = np.abs(normals) > 0.99 * np.linalg.norm(normals, axis=1, keepdims=True)
            inside[face_idx] |= ~((on_low | on_high) & flat).any(axis=1)
    if not inside.any():
        return mesh
    return with_faces(mesh, ~inside)


def with_faces(mesh: CollisionMesh, keep: npt.NDArray[np.bool_]) -> CollisionMesh:
    """`mesh` with the faces of `keep` only."""
    out = CollisionMesh(
        mesh.vertices,
        mesh.faces[keep],
        mesh.prop_faces[keep],
        mesh.clip_faces[keep],
        mesh.sheet_faces[keep],
        no_floor_faces=mesh.no_floor_faces[keep],
        glass_faces=mesh.glass_faces[keep],
        grate_faces=mesh.grate_faces[keep],
        pane_faces=mesh.pane_faces[keep],
        face_materials=mesh.face_materials[keep],
    )
    out.openings, out.walked = mesh.openings, mesh.walked
    return out


def _passable_through_doors(
    sim: SimMap, mesh: CollisionMesh, blocked: frozenset[tuple[int, int]], *, exact: bool
) -> frozenset[tuple[int, int]]:
    """`blocked` less the links that fail only because of an openable door or a breakable: those links are walked
    again on `mesh` without them, and stay blocked when they still fail."""
    doored = blocked & _door_links(sim)
    if not doored:
        return blocked
    edges = tuple(e for e in sim.edges if (e.source, e.target) in doored)
    open_mesh = without_doors(sim, mesh, breakables=True)
    if open_mesh is mesh:
        return blocked
    still = blocked_links(replace(sim, edges=edges, doors=()), open_mesh, exact=exact, _top_level=False)
    del open_mesh
    trim_heap()
    return (blocked - doored) | still


def dead_end_links(sim: SimMap, blocked: frozenset[tuple[int, int]]) -> frozenset[tuple[int, int]]:
    """The links outside `blocked` that lead into a dead end of `sim`: areas that a walk from the main part of the map
    (the largest one whose areas all lead to each other) enters and never leaves. A bot sent there stays for the rest
    of the round. A dead end from which a walk leads to an objective stays open: it is somewhere to go."""
    graph: nx.DiGraph[int] = nx.DiGraph()
    graph.add_nodes_from(area.id for area in sim.areas)
    graph.add_edges_from(
        (e.source, e.target) for e in sim.edges if e.kind == "ladder" or (e.source, e.target) not in blocked
    )
    main = max(nx.strongly_connected_components(graph), key=lambda part: (len(part), -min(part)), default=set())
    if len(main) < 2:
        return frozenset()
    dead = set(nx.descendants(graph, min(main))) - main
    inside = graph.subgraph(dead)
    for area in sorted(dead.intersection(a for stage in sim.stages for a in stage.objective_areas)):
        dead -= {area, *nx.ancestors(inside, area)}
    climbed = {(e.source, e.target) for e in sim.edges if e.kind == "ladder"}
    return frozenset((a, b) for a, b in graph.edges if b in dead and a not in dead and (a, b) not in climbed)


def route_blocks(sim: SimMap, mesh: CollisionMesh) -> frozenset[tuple[int, int]]:
    """The links of the whole map `sim` that no route takes: those its hull cannot pass (`blocked_links`) and those into
    a dead end (`dead_end_links`)."""
    blocked = blocked_links(sim, mesh)
    return blocked | dead_end_links(sim, blocked)


def _apply_links(sim: SimMap, blocked: frozenset[tuple[int, int]]) -> SimMap:
    total = len({(e.source, e.target) for e in sim.edges if e.kind != "ladder"})
    logger.info("route links of %s: %d of %d left out (the hull cannot pass them)", sim.map_name, len(blocked), total)
    checked = replace(sim, blocked_links=blocked)
    # A stage the nav mesh alone already leaves without a walk is not the hull's doing.
    for stage in sorted(set(cut_off_stages(checked)) - set(cut_off_stages(sim))):
        logger.warning(
            "%s stage %d: no walk the hull passes leads from the attacker spawn to the objective", sim.map_name, stage
        )
        areas = {a.id: a for a in sim.areas}
        for source, target in cut_off_gaps(checked, stage):
            logger.warning(
                "%s stage %d: the shortest walk to the objective needs the blocked link %d %s -> %d %s",
                sim.map_name,
                stage,
                source,
                tuple(round(c, 1) for c in areas[source].center),
                target,
                tuple(round(c, 1) for c in areas[target].center),
            )
    return checked


def with_hull_links(sim: SimMap, mesh: CollisionMesh, cache: Path | None = None) -> SimMap:
    """`sim` with the links its hull cannot pass left out of every route (`SimMap.blocked_links`).

    With `cache`, the links are read from `hull_links_path` when its stamp matches the map and the mesh, and
    otherwise built and written there (a folder that cannot be written is only logged). A stamp that does not
    match is logged as one line naming what differs."""
    stamp = _stamp(sim, mesh)
    path = None if cache is None else hull_links_path(cache, sim.map_name)
    blocked = _stored_links(sim, mesh, path, stamp)
    if blocked is None:
        blocked = route_blocks(sim, mesh)
        _store_links(sim, path, stamp, blocked)
    return _apply_links(sim, blocked)


def keep_hull_links(sim: SimMap, mesh: CollisionMesh, cache: Path, blocked: frozenset[tuple[int, int]]) -> SimMap:
    """`sim` as `with_hull_links` gives it when the links its routes leave out are `blocked`, which are written into
    `cache` for it."""
    _store_links(sim, hull_links_path(cache, sim.map_name), _stamp(sim, mesh), blocked)
    return _apply_links(sim, blocked)


def _build_links(
    sim: SimMap | tuple[Callable[..., tuple[SimMap, CollisionMesh]], Path, Path],
    mesh: CollisionMesh | None = None,
) -> tuple[frozenset[tuple[int, int]], float]:
    """`route_blocks` in a worker process, and the seconds it took there. A worker given a loader and two file
    paths reads its own map and mesh, so no parsed map is pickled across."""
    began = time.monotonic()
    if isinstance(sim, tuple):
        load, map_path, mesh_path = sim
        sim, mesh = load(map_path, mesh_path)
    assert mesh is not None
    return _blocked_links_and_clear(sim, mesh), time.monotonic() - began


def _blocked_links_and_clear(sim: SimMap, mesh: CollisionMesh) -> frozenset[tuple[int, int]]:
    """`route_blocks`, then JAX's compiled functions dropped: each map's tiles give new block shapes, and the
    programs compiled for one map would otherwise stay in memory while the next map is built."""
    try:
        return route_blocks(sim, mesh)
    finally:
        with JAX_DEVICE_LOCK:
            jax.clear_caches()


def _cgroup_number(path: Path) -> int | None:
    """The integer in a cgroup file, or None when the file is missing or holds `max`."""
    try:
        return int(path.read_text(encoding="ascii").split()[0])
    except (OSError, ValueError, IndexError):
        return None


def container_limits(
    cgroup: Path = Path("/sys/fs/cgroup"), meminfo: Path = Path("/proc/meminfo")
) -> tuple[int, int | None]:
    """The CPUs and the free memory in bytes this process may use. A container sees the node's CPU count and
    `MemAvailable`, so the cgroup's CPU quota and memory limit (version 2) bound them. The memory is None when
    nothing limits it."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    try:
        quota, period = cgroup.joinpath("cpu.max").read_text(encoding="ascii").split()[:2]
        cpus = max(1, min(cpus, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    free: int | None = None
    try:
        for line in meminfo.read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                free = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    limit = _cgroup_number(cgroup / "memory.max")
    if limit is not None:
        left = max(0, limit - (_cgroup_number(cgroup / "memory.current") or 0))
        free = left if free is None else min(free, left)
    return cpus, free


SYSFS_CPU: Final = Path("/sys/devices/system/cpu")


def physical_cores(sysfs: Path | None = None) -> int:
    """The physical cores among the CPUs this process may use: hardware threads that share a core count once.
    A CPU whose topology is unreadable counts as its own core."""
    sysfs = SYSFS_CPU if sysfs is None else sysfs
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1
    cores: set[str] = set()
    for cpu in cpus:
        try:
            cores.add(
                sysfs.joinpath(f"cpu{cpu}", "topology", "thread_siblings_list").read_text(encoding="ascii").strip()
            )
        except OSError:
            cores.add(f"cpu{cpu}")
    return max(1, len(cores))


def build_bytes(faces: int) -> int:
    """The memory (bytes) a process is planned for when it builds the links of a map whose mesh has `faces`."""
    return max(_WORKER_BYTES, _WORKER_FIXED_BYTES + _WORKER_BYTES_PER_FACE * faces)


def worker_count(
    builds: int,
    memory_per_worker: int = _WORKER_BYTES,
    cgroup: Path = Path("/sys/fs/cgroup"),
    meminfo: Path = Path("/proc/meminfo"),
) -> int:
    """How many processes build `builds` maps: no more than the physical cores, and no more than the free memory holds,
    both as the container's limits allow. `MAPGEN_HULL_LINK_WORKERS`, when set to a number, caps the count."""
    cpus, free = container_limits(cgroup, meminfo)
    if free is None:
        free = memory_per_worker
    count = min(builds, cpus, physical_cores(), free // memory_per_worker)
    cap = os.environ.get(WORKERS_CAP_ENV, "")
    if cap.isdigit():
        count = min(count, int(cap))
    return max(1, count)


def device_bytes() -> int | None:
    """The memory of the accelerator JAX uses (bytes), from the share this process may take; None on the CPU or
    when the device does not say."""
    if jax.default_backend() == "cpu":
        return None
    stats = jax.devices()[0].memory_stats() or {}
    limit = stats.get("bytes_limit")
    if not isinstance(limit, int) or limit <= 0:
        return None
    try:
        share = float(os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", _JAX_DEFAULT_FRACTION))
    except ValueError:
        return None
    return int(limit / share) if 0 < share <= 1 else None


@contextlib.contextmanager
def _worker_environment(
    device: int | None = None, worker_bytes: int = _DEVICE_WORKER_BYTES, ray_threads: int | None = None
) -> Generator[None]:
    """The environment the pool's workers start with. Each worker is single-threaded and the pool is sized to the
    physical cores: workers that each run several compute or BLAS threads fight over the cores and run several
    times slower than one alone. With `device` (the accelerator's memory, bytes), the workers build on the
    accelerator, each allocating as it goes and capped at `worker_bytes` of it; otherwise they run on the
    CPU, whatever the parent uses."""
    settings = {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "XLA_FLAGS": " ".join(
            filter(
                None,
                [os.environ.get("XLA_FLAGS"), "--xla_cpu_multi_thread_eigen=false", "intra_op_parallelism_threads=1"],
            )
        ),
    }
    if ray_threads is not None:
        settings["MAPGEN_RAY_THREADS"] = str(ray_threads)
    if device is None:
        settings["JAX_PLATFORMS"] = "cpu"
    else:
        settings["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        settings["XLA_PYTHON_CLIENT_MEM_FRACTION"] = f"{min(1.0, worker_bytes / device):.4f}"
        if "TF_GPU_ALLOCATOR" not in os.environ:
            settings["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
        settings["XLA_FLAGS"] = ensure_xla_flag(settings["XLA_FLAGS"], EXPORT_AUTOTUNE_FLAG)
    saved = {key: os.environ.get(key) for key in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _is_device_out_of_memory(error: BaseException) -> bool:
    """Whether a worker's failure is the accelerator running out of memory (XLA reports `RESOURCE_EXHAUSTED`)."""
    text = str(error)
    return "RESOURCE_EXHAUSTED" in text or "Out of memory" in text


def is_device_out_of_memory(error: BaseException) -> bool:
    """Whether a worker's failure is the accelerator running out of memory."""
    return _is_device_out_of_memory(error)


@contextlib.contextmanager
def _no_preallocation() -> Generator[None]:
    """JAX allocates on demand while the block runs, if it has not started its backend yet."""
    saved = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("XLA_PYTHON_CLIENT_PREALLOCATE", None)
        else:
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = saved


def export_pool(maps: int, jobs: int | None = None, *, uses_device: bool = True) -> tuple[int, int | None]:
    """The processes that export `maps` maps at once and the accelerator memory (bytes) their workers share, or
    None on the CPU. `jobs` sets the count; by default `worker_count` does. On an accelerator the count never
    exceeds what the device's budget holds, and one process does it all when the device does not tell its memory.
    With `uses_device` false the workers never touch the device, so it is not asked and sets no cap. The device is
    asked without a preallocation, so this process does not hold most of it while the workers run."""
    if uses_device:
        with _no_preallocation():
            device = device_bytes()
    else:
        device = None
    count = worker_count(maps, _EXPORT_WORKER_BYTES) if jobs is None else max(1, jobs)
    if uses_device and jax.default_backend() != "cpu":
        count = (
            1
            if device is None
            else min(count, max(1, min(_DEVICE_BUILD_BYTES, device) // _EXPORT_DEVICE_PROCESS_BYTES))
        )
    return max(1, min(count, maps)), device


def pool_environment(device: int | None, processes: int = 1) -> contextlib.AbstractContextManager[None]:
    """The environment for the `processes` workers of a pool: one compute thread each and, on an accelerator
    (`device`), a share of its memory each; on the CPU, JAX stays on the CPU. Each worker casts the rays of its
    map on its share of the container's cores (`ray_thread_budget`)."""
    return _worker_environment(device, _EXPORT_DEVICE_WORKER_BYTES, ray_thread_budget(processes))


def ray_thread_budget(processes: int, cores: int | None = None) -> int:
    """The threads each of `processes` workers casts rays on: the container's cores (its CPU quota counts)
    shared between them, at least one."""
    return max(1, (container_limits()[0] if cores is None else cores) // max(1, processes))


def with_hull_links_many(
    sources: Mapping[str, tuple[SimMap, CollisionMesh]],
    cache: Path | None = None,
    processes: int | None = None,
    files: Mapping[str, tuple[Path, Path]] | None = None,
    load: Callable[[Path, Path], tuple[SimMap, CollisionMesh]] | None = None,
) -> dict[str, SimMap]:
    """`with_hull_links` of every map in `sources` (name -> (map, mesh)): the maps whose stored links are stale
    or missing are built in separate processes (`processes`, default `worker_count`, and on an accelerator no more
    than `_DEVICE_BUILD_BYTES` of its memory holds), the rest are read."""
    stamps = {name: _stamp(sim, mesh) for name, (sim, mesh) in sources.items()}
    paths = {
        name: None if cache is None else hull_links_path(cache, sim.map_name) for name, (sim, _) in sources.items()
    }
    blocked: dict[str, frozenset[tuple[int, int]]] = {}
    for name, (sim, mesh) in sources.items():
        stored = _stored_links(sim, mesh, paths[name], stamps[name])
        if stored is not None:
            blocked[name] = stored
    missing = sorted(set(sources) - set(blocked))
    # On an accelerator the workers build on it, as many as its memory budget holds; when the device does not
    # tell its memory, one process builds every map.
    device = device_bytes() if missing else None
    on_device = jax.default_backend() != "cpu"
    # The pool is planned for its biggest map, since the biggest maps run first and together.
    biggest = max((build_bytes(len(sources[n][1].faces)) for n in missing), default=_WORKER_BYTES)
    most = worker_count(len(missing), biggest)
    if on_device:
        most = 1 if device is None else min(most, min(_DEVICE_BUILD_BYTES, device) // _DEVICE_PROCESS_BYTES)
    workers = min(len(missing), processes or most)
    if workers > 1:
        logger.info("building the hull links of %d maps in %d processes", len(missing), workers)

        # Workers start fresh: a forked process would carry the parent's device state.
        def _job(name: str) -> tuple[Any, ...]:
            if files is not None and load is not None and name in files:
                return ((load, *files[name]),)
            return sources[name]

        spawn = multiprocessing.get_context("spawn")
        with (
            _worker_environment(device),
            # A fresh worker for each map, so what one map leaves in a worker's memory never adds to the next.
            worker_pool(ProcessPoolExecutor, workers, mp_context=spawn, max_tasks_per_child=1) as pool,
        ):
            # The biggest meshes first, so one big map does not start last and set the total.
            order = sorted(missing, key=lambda n: (-len(sources[n][1].faces), n))
            futures = {pool.submit(_build_links, *_job(name)): name for name in order}
            failure: BaseException | None = None
            out_of_memory: list[str] = []
            # Each map is kept as soon as it is built, so a run that fails or is stopped keeps the finished ones.
            for future in as_completed(futures):
                name = futures[future]
                try:
                    blocked[name], seconds = future.result()
                except Exception as error:
                    if _is_device_out_of_memory(error):
                        out_of_memory.append(name)
                    else:
                        failure = failure or error
                    continue
                setuptiming.record("hull_links_build", seconds, name, process=True)
                _store_links(sources[name][0], paths[name], stamps[name], blocked[name])
        if failure is not None:
            raise failure
        # A map too big for its worker's share of the device is built here, where it has the whole device.
        for name in sorted(out_of_memory):
            logger.warning("the worker for %s ran out of device memory; building it in this process", name)
            with setuptiming.timed("hull_links_build", name):
                blocked[name] = _blocked_links_and_clear(*sources[name])
            _store_links(sources[name][0], paths[name], stamps[name], blocked[name])
    else:
        for name in missing:
            with setuptiming.timed("hull_links_build", name):
                blocked[name] = _blocked_links_and_clear(*sources[name])
            _store_links(sources[name][0], paths[name], stamps[name], blocked[name])
    return {name: _apply_links(sources[name][0], blocked[name]) for name in sorted(sources)}


def cut_off_stages(sim: SimMap) -> list[int]:
    """The stages of `sim` with an objective and an attacker spawn where no route (`SimMap.graph`) leads from a
    spawn area to an objective area."""
    graph = sim.graph("human")
    out = []
    for k, stage in enumerate(sim.stages):
        if stage.attacker_spawn is None:
            continue
        spawns = [a for a in stage.attacker_spawn.nav_areas if a in graph]
        goals = set(stage.objective_areas)
        if not spawns or not goals:
            continue
        reached = set(spawns).union(*(nx.descendants(graph, a) for a in spawns))
        if not reached & goals:
            out.append(k)
    return out


def cut_off_gaps(sim: SimMap, stage: int) -> list[tuple[int, int]]:
    """The links the hull blocks that the shortest walk from a spawn area of `stage` to an objective area crosses,
    in walk order, where a blocked link costs a whole unit and any other link almost nothing: the fewest gaps to
    close to give the stage a walk. Empty when the stage has no spawn or objective, or no walk over the nav
    links at all."""
    spec = sim.stages[stage]
    if spec.attacker_spawn is None:
        return []
    full = replace(sim, blocked_links=frozenset()).graph("human")
    spawns = [a for a in spec.attacker_spawn.nav_areas if a in full]
    goals = [a for a in spec.objective_areas if a in full]
    if not spawns or not goals:
        return []
    source, sink = -1, -2  # area ids are never negative
    for a in spawns:
        full.add_edge(source, a, weight=0.0)
    for a in goals:
        full.add_edge(a, sink, weight=0.0)
    for a, b in full.edges:
        if "weight" not in full.edges[a, b]:
            full.edges[a, b]["weight"] = 1.0 if (a, b) in sim.blocked_links else 1e-3
    try:
        path = nx.dijkstra_path(full, source, sink, weight="weight")
    except nx.NetworkXNoPath:
        return []
    return [(a, b) for a, b in pairwise(path) if (a, b) in sim.blocked_links]


__all__ = [
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "blocked_links",
    "build_bytes",
    "cut_off_gaps",
    "cut_off_stages",
    "dead_end_links",
    "hull_links_path",
    "passable_links",
    "with_hull_links",
    "with_hull_links_many",
    "worker_count",
]
