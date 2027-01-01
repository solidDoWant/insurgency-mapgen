"""Links that lead up a ledge at the border of their two areas, left out of every route.

`mapgen.sim.hullroutes` walks a link that its straight walk fails in two halves: from the near centre to the border,
and from the border to the far centre. The second half starts on the far area's floor, so nothing walked from one floor
up to the other: a ledge of 36 units between two areas passed, and a bot sent over it stood at its foot for good. Here
the second half starts where the first one ended. Only links whose far floor is higher at the border can be wrong in
that way, a few hundred of a map's thousands. They are walked again when a map is loaded, whatever its export holds,
and the closed ones are kept beside the map files (`border_ledges_path`), so that is done once per map.
"""

from __future__ import annotations

import functools
import hashlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.analyze.output import dumps
from mapgen.atomic import write_bytes_atomic
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import hullfield, hullroutes, setuptiming
from mapgen.sim.gpu_raytrace import JAX_DEVICE_LOCK
from mapgen.sim.map import SimArea, SimMap, sim_cache_dir

logger = logging.getLogger(__name__)

# A border whose floors, as the areas' own planes give them, rise by no more than this (units) is not walked again.
# Half a step: the planes of a stair or a slope miss its floor by less than that.
RISE: Final = hullfield.STEP_HEIGHT / 2
# Links whose fields are filled and walked together: bounds the memory.
_TOGETHER: Final = 64
_TOGETHER_GPU: Final = 256
SCHEMA_NAME: Final = "mapgen-border-ledges"
SCHEMA_VERSION: Final = 1
_SHIFTS: Final = ((0.0, 0.0), *hullroutes._GRID_SHIFTS)

type _Points = npt.NDArray[np.float32]


@jax.jit
def _floors_at(floors: jax.Array, free: jax.Array, origins: jax.Array, feet: jax.Array) -> jax.Array:
    """The height a hull stands on at each of `feet` (field, place, 3), on the field of its row."""

    def one(field: jax.Array, foot: jax.Array) -> Any:
        grid = (floors, free, origins[field], field)
        return hullfield._fits(grid, foot[2], foot[:2], hullfield.STANCE_HEIGHTS[0], hullfield.STEP_HEIGHT)[1]

    result: jax.Array = jax.vmap(lambda k, row: jax.vmap(lambda foot: one(k, foot))(row))(
        jnp.arange(feet.shape[0]), feet
    )
    return result


@jax.jit
def _floors_at_flat(  # noqa: PLR0917
    flat_floors: jax.Array,
    flat_free: jax.Array,
    origins: jax.Array,
    offsets: jax.Array,
    nxs: jax.Array,
    nys: jax.Array,
    feet: jax.Array,
) -> jax.Array:
    """The height a hull stands on at each of `feet` (field, place, 3), on flat-indexed fields."""

    def one(origin: jax.Array, offset: jax.Array, nx: jax.Array, ny: jax.Array, row: jax.Array) -> jax.Array:
        grid = (flat_floors, flat_free, origin, offset, nx, ny)
        return jax.vmap(
            lambda foot: hullfield._fits(grid, foot[2], foot[:2], hullfield.STANCE_HEIGHTS[0], hullfield.STEP_HEIGHT)[1]
        )(row)

    result: jax.Array = jax.vmap(one)(origins, offsets, nxs, nys, feet)
    return result


def _flat_batch_cap(n: int) -> int:
    """Power-of-4 batch cap for `_floors_at_flat` (`64, 256, ...`) to keep XLA compilations minimal."""
    cap = _TOGETHER
    while cap < n:
        cap <<= 2
    return cap


def _settled(grids: Sequence[tuple[Any, ...]], feet: _Points) -> _Points:
    """`feet` (link, place, 3) at the height of the floor a hull stands on there, each link on its own field."""
    if grids and all(len(g) == 6 for g in grids):
        z = np.full(feet.shape[:2], -np.inf, np.float32)
        groups: dict[int, list[int]] = {}
        for k, g in enumerate(grids):
            groups.setdefault(id(g[0]), []).append(k)
        pending: list[tuple[jax.Array, list[int]]] = []
        with JAX_DEVICE_LOCK:
            for members in groups.values():
                flat_floors, flat_free = grids[members[0]][0], grids[members[0]][1]
                n = len(members)
                pad_n = _flat_batch_cap(n) - n
                origins = np.pad(np.stack([np.asarray(grids[k][2], np.float32) for k in members]), ((0, pad_n), (0, 0)))
                offsets = np.pad(np.array([int(grids[k][3]) for k in members], np.int32), (0, pad_n))
                nxs = np.pad(np.array([int(grids[k][4]) for k in members], np.int32), (0, pad_n), constant_values=1)
                nys = np.pad(np.array([int(grids[k][5]) for k in members], np.int32), (0, pad_n), constant_values=1)
                padded_feet = np.pad(feet[members], ((0, pad_n), (0, 0), (0, 0)))
                put = jax.device_put((origins, offsets, nxs, nys, padded_feet))
                pending.append((_floors_at_flat(flat_floors, flat_free, *put), members))
            if pending:
                host_heights = jax.device_get([item[0] for item in pending])
                for (_, members), heights in zip(pending, host_heights, strict=True):
                    z[members] = np.asarray(heights)[: len(members)]
        return np.concatenate([feet[..., :2], np.where(np.isfinite(z), z, feet[..., 2])[..., None]], axis=-1)

    bucket = hullroutes._GRID_BUCKET
    nx, ny = (max(-(-np.shape(g[0])[k] // bucket) * bucket for g in grids) for k in (0, 1))

    def stacked(which: int, fill: float) -> npt.NDArray[np.float32]:
        out = np.full((_TOGETHER, nx, ny, hullfield.LAYERS), fill, np.float32)
        for k, grid in enumerate(grids):
            part = np.asarray(grid[which])
            out[k, : part.shape[0], : part.shape[1]] = part
        return out

    rows = ((0, _TOGETHER - len(grids)), (0, 0))
    origins = np.pad(np.stack([np.asarray(g[2]) for g in grids]), rows)
    stacked_floors = stacked(0, -np.inf)
    stacked_free = stacked(1, 0.0)
    padded_feet = np.pad(feet, (*rows, (0, 0)))
    with JAX_DEVICE_LOCK:
        heights = _floors_at(stacked_floors, stacked_free, origins, padded_feet)
        z = np.asarray(heights)[: len(grids)]
    return np.concatenate([feet[..., :2], np.where(np.isfinite(z), z, feet[..., 2])[..., None]], axis=-1)


@functools.partial(jax.jit, static_argnames="strides")
def _climbed_batch_flat(  # noqa: PLR0917
    flat_floors: jax.Array,
    flat_free: jax.Array,
    origins: jax.Array,
    offsets: jax.Array,
    nxs: jax.Array,
    nys: jax.Array,
    near_centers: jax.Array,
    far_centers: jax.Array,
    borders: jax.Array,
    move: jax.Array,
    *,
    strides: int,
) -> jax.Array:
    """Fused settle + straight walk + portal walks + start standing check over flat-indexed buffers."""

    def one(  # noqa: PLR0917
        origin: jax.Array,
        offset: jax.Array,
        nx: jax.Array,
        ny: jax.Array,
        near_c: jax.Array,
        far_c: jax.Array,
        border_pts: jax.Array,
    ) -> jax.Array:
        grid = (flat_floors, flat_free, origin, offset, nx, ny)
        straight = hullfield.link_passable(grid, near_c, far_c, hullfield.STANCE_HEIGHTS[0], strides, moves=move)
        stood, _ = hullfield._fits(grid, near_c[2], near_c[:2], hullfield.STANCE_HEIGHTS[0], hullfield.STEP_HEIGHT)

        def settle_one(foot: jax.Array) -> jax.Array:
            z = hullfield._fits(grid, foot[2], foot[:2], hullfield.STANCE_HEIGHTS[0], hullfield.STEP_HEIGHT)[1]
            return foot.at[2].set(jnp.where(jnp.isfinite(z), z, foot[2]))

        middle = jax.vmap(settle_one)(border_pts)
        first_ok = jax.vmap(
            lambda b: hullfield.link_passable(grid, near_c, b, hullfield.STANCE_HEIGHTS[0], strides, moves=move)
        )(border_pts)
        second_ok = jax.vmap(
            lambda m: hullfield.link_passable(grid, m, far_c, hullfield.STANCE_HEIGHTS[0], strides, moves=move)
        )(middle)
        through = (first_ok | ~stood) & second_ok
        return straight | jnp.any(through)

    result: jax.Array = jax.vmap(one)(origins, offsets, nxs, nys, near_centers, far_centers, borders)
    return result


def _climbed_flat_groups(
    grids: Sequence[tuple[Any, ...]],
    near_centers: _Points,
    far_centers: _Points,
    borders: _Points,
    strides: int,
) -> npt.NDArray[np.bool_]:
    """Run fused `_climbed_batch_flat` across flat-indexed grids with pipelined launches and a single D2H sync."""
    on_gpu = jax.default_backend() == "gpu"
    compiled_strides = hullroutes._step_bucket(strides, on_gpu=on_gpu)
    move_i32 = np.int32(strides)
    groups: dict[int, list[int]] = {}
    for k, g in enumerate(grids):
        groups.setdefault(id(g[0]), []).append(k)
    out = np.zeros(len(grids), np.bool_)
    pending: list[tuple[jax.Array, list[int]]] = []
    with JAX_DEVICE_LOCK:
        for members in groups.values():
            flat_floors, flat_free = grids[members[0]][0], grids[members[0]][1]
            n = len(members)
            pad_n = _flat_batch_cap(n) - n
            origins = np.pad(np.stack([np.asarray(grids[k][2], np.float32) for k in members]), ((0, pad_n), (0, 0)))
            offsets = np.pad(np.array([int(grids[k][3]) for k in members], np.int32), (0, pad_n))
            nxs = np.pad(np.array([int(grids[k][4]) for k in members], np.int32), (0, pad_n), constant_values=1)
            nys = np.pad(np.array([int(grids[k][5]) for k in members], np.int32), (0, pad_n), constant_values=1)
            near_p = np.pad(near_centers[members], ((0, pad_n), (0, 0)))
            far_p = np.pad(far_centers[members], ((0, pad_n), (0, 0)))
            borders_p = np.pad(borders[members], ((0, pad_n), (0, 0), (0, 0)))
            put = jax.device_put((origins, offsets, nxs, nys, near_p, far_p, borders_p))
            pending.append(
                (_climbed_batch_flat(flat_floors, flat_free, *put, move_i32, strides=compiled_strides), members)
            )
        if pending:
            host_results = jax.device_get([item[0] for item in pending])
            for (_, members), passed in zip(pending, host_results, strict=True):
                out[members] = np.asarray(passed)[: len(members)]
    return out


def _link_portals(
    areas: Mapping[int, SimArea],
    links: Sequence[tuple[int, int]],
) -> list[tuple[tuple[int, int], npt.NDArray[np.float32]]]:
    """Packed `(P, 2, 3)` float32 portal endpoints for each link that shares a border, caching per-area plane fits."""
    use_cached = vars(hullroutes).get("_portals") is hullroutes._DEFAULT_PORTALS
    area_cache: dict[
        int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], tuple[float, float, float, float, float], float]
    ] = {}
    out: list[tuple[tuple[int, int], npt.NDArray[np.float32]]] = []
    for a, b in links:
        if use_cached:
            packed = hullroutes._portals_from_cached(areas[a], areas[b], area_cache)
            if packed is not None:
                out.append(((a, b), packed))
        elif raw := hullroutes._portals(areas[a], areas[b]):
            out.append(((a, b), np.asarray(raw, np.float32)))
    return out


def _climbed(
    triangles: hullfield.MeshTriangles, areas: Mapping[int, SimArea], links: Sequence[tuple[int, int]]
) -> npt.NDArray[np.bool_]:
    """Whether a standing hull walks each of `links`, straight or through the border, with the grid at any of its
    places. All of `links` share a border."""
    good = np.zeros(len(links), np.bool_)
    centers = np.array([[areas[a].center, areas[b].center] for a, b in links], np.float32)
    borders = np.stack([p[:, 0] for _, p in _link_portals(areas, links)]).astype(np.float32)
    strides = 1 << (max(hullroutes._strides(c[:1], c[1:]) for c in centers) - 1).bit_length()
    batch = _TOGETHER_GPU if jax.default_backend() == "gpu" else _TOGETHER
    for shift in _SHIFTS:
        left = np.flatnonzero(~good)
        if not len(left):
            break
        for first in range(0, len(left), batch):
            some = left[first : first + batch]
            places = np.concatenate([centers[some], borders[some]], axis=1).astype(np.float64)
            low, high = places.min(axis=1), places.max(axis=1)
            around = np.concatenate([low[:, :2] - hullfield.PAD, high[:, :2] + hullfield.PAD], axis=1)
            around += np.tile(shift, 2)
            spans = np.stack([low[:, 2] - hullfield.PAD * 4, high[:, 2] + hullfield.PAD * 1.5], axis=1)
            requests = [(box, (float(a), float(b))) for box, (a, b) in zip(around, spans.tolist(), strict=True)]
            grids = hullroutes._grids_for_requests(triangles, requests)
            if grids and all(hullroutes._is_flat_grid(g) for g in grids):
                good[some] = _climbed_flat_groups(grids, centers[some, 0], centers[some, 1], borders[some], strides)
                continue
            count = borders.shape[1]
            near, far = (np.repeat(centers[some, k : k + 1], count, axis=1) for k in (0, 1))
            middle = _settled(grids, borders[some])
            jobs: list[tuple[Any, _Points, _Points, int]] = [
                (g, centers[k : k + 1, 0], centers[k : k + 1, 1], strides) for g, k in zip(grids, some, strict=True)
            ]
            for begins, ends in ((near, borders[some]), (middle, far)):
                jobs += [(g, begins[i], ends[i], strides) for i, g in enumerate(grids)]
            walked = hullroutes._walk_jobs(jobs)
            stands = hullroutes._standing_jobs([(g, centers[k : k + 1, 0]) for g, k in zip(grids, some, strict=True)])
            n = len(some)
            for i, k in enumerate(some):
                through = (walked[n + i] | ~stands[i]) & walked[2 * n + i]
                good[k] = bool(walked[i].any() or through.any())
    return good


def _shut(sim: SimMap, mesh: CollisionMesh, links: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """The links of `links` that nobody walks: not on the field, and not with the player's exact box either."""
    if not links:
        return []
    areas = {a.id: a for a in sim.areas}
    triangles = hullfield.mesh_triangles(mesh)
    failed = [link for link, good in zip(links, _climbed(triangles, areas, links), strict=True) if not good]
    return sorted(set(failed) - hullroutes._walked_exactly(triangles, areas, failed))


def rising_links(sim: SimMap) -> list[tuple[int, int]]:
    """The open links of `sim` whose far floor is over `RISE` higher at the border of the two areas."""
    areas = {a.id: a for a in sim.areas}
    links = {(e.source, e.target) for e in sim.edges if e.kind != "ladder" and not e.way_out} - sim.blocked_links
    return [
        link
        for link, portals in _link_portals(areas, sorted(links))
        if bool((portals[:, 1, 2] - portals[:, 0, 2] > RISE).any())
    ]


def border_ledges_path(folder: Path, map_name: str) -> Path:
    """Where the links that `without_border_ledges` closes on a map are kept, beside its hull links."""
    return folder / f"{map_name}.borderledges.json"


def _stamp(sim: SimMap, mesh: CollisionMesh) -> dict[str, object]:
    return {
        **hullroutes._stamp(sim, mesh),
        "schema": SCHEMA_NAME,
        "version": SCHEMA_VERSION,
        "blocked_sha256": hashlib.sha256(repr(sorted(sim.blocked_links)).encode()).hexdigest(),
        "rule": repr((RISE, hullfield.STEP_HEIGHT, hullfield.CELL)),
    }


def _ledges(sim: SimMap, mesh: CollisionMesh) -> frozenset[tuple[int, int]]:
    """The open links of `sim` up a ledge at their border. A link through a door that opens is walked without it."""
    shut = set(_shut(sim, mesh, rising_links(sim)))
    doored = shut & hullroutes._door_links(sim)
    if doored:
        opened = hullroutes.without_doors(sim, mesh, breakables=True)
        shut = (shut - doored) | set(_shut(sim, opened, sorted(doored)))
    return frozenset(shut)


def _document(stamp: dict[str, object], shut: frozenset[tuple[int, int]]) -> dict[str, object]:
    return {**stamp, "blocked": [list(link) for link in sorted(shut)]}


def keep_border_ledges(sim: SimMap, mesh: CollisionMesh, folder: Path, shut: frozenset[tuple[int, int]]) -> None:
    """Write `shut`, the links of `sim` up a ledge, into `folder`, where `without_border_ledges` finds them."""
    _keep(border_ledges_path(folder, sim.map_name), _document(_stamp(sim, mesh), shut))


def _keep(path: Path, document: dict[str, object]) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(path, dumps(document))
    except OSError as error:
        logger.info("cannot keep the border ledges in %s: %s", path, error)
        return False
    return True


def without_border_ledges(sim: SimMap, mesh: CollisionMesh, cache: Path | None = None) -> SimMap:
    """`sim`, a map with its climbs and its hull links (`hullroutes.with_hull_links`), with the links closed that lead
    up a ledge at their border which no hull walks up. `cache` is the folder that keeps them; when nobody may write
    there, as in a finished export, the simulator's own cache does (`sim_cache_dir`)."""
    folders = [] if cache is None else list(dict.fromkeys((cache, sim_cache_dir())))
    paths, stamp = [border_ledges_path(folder, sim.map_name) for folder in folders], _stamp(sim, mesh)
    shut = None
    for path in paths:
        if shut is None and path.is_file():
            shut = hullroutes._stored_links(sim, mesh, path, stamp)
    if shut is None:
        with setuptiming.timed("border_ledges", sim.map_name):
            shut = _ledges(sim, mesh)
        if paths and not any(_keep(path, _document(stamp, shut)) for path in paths):
            logger.warning("the border ledges of %s are kept nowhere: each run walks them again", sim.map_name)
    logger.info("border ledges of %s: %d links closed", sim.map_name, len(shut))
    if not shut:
        return sim
    closed = replace(sim, blocked_links=sim.blocked_links | shut)
    for stage in sorted(set(hullroutes.cut_off_stages(closed)) - set(hullroutes.cut_off_stages(sim))):
        logger.warning("%s stage %d: only a way up a ledge leads to the objective", sim.map_name, stage)
    return closed


__all__ = ["RISE", "border_ledges_path", "keep_border_ledges", "rising_links", "without_border_ledges"]
