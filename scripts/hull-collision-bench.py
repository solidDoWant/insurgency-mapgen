"""Prototype and speed measure of hull collision in the level-0 mover (not wired into the sim yet).

Two forms of "a bot's hull cannot end a tick inside solid space", each with step-up, floor snap and a slide
along one axis when the move is blocked:

- ``field``: a layered height field per region, built once from the collision mesh with vertical rays at
  ``--cell`` spacing: for each cell up to ``LAYERS`` walkable floors and the free height above each. A move
  reads the cells under the hull's footprint: O(1) per bot.
- ``brute``: every triangle of the region's mesh against the hull's box at the end of the move: O(triangles)
  per bot.

It times one level-0 environment step (the current mover, scripted policy) on regions of the exported region
files, and each collision form on the same batch of positions, and prints JSON. The collision cost adds to the
step cost; the ratio is what to compare between machines.

Usage: uv run python scripts/hull-collision-bench.py --regions DIR [--maps a,b] [--batch 64,512]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import trimesh

from mapgen.sim import level0env
from mapgen.sim.level0env import Level0Config
from mapgen.sim.regions import Region, load_exported_sources

# Hull sizes (units). Source's default player hull is 32 x 32 and 72 tall standing, 36 crouched; the real
# Insurgency sizes (and prone) come from the engine before this is built out.
HALF_WIDTH = 16.0
STAND = 72.0
STEP = 18.0
LAYERS = 4
WALKABLE_NZ = 0.7


def _crop(region: Region, mesh: Any, pad: float) -> tuple[np.ndarray, np.ndarray]:
    """The region's xy box (padded) and the mesh triangles whose box meets it, with the region's z span."""
    assert region.bounds is not None
    lo = region.bounds[:, :2].min(0) - pad
    hi = region.bounds[:, 2:].max(0) + pad
    tri = mesh.vertices[mesh.faces]
    tlo, thi = tri.min(1), tri.max(1)
    zlo, zhi = float(region.centers[:, 2].min()) - 200.0, float(region.centers[:, 2].max()) + 300.0
    keep = (
        (thi[:, 0] >= lo[0])
        & (tlo[:, 0] <= hi[0])
        & (thi[:, 1] >= lo[1])
        & (tlo[:, 1] <= hi[1])
        & (thi[:, 2] >= zlo)
        & (tlo[:, 2] <= zhi)
    )
    return np.concatenate([lo, hi]), tri[keep]


def build_field(box: np.ndarray, tri: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Floors and free heights (nx x ny x LAYERS each; floors -inf where none) from vertical rays."""
    nx = int(np.ceil((box[2] - box[0]) / cell)) + 1
    ny = int(np.ceil((box[3] - box[1]) / cell)) + 1
    floors = np.full((nx, ny, LAYERS), -np.inf, np.float32)
    free = np.zeros((nx, ny, LAYERS), np.float32)
    if len(tri) == 0:
        return floors, free
    mesh = trimesh.Trimesh(tri.reshape(-1, 3), np.arange(len(tri) * 3).reshape(-1, 3), process=False)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nz = np.abs(normals[:, 2]) / np.maximum(np.linalg.norm(normals, axis=1), 1e-9)
    gx, gy = np.meshgrid(box[0] + np.arange(nx) * cell, box[1] + np.arange(ny) * cell, indexing="ij")
    top = float(tri[:, :, 2].max()) + 10.0
    origins = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, top)], 1)
    dirs = np.tile([0.0, 0.0, -1.0], (len(origins), 1))
    locs, rays, faces = mesh.ray.intersects_location(origins, dirs, multiple_hits=True)
    order = np.lexsort((locs[:, 2], rays))
    locs, rays, faces = locs[order], rays[order], faces[order]
    starts = np.searchsorted(rays, np.arange(len(origins) + 1))
    for r in range(len(origins)):
        zs = locs[starts[r] : starts[r + 1], 2]
        walk = nz[faces[starts[r] : starts[r + 1]]] >= WALKABLE_NZ
        found: list[tuple[float, float]] = []
        for k, z in enumerate(zs):
            if not walk[k] or (found and z - found[-1][0] < 1.0):
                continue
            above = zs[k + 1 :]
            above = above[above > z + 1.0]
            found.append((float(z), float(above[0] - z) if len(above) else 1e4))
        found = found[-LAYERS:]
        i, j = divmod(r, ny)
        for k, (z, h) in enumerate(found):
            floors[i, j, k], free[i, j, k] = z, h
    return floors, free


def _field_try(floors: Any, free: Any, origin: Any, cell: float, pos: Any, xy: Any) -> tuple[Any, Any]:
    """Whether a standing hull fits with its feet near `pos[2]` at `xy`, and the floor it then stands on."""
    span = int(round(2 * HALF_WIDTH / cell)) + 1
    base = jnp.floor((xy - HALF_WIDTH - origin) / cell).astype(jnp.int32)
    ii = jnp.clip(base[0] + jnp.arange(span), 0, floors.shape[0] - 1)
    jj = jnp.clip(base[1] + jnp.arange(span), 0, floors.shape[1] - 1)
    f = floors[ii[:, None], jj[None, :]]  # span x span x LAYERS
    h = free[ii[:, None], jj[None, :]]
    z = pos[2]
    reachable = f <= z + STEP
    support = jnp.max(jnp.where(reachable, f, -jnp.inf))
    rises = jnp.any((f > z + STEP) & (f < support + STAND))
    under = jnp.where(reachable, f, -jnp.inf)
    top = jnp.max(under, axis=-1)
    roof = jnp.take_along_axis(h, jnp.argmax(under, axis=-1)[..., None], -1)[..., 0] + top
    low_roof = jnp.any(jnp.isfinite(top) & (roof < support + STAND))
    return jnp.isfinite(support) & ~rises & ~low_roof, support


def field_move(floors: Any, free: Any, origin: Any, cell: float, pos: Any, delta: Any) -> Any:
    """The end of the move `delta` (xy) from `pos`: the whole move, else along x, else along y, else none."""
    tries = jnp.stack(
        [pos[:2] + delta, pos[:2] + delta * jnp.array([1.0, 0.0]), pos[:2] + delta * jnp.array([0.0, 1.0])]
    )
    ok, floor = jax.vmap(lambda xy: _field_try(floors, free, origin, cell, pos, xy))(tries)
    pick = jnp.argmax(ok)
    moved = jnp.where(ok[pick], tries[pick], pos[:2])
    return jnp.concatenate([moved, jnp.where(ok[pick], floor[pick], pos[2])[None]])


def brute_move(tlo: Any, thi: Any, pos: Any, delta: Any) -> Any:
    """The same rule against the triangles' boxes (conservative): a move is blocked when any box meets the
    hull's box above step height."""
    tries = jnp.stack(
        [pos[:2] + delta, pos[:2] + delta * jnp.array([1.0, 0.0]), pos[:2] + delta * jnp.array([0.0, 1.0])]
    )

    def fits(xy: Any) -> tuple[Any, Any]:
        lo = jnp.concatenate([xy - HALF_WIDTH, pos[2:3] + STEP])
        hi = jnp.concatenate([xy + HALF_WIDTH, pos[2:3] + STAND])
        hit = jnp.all((thi >= lo) & (tlo <= hi), axis=-1)
        under = jnp.all((thi[:, :2] >= xy - HALF_WIDTH) & (tlo[:, :2] <= xy + HALF_WIDTH), axis=-1)
        floor = jnp.max(jnp.where(under & (thi[:, 2] <= pos[2] + STEP), thi[:, 2], -jnp.inf))
        return ~jnp.any(hit), floor

    ok, floor = jax.vmap(fits)(tries)
    pick = jnp.argmax(ok)
    moved = jnp.where(ok[pick], tries[pick], pos[:2])
    return jnp.concatenate([moved, jnp.where(ok[pick], floor[pick], pos[2])[None]])


def bots_move(pos: Any, delta: Any) -> Any:
    """Bot-to-bot: each bot's move (N x 2) cut short where its hull box would overlap another bot's hull box
    (same feet height within a hull height), then the overlap that is left pushed apart along the axis of
    least overlap. O(N^2) per episode."""
    want = pos[:, :2] + delta
    gap = jnp.abs(want[:, None, :] - pos[None, :, :2])
    near_z = jnp.abs(pos[:, None, 2] - pos[None, :, 2]) < STAND
    others = ~jnp.eye(pos.shape[0], dtype=bool)
    hits = jnp.all(gap < 2 * HALF_WIDTH, axis=-1) & near_z & others
    moved = jnp.where(jnp.any(hits, axis=1)[:, None], pos[:, :2], want)
    diff = moved[:, None, :] - moved[None, :, :]
    over = jnp.maximum(2 * HALF_WIDTH - jnp.abs(diff), 0.0)
    overlap = jnp.all(over > 0, axis=-1) & near_z & others
    axis = jnp.argmin(over, axis=-1)
    push = jnp.where(jax.nn.one_hot(axis, 2) > 0, jnp.sign(diff) * over * 0.5, 0.0)
    moved = moved + jnp.sum(jnp.where(overlap[..., None], push, 0.0), axis=1)
    return jnp.concatenate([moved, pos[:, 2:]], axis=1)


def _best(call: Callable[[], Any], repeats: int) -> float:
    jax.block_until_ready(call())  # type: ignore[no-untyped-call]
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(call())  # type: ignore[no-untyped-call]
        best = min(best, time.perf_counter() - start)
    return best


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regions", type=Path, required=True, help="folder of exported region files")
    parser.add_argument("--maps", default="tell_coop,district_coop,revolt_coop,drycanal_coop")
    parser.add_argument("--region-count", type=int, default=8)
    parser.add_argument("--batch", default="64,512")
    parser.add_argument("--cell", type=float, default=8.0)
    parser.add_argument("--bots", default="8,16", help="bots per episode for the bot-to-bot measure")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args(argv)
    sources = load_exported_sources(args.regions, args.maps.split(","))
    out: dict[str, Any] = {"device": str(jax.devices()[0]), "machine": platform.machine(), "cell": args.cell}
    rows = []
    for batch in (int(b) for b in args.batch.split(",")):
        config = Level0Config(batch=batch, region_sources=sources, region_count=args.region_count, held_out=())
        regions = [m for m in config.maps() if isinstance(m, Region)]
        state, obs = level0env.reset(jax.random.key(0), config)
        action = level0env.scripted_policy(obs, jax.random.key(1))
        step = jax.jit(level0env.step)
        step_s = _best(lambda: step(state, action).state.motors.position, args.repeats)

        built = time.perf_counter()
        crops = [_crop(r, sources[r.map_name].mesh, 64.0) for r in regions]
        fields = [build_field(box, tri, args.cell) for box, tri in crops]
        build_s = time.perf_counter() - built
        nx = max(f.shape[0] for f, _ in fields)
        ny = max(f.shape[1] for f, _ in fields)
        floors = np.full((len(fields), nx, ny, LAYERS), -np.inf, np.float32)
        free = np.zeros((len(fields), nx, ny, LAYERS), np.float32)
        for i, (f, h) in enumerate(fields):
            floors[i, : f.shape[0], : f.shape[1]], free[i, : f.shape[0], : f.shape[1]] = f, h
        origins = np.array([box[:2] for box, _ in crops], np.float32)
        tcount = max(len(t) for _, t in crops)
        tlo = np.full((len(crops), tcount, 3), 1e9, np.float32)
        thi = np.full((len(crops), tcount, 3), -1e9, np.float32)
        for i, (_, t) in enumerate(crops):
            tlo[i, : len(t)], thi[i, : len(t)] = t.min(1), t.max(1)

        pos = state.motors.position.reshape(-1, 3)
        maps = jnp.repeat(state.map_id, state.motors.position.shape[1])
        delta = jax.random.normal(jax.random.key(2), (pos.shape[0], 2)) * 17.0
        jf, jh, jo = jnp.asarray(floors), jnp.asarray(free), jnp.asarray(origins)
        cell = args.cell
        field = jax.jit(jax.vmap(lambda m, p, d: field_move(jf[m], jh[m], jo[m], cell, p, d)))
        field_s = _best(lambda: field(maps, pos, delta), args.repeats)
        jl, ju = jnp.asarray(tlo), jnp.asarray(thi)
        brute = jax.jit(jax.vmap(lambda m, p, d: brute_move(jl[m], ju[m], p, d)))
        brute_s = _best(lambda: brute(maps, pos, delta), args.repeats)
        rows.append(
            {
                "batch": batch,
                "regions": len(regions),
                "bots": int(pos.shape[0]),
                "step_ms": round(step_s * 1e3, 3),
                "field_ms": round(field_s * 1e3, 3),
                "brute_ms": round(brute_s * 1e3, 3),
                "field_overhead": round(field_s / step_s, 3),
                "brute_overhead": round(brute_s / step_s, 3),
                "max_triangles_per_region": tcount,
                "field_cells": int(nx * ny),
                "field_build_s": round(build_s, 1),
            }
        )
        for n in (int(b) for b in args.bots.split(",")):
            many = jax.random.uniform(jax.random.key(3), (batch, n, 3)) * jnp.array([400.0, 400.0, 0.0])
            moves = jax.random.normal(jax.random.key(4), (batch, n, 2)) * 17.0
            flat_maps = jnp.repeat(state.map_id, n)
            pair = jax.jit(jax.vmap(bots_move))
            pair_s = _best(lambda: pair(many, moves), args.repeats)
            world_s = _best(lambda: field(flat_maps, many.reshape(-1, 3), moves.reshape(-1, 2)), args.repeats)
            rows[-1][f"bots{n}_pair_ms"] = round(pair_s * 1e3, 3)
            rows[-1][f"bots{n}_field_ms"] = round(world_s * 1e3, 3)
        print(json.dumps(rows[-1]), file=sys.stderr, flush=True)  # progress
    out["rows"] = rows
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
