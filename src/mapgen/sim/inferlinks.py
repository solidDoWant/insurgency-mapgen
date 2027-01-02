"""Walk links between nav areas that touch at the same height but have no nav connection.

Real maps have areas whose edges meet with no connection either way. A player walks across such a seam, so
the export adds a walk link in each direction where a standing hull passes it (`mapgen.sim.hullroutes`). A
pair qualifies when the areas' edges lie at most `TOUCH_GAP` units apart horizontally, share a stretch of
border, and the areas' heights at the middle of that stretch differ by at most `STEP_HEIGHT`. Inferred links
are marked `inferred`, are not used by stock bots (the engine's bots follow nav connections only) and never
replace a link the nav mesh has.

Some parts of a nav mesh have no way out at all: every link that leaves them is one no hull walks, or there is none.
A player walks out over a gap wider than `TOUCH_GAP` or steps down off a ledge. `with_ways_out` adds those links.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import jax
import networkx as nx
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.navgraph import GRAVITY, STEP_HEIGHT
from mapgen.sim import borderledges, boxwalk, hullfield, hullroutes
from mapgen.sim.climbs import ClimbFeatures, apply_climbs
from mapgen.sim.gpu_raytrace import JAX_DEVICE_LOCK
from mapgen.sim.hullroutes import _fit_plane, _plane_height, blocked_links
from mapgen.sim.map import SimArea, SimEdge, SimMap
from mapgen.sim.movement import RUN_SPEED
from mapgen.workerpool import trim_heap

# Largest horizontal gap (units) between two edges that still counts as touching.
TOUCH_GAP: Final = 32.0
# Largest horizontal gap (units) between an area without a way out and the area its added link leads to.
WAY_OUT_GAP: Final = 64.0


def _touching_height_gap(source: SimArea, target: SimArea) -> tuple[float, float] | None:
    """(distance between the centres via the border, height difference at the border) of two areas that touch,
    or None when their edges are further apart than `TOUCH_GAP` or share no stretch of border."""
    a = np.asarray(source.corners, np.float64)
    b = np.asarray(target.corners, np.float64)
    lo_a, hi_a, lo_b, hi_b = a[:, :2].min(0), a[:, :2].max(0), b[:, :2].min(0), b[:, :2].max(0)
    gap = np.maximum(lo_b - hi_a, lo_a - hi_b)
    axis = int(np.argmax(gap))
    other = 1 - axis
    start, stop = max(lo_a[other], lo_b[other]), min(hi_a[other], hi_b[other])
    if gap[axis] < 0 or gap[axis] > TOUCH_GAP or stop <= start:
        return None
    point = np.empty(2)
    point[other] = (start + stop) / 2
    point[axis] = (hi_a[axis] + lo_b[axis]) / 2 if lo_b[axis] >= hi_a[axis] else (lo_a[axis] + hi_b[axis]) / 2
    rise = _plane_height(b, point[0], point[1]) - _plane_height(a, point[0], point[1])
    return float(np.linalg.norm(np.asarray(source.center[:2]) - point)), abs(rise)


def _touching_neighbors(
    i: int,
    lo: np.ndarray,
    hi: np.ndarray,
    planes: np.ndarray,
    mean_z: np.ndarray,
) -> np.ndarray:
    """Indices `j > i` of areas touching area `i` along a shared border stretch with height gap <= `STEP_HEIGHT`."""
    gap = np.maximum(lo[i + 1 :] - hi[i], lo[i] - hi[i + 1 :])
    gap_max = gap.max(axis=1)
    near = (gap_max <= TOUCH_GAP) & (gap_max >= 0)
    if not near.any():
        return np.empty(0, np.intp)
    idxs = i + 1 + np.flatnonzero(near)
    axis = np.argmax(gap[near], axis=1)
    other = 1 - axis
    lo_bi, hi_bi = lo[idxs], hi[idxs]
    lo_ai, hi_ai = lo[i], hi[i]
    row = np.arange(len(idxs))
    start = np.maximum(lo_ai[other], lo_bi[row, other])
    stop = np.minimum(hi_ai[other], hi_bi[row, other])
    has_border = stop > start
    if not has_border.any():
        return np.empty(0, np.intp)
    idxs, axis, other = idxs[has_border], axis[has_border], other[has_border]
    start, stop = start[has_border], stop[has_border]
    lo_bi, hi_bi = lo_bi[has_border], hi_bi[has_border]
    row = np.arange(len(idxs))
    pts = np.empty((len(idxs), 2), np.float64)
    pts[row, other] = (start + stop) / 2
    pts[row, axis] = np.where(
        lo_bi[row, axis] >= hi_ai[axis],
        (hi_ai[axis] + lo_bi[row, axis]) / 2,
        (lo_ai[axis] + hi_bi[row, axis]) / 2,
    )
    pa, pb = planes[i], planes[idxs]
    ha = pa[4] + pa[0] * (pts[:, 0] - pa[2]) + pa[1] * (pts[:, 1] - pa[3])
    ha = np.where(np.isfinite(ha), ha, mean_z[i])
    hb = pb[:, 4] + pb[:, 0] * (pts[:, 0] - pb[:, 2]) + pb[:, 1] * (pts[:, 1] - pb[:, 3])
    hb = np.where(np.isfinite(hb), hb, mean_z[idxs])
    return idxs[np.abs(hb - ha) <= STEP_HEIGHT]


def _candidates(sim: SimMap) -> list[SimEdge]:
    linked = {(e.source, e.target) for e in sim.edges}
    areas = sorted(sim.areas, key=lambda a: a.id)
    n = len(areas)
    if n < 2:
        return []
    corners = np.array([a.corners for a in areas], np.float64).reshape(n, 4, 3)
    lo, hi = corners[:, :, :2].min(axis=1), corners[:, :, :2].max(axis=1)
    centers = np.array([a.center for a in areas], np.float64).reshape(n, 3)
    planes = np.array([_fit_plane(corners[i]) for i in range(n)], np.float64)
    mean_z = corners[:, :, 2].mean(axis=1)
    ids = [a.id for a in areas]
    out: list[SimEdge] = []
    for i in range(n - 1):
        kept_idxs = _touching_neighbors(i, lo, hi, planes, mean_z)
        if not len(kept_idxs):
            continue
        first_id = ids[i]
        dists = np.linalg.norm(centers[i] - centers[kept_idxs], axis=1)
        for j, dist in zip(kept_idxs.tolist(), dists.tolist(), strict=True):
            second_id = ids[j]
            if (first_id, second_id) in linked and (second_id, first_id) in linked:
                continue
            for source, target in ((first_id, second_id), (second_id, first_id)):
                if (source, target) not in linked:
                    out.append(SimEdge(source, target, dist, dist / RUN_SPEED, "walk", False, True))
    return out


def with_inferred_walk_links(sim: SimMap, mesh: CollisionMesh) -> SimMap:
    """The map with a walk link added for each direction between touching same-height areas that the nav leaves
    unlinked and that a standing hull walks on `mesh`, appended after the nav's links in id order."""
    candidates = _candidates(sim)
    if not candidates:
        return sim
    # Most candidates have a wall between them, thousands on a big map, so only the quick walk on the field is made.
    blocked = blocked_links(replace(sim, edges=tuple(candidates)), mesh, exact=False, _top_level=False)
    kept = [e for e in candidates if (e.source, e.target) not in blocked]
    return replace(sim, edges=(*sim.edges, *kept)) if kept else sim


def _without_way_out(sim: SimMap, blocked: frozenset[tuple[int, int]]) -> frozenset[int]:
    """The areas of `sim` from which no walk leads to its main part, the largest one whose areas all lead to each
    other. `blocked` are the links no hull walks."""
    graph: nx.DiGraph[int] = nx.DiGraph()
    graph.add_nodes_from(area.id for area in sim.areas)
    graph.add_edges_from(
        (e.source, e.target) for e in sim.edges if e.kind == "ladder" or (e.source, e.target) not in blocked
    )
    main = max(nx.strongly_connected_components(graph), key=lambda part: (len(part), -min(part)))
    pred = graph.pred
    reached: set[int] = set(main)
    queue: list[int] = list(main)
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in pred[u]:
            if v not in reached:
                reached.add(v)
                queue.append(v)
    return frozenset(graph.nodes - reached)


def _near_pairs(sim: SimMap, closed: frozenset[int]) -> list[tuple[SimArea, SimArea]]:
    """Each area of `closed` with every other area within `WAY_OUT_GAP` of it that has a way out, is at most a step
    higher and at most a safe fall lower, and to which it has no link."""
    linked = {(e.source, e.target) for e in sim.edges}
    ends = sorted((a for a in sim.areas if a.id not in closed), key=lambda a: a.id)
    corners = np.array([a.corners for a in ends], np.float64).reshape(len(ends), 4, 3)
    lo, hi = corners.min(axis=1), corners.max(axis=1)
    out: list[tuple[SimArea, SimArea]] = []
    for area in sorted((a for a in sim.areas if a.id in closed), key=lambda a: a.id):
        low, high = np.min(area.corners, axis=0), np.max(area.corners, axis=0)
        gap = np.maximum(lo[:, :2] - high[:2], low[:2] - hi[:, :2]).max(axis=1)
        near = (gap <= WAY_OUT_GAP) & (lo[:, 2] <= high[2] + STEP_HEIGHT) & (hi[:, 2] >= low[2] - hullfield.SAFE_DROP)
        out.extend((area, ends[k]) for k in np.flatnonzero(near).tolist() if (area.id, ends[k].id) not in linked)
    return out


def _walked_out(
    sim: SimMap, mesh: CollisionMesh, pairs: Sequence[tuple[SimArea, SimArea]]
) -> list[tuple[SimArea, SimArea]]:
    """The `pairs` that a standing player walks from centre to centre without a fall that hurts: the step mover does,
    straight, on the field of the whole map and on small fields at each place of the grid, and so does the player's
    exact box."""
    if not pairs:
        return []
    triangles = hullfield.mesh_triangles(mesh)
    ways = np.array([[a.center, b.center] for a, b in pairs], np.float32)
    step = RUN_SPEED * hullroutes.MOVER_DT

    def walked_on_single_grid(grid: tuple[Any, ...], at: Iterable[int]) -> list[int]:
        rows = np.array(list(at))
        if not len(rows):
            return []
        if not hullroutes._is_flat_grid(grid):
            grid = hullroutes._bucketed(grid)
        moved = hullroutes.mover_passes_jobs(
            [(grid, ways[rows, 0], ways[rows, 1], hullroutes._EXACT_REACH)],
            step=step,
            least=hullroutes._LINK_ROWS,
            most_fall=hullfield.SAFE_DROP,
        )[0]
        stood = hullroutes._standing_jobs([(grid, ways[rows, 0])])[0]
        return rows[moved & stood].tolist()

    map_box, map_span = hullroutes.map_extent(sim)
    cache_key = ("whole_map_grid", hullroutes._box_key(map_box), (float(map_span[0]), float(map_span[1])))
    with hullroutes._TILE_FIELD_CACHE_LOCK:
        cached = triangles._field_cache.get("whole_map_entry")
    if cached is not None and cached[0] == cache_key:
        left = walked_on_single_grid(cached[1], range(len(pairs)))
    else:
        map_grid = hullfield._grid(map_box, hullfield.CELL)
        _, map_nx, map_ny = map_grid
        sub_boxes = [hullroutes._map_sub_box(map_box, map_grid, a, b) for a, b in pairs]
        seen_boxes: set[tuple[float, float, float, float]] = set()
        sub_cells = 0
        for sb in sub_boxes:
            bk = hullroutes._box_key(sb)
            if bk not in seen_boxes:
                seen_boxes.add(bk)
                _, snx, sny = hullfield._grid(sb, hullfield.CELL)
                sub_cells += snx * sny
        if sub_cells >= map_nx * map_ny:
            left = walked_on_single_grid(hullroutes._whole_map_field(triangles, sim), range(len(pairs)))
        else:
            longest = float(np.linalg.norm((ways[:, 1] - ways[:, 0])[:, :2], axis=1).max())
            raw_ticks = hullroutes._SLACK * math.ceil(longest / step) + 2
            shared_ticks = 1 << (raw_ticks - 1).bit_length()
            grids = hullroutes._grids_for_requests(triangles, [(sb, map_span) for sb in sub_boxes])
            moved = hullroutes.mover_passes_jobs(
                [(g, ways[k : k + 1, 0], ways[k : k + 1, 1], hullroutes._EXACT_REACH) for k, g in enumerate(grids)],
                step=step,
                least=hullroutes._LINK_ROWS,
                most_fall=hullfield.SAFE_DROP,
                min_ticks=shared_ticks,
            )
            stood = hullroutes._standing_jobs([(g, ways[k : k + 1, 0]) for k, g in enumerate(grids)])
            left = [k for k, (m, s) in enumerate(zip(moved, stood, strict=True)) if bool(m[0] and s[0])]
    for shift in ((0.0, 0.0), *hullroutes._GRID_SHIFTS):
        if left:
            grids = hullroutes._grids_about(triangles, ways[left].astype(np.float64), shift)
            moved = hullroutes.mover_passes_jobs(
                [
                    (g, ways[k : k + 1, 0], ways[k : k + 1, 1], hullroutes._EXACT_REACH)
                    for g, k in zip(grids, left, strict=True)
                ],
                step=step,
                least=hullroutes._LINK_ROWS,
                most_fall=hullfield.SAFE_DROP,
            )
            stood = hullroutes._standing_jobs([(g, ways[k : k + 1, 0]) for g, k in zip(grids, left, strict=True)])
            left = [k for k, m, s in zip(left, moved, stood, strict=True) if bool(m[0] and s[0])]
    if not left:
        return []
    survivors = [pairs[k] for k in left]
    src_corners = np.array([a.corners for a, _ in survivors], np.float64)
    dst_corners = np.array([b.corners for _, b in survivors], np.float64)
    passed = boxwalk.box_walks_many(triangles, src_corners, dst_corners, most_fall=hullfield.SAFE_DROP)
    return [pair for pair, ok in zip(survivors, passed.tolist(), strict=True) if ok]


def _shut_ways_out(sim: SimMap, blocked: frozenset[tuple[int, int]], closed: frozenset[int]) -> list[SimEdge]:
    """The nav's own links among `blocked` that lead from an area of `closed` to one that has a way out, but for those
    that a shut door stops."""
    shut = [
        e
        for e in sim.edges
        if (e.source, e.target) in blocked and e.source in closed and e.target not in closed and not e.inferred
    ]
    doors = hullroutes._through_shut_doors(sim, [(e.source, e.target) for e in shut]) if shut else frozenset()
    return [e for e in shut if (e.source, e.target) not in doors]


def _slides(sim: SimMap, mesh: CollisionMesh, links: Iterable[SimEdge]) -> frozenset[tuple[int, int]]:
    """The `links` that lead down and that a player gets over with his exact box, on faces too steep to stand on too: he
    slides down those. Nobody walks up such a face, so the way never rises more than a step over its lowest place."""
    areas = {a.id: a for a in sim.areas}
    down = [(areas[e.source], areas[e.target]) for e in links]
    down = [(a, b) for a, b in down if a.center[2] > b.center[2]]
    if not down:
        return frozenset()
    # The walk of the box meets the faces of a solid, not its inside, so a body that starts in one would get about.
    middle = np.array([[a.center, b.center] for a, b in down], np.float64)
    middle[:, :, 2] += STEP_HEIGHT + (hullfield.STANCE_HEIGHTS[0] - STEP_HEIGHT) / 2
    held = np.stack(mesh.solid_faces(middle.reshape(-1, 3))).max(axis=0).reshape(-1, 2).max(axis=1) >= 0
    mt = hullfield.mesh_triangles(mesh)
    open_down = [(a, b) for (a, b), inside in zip(down, held.tolist(), strict=True) if not inside]
    if not open_down:
        return frozenset()
    src_corners = np.array([a.corners for a, _ in open_down], np.float64)
    dst_corners = np.array([b.corners for _, b in open_down], np.float64)
    passed = boxwalk.box_walks_many(
        mt,
        src_corners,
        dst_corners,
        most_fall=hullfield.SAFE_DROP,
        most_rise=STEP_HEIGHT,
    )
    return frozenset((a.id, b.id) for (a, b), ok in zip(open_down, passed.tolist(), strict=True) if ok)


def _way_out(source: SimArea, target: SimArea) -> SimEdge:
    distance = float(np.linalg.norm(np.asarray(source.center) - np.asarray(target.center)))
    fall = source.center[2] - target.center[2]
    drops = fall > STEP_HEIGHT
    seconds = distance / RUN_SPEED + (math.sqrt(2 * fall / GRAVITY) if drops else 0.0)
    return SimEdge(source.id, target.id, distance, seconds, "drop" if drops else "walk", False, True, True)


def with_ways_out(sim: SimMap, mesh: CollisionMesh, blocked: frozenset[tuple[int, int]]) -> SimMap:
    """The map with one-way links out of the areas from which no walk leads to the main part of the map. First those of
    the nav's own links in `blocked`, the links of `sim` that nobody walks, that a player slides down (`_slides`): they
    are marked as ways out in their place. Then a new link to each area near a part that is still closed that has such
    a walk and that a standing player reaches on `mesh` over the gap or down the drop between them. These come after the
    other links, in id order. An area with a way out gets none."""
    if not sim.edges:
        return sim
    closed = _without_way_out(sim, blocked)
    slides = _slides(sim, mesh, _shut_ways_out(sim, blocked, closed))
    if slides:
        edges = tuple(replace(e, way_out=True) if (e.source, e.target) in slides else e for e in sim.edges)
        sim, closed = replace(sim, edges=edges), _without_way_out(sim, blocked - slides)
    pairs = _near_pairs(sim, closed)
    if not pairs:
        return sim
    doors = hullroutes._through_shut_doors(sim, [(a.id, b.id) for a, b in pairs])
    pairs = [(a, b) for a, b in pairs if (a.id, b.id) not in doors]
    added = tuple(_way_out(a, b) for a, b in _walked_out(sim, mesh, pairs)) if pairs else ()
    return replace(sim, edges=(*sim.edges, *added)) if added else sim


def with_exported_links(sim: SimMap, mesh: CollisionMesh, folder: Path) -> SimMap:
    """`sim`, a map with its climbs still aside, with its ways out (`with_ways_out`), and the links that its routes
    leave out written into `folder`: those of the hull (`hullroutes.hull_links_path`) and those up a ledge
    (`borderledges.border_ledges_path`). The ways out are found here and not when the map is built, for they need the
    exact walk of every link, which takes longer than all the rest of an export and is made once."""
    try:
        climbs = ClimbFeatures(ladders=True, surfaces=True)
        climbed = apply_climbs(sim, climbs)
        walked = blocked_links(climbed, mesh, _top_level=False)
        ledges = borderledges._ledges(replace(climbed, blocked_links=walked), mesh)
        # A route of a map without its climbs has only the links of the nav, so the climbs are no way out.
        linked = with_ways_out(sim, mesh, walked | ledges)
        ways = {(e.source, e.target) for e in linked.edges if e.way_out}
        walked, ledges = walked - ways, ledges - ways
        full = apply_climbs(linked, climbs)
        # A part that has a way out now is no dead end, so the links into it are judged after it got one.
        routes = hullroutes.keep_hull_links(full, mesh, folder, walked | hullroutes.dead_end_links(full, walked))
        borderledges.keep_border_ledges(routes, mesh, folder, ledges - routes.blocked_links)
        return linked
    finally:
        with JAX_DEVICE_LOCK:
            jax.clear_caches()
        trim_heap()


__all__ = ["TOUCH_GAP", "WAY_OUT_GAP", "with_exported_links", "with_inferred_walk_links", "with_ways_out"]
