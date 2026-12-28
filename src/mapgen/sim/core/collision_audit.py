"""Fast vectorized 3D hull-vs-mesh collision audit and replay clip checker.

Checks batches of agent foot positions and stances against a map's solid 3D
collision mesh (excluding openable doors, breakables, and no-hull-collision
displacement faces) using a pure-NumPy bounding volume hierarchy (BVH) and exact
Akenine-Moller 13-axis AABB-triangle Separating Axis Theorem (SAT) tests.

Also detects mid-air freezes (airborne agents with near-zero velocity suspended
above the nearest floor below their footprint) and audits exported ``step-*.json``
replays for wall/ceiling clips.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core.bvh import SightBVH
from mapgen.sim.core.map_bridge import MapSpec
from mapgen.sim.core.movement import STAND_EYE_HEIGHT, MoveAction, step_movement
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_SECURITY,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
    init_empty_state,
    snap_pos_to_floor_z,
)
from mapgen.sim.hullfield import STANCE_HEIGHTS
from mapgen.sim.hullroutes import without_doors
from mapgen.sim.map import SimMap, read_sim_map
from mapgen.sim.regions import read_mesh

# Default player hull half-width (32x32 horizontal box) and surface inset epsilon (world units).
DEFAULT_HULL_HALF_WIDTH: Final[float] = 16.0
DEFAULT_HULL_INSET: Final[float] = 2.0
# Default thresholds for mid-air freeze detection.
DEFAULT_FREEZE_VEL_EPS: Final[float] = 1.0
DEFAULT_AIR_GAP_EPS: Final[float] = 4.0
DEFAULT_MIN_FREEZE_TICKS: Final[int] = 2

STANCE_NAMES: Final[tuple[str, str, str]] = ("stand", "crouch", "prone")
_STANCE_NAME_TO_ID: Final[dict[str, int]] = {
    "stand": STANCE_STAND,
    "crouch": STANCE_CROUCH,
    "prone": STANCE_PRONE,
}

# BVH construction parameters.
_BVH_LEAF_SIZE: Final[int] = 16
_BVH_AABB_PAD: Final[float] = 1e-3
_BARY_EPS: Final[float] = 1e-5
_DET_EPS: Final[float] = 1e-8


class PositionAuditResult(NamedTuple):
    """Per-sample collision and mid-air freeze flags for a batch of positions."""

    clipped: npt.NDArray[np.bool_]
    mid_air_frozen: npt.NDArray[np.bool_]
    floor_gap: npt.NDArray[np.float32]


class TrajectoryFinding(NamedTuple):
    """Single collision or mid-air freeze event in a multi-tick rollout."""

    tick: int
    bot: int
    pos: tuple[float, float, float]
    stance: int
    stance_name: str
    reason: str


class TrajectoryAuditReport(NamedTuple):
    """Aggregated audit report across all ticks and bots of a rollout."""

    total_samples: int
    clip_count: int
    mid_air_freeze_count: int
    clips: tuple[TrajectoryFinding, ...]
    mid_air_freezes: tuple[TrajectoryFinding, ...]


class NavLinkPassabilitySummary(NamedTuple):
    """Passability summary for walk and drop nav links against the 3D collision mesh."""

    walk_total: int
    walk_passable: int
    walk_clipped: int
    drop_total: int
    drop_passable: int
    drop_clipped: int
    known_blocked: int


class ReplayClipFinding(NamedTuple):
    """Single clipped frame discovered in an exported ``step-*.json`` replay."""

    episode: int
    map_name: str
    bot: int
    frame: int
    pos: tuple[float, float, float]
    stance: int
    stance_name: str


class ReplayAuditReport(NamedTuple):
    """Aggregated clip audit report for an exported ``step-*.json`` replay."""

    replay_path: str
    episodes_checked: int
    frames_checked: int
    clip_count: int
    clips: tuple[ReplayClipFinding, ...]


def normalize_stances(stances: npt.ArrayLike) -> npt.NDArray[np.int32]:
    """Convert integer or string stance arrays to ``int32`` stance codes in ``{0, 1, 2}``."""
    arr = np.asarray(stances)
    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.int32)
    if np.issubdtype(arr.dtype, np.str_) or arr.dtype == object:
        flat = [_STANCE_NAME_TO_ID.get(str(v).lower(), STANCE_STAND) for v in arr.ravel().tolist()]
        return np.asarray(flat, dtype=np.int32).reshape(arr.shape)
    return np.clip(arr.astype(np.int32, copy=False), STANCE_STAND, STANCE_PRONE)


def stance_name(stance_id: int) -> str:
    """Return human-readable stance name for an integer stance code."""
    idx = max(STANCE_STAND, min(STANCE_PRONE, int(stance_id)))
    return STANCE_NAMES[idx]


def _extract_triangles_from_sight_bvh(
    bvh: SightBVH,
    origin_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Reconstruct world-space triangle ``(vertices, faces)`` from a :class:`SightBVH`."""
    leaf_v0 = np.asarray(bvh.leaf_v0, dtype=np.float64)
    leaf_e1 = np.asarray(bvh.leaf_e1, dtype=np.float64)
    leaf_e2 = np.asarray(bvh.leaf_e2, dtype=np.float64)
    if leaf_v0.size == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    bvh_origin = np.asarray(bvh.origin, dtype=np.float64).reshape(3)
    world_offset = bvh_origin + np.array([origin_xy[0], origin_xy[1], 0.0], dtype=np.float64)
    v0 = leaf_v0.reshape(-1, 3)
    e1 = leaf_e1.reshape(-1, 3)
    e2 = leaf_e2.reshape(-1, 3)
    area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    valid = area2 > _DET_EPS
    v0 = v0[valid] + world_offset[None, :]
    v1 = v0 + e1[valid]
    v2 = v0 + e2[valid]
    n_tris = len(v0)
    verts = np.concatenate([v0, v1, v2], axis=0)
    idx = np.arange(n_tris, dtype=np.int64)
    faces = np.stack([idx, idx + n_tris, idx + 2 * n_tris], axis=1)
    return verts, faces


def _aabb_triangle_intersects(
    box_center: npt.NDArray[np.float32],
    box_half: npt.NDArray[np.float32],
    v0: npt.NDArray[np.float32],
    v1: npt.NDArray[np.float32],
    v2: npt.NDArray[np.float32],
) -> npt.NDArray[np.bool_]:
    """Exact vectorized Akenine-Moller 13-axis SAT AABB-vs-triangle overlap test.

    All inputs have shape ``(K, 3)``. Returns ``bool[K]``.
    """
    tv0 = v0 - box_center
    tv1 = v1 - box_center
    tv2 = v2 - box_center

    # 3 box-face axes (X, Y, Z).
    tri_min = np.minimum(np.minimum(tv0, tv1), tv2)
    tri_max = np.maximum(np.maximum(tv0, tv1), tv2)
    hit = np.all((tri_min <= box_half) & (tri_max >= -box_half), axis=1)
    if not bool(np.any(hit)):
        return hit

    # Narrow to AABB-overlapping candidates for the remaining 10 SAT axes.
    idx = np.flatnonzero(hit)
    h = box_half[idx]
    a = tv0[idx]
    b = tv1[idx]
    c = tv2[idx]
    e0 = b - a
    e1 = c - b
    e2 = a - c

    # 1 triangle-normal axis.
    normal = np.cross(e0, e1)
    normal_r = np.sum(h * np.abs(normal), axis=1)
    normal_d = np.abs(np.sum(normal * a, axis=1))
    alive = normal_d <= normal_r

    # 9 edge cross-product axes: (e_i x u_j) for i in {0, 1, 2}, j in {x, y, z}.
    hx, hy, hz = h[:, 0], h[:, 1], h[:, 2]
    for edge, va, vc in ((e0, a, c), (e1, b, a), (e2, c, b)):
        if not bool(np.any(alive)):
            break
        ex, ey, ez = edge[:, 0], edge[:, 1], edge[:, 2]

        # Axis edge x (1, 0, 0) = (0, ez, -ey)
        p0 = ez * va[:, 1] - ey * va[:, 2]
        p1 = ez * vc[:, 1] - ey * vc[:, 2]
        rad = hy * np.abs(ez) + hz * np.abs(ey)
        alive &= (np.minimum(p0, p1) <= rad) & (np.maximum(p0, p1) >= -rad)

        # Axis edge x (0, 1, 0) = (-ez, 0, ex)
        p0 = -ez * va[:, 0] + ex * va[:, 2]
        p1 = -ez * vc[:, 0] + ex * vc[:, 2]
        rad = hx * np.abs(ez) + hz * np.abs(ex)
        alive &= (np.minimum(p0, p1) <= rad) & (np.maximum(p0, p1) >= -rad)

        # Axis edge x (0, 0, 1) = (ey, -ex, 0)
        p0 = ey * va[:, 0] - ex * va[:, 1]
        p1 = ey * vc[:, 0] - ex * vc[:, 1]
        rad = hx * np.abs(ey) + hy * np.abs(ex)
        alive &= (np.minimum(p0, p1) <= rad) & (np.maximum(p0, p1) >= -rad)

    out = np.zeros(len(box_center), dtype=np.bool_)
    out[idx[alive]] = True
    return out


def _build_bvh_tree(
    tri_min: npt.NDArray[np.float32],
    tri_max: npt.NDArray[np.float32],
    centroids: npt.NDArray[np.float32],
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
]:
    """Build a flat top-down median-split binary BVH over ``tri_min``/``tri_max``."""
    order = np.arange(len(tri_min), dtype=np.int32)
    node_min_list: list[npt.NDArray[np.float32]] = []
    node_max_list: list[npt.NDArray[np.float32]] = []
    left_list: list[int] = []
    right_list: list[int] = []
    leaf_start_list: list[int] = []
    leaf_count_list: list[int] = []

    stack: list[tuple[int, int, int, bool]] = [(0, len(tri_min), -1, False)]
    while stack:
        start, end, parent, is_left = stack.pop()
        node_id = len(node_min_list)
        if parent >= 0:
            if is_left:
                left_list[parent] = node_id
            else:
                right_list[parent] = node_id
        sub = order[start:end]
        node_min_list.append(tri_min[sub].min(axis=0) - np.float32(_BVH_AABB_PAD))
        node_max_list.append(tri_max[sub].max(axis=0) + np.float32(_BVH_AABB_PAD))
        left_list.append(-1)
        right_list.append(-1)

        count = end - start
        if count <= _BVH_LEAF_SIZE:
            leaf_start_list.append(start)
            leaf_count_list.append(count)
            continue

        leaf_start_list.append(-1)
        leaf_count_list.append(0)
        c_sub = centroids[sub]
        extent = c_sub.max(axis=0) - c_sub.min(axis=0)
        axis = int(np.argmax(extent))
        mid = count // 2
        if extent[axis] > 0.0:
            part = np.argpartition(c_sub[:, axis], mid)
            order[start:end] = sub[part]
        split = start + mid
        stack.append((split, end, node_id, False))
        stack.append((start, split, node_id, True))

    return (
        np.asarray(node_min_list, dtype=np.float32),
        np.asarray(node_max_list, dtype=np.float32),
        np.asarray(left_list, dtype=np.int32),
        np.asarray(right_list, dtype=np.int32),
        np.asarray(leaf_start_list, dtype=np.int32),
        np.asarray(leaf_count_list, dtype=np.int32),
        order,
    )


class CollisionAuditor:
    """Fast pure-NumPy BVH auditor for 3D hull-vs-mesh penetration and mid-air freezes."""

    def __init__(
        self,
        vertices: npt.ArrayLike,
        faces: npt.ArrayLike,
        *,
        hull_half_width: float = DEFAULT_HULL_HALF_WIDTH,
        hull_inset: float = DEFAULT_HULL_INSET,
        stance_heights: tuple[float, float, float] = STANCE_HEIGHTS,
    ) -> None:
        if hull_half_width <= 0.0:
            raise ValueError(f"hull_half_width must be positive, got {hull_half_width}")
        if hull_inset < 0.0 or hull_inset >= hull_half_width:
            raise ValueError(f"hull_inset must be in [0, hull_half_width), got {hull_inset}")
        if len(stance_heights) != 3 or any(h <= 2.0 * hull_inset for h in stance_heights):
            raise ValueError(f"stance_heights must have 3 values > 2*hull_inset, got {stance_heights}")

        self.hull_half_width = float(hull_half_width)
        self.hull_inset = float(hull_inset)
        self.stance_heights = np.asarray(stance_heights, dtype=np.float32)

        verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        tris_idx = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        self.num_triangles = len(tris_idx)

        if self.num_triangles == 0:
            self._origin = np.zeros(3, dtype=np.float64)
            self._node_min = np.zeros((0, 3), dtype=np.float32)
            self._node_max = np.zeros((0, 3), dtype=np.float32)
            self._left = np.zeros((0,), dtype=np.int32)
            self._right = np.zeros((0,), dtype=np.int32)
            self._leaf_start = np.zeros((0,), dtype=np.int32)
            self._leaf_count = np.zeros((0,), dtype=np.int32)
            self._v0 = np.zeros((0, 3), dtype=np.float32)
            self._v1 = np.zeros((0, 3), dtype=np.float32)
            self._v2 = np.zeros((0, 3), dtype=np.float32)
            self._tri_min = np.zeros((0, 3), dtype=np.float32)
            self._tri_max = np.zeros((0, 3), dtype=np.float32)
            return

        tri_world = verts[tris_idx]  # (F, 3, 3) float64
        world_min = tri_world.min(axis=(0, 1))
        world_max = tri_world.max(axis=(0, 1))
        self._origin = 0.5 * (world_min + world_max)
        tri_local = (tri_world - self._origin[None, None, :]).astype(np.float32)
        tri_min = tri_local.min(axis=1)
        tri_max = tri_local.max(axis=1)
        centroids = tri_local.mean(axis=1)

        (
            self._node_min,
            self._node_max,
            self._left,
            self._right,
            self._leaf_start,
            self._leaf_count,
            order,
        ) = _build_bvh_tree(tri_min, tri_max, centroids)

        ordered = tri_local[order]
        self._v0 = np.ascontiguousarray(ordered[:, 0])
        self._v1 = np.ascontiguousarray(ordered[:, 1])
        self._v2 = np.ascontiguousarray(ordered[:, 2])
        self._tri_min = np.ascontiguousarray(tri_min[order])
        self._tri_max = np.ascontiguousarray(tri_max[order])

    @classmethod
    def from_triangles(
        cls,
        vertices: npt.ArrayLike,
        faces: npt.ArrayLike,
        *,
        hull_half_width: float = DEFAULT_HULL_HALF_WIDTH,
        hull_inset: float = DEFAULT_HULL_INSET,
        stance_heights: tuple[float, float, float] = STANCE_HEIGHTS,
    ) -> CollisionAuditor:
        """Build an auditor directly from raw triangle vertices and face indices."""
        return cls(
            vertices,
            faces,
            hull_half_width=hull_half_width,
            hull_inset=hull_inset,
            stance_heights=stance_heights,
        )

    @classmethod
    def from_collision_mesh(
        cls,
        mesh: CollisionMesh,
        sim_map: SimMap | None = None,
        *,
        exclude_doors: bool = True,
        exclude_breakables: bool = True,
        hull_half_width: float = DEFAULT_HULL_HALF_WIDTH,
        hull_inset: float = DEFAULT_HULL_INSET,
        stance_heights: tuple[float, float, float] = STANCE_HEIGHTS,
    ) -> CollisionAuditor:
        """Build an auditor from a :class:`CollisionMesh`, stripping doors, breakables, and no-hull faces."""
        filtered = mesh
        if sim_map is not None and exclude_doors and sim_map.doors:
            filtered = without_doors(sim_map, mesh, breakables=exclude_breakables)
        keep = ~np.asarray(filtered.no_floor_faces, dtype=np.bool_)
        faces = np.asarray(filtered.faces, dtype=np.int64)[keep]
        return cls(
            filtered.vertices,
            faces,
            hull_half_width=hull_half_width,
            hull_inset=hull_inset,
            stance_heights=stance_heights,
        )

    @classmethod
    def from_simmesh_npz(
        cls,
        simmesh_path: Path,
        sim_map: SimMap | None = None,
        *,
        exclude_doors: bool = True,
        exclude_breakables: bool = True,
        hull_half_width: float = DEFAULT_HULL_HALF_WIDTH,
        hull_inset: float = DEFAULT_HULL_INSET,
        stance_heights: tuple[float, float, float] = STANCE_HEIGHTS,
    ) -> CollisionAuditor:
        """Load a ``<map>.simmesh.npz`` sidecar and build a :class:`CollisionAuditor`."""
        mesh = read_mesh(simmesh_path)
        return cls.from_collision_mesh(
            mesh,
            sim_map=sim_map,
            exclude_doors=exclude_doors,
            exclude_breakables=exclude_breakables,
            hull_half_width=hull_half_width,
            hull_inset=hull_inset,
            stance_heights=stance_heights,
        )

    @classmethod
    def from_map_spec(
        cls,
        map_spec: MapSpec,
        *,
        sim_map: SimMap | None = None,
        simmesh_path: Path | None = None,
        exclude_doors: bool = True,
        exclude_breakables: bool = True,
        hull_half_width: float = DEFAULT_HULL_HALF_WIDTH,
        hull_inset: float = DEFAULT_HULL_INSET,
        stance_heights: tuple[float, float, float] = STANCE_HEIGHTS,
    ) -> CollisionAuditor:
        """Build an auditor from a :class:`MapSpec` (preferring ``simmesh_path`` if supplied)."""
        if simmesh_path is not None and simmesh_path.is_file():
            return cls.from_simmesh_npz(
                simmesh_path,
                sim_map=sim_map,
                exclude_doors=exclude_doors,
                exclude_breakables=exclude_breakables,
                hull_half_width=hull_half_width,
                hull_inset=hull_inset,
                stance_heights=stance_heights,
            )
        sight_bvh = map_spec.tables.sight_bvh
        if sight_bvh is None:
            return cls(
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.int64),
                hull_half_width=hull_half_width,
                hull_inset=hull_inset,
                stance_heights=stance_heights,
            )
        origin_xy_arr = np.asarray(map_spec.origin_xy, dtype=np.float64).reshape(2)
        verts, faces = _extract_triangles_from_sight_bvh(
            sight_bvh,
            origin_xy=(float(origin_xy_arr[0]), float(origin_xy_arr[1])),
        )
        return cls(
            verts,
            faces,
            hull_half_width=hull_half_width,
            hull_inset=hull_inset,
            stance_heights=stance_heights,
        )

    def _hull_boxes_local(
        self,
        positions: npt.NDArray[np.float64],
        stances: npt.NDArray[np.int32],
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        """Compute recentered inset hull AABBs ``(bmin, bmax, center, half)`` in float32."""
        local_pos = (positions - self._origin[None, :]).astype(np.float32)
        heights = self.stance_heights[stances]
        half_w = np.float32(self.hull_half_width - self.hull_inset)
        inset = np.float32(self.hull_inset)

        bmin = np.empty_like(local_pos)
        bmax = np.empty_like(local_pos)
        bmin[:, 0] = local_pos[:, 0] - half_w
        bmin[:, 1] = local_pos[:, 1] - half_w
        bmin[:, 2] = local_pos[:, 2] + inset
        bmax[:, 0] = local_pos[:, 0] + half_w
        bmax[:, 1] = local_pos[:, 1] + half_w
        bmax[:, 2] = local_pos[:, 2] + heights - inset

        center = np.float32(0.5) * (bmin + bmax)
        half = np.float32(0.5) * (bmax - bmin)
        return bmin, bmax, center, half

    def check_mesh_clips(
        self,
        positions: npt.ArrayLike,
        stances: npt.ArrayLike,
    ) -> npt.NDArray[np.bool_]:
        """Return ``bool[N]`` marking positions whose inset 3D hull intersects any solid triangle."""
        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        st = normalize_stances(stances).reshape(-1)
        n = len(pos)
        if len(st) != n:
            raise ValueError(f"positions length ({n}) and stances length ({len(st)}) must match")
        if n == 0 or self.num_triangles == 0:
            return np.zeros(n, dtype=np.bool_)

        bmin, bmax, center, half = self._hull_boxes_local(pos, st)
        clipped = np.zeros(n, dtype=np.bool_)

        finite = np.all(np.isfinite(pos), axis=1)
        box_ids = np.flatnonzero(finite).astype(np.int32)
        node_ids = np.zeros(len(box_ids), dtype=np.int32)

        while len(box_ids) > 0:
            overlap = np.all(
                (bmin[box_ids] <= self._node_max[node_ids]) & (bmax[box_ids] >= self._node_min[node_ids]),
                axis=1,
            )
            if not bool(np.any(overlap)):
                break
            box_ids = box_ids[overlap]
            node_ids = node_ids[overlap]

            is_leaf = self._leaf_count[node_ids] > 0
            if bool(np.any(is_leaf)):
                leaf_boxes = box_ids[is_leaf]
                leaf_nodes = node_ids[is_leaf]
                starts = self._leaf_start[leaf_nodes]
                counts = self._leaf_count[leaf_nodes]
                total_pairs = int(counts.sum())
                if total_pairs > 0:
                    pair_boxes = np.repeat(leaf_boxes, counts)
                    # Build flattened triangle indices for each leaf without Python loops.
                    offsets = np.arange(total_pairs, dtype=np.int32) - np.repeat(
                        np.cumsum(counts, dtype=np.int32) - counts, counts
                    )
                    pair_tris = np.repeat(starts, counts) + offsets
                    tri_overlap = np.all(
                        (bmin[pair_boxes] <= self._tri_max[pair_tris]) & (bmax[pair_boxes] >= self._tri_min[pair_tris]),
                        axis=1,
                    )
                    if bool(np.any(tri_overlap)):
                        cand_b = pair_boxes[tri_overlap]
                        cand_t = pair_tris[tri_overlap]
                        hits = _aabb_triangle_intersects(
                            center[cand_b],
                            half[cand_b],
                            self._v0[cand_t],
                            self._v1[cand_t],
                            self._v2[cand_t],
                        )
                        if bool(np.any(hits)):
                            clipped[cand_b[hits]] = True

            internal = ~is_leaf
            if not bool(np.any(internal)):
                break
            int_boxes = box_ids[internal]
            int_nodes = node_ids[internal]
            keep = ~clipped[int_boxes]
            if not bool(np.any(keep)):
                break
            int_boxes = int_boxes[keep]
            int_nodes = int_nodes[keep]
            box_ids = np.concatenate([int_boxes, int_boxes])
            node_ids = np.concatenate([self._left[int_nodes], self._right[int_nodes]])

        return clipped

    def _update_downward_leaf_hits(
        self,
        leaf_rays: npt.NDArray[np.int32],
        leaf_nodes: npt.NDArray[np.int32],
        origins_local: npt.NDArray[np.float32],
        best_z: npt.NDArray[np.float32],
    ) -> None:
        """Update ``best_z`` in place for downward rays intersecting triangles in ``leaf_nodes``."""
        px, py, pz = origins_local[:, 0], origins_local[:, 1], origins_local[:, 2]
        starts = self._leaf_start[leaf_nodes]
        counts = self._leaf_count[leaf_nodes]
        total_pairs = int(counts.sum())
        if total_pairs <= 0:
            return
        pair_rays = np.repeat(leaf_rays, counts)
        offsets = np.arange(total_pairs, dtype=np.int32) - np.repeat(np.cumsum(counts, dtype=np.int32) - counts, counts)
        pair_tris = np.repeat(starts, counts) + offsets
        tmin = self._tri_min[pair_tris]
        tmax = self._tri_max[pair_tris]
        tri_overlap = (
            (px[pair_rays] >= tmin[:, 0])
            & (px[pair_rays] <= tmax[:, 0])
            & (py[pair_rays] >= tmin[:, 1])
            & (py[pair_rays] <= tmax[:, 1])
            & (tmin[:, 2] <= pz[pair_rays])
        )
        if not bool(np.any(tri_overlap)):
            return
        cr = pair_rays[tri_overlap]
        ct = pair_tris[tri_overlap]
        v0 = self._v0[ct]
        e1 = self._v1[ct] - v0
        e2 = self._v2[ct] - v0
        qx = px[cr] - v0[:, 0]
        qy = py[cr] - v0[:, 1]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        non_vert = np.abs(det) > np.float32(_DET_EPS)
        if not bool(np.any(non_vert)):
            return
        cr = cr[non_vert]
        v0 = v0[non_vert]
        e1 = e1[non_vert]
        e2 = e2[non_vert]
        qx = qx[non_vert]
        qy = qy[non_vert]
        inv_det = np.float32(1.0) / det[non_vert]
        u = (qx * e2[:, 1] - qy * e2[:, 0]) * inv_det
        v = (e1[:, 0] * qy - e1[:, 1] * qx) * inv_det
        inside = (u >= np.float32(-_BARY_EPS)) & (v >= np.float32(-_BARY_EPS)) & (u + v <= np.float32(1.0 + _BARY_EPS))
        if not bool(np.any(inside)):
            return
        hit_r = cr[inside]
        hit_z = v0[inside, 2] + u[inside] * e1[inside, 2] + v[inside] * e2[inside, 2]
        below = hit_z <= pz[hit_r]
        if bool(np.any(below)):
            np.maximum.at(best_z, hit_r[below], hit_z[below])

    def _downward_hit_z(self, origins_local: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """Return highest triangle Z ``<= origins_local[:, 2]`` under each ``(x, y)`` ray, or ``-inf``."""
        m = len(origins_local)
        if m == 0 or self.num_triangles == 0:
            return np.full(m, -np.inf, dtype=np.float32)

        best_z = np.full(m, -np.inf, dtype=np.float32)
        px = origins_local[:, 0]
        py = origins_local[:, 1]
        pz = origins_local[:, 2]

        finite = np.all(np.isfinite(origins_local), axis=1)
        ray_ids = np.flatnonzero(finite).astype(np.int32)
        node_ids = np.zeros(len(ray_ids), dtype=np.int32)

        while len(ray_ids) > 0:
            nmin = self._node_min[node_ids]
            nmax = self._node_max[node_ids]
            overlap = (
                (px[ray_ids] >= nmin[:, 0])
                & (px[ray_ids] <= nmax[:, 0])
                & (py[ray_ids] >= nmin[:, 1])
                & (py[ray_ids] <= nmax[:, 1])
                & (nmin[:, 2] <= pz[ray_ids])
                & (nmax[:, 2] > best_z[ray_ids])
            )
            if not bool(np.any(overlap)):
                break
            ray_ids = ray_ids[overlap]
            node_ids = node_ids[overlap]

            is_leaf = self._leaf_count[node_ids] > 0
            if bool(np.any(is_leaf)):
                self._update_downward_leaf_hits(ray_ids[is_leaf], node_ids[is_leaf], origins_local, best_z)

            internal = ~is_leaf
            if not bool(np.any(internal)):
                break
            int_rays = ray_ids[internal]
            int_nodes = node_ids[internal]
            ray_ids = np.concatenate([int_rays, int_rays])
            node_ids = np.concatenate([self._left[int_nodes], self._right[int_nodes]])

        return best_z

    def floor_gap_below(self, positions: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """Return vertical distance from each foot position to the highest floor under its inset footprint.

        Samples 5 vertical downward rays per position (center plus the 4 inset footprint corners)
        starting at ``z + hull_inset``. Returns ``+inf`` when no surface lies beneath the footprint.
        """
        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        n = len(pos)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        if self.num_triangles == 0:
            return np.full(n, np.inf, dtype=np.float32)

        local_pos = (pos - self._origin[None, :]).astype(np.float32)
        half_w = np.float32(self.hull_half_width - self.hull_inset)
        inset = np.float32(self.hull_inset)
        offsets = np.array(
            [
                [0.0, 0.0, inset],
                [-half_w, -half_w, inset],
                [-half_w, half_w, inset],
                [half_w, -half_w, inset],
                [half_w, half_w, inset],
            ],
            dtype=np.float32,
        )
        origins = (local_pos[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
        hit_z = self._downward_hit_z(origins).reshape(n, 5)
        highest_floor = hit_z.max(axis=1)
        gap = np.where(
            np.isfinite(highest_floor),
            np.maximum(np.float32(0.0), local_pos[:, 2] - highest_floor),
            np.float32(np.inf),
        )
        return gap.astype(np.float32)

    def audit_positions(
        self,
        positions: npt.ArrayLike,
        stances: npt.ArrayLike,
        *,
        alive: npt.ArrayLike | None = None,
        on_ground: npt.ArrayLike | None = None,
        on_ladder: npt.ArrayLike | None = None,
        vel: npt.ArrayLike | None = None,
        freeze_vel_eps: float = DEFAULT_FREEZE_VEL_EPS,
        air_gap_eps: float = DEFAULT_AIR_GAP_EPS,
    ) -> PositionAuditResult:
        """Audit a batch of agent snapshots for mesh-penetration clips and mid-air freezes."""
        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        st = normalize_stances(stances).reshape(-1)
        n = len(pos)
        if len(st) != n:
            raise ValueError(f"positions length ({n}) and stances length ({len(st)}) must match")

        alive_mask = np.ones(n, dtype=np.bool_) if alive is None else np.asarray(alive, dtype=np.bool_).reshape(-1)
        clipped = np.zeros(n, dtype=np.bool_)
        if bool(np.any(alive_mask)):
            clipped[alive_mask] = self.check_mesh_clips(pos[alive_mask], st[alive_mask])

        floor_gap = np.zeros(n, dtype=np.float32)
        mid_air_frozen = np.zeros(n, dtype=np.bool_)
        if on_ground is not None:
            grounded = np.asarray(on_ground, dtype=np.bool_).reshape(-1)
            ladder = (
                np.zeros(n, dtype=np.bool_) if on_ladder is None else np.asarray(on_ladder, dtype=np.bool_).reshape(-1)
            )
            cand = alive_mask & (~grounded) & (~ladder)
            if vel is not None:
                vel_arr = np.asarray(vel, dtype=np.float64).reshape(-1, 3)
                speed = np.linalg.norm(vel_arr, axis=1)
                cand &= speed <= float(freeze_vel_eps)
            if bool(np.any(cand)):
                gaps = self.floor_gap_below(pos[cand])
                floor_gap[cand] = gaps
                mid_air_frozen[cand] = gaps > float(air_gap_eps)

        return PositionAuditResult(clipped=clipped, mid_air_frozen=mid_air_frozen, floor_gap=floor_gap)

    def audit_trajectory(
        self,
        positions: npt.ArrayLike,
        stances: npt.ArrayLike,
        *,
        alive: npt.ArrayLike | None = None,
        on_ground: npt.ArrayLike | None = None,
        on_ladder: npt.ArrayLike | None = None,
        vel: npt.ArrayLike | None = None,
        freeze_vel_eps: float = DEFAULT_FREEZE_VEL_EPS,
        air_gap_eps: float = DEFAULT_AIR_GAP_EPS,
        min_freeze_ticks: int = DEFAULT_MIN_FREEZE_TICKS,
    ) -> TrajectoryAuditReport:
        """Audit a ``[T, A, 3]`` trajectory for mesh clips and sustained mid-air freezes."""
        pos = np.asarray(positions, dtype=np.float64)
        if pos.ndim != 3 or pos.shape[2] != 3:
            raise ValueError(f"positions must have shape (T, A, 3), got {pos.shape}")
        num_ticks, num_bots = pos.shape[0], pos.shape[1]
        st = normalize_stances(stances)
        if st.shape != (num_ticks, num_bots):
            raise ValueError(f"stances must have shape {(num_ticks, num_bots)}, got {st.shape}")

        alive_mask = (
            np.ones((num_ticks, num_bots), dtype=np.bool_)
            if alive is None
            else np.asarray(alive, dtype=np.bool_).reshape(num_ticks, num_bots)
        )
        total_samples = int(alive_mask.sum())

        flat_pos = pos.reshape(-1, 3)
        flat_st = st.reshape(-1)
        flat_alive = alive_mask.reshape(-1)
        res = self.audit_positions(
            flat_pos,
            flat_st,
            alive=flat_alive,
            on_ground=None if on_ground is None else np.asarray(on_ground, dtype=np.bool_).reshape(-1),
            on_ladder=None if on_ladder is None else np.asarray(on_ladder, dtype=np.bool_).reshape(-1),
            vel=None if vel is None else np.asarray(vel, dtype=np.float64).reshape(-1, 3),
            freeze_vel_eps=freeze_vel_eps,
            air_gap_eps=air_gap_eps,
        )

        clipped_2d = res.clipped.reshape(num_ticks, num_bots)
        clips: list[TrajectoryFinding] = []
        for tick, bot in np.argwhere(clipped_2d):
            t_i, b_i = int(tick), int(bot)
            st_i = int(st[t_i, b_i])
            p = pos[t_i, b_i]
            clips.append(
                TrajectoryFinding(
                    tick=t_i,
                    bot=b_i,
                    pos=(float(p[0]), float(p[1]), float(p[2])),
                    stance=st_i,
                    stance_name=stance_name(st_i),
                    reason="mesh_clip",
                )
            )

        frozen_raw = res.mid_air_frozen.reshape(num_ticks, num_bots)
        min_run = max(1, int(min_freeze_ticks))
        freezes: list[TrajectoryFinding] = []
        if bool(np.any(frozen_raw)):
            for b_i in range(num_bots):
                streak = 0
                for t_i in range(num_ticks):
                    if frozen_raw[t_i, b_i]:
                        streak += 1
                        if streak == min_run:
                            st_i = int(st[t_i, b_i])
                            p = pos[t_i, b_i]
                            freezes.append(
                                TrajectoryFinding(
                                    tick=t_i,
                                    bot=b_i,
                                    pos=(float(p[0]), float(p[1]), float(p[2])),
                                    stance=st_i,
                                    stance_name=stance_name(st_i),
                                    reason="mid_air_freeze",
                                )
                            )
                    else:
                        streak = 0

        return TrajectoryAuditReport(
            total_samples=total_samples,
            clip_count=len(clips),
            mid_air_freeze_count=len(freezes),
            clips=tuple(clips),
            mid_air_freezes=tuple(freezes),
        )

    def audit_nav_links(
        self,
        sim_map: SimMap,
        *,
        blocked_links: frozenset[tuple[int, int]] = frozenset(),
        samples_per_link: int = 5,
    ) -> NavLinkPassabilitySummary:
        """Check standing-hull 3D clearance along all active ``walk`` and ``drop`` nav links."""
        area_centers = {area.id: np.asarray(area.center, dtype=np.float64) for area in sim_map.areas}
        n_samples = max(2, int(samples_per_link))
        ts = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)

        walk_edges: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = []
        drop_edges: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = []
        known_blocked = 0

        for edge in sim_map.edges:
            if edge.kind not in ("walk", "drop"):
                continue
            if (edge.source, edge.target) in blocked_links:
                known_blocked += 1
                continue
            src = area_centers.get(edge.source)
            dst = area_centers.get(edge.target)
            if src is None or dst is None:
                continue
            if edge.kind == "walk":
                walk_edges.append((src, dst))
            else:
                drop_edges.append((src, dst))

        def _count_clipped(
            edges: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]],
            *,
            is_drop: bool,
        ) -> int:
            if not edges:
                return 0
            srcs = np.asarray([e[0] for e in edges], dtype=np.float64)
            dsts = np.asarray([e[1] for e in edges], dtype=np.float64)
            pts = srcs[:, None, :] * (1.0 - ts[None, :, None]) + dsts[:, None, :] * ts[None, :, None]
            if is_drop:
                # During a drop, keep the upper Z until approaching the landing area.
                pts[:, :-1, 2] = np.maximum(srcs[:, None, 2], pts[:, :-1, 2])
            flat_pts = pts.reshape(-1, 3)
            stances = np.full(len(flat_pts), STANCE_STAND, dtype=np.int32)
            clipped = self.check_mesh_clips(flat_pts, stances).reshape(len(edges), n_samples)
            return int(np.any(clipped, axis=1).sum())

        walk_clipped = _count_clipped(walk_edges, is_drop=False)
        drop_clipped = _count_clipped(drop_edges, is_drop=True)
        return NavLinkPassabilitySummary(
            walk_total=len(walk_edges),
            walk_passable=len(walk_edges) - walk_clipped,
            walk_clipped=walk_clipped,
            drop_total=len(drop_edges),
            drop_passable=len(drop_edges) - drop_clipped,
            drop_clipped=drop_clipped,
            known_blocked=known_blocked,
        )


def _load_auditor_for_map(
    map_name: str,
    maps_dir: Path,
    *,
    hull_half_width: float = DEFAULT_HULL_HALF_WIDTH,
    hull_inset: float = DEFAULT_HULL_INSET,
    auditor_cache: dict[str, CollisionAuditor] | None = None,
) -> CollisionAuditor:
    """Load and cache a :class:`CollisionAuditor` for ``map_name`` from ``maps_dir``."""
    if auditor_cache is not None and map_name in auditor_cache:
        return auditor_cache[map_name]
    if Path(map_name).name != map_name:
        raise ValueError(f"invalid map name in replay: {map_name!r}")
    simmesh_path = maps_dir / f"{map_name}.simmesh.npz"
    if not simmesh_path.is_file():
        raise FileNotFoundError(f"missing collision mesh sidecar: {simmesh_path}")
    simmap_path = maps_dir / f"{map_name}.simmap.json"
    sim_map = read_sim_map(simmap_path) if simmap_path.is_file() else None
    auditor = CollisionAuditor.from_simmesh_npz(
        simmesh_path,
        sim_map=sim_map,
        exclude_doors=True,
        exclude_breakables=True,
        hull_half_width=hull_half_width,
        hull_inset=hull_inset,
    )
    if auditor_cache is not None:
        auditor_cache[map_name] = auditor
    return auditor


def audit_replay_document(
    document: Mapping[str, Any],
    maps_dir: Path,
    *,
    replay_path: str = "<memory>",
    hull_half_width: float = DEFAULT_HULL_HALF_WIDTH,
    hull_inset: float = DEFAULT_HULL_INSET,
    auditor_cache: dict[str, CollisionAuditor] | None = None,
) -> ReplayAuditReport:
    """Audit every frame of every alive bot in a parsed ``step-*.json`` replay document."""
    cache = {} if auditor_cache is None else auditor_cache
    area_maps: Sequence[Mapping[str, Any]] = document.get("area_maps") or ()
    episode_map: Sequence[int] = document.get("episode_map") or ()
    players_blocks: Sequence[Mapping[str, Any]] = document.get("players") or ()
    bot_tracks: Sequence[Sequence[Sequence[float]]] = document.get("bot") or ()

    num_episodes = len(players_blocks) if players_blocks else len(bot_tracks)
    frames_checked = 0
    clips: list[ReplayClipFinding] = []

    for ep in range(num_episodes):
        if ep >= len(episode_map):
            raise ValueError(f"episode {ep} missing entry in episode_map")
        map_idx = int(episode_map[ep])
        if map_idx < 0 or map_idx >= len(area_maps):
            raise ValueError(f"episode {ep} references out-of-range area_maps index {map_idx}")
        map_name = str(area_maps[map_idx]["map_name"])
        auditor = _load_auditor_for_map(
            map_name,
            maps_dir,
            hull_half_width=hull_half_width,
            hull_inset=hull_inset,
            auditor_cache=cache,
        )

        if players_blocks:
            player_list: Sequence[Mapping[str, Any]] = players_blocks[ep].get("list") or ()
            for bot_idx, player in enumerate(player_list):
                track = np.asarray(player.get("track") or (), dtype=np.float64).reshape(-1, 3)
                if len(track) == 0:
                    continue
                n_frames = len(track)
                raw_stance = player.get("stance")
                stances = (
                    np.full(n_frames, STANCE_STAND, dtype=np.int32)
                    if raw_stance is None
                    else normalize_stances(raw_stance).reshape(-1)
                )
                raw_alive = player.get("alive")
                alive = (
                    np.ones(n_frames, dtype=np.bool_)
                    if raw_alive is None
                    else np.asarray(raw_alive, dtype=np.bool_).reshape(-1)
                )
                alive_frames = np.flatnonzero(alive)
                frames_checked += len(alive_frames)
                if len(alive_frames) == 0:
                    continue
                clipped = auditor.check_mesh_clips(track[alive_frames], stances[alive_frames])
                for local_idx in np.flatnonzero(clipped):
                    frame_idx = int(alive_frames[local_idx])
                    st_i = int(stances[frame_idx])
                    p = track[frame_idx]
                    clips.append(
                        ReplayClipFinding(
                            episode=ep,
                            map_name=map_name,
                            bot=bot_idx,
                            frame=frame_idx,
                            pos=(float(p[0]), float(p[1]), float(p[2])),
                            stance=st_i,
                            stance_name=stance_name(st_i),
                        )
                    )
        else:
            track = np.asarray(bot_tracks[ep], dtype=np.float64).reshape(-1, 3)
            if len(track) == 0:
                continue
            stances = np.full(len(track), STANCE_STAND, dtype=np.int32)
            frames_checked += len(track)
            clipped = auditor.check_mesh_clips(track, stances)
            for frame_idx in np.flatnonzero(clipped):
                f_i = int(frame_idx)
                p = track[f_i]
                clips.append(
                    ReplayClipFinding(
                        episode=ep,
                        map_name=map_name,
                        bot=0,
                        frame=f_i,
                        pos=(float(p[0]), float(p[1]), float(p[2])),
                        stance=STANCE_STAND,
                        stance_name=STANCE_NAMES[STANCE_STAND],
                    )
                )

    return ReplayAuditReport(
        replay_path=replay_path,
        episodes_checked=num_episodes,
        frames_checked=frames_checked,
        clip_count=len(clips),
        clips=tuple(clips),
    )


class StressRolloutData(NamedTuple):
    """World-space trajectory arrays collected from a randomized movement stress rollout."""

    positions: npt.NDArray[np.float64]  # float64[T, A, 3] world coordinates
    velocities: npt.NDArray[np.float32]  # float32[T, A, 3]
    stances: npt.NDArray[np.int32]  # int32[T, A]
    alive: npt.NDArray[np.bool_]  # bool[T, A]
    on_ground: npt.NDArray[np.bool_]  # bool[T, A]
    on_ladder: npt.NDArray[np.bool_]  # bool[T, A]


def generate_stress_move_actions(
    num_ticks: int,
    num_agents: int,
    *,
    seed: int = 0,
) -> MoveAction:
    """Generate a deterministic randomized ``MoveAction`` schedule covering walk, sprint, stances, jump, and slide."""
    rng = np.random.default_rng(seed)
    move_xy = np.zeros((num_ticks, 1, num_agents, 2), dtype=np.float32)
    yaw_delta = np.zeros((num_ticks, 1, num_agents), dtype=np.float32)
    pitch_delta = np.zeros((num_ticks, 1, num_agents), dtype=np.float32)
    want_stance = np.zeros((num_ticks, 1, num_agents), dtype=np.int8)
    want_sprint = np.zeros((num_ticks, 1, num_agents), dtype=np.bool_)
    want_jump = np.zeros((num_ticks, 1, num_agents), dtype=np.bool_)
    want_slide = np.zeros((num_ticks, 1, num_agents), dtype=np.bool_)
    want_lean = np.zeros((num_ticks, 1, num_agents), dtype=np.int8)

    for bot in range(num_agents):
        tick = 0
        while tick < num_ticks:
            seg_len = int(rng.integers(8, 22))
            end = min(num_ticks, tick + seg_len)
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            move_xy[tick:end, 0, bot, 0] = np.float32(np.cos(angle))
            move_xy[tick:end, 0, bot, 1] = np.float32(np.sin(angle))
            yaw_delta[tick:end, 0, bot] = np.float32(rng.uniform(-12.0, 12.0))
            pitch_delta[tick:end, 0, bot] = np.float32(rng.uniform(-4.0, 4.0))

            mode = int(rng.integers(0, 6))
            if mode == 0:
                # Walk standing
                want_stance[tick:end, 0, bot] = STANCE_STAND
            elif mode == 1:
                # Sprint and occasionally slide at segment end
                want_stance[tick:end, 0, bot] = STANCE_STAND
                want_sprint[tick:end, 0, bot] = True
                if end - tick >= 4:
                    want_slide[end - 2 : end, 0, bot] = True
            elif mode == 2:
                # Crouch walk
                want_stance[tick:end, 0, bot] = STANCE_CROUCH
            elif mode == 3:
                # Prone crawl then stand up on next segment
                want_stance[tick:end, 0, bot] = STANCE_PRONE
            elif mode == 4:
                # Jump pulse while moving
                want_stance[tick:end, 0, bot] = STANCE_STAND
                want_jump[tick, 0, bot] = True
                if tick + 10 < end:
                    want_jump[tick + 10, 0, bot] = True
            else:
                # Stand-up transition / lean while wall-sliding
                want_stance[tick:end, 0, bot] = STANCE_STAND
                want_lean[tick:end, 0, bot] = np.int8(rng.choice([-1, 0, 1]))
            tick = end

    return MoveAction(
        move_xy=jnp.asarray(move_xy),
        yaw_delta=jnp.asarray(yaw_delta),
        pitch_delta=jnp.asarray(pitch_delta),
        want_stance=jnp.asarray(want_stance),
        want_sprint=jnp.asarray(want_sprint),
        want_jump=jnp.asarray(want_jump),
        want_slide=jnp.asarray(want_slide),
        want_lean=jnp.asarray(want_lean),
    )


def _scan_movement_rollout(
    agents: Any,
    actions: MoveAction,
    tables: SimStaticTables,
    world: WorldDynamicState,
    config: SimConfig,
) -> dict[str, jax.Array]:
    """Run ``step_movement`` over a sequence of ``MoveAction`` ticks with ``jax.lax.scan``."""

    def _step(carry: Any, action: MoveAction) -> tuple[Any, dict[str, jax.Array]]:
        nxt = step_movement(carry, action, tables, config, world=world)
        snap = {
            "pos": nxt.pos[0],
            "vel": nxt.vel[0],
            "stance": nxt.stance[0],
            "alive": nxt.alive[0],
            "on_ground": nxt.on_ground[0],
            "on_ladder": nxt.on_ladder[0],
        }
        return nxt, snap

    _, history = jax.lax.scan(_step, agents, actions)
    return history


_JIT_SCAN_MOVEMENT = jax.jit(_scan_movement_rollout, static_argnames=("config",))


def run_movement_stress_rollout(
    map_spec: MapSpec,
    *,
    num_bots: int = 16,
    num_ticks: int = 150,
    seed: int = 0,
    open_doors: bool = True,
) -> StressRolloutData:
    """Spawn ``num_bots`` across random nav areas and run a randomized movement stress rollout."""
    if num_bots < 1:
        raise ValueError(f"num_bots must be >= 1, got {num_bots}")
    if num_ticks < 1:
        raise ValueError(f"num_ticks must be >= 1, got {num_ticks}")

    cap_agents = int(map_spec.config.caps.agents)
    active_bots = min(num_bots, cap_agents)
    rng = np.random.default_rng(seed)

    state = init_empty_state(jax.random.PRNGKey(seed), batch_size=1, caps=map_spec.config.caps)
    num_areas = max(1, int(map_spec.valid_area_count))
    area_pos_np = np.asarray(map_spec.tables.area_centers[:num_areas], dtype=np.float32)

    replace_pick = active_bots > num_areas
    chosen_areas = rng.choice(num_areas, size=active_bots, replace=replace_pick).astype(np.int32)

    pos_np = np.zeros((1, cap_agents, 3), dtype=np.float32)
    pos_np[0, :active_bots] = area_pos_np[chosen_areas]
    snapped_pos = snap_pos_to_floor_z(
        jnp.asarray(pos_np, dtype=jnp.float32),
        map_spec.tables,
        cell_size=map_spec.cell_size,
    )

    active_np = np.zeros((1, cap_agents), dtype=np.bool_)
    active_np[0, :active_bots] = True
    area_idx_np = np.full((1, cap_agents), NO_INDEX, dtype=np.int32)
    area_idx_np[0, :active_bots] = chosen_areas
    yaw_np = np.zeros((1, cap_agents), dtype=np.float32)
    yaw_np[0, :active_bots] = rng.uniform(-180.0, 180.0, size=active_bots).astype(np.float32)

    motor = state.agents.motor._replace(
        eye_height=jnp.full((1, cap_agents), STAND_EYE_HEIGHT, dtype=jnp.float32),
        stamina_max=jnp.full((1, cap_agents), 100.0, dtype=jnp.float32),
        fall_start_z=jnp.full((1, cap_agents), jnp.nan, dtype=jnp.float32),
    )
    agents = state.agents._replace(
        pos=snapped_pos,
        vel=jnp.zeros((1, cap_agents, 3), dtype=jnp.float32),
        yaw=jnp.asarray(yaw_np, dtype=jnp.float32),
        pitch=jnp.zeros((1, cap_agents), dtype=jnp.float32),
        stance=jnp.full((1, cap_agents), STANCE_STAND, dtype=jnp.int8),
        health=jnp.full((1, cap_agents), FULL_HEALTH, dtype=jnp.float32),
        alive=jnp.asarray(active_np, dtype=jnp.bool_),
        stamina=jnp.full((1, cap_agents), 100.0, dtype=jnp.float32),
        on_ground=jnp.asarray(active_np, dtype=jnp.bool_),
        on_ladder=jnp.zeros((1, cap_agents), dtype=jnp.bool_),
        area_idx=jnp.asarray(area_idx_np, dtype=jnp.int32),
        team=jnp.full((1, cap_agents), TEAM_SECURITY, dtype=jnp.int8),
        active_mask=jnp.asarray(active_np, dtype=jnp.bool_),
        motor=motor,
    )

    world = state.world
    if open_doors:
        world = world._replace(
            door_open=jnp.ones_like(world.door_open),
            breakable_hp=jnp.zeros_like(world.breakable_hp),
        )

    actions = generate_stress_move_actions(num_ticks, cap_agents, seed=seed + 1)
    history = _JIT_SCAN_MOVEMENT(agents, actions, map_spec.tables, world, map_spec.config)

    origin_xy = np.asarray(map_spec.origin_xy, dtype=np.float64).reshape(2)
    pos_local = np.asarray(history["pos"][:, :active_bots], dtype=np.float64)
    pos_world = pos_local + np.array([origin_xy[0], origin_xy[1], 0.0], dtype=np.float64)[None, None, :]

    return StressRolloutData(
        positions=pos_world,
        velocities=np.asarray(history["vel"][:, :active_bots], dtype=np.float32),
        stances=np.asarray(history["stance"][:, :active_bots], dtype=np.int32),
        alive=np.asarray(history["alive"][:, :active_bots], dtype=np.bool_),
        on_ground=np.asarray(history["on_ground"][:, :active_bots], dtype=np.bool_),
        on_ladder=np.asarray(history["on_ladder"][:, :active_bots], dtype=np.bool_),
    )


def audit_replay_file(
    replay_path: Path,
    maps_dir: Path,
    *,
    hull_half_width: float = DEFAULT_HULL_HALF_WIDTH,
    hull_inset: float = DEFAULT_HULL_INSET,
    auditor_cache: dict[str, CollisionAuditor] | None = None,
) -> ReplayAuditReport:
    """Load an exported ``step-*.json`` replay file and audit every alive bot frame for clips."""
    document = json.loads(replay_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{replay_path}: expected JSON object")
    return audit_replay_document(
        document,
        maps_dir,
        replay_path=str(replay_path),
        hull_half_width=hull_half_width,
        hull_inset=hull_inset,
        auditor_cache=auditor_cache,
    )


__all__ = [
    "DEFAULT_AIR_GAP_EPS",
    "DEFAULT_FREEZE_VEL_EPS",
    "DEFAULT_HULL_HALF_WIDTH",
    "DEFAULT_HULL_INSET",
    "DEFAULT_MIN_FREEZE_TICKS",
    "STANCE_NAMES",
    "CollisionAuditor",
    "NavLinkPassabilitySummary",
    "PositionAuditResult",
    "ReplayAuditReport",
    "ReplayClipFinding",
    "StressRolloutData",
    "TrajectoryAuditReport",
    "TrajectoryFinding",
    "audit_replay_document",
    "audit_replay_file",
    "generate_stress_move_actions",
    "normalize_stances",
    "run_movement_stress_rollout",
    "stance_name",
]
