"""Walk links between nav areas that touch at the same height but have no nav connection.

Real maps have areas whose edges meet with no connection either way. A player walks across such a seam, so
the export adds a walk link in each direction where a standing hull passes it (`mapgen.sim.hullroutes`). A
pair qualifies when the areas' edges lie at most `TOUCH_GAP` units apart horizontally, share a stretch of
border, and the areas' heights at the middle of that stretch differ by at most `STEP_HEIGHT`. Inferred links
are marked `inferred`, are not used by stock bots (the engine's bots follow nav connections only) and never
replace a link the nav mesh has.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Final

import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.navgraph import STEP_HEIGHT
from mapgen.sim.hullroutes import _plane_height, blocked_links
from mapgen.sim.map import SimArea, SimEdge, SimMap
from mapgen.sim.movement import RUN_SPEED

# Environment variable that turns the inference on when it is "1".
INFER_ENV: Final = "MAPGEN_INFER_WALK_LINKS"
# Largest horizontal gap (units) between two edges that still counts as touching.
TOUCH_GAP: Final = 32.0


def inference_enabled() -> bool:
    """Whether the environment asks for inferred walk links (off unless `MAPGEN_INFER_WALK_LINKS` is `1`)."""
    return os.environ.get(INFER_ENV) == "1"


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


def _candidates(sim: SimMap) -> list[SimEdge]:
    linked = {(e.source, e.target) for e in sim.edges}
    areas = sorted(sim.areas, key=lambda a: a.id)
    boxes = np.array([np.asarray(a.corners, np.float64)[:, :2] for a in areas]).reshape(len(areas), 4, 2)
    lo, hi = boxes.min(axis=1), boxes.max(axis=1)
    out: list[SimEdge] = []
    for i, first in enumerate(areas):
        # Cheap box test for every later area at once; the exact test runs on the few that pass.
        gap = np.maximum(lo[i + 1 :] - hi[i], lo[i] - hi[i + 1 :])
        near = (gap.max(axis=1) <= TOUCH_GAP) & (gap.max(axis=1) >= 0)
        for k in np.flatnonzero(near):
            second = areas[i + 1 + int(k)]
            if (first.id, second.id) in linked and (second.id, first.id) in linked:
                continue
            found = _touching_height_gap(first, second)
            if found is None or found[1] > STEP_HEIGHT:
                continue
            distance = float(np.linalg.norm(np.asarray(first.center) - np.asarray(second.center)))
            for source, target in ((first.id, second.id), (second.id, first.id)):
                if (source, target) not in linked:
                    out.append(SimEdge(source, target, distance, distance / RUN_SPEED, "walk", False, True))
    return out


def with_inferred_walk_links(sim: SimMap, mesh: CollisionMesh) -> SimMap:
    """The map with a walk link added for each direction between touching same-height areas that the nav leaves
    unlinked and that a standing hull walks on `mesh`, appended after the nav's links in id order."""
    candidates = _candidates(sim)
    if not candidates:
        return sim
    blocked = blocked_links(replace(sim, edges=tuple(candidates)), mesh)
    kept = [e for e in candidates if (e.source, e.target) not in blocked]
    return replace(sim, edges=(*sim.edges, *kept)) if kept else sim


__all__ = ["INFER_ENV", "TOUCH_GAP", "inference_enabled", "with_inferred_walk_links"]
