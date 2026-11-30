"""sightlines: how far standing players see, and the long open lanes across approaches.

Samples standing eye positions over the nav mesh and casts rays between them
(rules in `mapgen.model.sightlines`). Sampling density (`grid_spacing`), range,
the long-lane length and the seed are parameters; their values are in the
output. Sight is blocked as `mapgen.geometry.collision` describes.

A long open lane is a visible pair at least `long_lane_length` apart whose
line, seen from above, crosses a polyline of the `approaches` analyzer. Each
lane lists the stage and approach it crosses, its endpoints (eye positions) and
its length. At most `MAX_LANES` are listed, longest first;
`long_lane_count` is the total.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mapgen.analyze import MapFiles, register
from mapgen.geometry.collision import load_collision_mesh
from mapgen.model.nav import load_nav
from mapgen.model.sightlines import (
    GRID_SPACING,
    HISTOGRAM_BIN,
    LONG_LANE_LENGTH,
    MAX_LONG_PAIRS,
    MAX_RANGE,
    MAX_SHORT_PAIRS,
    SEED,
    Field,
    measure_field,
    sample_eyes,
    segments_cross_polyline,
    weighted_quantile,
)

MAX_LANES = 200
_QUANTILES = (0.5, 0.9, 0.99)


def _round(values: Sequence[float], digits: int = 1) -> list[float]:
    return [round(float(v), digits) for v in values]


def _distribution(values: np.ndarray[Any, Any], weights: np.ndarray[Any, Any]) -> dict[str, object]:
    out: dict[str, object] = {f"p{int(q * 100)}": round(weighted_quantile(values, weights, q), 1) for q in _QUANTILES}
    out["max"] = round(float(values.max()), 1) if len(values) else 0.0
    return out


def find_lanes(
    field: Field, approaches: Sequence[Mapping[str, Any]], long_length: float
) -> tuple[int, list[dict[str, object]]]:
    """Visible pairs of at least `long_length` that cross an approach: (count, the longest MAX_LANES)."""
    eyes = field.samples.eyes
    long_pairs = np.flatnonzero(field.lengths >= long_length)
    starts, ends = eyes[field.pair_ends[long_pairs, 0]], eyes[field.pair_ends[long_pairs, 1]]
    crossings: list[list[tuple[int, int]]] = [[] for _ in long_pairs]
    for stage in approaches:
        for index, approach in enumerate(stage["approaches"]):
            hits = segments_cross_polyline(starts, ends, np.array(approach["polyline"], dtype=np.float64))
            for k in np.flatnonzero(hits).tolist():
                crossings[k].append((int(stage["stage"]), index))
    lanes = []
    for k, pair in enumerate(long_pairs):
        if not crossings[k]:
            continue
        a, b = (int(x) for x in field.pair_ends[pair])
        start, end = sorted((tuple(eyes[a].round(1)), tuple(eyes[b].round(1))))
        lanes.append(
            {
                "length": round(float(field.lengths[pair]), 1),
                "start": [float(v) for v in start],
                "end": [float(v) for v in end],
                "crosses": [{"stage": s, "approach": i} for s, i in sorted(crossings[k])],
            }
        )
    lanes.sort(key=lambda lane: (-float(lane["length"]), lane["start"], lane["end"]))  # type: ignore[arg-type]
    return len(lanes), lanes[:MAX_LANES]


@register(
    "sightlines",
    version=2,
    physics_models=True,
    description="Sightline lengths and visible area from sampled eye positions; long open lanes across approaches.",
    inputs=["bsp", "nav"],
    uses=["approaches"],
)
def sightlines(files: MapFiles) -> Mapping[str, object]:
    mesh = load_collision_mesh(files.path("bsp"), files.models_root)
    samples = sample_eyes(load_nav(files.path("nav")), mesh)
    field = measure_field(mesh, samples)
    stages = files.output("approaches")["stages"]
    assert isinstance(stages, list)
    lane_count, lanes = find_lanes(field, stages, LONG_LANE_LENGTH)

    edges = np.arange(0.0, MAX_RANGE + HISTOGRAM_BIN, HISTOGRAM_BIN)
    histogram, _ = np.histogram(field.lengths, bins=edges, weights=field.pair_weights)
    eyes = samples.eyes
    return {
        "parameters": {
            "eye_height": 64.0,
            "grid_spacing": GRID_SPACING,
            "max_range": MAX_RANGE,
            "long_lane_length": LONG_LANE_LENGTH,
            "max_short_pairs": MAX_SHORT_PAIRS,
            "max_long_pairs": MAX_LONG_PAIRS,
            "seed": SEED,
        },
        "samples": {
            "total": samples.total,
            "skipped_inside_solid": samples.skipped_inside_solid,
            "skipped_share": round(samples.skipped_inside_solid / samples.total, 6) if samples.total else 0.0,
            "used": len(eyes),
        },
        "pairs": {"candidates": field.candidate_pairs, "cast": field.cast_pairs, "visible": len(field.lengths)},
        "length_histogram": {
            "bin": HISTOGRAM_BIN,
            "estimated_pairs": _round(histogram.tolist()),
        },
        "length_distribution": _distribution(field.lengths, field.pair_weights),
        "visible_area_distribution": _distribution(field.visible_area, np.ones(len(eyes))),
        "longest_sightline_distribution": _distribution(field.longest, np.ones(len(eyes))),
        "per_sample": [
            {
                "area": int(samples.areas[i]),
                "eye": _round(eyes[i].tolist(), 1),
                "visible_area": round(float(field.visible_area[i]), 1),
                "longest": round(float(field.longest[i]), 1),
            }
            for i in range(len(eyes))
        ],
        "long_lane_count": lane_count,
        "long_lanes": lanes,
    }
