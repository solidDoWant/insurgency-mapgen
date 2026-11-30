"""Sightline field: standing eye positions over the nav mesh and how far they see.

Samples: every nav area gets its centre; an area wider or deeper than
`grid_spacing` also gets one sample per `grid_spacing` cell. Each sample is a
standing eye position (`EYE_HEIGHT` above the nav surface) and carries a weight
of area / samples-in-that-area, the floor it stands for. A sample whose eye
lies inside solid geometry is skipped and counted, never moved: the shipped
navs were saved against older builds of the maps.

Pairs: every pair of samples no further apart than `max_range` is a candidate.
Visibility is symmetric, so each pair is cast once. When there are more
candidates than the budget (`max_pairs`, kept apart for long and short pairs),
a seeded random subset is cast and each cast pair stands for 1 / keep-share
pairs. Long pairs (at least `long_length`) have their own budget so that the
long open lanes are not thinned by the many short pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import NavMesh
from mapgen.model.navgraph import area_center, area_height_at
from mapgen.model.spawnsafety import EYE_HEIGHT

GRID_SPACING: Final = 256.0
MAX_RANGE: Final = 4096.0
# A sightline at least this long is a long open lane when it crosses an approach.
LONG_LANE_LENGTH: Final = 2500.0
SEED: Final = 1
MAX_SHORT_PAIRS: Final = 1_000_000
MAX_LONG_PAIRS: Final = 1_000_000
HISTOGRAM_BIN: Final = 256.0

_ROW_CHUNK: Final = 256
_CAST_BATCH: Final = 50_000


@dataclass(frozen=True)
class Samples:
    eyes: NDArray[np.float64]  # (N, 3)
    areas: NDArray[np.int64]  # nav area id of each sample
    weights: NDArray[np.float64]  # floor area each sample stands for
    skipped_inside_solid: int
    total: int  # samples before skipping


@dataclass(frozen=True)
class Field:
    samples: Samples
    visible_area: NDArray[np.float64]  # per sample, estimated floor area it sees
    longest: NDArray[np.float64]  # per sample, longest visible cast
    lengths: NDArray[np.float64]  # visible pairs: length
    pair_weights: NDArray[np.float64]  # visible pairs: pairs each stands for
    pair_ends: NDArray[np.int64]  # visible pairs: (N, 2) sample indices
    candidate_pairs: int
    cast_pairs: int


def sample_eyes(nav: NavMesh, mesh: CollisionMesh, grid_spacing: float = GRID_SPACING) -> Samples:
    """Standing eye positions over the nav mesh, minus those inside solid geometry."""
    eyes: list[tuple[float, float, float]] = []
    areas: list[int] = []
    weights: list[float] = []
    for area in sorted(nav.areas, key=lambda a: a.id):
        nw, se = area.north_west, area.south_east
        width, depth = abs(se[0] - nw[0]), abs(se[1] - nw[1])
        centre = area_center(area)
        points = [(centre[0], centre[1])]
        cols, rows = int(width // grid_spacing), int(depth // grid_spacing)
        if cols > 1 or rows > 1:
            cols, rows = max(cols, 1), max(rows, 1)
            for r in range(rows):
                for c in range(cols):
                    x = nw[0] + (c + 0.5) * (se[0] - nw[0]) / cols
                    y = nw[1] + (r + 0.5) * (se[1] - nw[1]) / rows
                    points.append((x, y))
        share = width * depth / len(points)
        for x, y in points:
            eyes.append((x, y, area_height_at(area, x, y) + EYE_HEIGHT))
            areas.append(area.id)
            weights.append(share)
    array = np.array(eyes, dtype=np.float64).reshape(-1, 3)
    inside = mesh.inside_solid(array)
    keep = ~inside
    return Samples(
        array[keep],
        np.array(areas, dtype=np.int64)[keep],
        np.array(weights, dtype=np.float64)[keep],
        int(inside.sum()),
        len(array),
    )


def _row_candidates(
    eyes: NDArray[np.float64], lo: int, hi: int, max_range: float
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Pairs (i, j) with lo <= i < hi, j > i and distance <= max_range."""
    dist = np.linalg.norm(eyes[lo:hi, None, :] - eyes[None, :, :], axis=2)
    mask = dist <= max_range
    mask &= np.arange(len(eyes))[None, :] > np.arange(lo, hi)[:, None]
    rows, cols = np.nonzero(mask)
    return rows.astype(np.int64) + lo, cols.astype(np.int64), dist[rows, cols]


def measure_field(
    mesh: CollisionMesh,
    samples: Samples,
    *,
    max_range: float = MAX_RANGE,
    long_length: float = LONG_LANE_LENGTH,
    max_short_pairs: int = MAX_SHORT_PAIRS,
    max_long_pairs: int = MAX_LONG_PAIRS,
    seed: int = SEED,
) -> Field:
    """Cast the candidate pairs (or a seeded subset of them) and gather what each sample sees."""
    eyes = samples.eyes
    count = len(eyes)
    short_total = long_total = 0
    for lo in range(0, count, _ROW_CHUNK):
        _, _, dist = _row_candidates(eyes, lo, min(lo + _ROW_CHUNK, count), max_range)
        long_total += int((dist >= long_length).sum())
        short_total += int((dist < long_length).sum())
    keep_short = min(1.0, max_short_pairs / short_total) if short_total else 1.0
    keep_long = min(1.0, max_long_pairs / long_total) if long_total else 1.0

    rng = np.random.default_rng(seed)
    visible_area = np.zeros(count)
    longest = np.zeros(count)
    lengths: list[NDArray[np.float64]] = []
    pair_weights: list[NDArray[np.float64]] = []
    pair_ends: list[NDArray[np.int64]] = []
    cast = 0
    for lo in range(0, count, _ROW_CHUNK):
        i, j, dist = _row_candidates(eyes, lo, min(lo + _ROW_CHUNK, count), max_range)
        share = np.where(dist >= long_length, keep_long, keep_short)
        chosen = rng.random(len(dist)) < share
        i, j, dist, share = i[chosen], j[chosen], dist[chosen], share[chosen]
        cast += len(dist)
        for start in range(0, len(dist), _CAST_BATCH):
            sl = slice(start, start + _CAST_BATCH)
            segments = np.stack([eyes[i[sl]], eyes[j[sl]]], axis=1)
            seen = mesh.visible_many(segments)
            a, b, d, w = i[sl][seen], j[sl][seen], dist[sl][seen], 1.0 / share[sl][seen]
            np.add.at(visible_area, a, w * samples.weights[b])
            np.add.at(visible_area, b, w * samples.weights[a])
            np.maximum.at(longest, a, d)
            np.maximum.at(longest, b, d)
            lengths.append(d)
            pair_weights.append(w)
            pair_ends.append(np.stack([a, b], axis=1))
    return Field(
        samples,
        visible_area,
        longest,
        np.concatenate(lengths) if lengths else np.zeros(0),
        np.concatenate(pair_weights) if pair_weights else np.zeros(0),
        np.concatenate(pair_ends) if pair_ends else np.zeros((0, 2), dtype=np.int64),
        short_total + long_total,
        cast,
    )


def weighted_quantile(values: NDArray[np.float64], weights: NDArray[np.float64], q: float) -> float:
    """The smallest value whose cumulative weight reaches share `q` of the total (0 when empty)."""
    if len(values) == 0:
        return 0.0
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    index = int(np.searchsorted(cumulative, q * cumulative[-1], side="left"))
    return float(values[order][min(index, len(values) - 1)])


def segments_cross_polyline(
    starts: NDArray[np.float64], ends: NDArray[np.float64], polyline: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """For N segments, whether each crosses a polyline when seen from above (x and y only).

    Touching counts as crossing."""
    result = np.zeros(len(starts), dtype=np.bool_)
    if len(starts) == 0 or len(polyline) < 2:
        return result
    p, r = starts[:, None, :2], (ends - starts)[:, None, :2]
    q, s = polyline[None, :-1, :2], (polyline[1:, :2] - polyline[:-1, :2])[None]

    def cross(u: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])

    denominator = cross(r, s)
    qp = q - p
    parallel = np.abs(denominator) < 1e-9
    safe = np.where(parallel, 1.0, denominator)
    t = cross(qp, s) / safe
    u = cross(qp, r) / safe
    hit = ~parallel & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    return np.asarray(hit.any(axis=1))
