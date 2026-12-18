"""The one ray sampler behind the spec sight-line lint, the `sightlines` solver and the compiled-map check.

The three must test the same rays, or a spec that passes the lint fails the compiled validation late.
This module fixes the three things they share: the floor sample points of a zone, the eye heights a ray
starts and ends at, and the zone pairs tested for each stage and counterattack. They differ only in the
geometry the rays are cast against (spec boxes or the compiled mesh).
"""

from collections.abc import Iterable, Sequence

from mapgen.model.spawnsafety import EYE_HEIGHT

Point = tuple[int, int, int]
Ray = tuple[tuple[float, float, float], tuple[float, float, float]]

EYE_STANDING = int(EYE_HEIGHT)
EYE_CROUCHED = 46
# The top of a 128-high zone: a player on a ledge or a tall spawn looks along it.
EYE_ZONE_TOP = 128
# Ordered: standing first, then the top of the zone, then crouched; the first ray that gets through is reported.
EYE_HEIGHTS = (EYE_STANDING, EYE_ZONE_TOP, EYE_CROUCHED)
SAMPLES_PER_AXIS = 3


def zone_rays(first: Sequence[Sequence[float]], second: Sequence[Sequence[float]]) -> list[Ray]:
    """Every ray between floor points of two zones: each eye height at one end against each at the other.

    Order is by start eye height, then end eye height, then the points, so the first clear ray is the same
    wherever the rays are cast.
    """
    return [
        ((a[0], a[1], a[2] + eye_a), (b[0], b[1], b[2] + eye_b))
        for eye_a in EYE_HEIGHTS
        for eye_b in EYE_HEIGHTS
        for a in first
        for b in second
    ]


def zone_pairs(count: int) -> list[tuple[int, bool, tuple[int, str], tuple[int, str]]]:
    """The zone pairs to test for `count` stages, as (stage index, counterattack, first, second).

    A zone is (stage index, role) with role `attackers`, `defenders` or `capture`. Each stage pairs its
    capture zone with both spawn zones and the two spawn zones with each other. The counterattack after a
    stage pairs its defenders' zone with the next stage's attackers' zone; the last stage adds none.
    """
    pairs: list[tuple[int, bool, tuple[int, str], tuple[int, str]]] = []
    for i in range(count):
        pairs.append((i, False, (i, "capture"), (i, "attackers")))
        pairs.append((i, False, (i, "capture"), (i, "defenders")))
        pairs.append((i, False, (i, "attackers"), (i, "defenders")))
        if i + 1 < count:
            pairs.append((i, True, (i, "defenders"), (i + 1, "attackers")))
    return pairs


def grid_axis(low: int, high: int) -> list[int]:
    """`SAMPLES_PER_AXIS` evenly spread coordinates from `low` to `high`, deduplicated and sorted."""
    steps = SAMPLES_PER_AXIS - 1
    return sorted({low + (high - low) * i // steps for i in range(SAMPLES_PER_AXIS)})


# Most points of a zone used as ray ends, picked evenly from the sorted points.
MAX_ZONE_POINTS = 9


def spread_points[T: tuple[float, ...]](points: Iterable[T]) -> list[T]:
    """At most `MAX_ZONE_POINTS` of the distinct points, sorted and picked evenly from first to last."""
    ordered = sorted(set(points))
    if len(ordered) <= MAX_ZONE_POINTS:
        return ordered
    return [ordered[i * (len(ordered) - 1) // (MAX_ZONE_POINTS - 1)] for i in range(MAX_ZONE_POINTS)]
