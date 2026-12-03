"""Compare the shape of two nav meshes: ours against a stock map's.

Bots pick patrol and guard destinations from the nav (areas, area attributes, hiding spots, encounter paths,
place names and the Insurgency per-area data). This lists those features for both meshes and the ones that
differ, as JSON that is the same for the same inputs.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from typing import Any, Final

from mapgen.model.nav import AreaAttribute, HidingSpotFlag, NavMesh

SCHEMA_VERSION: Final = 2
_SPOT_VALUES: Final = 8


def _bit_counts(values: Iterable[int], names: dict[int, str]) -> dict[str, int]:
    """How many values have each named bit set; bits without a name count under ``bit_<n>``."""
    counts: Counter[str] = Counter()
    for value in values:
        for bit in range(32):
            if value >> bit & 1:
                counts[names.get(1 << bit, f"bit_{bit}")] += 1
    return dict(sorted(counts.items()))


def _top(values: Iterable[int | None], limit: int = _SPOT_VALUES) -> dict[str, int]:
    """The ``limit`` most common values (ties by value) as text keys; ``none`` stands for a missing value."""
    counts = Counter("none" if v is None else str(v) for v in values)
    best = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return dict(sorted(best))


def hiding_spots_within(mesh: NavMesh, point: tuple[float, float, float], radius: float) -> int:
    """How many hiding spots lie within ``radius`` units of ``point`` (straight-line distance)."""
    return sum(1 for a in mesh.areas for s in a.hiding_spots if math.dist(s.position, point) <= radius)


def describe(mesh: NavMesh) -> dict[str, Any]:
    """The features of one mesh that bots could read, as plain numbers."""
    areas = mesh.areas
    spots = [spot for area in areas for spot in area.hiding_spots]
    sizes = [(a.south_east[0] - a.north_west[0]) * (a.south_east[1] - a.north_west[1]) for a in areas]
    sides = [max(a.south_east[0] - a.north_west[0], a.south_east[1] - a.north_west[1]) for a in areas]
    count = len(areas)
    return {
        "version": mesh.version,
        "sub_version": mesh.sub_version,
        "is_analyzed": mesh.is_analyzed,
        "area_count": count,
        "ladder_count": len(mesh.ladders),
        "area_size_mean": round(sum(sizes) / count, 1) if count else 0.0,
        "area_side_max": round(max(sides), 1) if sides else 0.0,
        "area_size_max": round(max(sizes), 1) if sizes else 0.0,
        "area_attributes": _bit_counts((a.attributes for a in areas), {int(m): m.name.lower() for m in AreaAttribute}),
        "hiding_spot_count": len(spots),
        "hiding_spots_per_area": round(len(spots) / count, 3) if count else 0.0,
        "hiding_spot_flags": _bit_counts((s.flags for s in spots), {int(m): m.name.lower() for m in HidingSpotFlag}),
        "hiding_spot_flag_values": _top(s.flags for s in spots),
        "hiding_spot_insurgency_data": _top(s.insurgency_data for s in spots),
        "encounter_path_count": sum(len(a.encounter_paths) for a in areas),
        "place_names": list(mesh.places),
        "named_area_count": sum(1 for a in areas if a.place_index != 0),
        "insurgency_area_data": _top(a.insurgency_area_data for a in areas),
        "visible_area_links": sum(len(a.visible_areas) for a in areas),
    }


def compare(
    ours: NavMesh,
    stock: NavMesh,
    points: Iterable[tuple[float, float, float]] = (),
    radius: float = 1500.0,
) -> dict[str, Any]:
    """Both meshes' features, and the keys on which they differ.

    With ``points`` (for example control point positions), each mesh also lists how many
    hiding spots lie within ``radius`` units of each point.
    """
    a, b = describe(ours), describe(stock)
    near = list(points)
    if near:
        for desc, mesh in ((a, ours), (b, stock)):
            desc["hiding_spots_near_points"] = [hiding_spots_within(mesh, p, radius) for p in near]
    differences = {key: {"ours": a[key], "stock": b[key]} for key in sorted(a) if a[key] != b[key]}
    return {"schema_version": SCHEMA_VERSION, "ours": a, "stock": b, "differences": differences}


def compare_json(
    ours: NavMesh,
    stock: NavMesh,
    points: Iterable[tuple[float, float, float]] = (),
    radius: float = 1500.0,
) -> str:
    return json.dumps(compare(ours, stock, points, radius), indent=2, sort_keys=True) + "\n"
