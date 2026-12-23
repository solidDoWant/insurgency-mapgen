"""The check every region export runs on each map: does the collision mesh hold the ground the nav areas stand on?

For each nav area centre the check reads the mesh:

- `no_floor`: no mesh surface from `FLOOR_REACH_UP` above the centre down to `HULL_HEIGHT` below it.
- `in_solid`: the point `CROUCH_MIDDLE` above the centre (the middle of a crouching player's hull) is inside
  closed geometry.
- `off_by_step` and `off_by_reach`: the first floor under the centre is more than `STEP_HEIGHT` or
  `FLOOR_REACH_DOWN` (the reach the region sampler trusts) from the area's height.

`in_solid_sources` breaks the `in_solid` count down by what the first face that a ray from the point meets belongs
to (`CollisionMesh.face_sources`). Points it cannot name, all of them when the mesh has no such names, count as
`unattributed`, so the split always adds up to the `in_solid` count.

- `ladder_defects`: the ladder edges that cannot be climbed (`RegionSource.ladder_defects`: no climb, or a foot
  off the floor of its area), by reason. The region data leaves them out; the check fails a map where more than
  `LADDER_DEFECT_LIMIT` of its ladder edges are such, which says the ladder data of the map is wrong as a whole.

- `props` (`mapgen.geometry.collision.prop_shapes`): the solid props, static ones and those of entities, with how many
  have a shape in the mesh, a model without one, and no model at all. A prop with no model is missing from the mesh
  without a trace, so the check fails and names it, unless the export allows it.

The report also holds the map's `unknown_classes`, the brush entity classes the exporter neither keeps as solid
nor knows to leave out (`mapgen.geometry.collision.unknown_brush_classes`).

`failures` says why a report fails: a share of the areas past its limit in `LIMITS`, or any unknown class. The
limits come from the thirteen stock maps (`docs/dev/sim-trainer.md`, Region export check).
"""

from __future__ import annotations

import platform
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.map import SimMap
from mapgen.sim.regions import FLOOR_REACH_DOWN, FLOOR_REACH_UP, LADDER_OFF_FLOOR, LADDER_TOO_SHORT, RegionSource

SCHEMA: Final = "sim_export_check"
VERSION: Final = 4
# A standing player's hull is 72 units tall, a crouching one's 36; a player steps up 18 units without a jump.
HULL_HEIGHT: Final = 72.0
CROUCH_MIDDLE: Final = 18.0
STEP_HEIGHT: Final = 18.0
# The most share of a map's nav areas each check may count before the export fails: twice the worst of the thirteen
# stock maps, and at least 1 %. The worst are 0.16 % for no_floor and off_by_reach and 9.04 % for in_solid, which
# was measured with displacements counted and over-counts: `CollisionMesh.inside_solid` takes an area in the open
# for one inside geometry where the mesh is not closed (sky sides are left out). It now leaves displacements out, so
# the real shares are lower. The table is in `docs/dev/sim-trainer.md`, Region export check.
LIMITS: Final = {"in_solid": 0.18, "no_floor": 0.01, "off_by_reach": 0.01}
# The most share of a map's ladder edges that cannot be climbed before the export fails: twice the worst of the
# community maps with ladders (24 %), rounded up.
LADDER_DEFECT_LIMIT: Final = 0.5
CHECKS: Final = ("no_floor", "in_solid", "off_by_step", "off_by_reach")


def processor_name() -> str:
    """The model of this machine's processor. Two processors round the last digits of a map file in different ways, so
    a map is compared byte for byte only on the kind that built it."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def check_export(
    sim: SimMap, mesh: CollisionMesh, unknown_classes: Mapping[str, int], props: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The check's report of one exported map: the number of areas, the count and share of each check, the unknown
    brush classes with their entity counts, and `props` (`prop_shapes`)."""
    centres = np.array([a.center for a in sim.areas], np.float64).reshape(-1, 3)
    probes = centres.copy()
    probes[:, 2] += FLOOR_REACH_UP
    floor = mesh.floor_below(probes) if len(centres) else np.zeros(0)
    found = np.isfinite(floor)
    gap = np.where(found, np.abs(floor - centres[:, 2]), 0.0)
    middles = centres.copy()
    middles[:, 2] += CROUCH_MIDDLE
    inside = mesh.inside_solid_faces(middles) if len(centres) else np.zeros(0, np.int64)
    sources: dict[str, int] = {}
    if mesh.face_sources is not None:
        for source in mesh.face_sources[inside[inside >= 0]]:
            sources[str(source)] = sources.get(str(source), 0) + 1
    unattributed = int((inside >= 0).sum()) - sum(sources.values())
    if unattributed > 0:
        sources["unattributed"] = unattributed
    counts = {
        "no_floor": int((~found | (floor < centres[:, 2] - HULL_HEIGHT)).sum()),
        "in_solid": int((inside >= 0).sum()),
        "off_by_step": int((found & (gap > STEP_HEIGHT)).sum()),
        "off_by_reach": int((found & (gap > FLOOR_REACH_DOWN)).sum()),
    }
    areas = len(centres)
    source = RegionSource(sim, mesh)
    defects = source.ladder_defects
    ladder_edges = sum(d.get("kind") == "ladder" for *_, d in sim.graph("human").edges(data=True))
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "map": sim.map_name,
        "areas": areas,
        "checks": {
            name: {"count": counts[name], "share": round(counts[name] / areas, 6) if areas else 0.0} for name in CHECKS
        },
        "ladder_defects": {
            "edges": len(defects),
            "ladder_edges": ladder_edges,
            LADDER_OFF_FLOOR: sum(r == LADDER_OFF_FLOOR for r in defects.values()),
            LADDER_TOO_SHORT: sum(r == LADDER_TOO_SHORT for r in defects.values()),
        },
        "in_solid_sources": dict(sorted(sources.items())),
        "limits": dict(sorted(LIMITS.items())),
        "unknown_classes": dict(sorted(unknown_classes.items())),
        "props": dict(props or {}),
    }


def failures(report: Mapping[str, Any], *, missing_models: bool = False) -> list[str]:
    """Why the report fails, one line per reason; empty when it passes. With `missing_models`, a solid prop whose model
    is nowhere is no reason."""
    name = report["map"]
    sources = report.get("in_solid_sources", {})
    detail = ", ".join(f"{source} {count}" for source, count in sorted(sources.items(), key=lambda i: (-i[1], i[0])))
    reasons = [
        (
            f"{name}: {check} in {report['checks'][check]['count']} of {report['areas']} nav areas "
            f"({report['checks'][check]['share']:.2%}), more than the limit of {limit:.0%}"
            + (f" (by source: {detail})" if check == "in_solid" and detail else "")
        )
        for check, limit in sorted(LIMITS.items())
        if report["checks"][check]["share"] > limit
    ]
    ladders = report.get("ladder_defects", {"edges": 0, "ladder_edges": 0})
    if ladders["edges"] > LADDER_DEFECT_LIMIT * ladders["ladder_edges"]:
        reasons.append(
            f"{name}: {ladders['edges']} of {ladders['ladder_edges']} ladder edges cannot be climbed "
            f"({LADDER_TOO_SHORT} {ladders[LADDER_TOO_SHORT]}, {LADDER_OFF_FLOOR} {ladders[LADDER_OFF_FLOOR]}), "
            f"more than the limit of {LADDER_DEFECT_LIMIT:.0%}"
        )
    reasons += [
        f"{name}: {count} brush entities of class {cls!r}, which the exporter does not know: add it to the solid or "
        "the left-out classes in mapgen.geometry.collision"
        for cls, count in report["unknown_classes"].items()
    ]
    if not missing_models:
        reasons += [
            f"{name}: no model {model!r} for {count} solid props, so they are missing from the mesh: import the corpus "
            "again from a game install, or allow it with --allow-missing-models"
            for model, count in report.get("props", {}).get("missing", {}).items()
        ]
    return reasons


__all__ = ["CHECKS", "LIMITS", "SCHEMA", "VERSION", "check_export", "failures", "processor_name"]
