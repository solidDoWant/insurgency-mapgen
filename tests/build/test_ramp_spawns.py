"""Spawn points keep their player hull clear of ramp wedges, by the rule lint uses."""

from typing import Any

from srctools import Keyvalues
from srctools.vmf import VMF

from mapgen.build.layout import make_layout
from mapgen.build.vmf import build_map
from mapgen.spec import parse_spec
from mapgen.spec.lint import lint_data, ramp_boxes

HULL_HALF = 16
HULL_HEIGHT = 72

RAMP_SPEC: dict[str, Any] = {
    "mapspec": 1,
    "map": {"name": "rampspawn", "sky_height": 512, "light": {"pitch": -60, "yaw": 45, "brightness": 200}},
    "areas": [
        {"id": "low", "kind": "yard", "min": [0, 0, 0], "size": [512, 512, 256]},
        {"id": "high", "kind": "room", "min": [528, 0, 64], "size": [512, 512, 192]},
    ],
    "openings": [
        {"id": "door_a", "between": ["low", "high"], "kind": "door", "offset": 64, "width": 96, "height": 128},
        {"id": "door_b", "between": ["low", "high"], "kind": "door", "offset": 320, "width": 96, "height": 128},
    ],
    "ramps": [{"id": "ramp_a", "opening": "door_a", "run": 128}, {"id": "ramp_b", "opening": "door_b", "run": 128}],
    "stages": [
        {
            "id": "stage_one",
            "objective": {"kind": "capture", "zone": {"min": [96, 160, 0], "size": [192, 192, 128]}},
            "attackers": {"area": "low", "zone": {"min": [320, 16, 0], "size": [192, 192, 128]}, "points": 8},
            "defenders": {"area": "high", "zone": {"min": [560, 16, 64], "size": [448, 192, 128]}, "points": 16},
        },
        {
            "id": "stage_two",
            "objective": {"kind": "capture", "zone": {"min": [752, 160, 64], "size": [192, 192, 128]}},
            "attackers": {"area": "low", "zone": {"min": [32, 16, 0], "size": [240, 144, 128]}, "points": 8},
            "defenders": {"area": "high", "zone": {"min": [560, 304, 64], "size": [448, 192, 128]}, "points": 16},
        },
    ],
}


def _spawn_origins(data: dict[str, Any]) -> list[tuple[float, float, float]]:
    spec, findings = parse_spec(data)
    assert spec is not None, findings
    vmf = VMF.parse(Keyvalues.parse(build_map(spec).vmf))
    origins = []
    for ent in vmf.by_class["ins_spawnpoint"]:
        if ent["objective_ring"]:
            continue
        x, y, z = (float(v) for v in ent["origin"].split())
        origins.append((x, y, z))
    return origins


def test_no_spawn_hull_overlaps_a_ramp_wedge() -> None:
    spec, _ = parse_spec(RAMP_SPEC)
    assert spec is not None
    wedges = make_layout(spec).wedges
    assert len(wedges) == 2
    origins = _spawn_origins(RAMP_SPEC)
    assert origins
    for x, y, z in origins:
        for wedge in wedges:
            overlaps = (
                x + HULL_HALF > wedge.lo[0]
                and x - HULL_HALF < wedge.hi[0]
                and y + HULL_HALF > wedge.lo[1]
                and y - HULL_HALF < wedge.hi[1]
                and z + HULL_HEIGHT > wedge.lo[2]
                and z < wedge.hi[2]
            )
            assert not overlaps, ((x, y, z), wedge.spec_id)


def test_lint_counts_only_cells_clear_of_the_ramp() -> None:
    # 16 grid cells fit the attacker zone, but the ramp takes some of them
    data = {**RAMP_SPEC, "stages": [dict(s) for s in RAMP_SPEC["stages"]]}
    data["stages"][0]["attackers"] = {**data["stages"][0]["attackers"], "points": 16}
    findings = [f for f in lint_data(data) if f.code == "spawn-zone-too-small"]
    assert [f.ids for f in findings] == [("stage_one", "low")]


def test_spec_without_ramps_keeps_its_spawn_points() -> None:
    data = {**RAMP_SPEC, "ramps": [], "openings": [dict(o) for o in RAMP_SPEC["openings"]]}
    assert len(_spawn_origins(data)) == 48


def test_ramp_boxes_match_the_built_wedges() -> None:
    spec, _ = parse_spec(RAMP_SPEC)
    assert spec is not None
    boxes = ramp_boxes(spec)["low"]
    wedges = make_layout(spec).wedges
    assert [(b.min, b.max) for b in boxes] == [(w.lo, w.hi) for w in wedges]
