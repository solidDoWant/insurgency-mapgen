"""Spawn points face the way out of their area, and ring points face their objective."""

from math import atan2, degrees, hypot
from typing import Any

from srctools import Keyvalues
from srctools.vmf import VMF, Entity

from mapgen.build.vmf import build_map
from mapgen.spec import parse_spec

SPEC: dict[str, Any] = {
    "mapspec": 1,
    "map": {"name": "facing", "sky_height": 512, "light": {"pitch": -60, "yaw": 45, "brightness": 200}},
    "areas": [
        {"id": "hall", "kind": "yard", "min": [0, 0, 0], "size": [1024, 512, 256]},
        {"id": "den", "kind": "room", "min": [0, 528, 0], "size": [512, 512, 192]},
    ],
    "openings": [
        {"id": "door", "between": ["hall", "den"], "kind": "door", "offset": 192, "width": 96, "height": 128},
    ],
    "stages": [
        {
            "id": "stage_one",
            "objective": {"kind": "capture", "zone": {"min": [704, 160, 0], "size": [192, 192, 128]}},
            "attackers": {"area": "hall", "zone": {"min": [16, 16, 0], "size": [256, 192, 128]}, "points": 8},
            "defenders": {"area": "den", "zone": {"min": [16, 560, 0], "size": [480, 224, 128]}, "points": 16},
        },
    ],
}


def _angle_gap(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def _yaw(ent: Entity) -> float:
    pitch, yaw, roll = (float(v) for v in ent["angles"].split())
    assert (pitch, roll) == (0, 0)
    assert yaw == int(yaw)
    return yaw


def _points(data: dict[str, Any]) -> list[Entity]:
    spec, findings = parse_spec(data)
    assert spec is not None, findings
    return list(VMF.parse(Keyvalues.parse(build_map(spec).vmf)).by_class["ins_spawnpoint"])


def _origin(ent: Entity) -> tuple[float, float]:
    x, y, _ = (float(v) for v in ent["origin"].split())
    return x, y


def test_zone_points_face_the_exit_toward_the_objective() -> None:
    den = [p for p in _points(SPEC) if not p["objective_ring"] and _origin(p)[1] > 528]
    assert den
    for point in den:
        x, y = _origin(point)
        # The door sits on the den's -Y wall, centred at x=240.
        want = degrees(atan2(528 - y, 240 - x))
        assert _angle_gap(_yaw(point), want) <= 45


def test_ring_points_face_the_control_point() -> None:
    ring = [p for p in _points(SPEC) if p["objective_ring"]]
    assert ring
    for point in ring:
        x, y = _origin(point)
        assert hypot(800 - x, 256 - y) > 0
        want = degrees(atan2(256 - y, 800 - x))
        assert _angle_gap(_yaw(point), want) <= 1


def test_spawn_facing_is_byte_identical_across_builds() -> None:
    spec, _ = parse_spec(SPEC)
    assert spec is not None
    assert build_map(spec).vmf == build_map(spec).vmf
