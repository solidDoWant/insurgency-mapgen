"""The sight-line lint, the solver and the compiled-map check cast the same rays."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from mapgen.build.validate import check_sightlines
from mapgen.geometry import CollisionMesh
from mapgen.model.objectives import Objective, ObjectiveGraph, SpawnZone, Stage
from mapgen.spec import sightline
from mapgen.spec.lint import lint_data, load_yaml
from mapgen.spec.model import Spec, parse_spec
from mapgen.spec.rays import EYE_HEIGHTS, zone_pairs, zone_rays
from mapgen.spec.sightline import Scene, Zone, zone_points

Ray = tuple[tuple[float, float, float], tuple[float, float, float]]


def _area(ident: str, x: int) -> dict[str, Any]:
    return {"id": ident, "kind": "room", "min": [x, 0, 0], "size": [512, 512, 192]}


def _zone(x: int) -> dict[str, Any]:
    return {"min": [x, 0, 0], "size": [512, 512, 128]}


def _spec() -> Spec:
    data: dict[str, Any] = {
        "mapspec": 1,
        "map": {"name": "rays", "sky_height": 512, "light": {"pitch": -60, "yaw": 45, "brightness": 200}},
        "areas": [_area(f"a{i}", i * 528) for i in range(6)],
        "openings": [],
        "stages": [
            {
                "id": f"s{i}",
                "objective": {"kind": "capture", "zone": _zone(i * 1056)},
                "attackers": {"area": f"a{2 * i}", "zone": _zone(i * 1056), "points": 32},
                "defenders": {"area": f"a{2 * i + 1}", "zone": _zone(i * 1056 + 528), "points": 32},
            }
            for i in range(3)
        ],
    }
    spec, _ = parse_spec(data)
    assert spec is not None
    return spec


def _xyz(point: Sequence[float]) -> tuple[float, float, float]:
    x, y, z = map(float, point)
    return (x, y, z)


class _RecordingScene(Scene):
    batches: ClassVar[list[list[Ray]]] = []

    def first_clear(self, rays: list[Any]) -> int | None:
        _RecordingScene.batches.append([(_xyz(a), _xyz(b)) for a, b in rays])
        return None


class _RecordingMesh(CollisionMesh):
    def __init__(self) -> None:
        self.batches: list[list[Ray]] = []

    def visible_many(self, segments: ArrayLike) -> NDArray[np.bool_]:
        rays = np.asarray(segments)
        self.batches.append([(tuple(r[0]), tuple(r[1])) for r in rays.tolist()])
        return np.zeros(len(rays), dtype=bool)


def _graph(spec: Spec) -> ObjectiveGraph:
    def points(zone: Zone) -> tuple[tuple[float, float, float], ...]:
        return tuple((float(x), float(y), float(z)) for x, y, z in zone_points(spec, zone))

    stages = []
    for i, stage in enumerate(spec.stages):
        capture = points(Zone(stage.id, "capture"))
        (x0, y0, z0), (x1, y1, _) = capture[0], capture[-1]
        goal = Objective(
            stage.id, "capture_zone", capture[len(capture) // 2], "bsp", ((x0, y0, z0), (x1, y1, z0)), (), ()
        )
        att = SpawnZone(f"att{i}", 2, (), points(Zone(stage.id, "attackers")), (), ())
        dfn = SpawnZone(f"def{i}", 3, (), points(Zone(stage.id, "defenders")), (), ())
        stages.append(Stage(i, goal, att, dfn, ()))
    return ObjectiveGraph("m", 2, tuple(stages), ())


def test_lint_solver_and_validation_cast_the_same_pairs_and_heights(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _spec()
    monkeypatch.setattr(sightline, "Scene", _RecordingScene)
    _RecordingScene.batches = []
    lint_data(spec.model_dump(mode="json"))
    assert len(_RecordingScene.batches) == len(zone_pairs(3))
    mesh = _RecordingMesh()
    check_sightlines(_graph(spec), mesh)
    assert len(mesh.batches) == len(zone_pairs(3))
    pairs = zone_pairs(3)
    for (_, _, first, second), lint_rays, built_rays in zip(pairs, _RecordingScene.batches, mesh.batches, strict=True):
        if "capture" not in (first[1], second[1]):
            assert lint_rays == built_rays
        assert {(a[2], b[2]) for a, b in lint_rays} == {(a[2], b[2]) for a, b in built_rays}


def test_rays_use_standing_zone_top_and_crouched_eyes_at_both_ends() -> None:
    assert EYE_HEIGHTS == (69, 128, 46)
    rays = zone_rays([(0, 0, 0)], [(10, 0, 0)])
    assert sorted((a[2], b[2]) for a, b in rays) == sorted((a, b) for a in EYE_HEIGHTS for b in EYE_HEIGHTS)


def test_pairs_cover_each_stage_and_each_counterattack() -> None:
    assert zone_pairs(2) == [
        (0, False, (0, "capture"), (0, "attackers")),
        (0, False, (0, "capture"), (0, "defenders")),
        (0, False, (0, "attackers"), (0, "defenders")),
        (0, True, (0, "defenders"), (1, "attackers")),
        (1, False, (1, "capture"), (1, "attackers")),
        (1, False, (1, "capture"), (1, "defenders")),
        (1, False, (1, "attackers"), (1, "defenders")),
    ]


FIXTURES = Path(__file__).parent.parent / "fixtures" / "sightline_regression"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("seed12", "in stage s3 the capture zone and the defenders spawn zone"),
        (
            "seed12",
            "in the counterattack after stage s3 the defenders spawn zone and the attackers spawn zone of stage s4",
        ),
        ("seed17", "in stage s4 the capture zone and the attackers spawn zone"),
    ],
)
def test_lint_flags_the_sight_lines_the_compiled_check_found(name: str, expected: str) -> None:
    text = (FIXTURES / f"{name}.spec.yaml").read_text(encoding="utf-8")
    messages = [str(f) for f in lint_data(load_yaml(text)) if f.code == "spawn-sightline"]
    assert any(expected in m for m in messages), messages


def test_capture_points_include_the_corners_of_the_zone() -> None:
    spec = _spec()
    zone = spec.stages[0].objective
    assert zone is not None
    assert zone.zone is not None
    points = zone_points(spec, Zone("s0", "capture"))
    # A room's zone is written 8 units inside its walls, and the points sit on that written zone.
    assert (zone.zone.min[0] + 8, zone.zone.min[1] + 8, 0) in points
    assert (zone.zone.max[0] - 8, zone.zone.max[1] - 8, 0) in points
