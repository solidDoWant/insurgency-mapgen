"""The VMF writer, checked on the brush planes of the VMF it writes."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import ndimage
from srctools import Keyvalues, Vec
from srctools.vmf import VMF, Side, Solid

from mapgen.build.vmf import BuiltMap, build_map
from mapgen.cli import main
from mapgen.report.built import read_ids
from mapgen.spec import Spec, parse_spec
from mapgen.spec.lint import lint_data, load_yaml, shared_wall

FIRST = Path(__file__).parents[2] / "specs" / "examples" / "first.yaml"
CELL = 16


def _spec(data: object) -> Spec:
    spec, findings = parse_spec(data)
    assert spec is not None, findings
    return spec


def _first() -> Spec:
    data = load_yaml(FIRST.read_text(encoding="utf-8"))
    assert lint_data(data) == []
    return _spec(data)


def _ramp_spec() -> Spec:
    """Two rooms 32 units apart in floor height, joined by a door with a ramp, and a yard."""
    return _spec(
        {
            "mapspec": 1,
            "map": {"name": "ramps", "sky_height": 512, "light": {"pitch": -60, "yaw": 45, "brightness": 200}},
            "areas": [
                {"id": "low", "kind": "room", "min": [0, 0, 0], "size": [256, 256, 128]},
                {"id": "high", "kind": "room", "min": [272, 0, 32], "size": [256, 256, 128]},
                {"id": "court", "kind": "yard", "min": [0, 272, 0], "size": [256, 256, 128]},
            ],
            "openings": [
                {
                    "id": "ramp_door",
                    "between": ["low", "high"],
                    "kind": "door",
                    "offset": 64,
                    "width": 96,
                    "height": 96,
                },
                {
                    "id": "court_gap",
                    "between": ["low", "court"],
                    "kind": "gap",
                    "offset": 0,
                    "width": 64,
                    "height": 128,
                },
            ],
            "ramps": [{"id": "slope", "opening": "ramp_door", "run": 64}],
            "cover": [{"id": "crate", "area": "court", "min": [96, 368, 0], "size": [64, 64, 64]}],
        }
    )


def _outward_normal(side: Side) -> np.ndarray:
    """The side's plane normal as vbsp reads it: `(p0 - p1) x (p2 - p1)`, pointing out of the brush."""
    a, b, c = (np.array(tuple(p), dtype=float) for p in side.planes)
    return np.cross(a - b, c - b)


def _sides_facing_into_their_brush(solids: list[Solid]) -> list[tuple[int, str]]:
    """The sides whose plane, read the way vbsp reads it, faces the brush's own centre."""
    wrong = []
    for solid in solids:
        points = np.array([tuple(p) for side in solid.sides for p in side.planes], dtype=float)
        center = points.mean(axis=0)
        for side in solid.sides:
            origin = np.array(tuple(side.planes[0]), dtype=float)
            if float(np.dot(_outward_normal(side), center - origin)) >= 0:
                wrong.append((solid.id, side.mat))
    return wrong


class Built:
    """A built map read back from its VMF text."""

    def __init__(self, spec: Spec) -> None:
        self.spec = spec
        self.files: BuiltMap = build_map(spec)
        self.vmf = VMF.parse(Keyvalues.parse(self.files.vmf))
        self.group_names = {group.id: group.name for group in self.vmf.vis_tree}
        self.planes = {solid.id: self._planes(solid) for solid in self.vmf.brushes}
        self._stack_planes()

    @staticmethod
    def _planes(solid: Solid) -> list[tuple[np.ndarray, np.ndarray]]:
        planes = []
        for side in solid.sides:
            planes.append((_outward_normal(side), np.array(tuple(side.planes[0]), dtype=float)))
        return planes

    def _stack_planes(self) -> None:
        """All brushes' planes in two padded arrays, so ``solid_at`` tests every brush at once.

        A padding plane has a zero normal, which every point satisfies.
        """
        most = max((len(planes) for planes in self.planes.values()), default=0)
        count = len(self.planes)
        self._normals = np.zeros((count, most, 3))
        self._origins = np.zeros((count, most, 3))
        for i, planes in enumerate(self.planes.values()):
            for j, (normal, origin) in enumerate(planes):
                self._normals[i, j], self._origins[i, j] = normal, origin

    def brush_group(self, solid: Solid) -> str:
        assert len(solid.visgroup_ids) == 1, f"brush {solid.id} is not in exactly one visgroup"
        return self.group_names[next(iter(solid.visgroup_ids))]

    def brushes_of(self, spec_id: str) -> list[Solid]:
        return [solid for solid in self.vmf.brushes if self.brush_group(solid) == spec_id]

    def contains(self, solid: Solid, point: tuple[float, float, float]) -> bool:
        p = np.array(point, dtype=float)
        return all(float(np.dot(normal, p - origin)) <= 0 for normal, origin in self.planes[solid.id])

    def solid_at(self, point: tuple[float, float, float]) -> bool:
        offsets = np.einsum("bpk,bpk->bp", self._normals, np.array(point, dtype=float) - self._origins)
        return bool((offsets <= 0).all(axis=1).any())

    def solid_at_points(self, points: np.ndarray) -> np.ndarray:
        """Whether each row of `points` is inside any brush, testing all points per brush in one call."""
        inside = np.zeros(len(points), dtype=bool)
        for planes in self.planes.values():
            in_brush = np.ones(len(points), dtype=bool)
            for normal, origin in planes:
                in_brush &= (points - origin) @ normal <= 0
            inside |= in_brush
        return inside

    def bounds(self, solid: Solid) -> tuple[np.ndarray, np.ndarray]:
        points = np.array([tuple(p) for side in solid.sides for p in side.planes])
        return points.min(axis=0), points.max(axis=0)


@pytest.mark.parametrize("make", [_first, _ramp_spec], ids=["first", "ramps"])
def test_every_brush_is_in_the_visgroup_of_the_spec_id_that_made_it(make: Callable[[], Spec]) -> None:
    built = Built(make())
    spec = built.spec
    for solid in built.vmf.brushes:
        assert built.brush_group(solid) in {*spec.elements(), "map"}
    for area in spec.areas:
        brushes = built.brushes_of(area.id) or pytest.fail(f"area {area.id} has no brushes")
        for solid in brushes:
            low, high = built.bounds(solid)
            assert (low >= np.array(area.min) - 16).all()
            assert (high <= np.array(area.box.max) + 16).all() or area.kind == "yard"
    for cover in spec.cover:
        (solid,) = built.brushes_of(cover.id)
        low, high = built.bounds(solid)
        assert tuple(low) == cover.min
        assert tuple(high) == cover.box.max
    for ramp in spec.ramps:
        assert len(built.brushes_of(ramp.id)) == 1
    assert built.brushes_of("map"), "the hull has brushes"


def test_ids_file_maps_every_solid_to_its_spec_id() -> None:
    built = Built(_first())
    document = json.loads(built.files.ids)
    assert document["schema_version"] == 1
    assert {entry["id"]: entry["spec_id"] for entry in document["solids"]} == {
        solid.id: built.brush_group(solid) for solid in built.vmf.brushes
    }
    assert document["elements"]["crate_plaza"] == {"mins": [1040, 208, 0], "maxs": [1104, 272, 64]}


@pytest.mark.parametrize("make", [_first, _ramp_spec], ids=["first", "ramps"])
def test_build_is_byte_identical_across_runs(make: Callable[[], Spec]) -> None:
    assert build_map(make()) == build_map(make())


def _opening_box(spec: Spec, opening_id: str) -> tuple[np.ndarray, np.ndarray]:
    opening = next(o for o in spec.openings if o.id == opening_id)
    first, second = (next(a for a in spec.areas if a.id == name) for name in opening.between)
    wall = shared_wall(first.box, second.box)
    assert wall is not None
    low, high = [0, 0, 0], [0, 0, 0]
    gaps = sorted(
        (first.min[wall.normal], first.box.max[wall.normal], second.min[wall.normal], second.box.max[wall.normal])
    )
    low[wall.normal], high[wall.normal] = gaps[1], gaps[2]
    low[wall.along] = wall.start + opening.offset
    high[wall.along] = low[wall.along] + opening.width
    bottom = max(first.min[2], second.min[2]) + (opening.sill or 0)
    low[2], high[2] = bottom, bottom + opening.height
    return np.array(low), np.array(high)


@pytest.mark.parametrize("make", [_first, _ramp_spec], ids=["first", "ramps"])
def test_openings_are_gaps_of_the_spec_size_in_the_shared_wall(make: Callable[[], Spec]) -> None:
    built = Built(make())
    for opening in built.spec.openings:
        first, second = (next(a for a in built.spec.areas if a.id == name) for name in opening.between)
        wall = shared_wall(first.box, second.box)
        assert wall is not None
        low, high = _opening_box(built.spec, opening.id)
        mid = (low[wall.normal] + high[wall.normal]) / 2
        # Every 16-unit cell of the shared section is empty inside the opening and solid outside it.
        for along in range(wall.start, wall.start + wall.length, CELL):
            for z in range(wall.z_low, wall.z_high, CELL):
                point = [0.0, 0.0, z + CELL / 2]
                point[wall.normal], point[wall.along] = mid, along + CELL / 2
                inside = low[wall.along] <= along < high[wall.along] and low[2] <= z < high[2]
                other = any(_inside_opening(built.spec, o.id, point) for o in built.spec.openings if o.id != opening.id)
                if not other:
                    assert built.solid_at((point[0], point[1], point[2])) != inside, (opening.id, along, z)


def _inside_opening(spec: Spec, opening_id: str, point: list[float]) -> bool:
    low, high = _opening_box(spec, opening_id)
    return all(low[i] <= point[i] < high[i] for i in range(3))


def test_ramp_rises_from_the_lower_floor_to_the_higher_floor_through_the_opening() -> None:
    built = Built(_ramp_spec())
    # The ramp fills the door's width in the lower room, against the wall: 32 high at the wall, 0 at 64 units out.
    for y in (80.0, 120.0, 150.0):
        for depth in (4.0, 16.0, 32.0, 60.0):
            x = 256.0 - depth
            height = 32.0 * (1 - depth / 64.0)
            assert built.solid_at((x, y, height - 1)), (x, y)
            assert not built.solid_at((x, y, height + 1)), (x, y)
    assert not built.solid_at((256.0 - 70.0, 120.0, 4.0)), "the ramp stops after its run"
    assert not built.solid_at((200.0, 40.0, 4.0)), "the ramp is only as wide as the opening"
    assert not built.solid_at((200.0, 200.0, 4.0))


def test_cover_is_a_solid_box() -> None:
    built = Built(_ramp_spec())
    assert built.solid_at((128, 400, 32))
    assert built.solid_at((97, 369, 1))
    assert built.solid_at((159, 431, 63))
    assert not built.solid_at((95, 400, 32))
    assert not built.solid_at((128, 400, 65))


def _flood(built: Built) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hull = built.brushes_of("map")
    lows, highs = zip(*(built.bounds(solid) for solid in hull), strict=True)
    low = np.min(lows, axis=0)
    shape = tuple(int(n) for n in np.atleast_1d((np.max(highs, axis=0) - low) // CELL))
    solid = np.zeros(shape, dtype=bool)
    # One test per brush over the cells inside its bounds keeps this fast.
    for brush in built.vmf.brushes:
        b_low, b_high = built.bounds(brush)
        start = np.floor((b_low - low) / CELL).astype(int)
        stop = np.ceil((b_high - low) / CELL).astype(int)
        for index in np.ndindex(*(stop - start)):
            cell = start + np.array(index)
            center = low + (cell + 0.5) * CELL
            if built.contains(brush, (center[0], center[1], center[2])):
                solid[tuple(cell)] = True
    labels, _ = ndimage.label(~solid)
    return low, labels, solid


def test_every_area_is_sealed_inside_the_hull() -> None:
    built = Built(_first())
    low, labels, solid = _flood(built)
    outer = {int(v) for v in np.unique(labels[[0, -1], :, :])} | {int(v) for v in np.unique(labels[:, [0, -1], :])}
    reached: set[int] = set()
    for area in built.spec.areas:
        center = (np.array(area.min) + np.array(area.size) / 2 - low) // CELL
        label = int(labels[tuple(center.astype(int))])
        assert label != 0, f"the middle of {area.id} is solid"
        reached.add(label)
    assert not reached & (outer - {0})
    # The air an area's flood reaches is the areas and their openings, never the space around them.
    allowed = np.zeros_like(solid)
    # A yard is open up to the sky ceiling.
    boxes = [
        (
            np.array(a.min),
            np.array(a.box.max) if a.kind == "room" else np.array([*a.box.max[:2], built.spec.map.sky_height]),
        )
        for a in built.spec.areas
    ]
    boxes += [_opening_box(built.spec, o.id) for o in built.spec.openings]
    for b_low, b_high in boxes:
        s = ((b_low - low) // CELL).astype(int)
        e = ((b_high - low) // CELL).astype(int)
        allowed[s[0] : e[0], s[1] : e[1], s[2] : e[2]] = True
    flooded = np.isin(labels, list(reached))
    assert not (flooded & ~allowed).any(), "the flood from the areas escaped into the space around them"


def test_build_command_writes_the_vmf_and_the_id_map_and_refuses_a_bad_spec(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert main(["build", str(FIRST), "--out", str(out)]) == 0
    assert sorted(path.name for path in out.iterdir()) == [
        "materials",
        "mg_first_coop.ids.json",
        "mg_first_coop.txt",
        "mg_first_coop.vmf",
        "resource",
    ]
    bad = tmp_path / "bad.yaml"
    bad.write_text(FIRST.read_text(encoding="utf-8").replace("sky_height: 512", "sky_height: 500"), encoding="utf-8")
    assert main(["build", str(bad), "--out", str(tmp_path / "none")]) == 1
    assert not (tmp_path / "none").exists()


def test_report_reads_the_ids_file_the_build_writes(tmp_path: Path) -> None:
    path = tmp_path / "ids.json"
    path.write_text(Built(_first()).files.ids, encoding="utf-8")
    crate = next(element for element in read_ids(path) if element.id == "crate_plaza")
    assert crate.low == (1040.0, 208.0, 0.0)
    assert crate.high == (1104.0, 272.0, 64.0)


def _entities(built: Built, classname: str) -> list[Any]:
    return [ent for ent in built.vmf.entities if ent["classname"] == classname]


def test_every_entity_has_a_mapgen_id_listed_in_the_ids_file() -> None:
    built = Built(_first())
    assert built.vmf.entities
    for ent in built.vmf.entities:
        assert ent["mapgen_id"] in {*built.spec.elements(), "map"}
    document = json.loads(built.files.ids)
    assert {e["id"]: e["spec_id"] for e in document["entities"]} == {
        ent.id: ent["mapgen_id"] for ent in built.vmf.entities
    }


def test_map_has_lights_one_viewpoint_and_a_player_start() -> None:
    built = Built(_first())
    for classname in ("light_environment", "env_sun", "ins_viewpoint", "info_player_start"):
        assert len(_entities(built, classname)) == 1, classname
    assert _entities(built, "light_environment")[0]["pitch"] == "-60"


def test_each_room_has_one_light_under_its_ceiling_and_yards_have_none() -> None:
    built = Built(_first())
    rooms = [a for a in built.spec.areas if a.kind == "room"]
    assert rooms
    assert any(a.kind == "yard" for a in built.spec.areas)
    lights = _entities(built, "light")
    assert sorted(light["mapgen_id"] for light in lights) == sorted(a.id for a in rooms)
    by_id = {light["mapgen_id"]: light for light in lights}
    for room in rooms:
        x = room.box.min[0] + room.box.size[0] / 2
        y = room.box.min[1] + room.box.size[1] / 2
        assert by_id[room.id]["origin"].split() == [f"{v:g}" for v in (x, y, room.box.max[2] - 16)]
    assert all(light["_light"] == "238 227 196 50" for light in lights)


def test_each_stage_has_spawn_zones_for_both_teams_named_for_the_script() -> None:
    built = Built(_first())
    zones = _entities(built, "ins_spawnzone")
    assert len(zones) == 2 * len(built.spec.stages)
    for index, stage in enumerate(built.spec.stages):
        mine = [z for z in zones if z["mapgen_id"] == stage.id]
        assert sorted((z["targetname"], z["TeamNum"]) for z in mine) == [
            (f"spawnzone_{index + 1}", "2"),
            (f"spawnzone_{index + 1}", "3"),
        ]
        assert all(len(z.solids) == 1 for z in mine)


def test_spawn_points_sit_on_the_grid_inside_their_zone_and_clear_of_every_surface() -> None:
    built = Built(_first())
    spec = built.spec
    points = _entities(built, "ins_spawnpoint")
    for stage in spec.stages:
        for team, spawn in (("2", stage.attackers), ("3", stage.defenders)):
            assert spawn is not None
            mine = [
                p for p in points if p["mapgen_id"] == stage.id and p["TeamNum"] == team and not p["objective_ring"]
            ]
            assert len(mine) == spawn.points
            area = next(a for a in spec.areas if a.id == spawn.area)
            for point in mine:
                x, y, z = (float(v) for v in point["origin"].split())
                assert (x - spawn.zone.min[0] - 24) % 64 == 0
                assert (y - spawn.zone.min[1] - 24) % 64 == 0
                assert z == area.min[2]
                hull_lo = (x - 24, y - 24, z + 1)
                hull_hi = (x + 24, y + 24, z + 1 + 72 + 8)
                for solid in built.vmf.brushes:
                    low, high = built.bounds(solid)
                    if built.brush_group(solid) == "map":
                        continue
                    apart = any(hull_hi[i] <= low[i] or high[i] <= hull_lo[i] for i in range(3))
                    inside_solid = not apart
                    # Only the floor may touch the clearance box.
                    assert not inside_solid or high[2] <= hull_lo[2] + 0.5, (point["origin"], solid.id)


def test_capture_stages_have_a_linked_control_point_and_trigger_and_cache_stages_have_none() -> None:
    built = Built(_first())
    points = {p["targetname"]: p for p in _entities(built, "point_controlpoint")}
    triggers = _entities(built, "trigger_capture_zone")
    captures = [s.id for s in built.spec.stages if s.objective is not None and s.objective.kind == "capture"]
    assert sorted(points) == sorted(captures)
    assert sorted(t["controlpoint"] for t in triggers) == sorted(captures)
    for trigger in triggers:
        assert trigger["mapgen_id"] == trigger["controlpoint"]
        assert len(trigger.solids) == 1


def test_each_cache_has_a_named_explosion_just_above_it() -> None:
    built = Built(_first())
    explosions = _entities(built, "env_explosion")
    # The spec puts the stage_bunker cache at 1456 256 16, which the writer sets down on the floor (z 0).
    assert [(e["targetname"], e["origin"], e["iMagnitude"], e["spawnflags"]) for e in explosions] == [
        ("boom_stage_bunker", "1456 256 24", "500", "2")
    ]
    assert explosions[0]["mapgen_id"] == "stage_bunker"


def test_spawn_points_skip_cells_within_eight_units_of_cover_and_walls() -> None:
    spec = _spec(
        {
            "mapspec": 1,
            "map": {"name": "tight", "sky_height": 512, "light": {"pitch": -60, "yaw": 45, "brightness": 200}},
            "areas": [{"id": "hall", "kind": "room", "min": [0, 0, 0], "size": [128, 48, 128]}],
            "cover": [{"id": "crate", "area": "hall", "min": [88, 0, 0], "size": [16, 48, 32]}],
            "stages": [
                {
                    "id": "only",
                    "attackers": {"area": "hall", "zone": {"min": [0, 0, 0], "size": [128, 48, 128]}, "points": 3},
                    "defenders": {"area": "hall", "zone": {"min": [0, 0, 0], "size": [128, 48, 128]}, "points": 3},
                }
            ],
        }
    )
    built = Built(spec)
    origins = sorted(p["origin"] for p in _entities(built, "ins_spawnpoint") if p["TeamNum"] == "2")
    # x=72 is within 8 units of the crate and x=120 is within 8 of the wall; only x=24 is clear.
    assert origins == ["24 24 0"]


ALLOWED_MATERIALS = {"dev/dev_measuregeneric01", "tools/toolsnodraw", "tools/toolsskybox", "tools/toolstrigger"}


@pytest.mark.parametrize("make", [_first, _ramp_spec], ids=["first", "ramps"])
def test_every_side_uses_a_material_the_game_has(make: Callable[[], Spec]) -> None:
    built = Built(make())
    sides = [side for solid in built.vmf.brushes for side in solid.sides]
    sides += [side for ent in built.vmf.entities for solid in ent.solids for side in solid.sides]
    assert {side.mat for side in sides} <= ALLOWED_MATERIALS


@pytest.mark.parametrize("make", [_first, _ramp_spec], ids=["first", "ramps"])
def test_a_face_that_borders_open_air_even_in_part_is_visible(make: Callable[[], Spec]) -> None:
    built = Built(make())
    checked = 0
    for solid in built.vmf.brushes:
        if built.brush_group(solid) == "map":
            continue
        low, high = built.bounds(solid)
        for side in solid.sides:
            normal = _outward_normal(side)
            axis = int(np.argmax(np.abs(normal)))
            if side.mat == "tools/toolsskybox" or abs(normal[axis]) != np.abs(normal).sum():
                continue
            u, v = [i for i in range(3) if i != axis]
            sign = np.sign(normal[axis])
            plane = side.planes[0][axis]
            cus, cvs = np.meshgrid(np.arange(low[u] + 4, high[u], 8), np.arange(low[v] + 4, high[v], 8), indexing="ij")
            probes = np.zeros((cus.size, 3))
            probes[:, axis], probes[:, u], probes[:, v] = plane + sign * 0.5, cus.ravel(), cvs.ravel()
            in_area = np.zeros(len(probes), dtype=bool)
            for a in built.spec.areas:
                in_area |= ((probes >= np.array(a.min)) & (probes < np.array(a.box.max))).all(axis=1)
            visible_expected = bool(in_area.any() and (~built.solid_at_points(probes[in_area])).any())
            checked += 1
            if visible_expected:
                assert side.mat == "dev/dev_measuregeneric01", (solid.id, built.brush_group(solid))
    assert checked


def test_plane_winding_check_accepts_the_brushes_srctools_writes() -> None:
    vmf = VMF()
    solid = vmf.make_prism(Vec(0, 0, 0), Vec(64, 32, 16)).solid
    assert _sides_facing_into_their_brush([solid]) == []
    for side in solid.sides:
        side.planes.reverse()
    assert len(_sides_facing_into_their_brush([solid])) == len(solid.sides)


@pytest.mark.parametrize("make", [_first, _ramp_spec], ids=["first", "ramps"])
def test_every_side_plane_faces_out_of_its_brush(make: Callable[[], Spec]) -> None:
    built = Built(make())
    solids = list(built.vmf.brushes) + [solid for ent in built.vmf.entities for solid in ent.solids]
    assert solids
    assert _sides_facing_into_their_brush(solids) == []


def test_spawn_entities_carry_the_keyvalues_of_the_stock_coop_maps() -> None:
    built = Built(_first())
    for zone in _entities(built, "ins_spawnzone"):
        assert zone["StartDisabled"] == "1"
        assert zone["spawnflags"] == "2"
    models = {"2": "models/characters/security_light.mdl", "3": "models/characters/insurgent_light.mdl"}
    points = _entities(built, "ins_spawnpoint")
    assert {p["TeamNum"] for p in points} == {"2", "3"}
    for point in points:
        assert point["model"] == models[point["TeamNum"]]
        assert point["spawnflags"] == "1"
